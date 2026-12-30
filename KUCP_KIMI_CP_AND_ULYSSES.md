# KUCP Combines Kimi CP and Ulysses for KDA

A document spans 64 GPUs. Each GPU needs the incoming state of all 96 attention heads to process its own tokens. How many heads does it need to scan across the document?

**One or two.** The original [Kimi CP algorithm](https://arxiv.org/html/2607.24653v2#S5.SS1.SSS2) uses AllGather so that every GPU can reconstruct its own entry state. That gives each GPU a copy of every other GPU's summaries for all 96 heads. We can instead give each head a single owner, have the owner compute all the entry states for that head, and send each state to the GPU that needs it.

I call this **Kimi–Ulysses Context Parallelism (KUCP)**. It keeps the recurrence from Kimi's KDA Context Parallelism (KCP) and borrows the idea of dividing work by head from Ulysses. The switch to head ownership happens **after** each GPU has summarized its local tokens.

For a single document at CP64, this cut the average data received per GPU from **1,134 MiB to 29.53 MiB** per Kimi Delta Attention (KDA) forward and backward pair. The 256K run took **4.075 ms**, down from **9.729 ms** with Kimi CP AllGather. Doubling the window to 512K increased the work on local tokens, while the communication volume stayed the same.

![One document at CP64 with 96 heads. Kimi CP AllGather and KUCP receive 1,134 and 29.53 MiB per rank on average. Forward and backward take 9.729 and 4.075 ms at 256K, then 11.944 and 5.714 ms at 512K.](pictures/kucp-traffic.png)

*The baseline is the AllGather implementation of Kimi CP in [upstream cuDNN Frontend](https://github.com/NVIDIA/cudnn-frontend/commit/387fe3a27804c913f1af5ef7e6d569617a06d326). The comparison uses [head exchange in #4202](https://github.com/NVIDIA/cudnn-frontend/pull/4202). Both paths use one summary row per rank for a single document.*

## What does a rank need from its neighbors?

Consider rank 2 of a four-rank document. It can read its own tokens immediately. The missing input is the state after ranks 0 and 1. For one head, let **S** be the incoming state. The tokens on rank **r** transform it according to

```math
F_r(S) = S M_r + H_r.
```

Here **H** is the state produced by running the fragment from zero, and **M** describes how the fragment transforms an existing state. Both depend only on local tokens. This is the construction in [Kimi K3, section 5.1.2](https://arxiv.org/html/2607.24653v2#S5.SS1.SSS2), written with the value dimension first to match the [cuDNN KDA implementation](https://github.com/NVIDIA/cudnn-frontend/blob/fa939a03043b84b91d683c68725d657f473d9c52/docs/operations/linear_attention/kda_cp.md).

Starting the document at zero gives rank 2 the following entry state.

```math
S_2 = F_1(F_0(0)) = H_0 M_1 + H_1.
```

A plain sum would lose the effect of rank 1 on the earlier state. Order matters within a head. Across heads, however, the computations are independent. Head 5 can compute its entry state without reading head 6.

## Where the Ulysses idea fits

Back on 64 GPUs, follow the pair **(H, M)** for head 5 on rank 0. With Kimi CP, AllGather delivers that pair to the other 63 ranks. Each rank uses the preceding pairs to reconstruct its own entry state. With KUCP, the pair goes to the owner of head 5. That owner walks the document once and records the state just before each rank's fragment.

[DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509) uses AllToAll to switch from owning a range of tokens to owning a subset of heads across the sequence. We apply that switch to KCP summaries. Q, K, V and the token-level gates stay on the original ranks. Only the boundary calculation changes hands.

## Follow a pair of heads through four collectives

For a smaller example, give four ranks ten heads. Assign consecutive groups of **2, 3, 2 and 3** heads. Rank 2 owns heads 5 and 6. It has two jobs that are easy to confuse. As a token rank it needs all ten entry states for its own tokens. As a head owner it computes two entry states for every token rank.

![Two four-by-four matrices of head counts. Each token rank sends 2, 3, 2 and 3 summaries to the four owners. Each owner returns its own number of states to every token rank, transposing the split matrix.](pictures/kucp-uneven-splits.png)

1. **Forward, send summaries.** Every token rank sends the pair **(H, M)** for heads 5 and 6 to rank 2. Rank 2 receives four pairs per head, including its own.
2. **Forward, return states.** Rank 2 scans those pairs. For each fragment it returns the state *before* applying that fragment's update. It keeps its shard of **M** for backward.
3. **Backward, send gradient updates.** Each token rank sends the local contribution **G** for heads 5 and 6 to rank 2. The saved transitions let the owner run the same chain in reverse.
4. **Backward, return gradients.** Rank 2 sends the boundary gradients back to the token ranks in head order.

If **D** is the gradient with respect to a boundary state, the reverse step is

```math
D_r = D_{r+1} M_r^{\mathsf T} + G_r.
```

The two return exchanges invert the split sizes. Read row R2 of the left matrix and column R2 of the right matrix. Rank 2 sends two, three, two and three heads to the owners, then gets exactly those ranges back. No head needs padding.

## Why the traffic falls by a factor of 38.4

Count the bytes a rank **receives from other ranks** for one document and one forward and backward pair. Average over the group. A local copy contributes zero. The count excludes protocol overhead and any forwarding by the collective implementation.

Let **P** be the rank count, **N** the head count and **d** the common key and value width. A row containing one FP32 matrix for each head takes **B** bytes. Write **f** for the fraction of destinations on other ranks.

```math
B = 4 N d^2, \qquad f = \frac{P-1}{P}.
```

**Kimi CP AllGather** receives **H** and **M** from each of the other ranks in forward. The cuDNN implementation saves the transitions, so backward gathers only **G**. Each rank receives three matrices per head from each peer.

**KUCP** sends **H** and **M** to their owners and gets one state back. Backward sends **G** and gets one boundary gradient back. Each of these five matrices has one destination. Averaged over all ranks, the remote fraction is **f** even when some owners handle more heads than others.

```math
\begin{aligned}
V_{\mathrm{KCP}} &= (2+1)B(P-1), \\
V_{\mathrm{KUCP}} &= (2+1+1+1)B f, \\
\frac{V_{\mathrm{KCP}}}{V_{\mathrm{KUCP}}} &= \frac{3P}{5}.
\end{aligned}
```

At CP64 with 96 heads of width 128, **B** is 6 MiB. Kimi CP receives **3 × 6 × 63 = 1,134 MiB**. KUCP receives **5 × 6 × 63 / 64 = 29.53 MiB** on average. The ratio depends on group size alone for this exchange.

| Ranks | Kimi CP AllGather | KUCP mean | Kimi CP / KUCP |
|---|---:|---:|---:|
| 32 | 558 MiB | 29.06 MiB | 19.2× |
| 64 | 1,134 MiB | 29.53 MiB | 38.4× |

Both algorithms already summarize a whole token range with fixed-size matrices. The saving comes from eliminating the copies sent to ranks that no longer scan those heads.

## What the average hides

The [uneven split in #4202](https://github.com/NVIDIA/cudnn-frontend/blob/fa939a03043b84b91d683c68725d657f473d9c52/python/cudnn/linear_attention/_kimi_cp_pieces.py#L106-L163) gives rank **r** the heads between two consecutive cuts, each computed as the integer part of **r N / P**. With 96 heads over 64 ranks, adjacent owners alternate between one and two heads. Any eight consecutive ranks own twelve heads.

An owner of **h** heads receives three summary matrices per owned head from each peer. As a token rank it receives two returned matrices for every head owned elsewhere.

```math
V_{\mathrm{recv}}(h)
= 4d^2 \left[3h(P-1) + 2(N-h)\right].
```

A one-head owner receives **23.69 MiB**. A two-head owner receives **35.38 MiB**. Both contribute to the 29.53 MiB mean, but a step finishes only when the slowest rank finishes. The two-head owner has twice as many heads to scan and about 49% more data to receive.

## What changes with packed documents?

Suppose document A ends on rank 2 and document B starts there. A began on an earlier rank, so it needs an incoming state in forward. B continues onto a later rank, so it needs an incoming gradient in backward. The scan resets at the document boundary.

When two crossing documents meet like this, the upstream cuDNN implementation reserves two summary rows per rank on the AllGather path. That doubles the logical payload at CP64 from 1,134 to 2,268 MiB. This extra row is a packing choice in that implementation.

There are two distinct savings. [PR #4184](https://github.com/NVIDIA/cudnn-frontend/pull/4184) uses one outgoing row per rank, with B's summary in forward and A's gradient update in backward. [PR #4202](https://github.com/NVIDIA/cudnn-frontend/pull/4202) then sends each head's summary to a single owner. On this route the mean falls from 2,268 to 1,134 to 29.53 MiB. The single-document comparison at the top skips the first saving entirely.

## Measured against upstream Kimi CP

We ran the same local KDA kernels on 64 GPUs with 96 heads and width 128. The baseline used the [upstream Kimi CP planner and exchange](https://github.com/NVIDIA/cudnn-frontend/commit/387fe3a27804c913f1af5ef7e6d569617a06d326). The [candidate](https://github.com/NVIDIA/cudnn-frontend/commit/4640ad0ff4e2ffb6504da27cc16a6d0aad242769) enabled `head_exchange=True` and included both changes. Each packed row includes 128 layouts. The planner kept neighbor exchange on five short-chain layouts across the two windows.

| CP64 input | Kimi CP | With KUCP | Speedup | Used head exchange | Bitwise matches |
|---|---:|---:|---:|---:|---:|
| 256K single | 9.729 ms | 4.075 ms | **2.39×** | 1/1 | 1/1 |
| 512K single | 11.944 ms | 5.714 ms | **2.09×** | 1/1 | 1/1 |
| 256K packed | 12.428 ms | 4.411 ms | **2.82×** | 126/128 | 128/128 |
| 512K packed | 13.766 ms | 6.204 ms | **2.22×** | 125/128 | 128/128 |

For a single document, the saving was **5.65 ms at 256K** and **6.23 ms at 512K**. At the longer window each rank processes 8,192 tokens instead of 4,096. Both paths spend more time on local KDA work, so the speedup shrinks even though the absolute time saved grows.

### How much did head exchange alone save?

In a separate experiment we held the one-row packing and routing rules fixed. The [earlier implementation](https://github.com/NVIDIA/cudnn-frontend/commit/81652e6a93f5b0f4170ca2a2442a6b4aff62ef8c) fell back to one-row AllGather because 96 heads could not split evenly over 64 ranks. Enabling uneven splits reduced the packed mean from **9.345 to 4.349 ms at 256K (2.15×)** and from **10.713 to 6.356 ms at 512K (1.69×)**. All 251 layouts that switched to head exchange ran faster. This experiment isolates one part of the total speedup reported in the table.

### What we timed and checked

CUDA events covered KDA forward, backward and communication. We used the slowest rank at each step, took the median after warmup and averaged layout medians with equal weight. For the upstream comparison we timed 25 steps per single-document case and five per packed layout. We excluded input preparation, compilation, plan creation, projections and the external reduction of replicated parameter gradients.

We used synthetic BF16 Q, K, V and output gradients, L2-normalized Q and K, FP32 gates and beta, trainable safe gates and a checkpoint interval of 16. Both paths used PyTorch 2.12.1, CUDA 13.0, NCCL 2.29.7 and CUTLASS DSL 4.8.0, with the Python launcher for the forward and summary kernels.

For every 96-head case in the table, the output and seven local gradients matched byte for byte on every rank. We checked gradients for Q, K, V, the gate, beta, `a_log` and `dt_bias`. This comparison holds the inputs and rank cuts fixed. A different planner decision can change floating-point grouping, as the [full #4202 results](https://github.com/NVIDIA/cudnn-frontend/pull/4202) show for some 64-head layouts.

The [earlier CP64 note](KDA_HEAD_EXCHANGE_CP64.md) covers 64 heads and the cost of recomputation in a complete FLA layer.

## When I would use KUCP

For a document that crosses one boundary, a neighbor can send the state directly. For one that spans all 64 ranks, passing the state along the chain can put 63 dependent transfers on the critical path. KUCP moves the ordered recurrence onto the head owner, where those 63 dependencies are local.

The four collectives still have startup costs, and every GPU still has its own tokens to process. That explains why a 38.4× drop in single-document payload translates into a much smaller change in step time. To judge a packed workload, I would check `plan.strategy_for_heads(96)`, count how often it returns `head_exchange`, then measure the slowest rank over the whole mix. Short documents that already use neighbor exchange belong in that measurement too.
