# How Head Exchange Speeds Up KDA at CP64

One GPU needs a 4 MiB state to continue a document. Why does it receive 504 MiB to compute that state?

That was the question behind our **Kimi Delta Attention (KDA)** experiments with 64 GPUs in one context-parallel group (CP64). With 64 heads, each GPU can take responsibility for one head, assemble its boundary states in document order, and send each state to the GPU that needs it. The token tensors stay put.

On packed 256K sequences, this saved **5.69 ms per full layer** in our Flash Linear Attention (FLA) experiment and **2.29 ms per forward and backward pair** in cuDNN Frontend. At 512K the savings were almost the same in milliseconds. The timers cover different work, so each speedup below uses that implementation's own baseline.

![At 256K and 512K, head exchange sped up the full FLA layer by 1.33× and 1.19× and the cuDNN KDA operator by 1.40× and 1.36×. Each panel uses its own latency scale.](pictures/kda-cp64-timings.png)

## What can a GPU know before its neighbor finishes?

Take a single document spanning all 64 ranks. At 256K tokens each rank holds 4,096 tokens. Rank 37 needs the state left by rank 36 before it can produce its final outputs. It can already calculate **how its own tokens would transform any incoming state**.

For one head, write the state with values along the rows and keys along the columns. The decay vector **α** scales the previous state. Then the delta rule writes a correction with strength **β** using the current key **k** and value **v**.

```math
S_t = S_{t-1}\underbrace{\mathrm{diag}(\alpha_t)(I-\beta_t k_t k_t^\top)}_{A_t}
      + \underbrace{\beta_t v_t k_t^\top}_{B_t}.
```

Two tokens are enough to see what happens when we compose these updates.

```math
S_2 = (S_0 A_1+B_1) A_2+B_2
    = S_0 (A_1 A_2) + (B_1 A_2+B_2).
```

The first term carries the incoming state through both tokens. The second term depends only on local inputs. Call the transition matrix **M** and the state produced from a zero starting state **H**. We can summarize a whole document fragment on rank *r* with the same pair, whether it contains 4,096 or 8,192 tokens.

```math
S_{r+1}^{(h)} = S_r^{(h)} M_r^{(h)} + H_r^{(h)}.
```

The superscript **h** indexes independent heads. Rank 37 needs the earlier fragments of the same document for head 5. It can compute that head's state without ever reading head 6.

## Apply the Ulysses idea to summaries

[DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509) uses AllToAll to switch from owning part of the sequence to owning a subset of heads. In KDA we can make that switch **after** the local tokens have been compressed into summaries. Q, K, V and the token-level gates stay on their original ranks.

![Four ranks start with head groups A through D. AllGather replicates every group on every rank. Head exchange gives each rank one group to scan, then returns the boundary states to their token ranks.](pictures/kda-cp64-head-exchange.png)

*The four-rank example and the traffic figures in this diagram use the cuDNN compact exchange from [PR #4202](https://github.com/NVIDIA/cudnn-frontend/pull/4202).*

Follow head 5 through a forward pass at CP64.

1. **Send the summaries.** Each rank sends its head-5 pair to rank 5 in the first AllToAll. Rank 5 receives that head's summaries in rank order. The other 63 ranks do the same for their own heads.
2. **Compute the entry states.** Rank 5 can now find the state for rank 37 locally. For a document starting on rank 0, that state includes the updates from ranks 0 through 36. The update from rank 37 belongs to the next boundary.
3. **Return the states.** A second AllToAll gives rank 37 the entry states for all 64 heads. It can finish its local token computation.

With packed sequences the scan restarts at each document boundary. If a document ends on rank 37 and another begins there, the first needs an incoming state from the left and the second starts at zero. Backward reverses those roles. A rank holding only local documents can still own a head for documents that cross other ranks.

The implementations use that ownership differently. Our FLA variant runs a separate merge for each destination, preserving that destination's rank order and [TF32x3 arithmetic](KDA_CP_TRANSITION_CHAIN_PRECISION_FLA_VS_CUDNN.md). The cuDNN variant walks each crossing document for the owned heads and saves the transition shard for backward. With **G** denoting the local state-gradient contribution, the reverse recurrence is

```math
D_r = D_{r+1} M_r^\top + G_r.
```

That saved transition matters. The cuDNN backward exchange only needs to send **G** and return the boundary gradients.

## Why more collectives moved fewer bytes

A row of 64 FP32 matrices of size 128 × 128 occupies **4 MiB**. In a forward AllGather each rank receives two rows from 63 peers, or **504 MiB**. With head exchange it receives one head out of 64 from each peer, then receives one row's worth of returned states minus its local share. The first call brings in 7.875 MiB of summaries. The second brings in 3.9375 MiB of states, for **11.81 MiB** in total.

The two implementations differ in what they send during backward and whether they repeat the forward exchange during recomputation.

| CP64 boundary traffic per rank | Baseline | Head exchange | Reduction |
|---|---:|---:|---:|
| FLA layer with recomputation | 1,512 MiB | 35.44 MiB | 97.7% |
| cuDNN compact forward and backward | 756 MiB | 19.69 MiB | 97.4% |

- **FLA** exchanges two summary rows in each of forward, recomputation and backward. Three AllGathers become three pairs of AllToAll calls. The receive volume in MiB goes from `3 × 8 × 63` to `3 × (8 + 4) × 63/64`.
- **cuDNN** exchanges two summary rows in forward and one in backward. Two AllGathers become four AllToAll calls. The corresponding calculation is `(8 + 4) × 63` versus `(8 + 4 + 4 + 4) × 63/64`.

For a fixed row size and **P** ranks, an AllGather receives **P − 1** remote copies of each row. An AllToAll receives **(P − 1) / P** of a row when the heads split evenly. That is why an extra collective pays off at CP64.

These figures count logical remote bytes received on the exchange path. They exclude local copies, convolution halos, protocol overhead and plan setup. Projections, convolution and local attention still take time.

## FLA results for a complete layer

We measured a standalone KDA layer with an experimental patch to FLA 0.4.2. The baseline used AllGather with the same TF32x3 state merges. The timer covered projections, convolution, KDA, communication, output normalization and gating, full-layer recomputation and backward. Both paths used 64 heads of width 128, BF16 activations, MXFP8 projections, safe gating and Q/K L2 normalization.

| Window | AllGather | Head exchange | Speedup | Less time |
|---|---:|---:|---:|---:|
| 256K | 23.144 ms | 17.449 ms | **1.33×** | 24.6% |
| 512K | 35.120 ms | 29.515 ms | **1.19×** | 16.0% |

We selected 12 packed sequences per window across a range of document counts and used seeded weights, embeddings and upstream gradients. We alternated the two paths and recorded the slowest rank's CUDA event time for each step. Each table entry averages the 12 per-pack medians, with 12 timed steps per path per pack. Head exchange was faster in **all 24 pairs**. Input lookup, gradient clearing, data-parallel reduction and the optimizer were outside the timer.

The output, input gradient and seven parameter gradients matched byte for byte on all ranks. That is **13,824 tensor comparisons** at CP64, with zero nonfinite values. We also checked the disabled path against the unmodified baseline.

## cuDNN results for the KDA operator

We compared the one-row compact exchange and automatic planner in [#4184](https://github.com/NVIDIA/cudnn-frontend/pull/4184) (`0bc661872`) with the opt-in head exchange in [#4202](https://github.com/NVIDIA/cudnn-frontend/pull/4202) (`e8f8b7991`). This timer covered KDA forward, backward and communication on 64 NVIDIA B200 GPUs. It excluded projections, Q/K normalization, compilation, plan setup and the external reduction of replicated parameter gradients.

| Window | #4184 | #4202 | Speedup | Head exchange selected |
|---|---:|---:|---:|---:|
| 256K | 8.016 ms | 5.729 ms | **1.399×** | 111/128 |
| 512K | 8.175 ms | 6.029 ms | **1.356×** | 97/128 |

We replayed 128 packed layouts per window with synthetic BF16 Q/K/V, 64 heads of width 128, FP32 gates and beta, trainable safe-gate parameters and checkpoint interval 16. We alternated route order across layouts and timed two steps per route after the correctness check. The table reports the mean of the slowest-rank times, including layouts where the planner kept its existing route.

A single 256K document shows why the layout matters. Every boundary belongs to one long chain, and the median dropped from **7.342 to 2.832 ms** over 20 timed steps per route, a **2.59×** speedup. A pack of shorter documents may already use a cheaper neighbor exchange. The **1.399×** packed result includes those cases.

Across 256 packed comparisons and six synthetic controls, **214 exercised head exchange** and 48 kept the existing route. All 262 matched the reference bitwise for the output and seven local gradients on every rank. Each library used its own reference.

## When I would use it

At CP64, 64 heads divide evenly into one head per owner. Doubling the window doubles the tokens each rank processes, while the size of a boundary matrix stays fixed. That helps explain why the full layer saved roughly 5.6 ms at both lengths and why the percentage gain fell at 512K.

For another workload, I would first check how often the planner actually chooses head exchange. In the cuDNN proposal, pass the same flag on every rank and inspect the route for the output head count.

```python
from contextlib import closing
from cudnn.ops import prepare_kda_cp

with closing(prepare_kda_cp(bounds, group, head_exchange=True)) as plan:
    print(plan.strategy_for_heads(64))
```

Short chains can keep neighbor exchange. The revision measured here fell back on uneven head splits. The [KUCP follow-up](KUCP_KIMI_CP_AND_ULYSSES.md) explains how variable splits now cover 96 heads on 64 ranks. At small group sizes the additional collective can cost more than it saves. For a deployment decision, I would count how often each route runs and time the same pack mix with the flag off and on. For our 256K cuDNN workload, the number I would use for planning is **1.40×** across the packed mix. The 2.59× single-document result describes just one layout.
