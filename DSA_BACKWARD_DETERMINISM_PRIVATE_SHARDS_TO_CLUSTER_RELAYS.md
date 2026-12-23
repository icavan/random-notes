# Deterministic DSA Backward: Private Shards, Cluster Relays, and Conflict Ranks

Three query blocks on different SMs all select KV row 7. Which one gets to add its gradient first?

In DeepSeek Sparse Attention (DSA) backward, a query scatters its gradient to the rows in its Top-K list. A global FP32 `atomicAdd` keeps concurrent updates from losing a contribution, but the GPU scheduler can change the order of additions. That matters even with three numbers. In FP32, adding one to $2^{24}$ rounds back to $2^{24}$.

```math
(2^{24} - 2^{24}) + 1 = 1
\qquad
(2^{24} + 1) - 2^{24} = 0
```

Both orders are reproducible if we choose one and stick to it. **For every output element, the kernel needs a fixed addition tree.** Queries that touch unrelated rows can run freely.

Three generations of cuDNN Frontend's SM100 backward kernel put that observation to work. For the same million-token example, scratch fell from **288.008 GiB to 20.008 GiB to 3.035 GiB**.

| Design | What determines where a query writes? | What fixes the order? |
|---|---|---|
| [Private shards · #810](https://github.com/NVIDIA/cudnn-frontend/pull/810) | Its position in the wave | Separate destinations and a fixed fold |
| [Cluster relay · #1770](https://github.com/NVIDIA/cudnn-frontend/pull/1770) | Its cluster | Lower-ranked writers on the same row finish first |
| [Conflict ranks · #2313](https://github.com/NVIDIA/cudnn-frontend/pull/2313) | Its position **among the writers of that row** | Unique destinations and an ordered overflow reduction |

A *wave* is a group of queries processed in one backward launch. The figures follow the same four queries through the generic M64 path. Each color identifies one query. Q0, Q2 and Q3 select row 7. Only Q3 selects row 25. Each `Q` in a sum stands for that query's contribution to one element of the row. A *plane* is a full FP32 array with one vector per KV row.

**How to read the memory figures.** The drawings show four rows so we can follow individual writes. The colored ticks underneath count full FP32 planes for a larger case with 16,384 queries, 1,048,576 KV rows, 64 heads, Dqk 576, Dv 512 and Top-K 2,048. The totals include temporary GPU storage for backward, excluding inputs and final gradients.

Each query touches just **one row in 512** at full Top-K. The first design still gives each active query room for all 1,048,576 rows. The second shares planes within a cluster and uses the sparse indices to decide who waits. The third uses the limited number of selections to bound how much extra room the entire wave can need.

## 1. Private shards give each writer a separate destination

![Four query columns map to four private planes. Row 7 occupies planes 0, 2 and 3. Row 25 uses only plane 3.](pictures/dsa-backward-determinism-private-shards.png)

**Move the decision about addition order out of the scatter.** Give each query thread block (CTA) in a wave its own plane. Q3 always writes plane 3, even if it reaches row 7 before Q0. Each CTA can finish as soon as it has written its own contributions.

The key to making that affordable is reuse. With a wave width of 128, query 3 writes plane 3, then query 131 writes the same plane in the next launch. Both launches run in one CUDA stream. That fixes the order across waves without making a resident CTA spin on a predecessor that the scheduler may not have admitted yet.

After the last wave, the 128-plane kernel sums consecutive groups of eight in ascending order, then folds the 16 partial sums in order. In the drawing, the zero in plane 1 reserves Q1's place even though Q1 never selected row 7.

[Smaller plans](https://github.com/NVIDIA/cudnn-frontend/pull/1679) use 32 shards for up to 128 queries and 64 for up to 256. Larger plans use 128. For our long sequence, each plane alone takes 2.25 GiB.

```math
1{,}048{,}576 \times 576 \times 4\ \mathrm{bytes} = 2.25\ \mathrm{GiB}
```

### What wave reuse saves

Imagine keeping a private plane for every query until the final reduction. That hypothetical layout would take 16,384 × 2.25 GiB = **36 TiB**. The kernel processes 128 waves of 128 queries and reuses the same 128 planes in every wave. That cuts the plane allocation by a factor of 128, to **288 GiB**. Two FP32 statistics per query and head add 8 MiB, giving **288.008 GiB** of scratch.

There is still substantial waste *within* a wave. A query deposits at most 2,048 vectors of 576 floats, or **4.5 MiB**, into its 2,304 MiB plane. Even if later waves fill more of that plane, the allocation has to cover every possible row from the start.

**Look at row 25.** Only Q3 writes it. What would go wrong if all four queries shared that row? Nothing. Row 7 is where sharing needs a rule.

## 2. Cluster relays let writers share a plane

![The cluster mask for row 7 admits Q0, Q2 and Q3 in order. Row 25 has only Q3 and needs no handoff.](pictures/dsa-backward-determinism-row-aware-cluster-relay.png)

**Use the Top-K list to find out who must wait.** Divide the 128-CTA wave into hardware clusters. Each cluster owns one plane. A setup kernel scans the active Top-K entries and sets a bit for each writer in a row's cluster-local mask. The result of `atomicOr` is the same whichever CTA marks its bit first.

Read the bits in the figure from Q0 through Q3. Row 7 starts with writers `{0, 2, 3}`. Q0 goes first. Q2 can proceed as soon as Q0 publishes its update and clears its bit. Q1 never appears in this chain. Q3 follows Q2. On row 25, Q3 has no predecessor at all.

A writer at cluster rank $i$ can proceed once the live mask $M_r$ has no set bits below $i$.

```math
M_r \mathbin{\&} (2^i-1) = 0
```

Two separate properties make this safe. GPU-scope release and acquire operations, together with CTA barriers, make the previous writer's update visible. Hardware cluster co-residency gives every predecessor a chance to run. The [relay liveness note](DETERMINISTIC_RELAY_ORDERING_AND_HARDWARE_CLUSTER_LIVENESS.md) explains why a static grid-wide ticket can deadlock.

### What sharing a plane saves

In the drawing, four CTAs share one plane. The million-token plan groups 128 CTAs into eight clusters of 16. That removes 120 planes and saves **270 GiB**. For each row, the cluster now reserves one 2,304-byte FP32 vector for the accumulated gradient, plus a 16-bit mask per wave to track its writers.

| Allocation | Calculation | Size |
|---|---|---:|
| Shared planes | 8 × 2.25 GiB | 18 GiB |
| Writer masks | 128 waves × 8 clusters × 1,048,576 rows × 2 bytes | 2 GiB |
| Query statistics | 16,384 queries × 64 heads × 8 bytes | 8 MiB |

After paying for the masks, the net saving is **268 GiB**, or **93.1%**. Stream order still governs plane reuse across waves, and a fixed fold combines the planes.

The cluster size determines how many planes to allocate. **Sparsity determines who has to wait.** An empty mask costs the same two bytes as a full one, but it creates no dependency. A row with a single writer needs no handoff.

There are two costs left. We still reserve eight slots for row 25 even if Q3 is its only writer. On a popular row like row 7, the wait grows as more queries in the cluster select it.

## 3. Conflict ranks turn a writer mask into an address

![Each active query counts earlier writers of the same row. With two dense planes, Q3 gets an overflow record for row 7 and plane 0 for row 25.](pictures/dsa-backward-determinism-conflict-rank-records.png)

**Count the earlier writers once, before the scatter.** The relay repeatedly asks whether any lower bit is still set. The `records` kernel asks how many lower bits were set in the first place. It builds the bitmap over the whole query wave, so each row gets its own compact numbering of writers.

```math
c(i,r) = \mathrm{popcount}\!\left(M_r \mathbin{\&} (2^i-1)\right)
```

Here $i$ is the logical position in the wave. On row 7, Q3 sees two earlier writers and gets rank 2. On row 25, the very same Q3 sees none and gets rank 0. **A query can change planes from one row to the next.**

### Where the extra writers go

Suppose the plan reserves two dense planes, as in the figure. Ranks 0 and 1 write planes 0 and 1. Higher ranks write private FP32 vectors in an overflow pool. All three contributions to row 7 can now be written concurrently.

1. Q0 writes `P0[7]`, Q2 writes `P1[7]`, and Q3 writes an overflow record.
2. The next setup adds Q3's record to `P0[7]`. A final setup drains the last wave.
3. The output kernel folds the initialized planes in increasing plane order. For this single wave, row 7 evaluates as `(Q0 + Q3) + Q2`.

Compare that with the relay's `(Q0 + Q2) + Q3`. Substitute the three numbers from the opening example in Q0, Q2, Q3 order. The relay gives 1 and the records layout gives 0. Both repeat exactly.

The [destination assignment code](https://github.com/NVIDIA/cudnn-frontend/blob/baf7523d94c933b2abc4fbf7c38092506fd42250/python/cudnn/deepseek_sparse_attention/sparse_attention_backward/dsa_bwd_sm100_rank_shard_m64.py#L943-L993) can reserve space for different rows with an atomic counter. Their physical offsets can vary. Each row's records still appear in conflict-rank order within its reserved range. **The allocator can race without changing the arithmetic.**

For long runs, warps reduce fixed segments of 16 or 32 records, then merge the partials in segment order. A per-row count tracks how many planes have been initialized. The first writer stores directly, and the final fold skips untouched planes. An idle warp of the main kernel can already mark the next wave's writers. The [kernel's launch notes](https://github.com/NVIDIA/cudnn-frontend/blob/baf7523d94c933b2abc4fbf7c38092506fd42250/python/cudnn/deepseek_sparse_attention/sparse_attention_backward/dsa_bwd_sm100_rank_shard_m64.py#L4-L87) describe which work can overlap.

### How sparsity bounds the overflow pool

Count the contributions in the third drawing. The four rows have 3, 2, 2 and 1 writers. With two planes, only the third writer on row 7 spills. With one plane, those same rows would spill 2, 1, 1 and 0 vectors. Dropping a plane trades a dense copy of **every** row for extra work on **only the rows that overflow**.

For a row with $n_r$ writers and $P$ planes, the number of records used is the excess over $P$. Assuming unique active indices within each query, the whole wave satisfies

```math
R_{\mathrm{used}} = \sum_r \max(0,n_r-P)
\;\le\; \sum_r n_r
\;\le\; WK .
```

Here $W$ is the number of queries in the wave and $K$ is the Top-K width. This bound holds even if all queries pick exactly the same keys. The plan can reserve one record per possible Top-K slot, reuse that pool every wave, and handle any overlap pattern.

### Why a single dense plane works at 1M KV

Some paired plans use 74 queries per wave. The full M64 wave in this example has 148 queries and at most 148 × 2,048 = **303,104 slots**. Even if every slot selects a different row, **745,472 rows (71.1%) go untouched in that wave**. Across $N$ KV rows, the average at full width is

```math
\frac{WK}{N} = \frac{148 \times 2{,}048}{1{,}048{,}576} \approx 0.289
```

A popular row can still have 148 writers. The [plane selection rule](https://github.com/NVIDIA/cudnn-frontend/blob/baf7523d94c933b2abc4fbf7c38092506fd42250/python/cudnn/deepseek_sparse_attention/sparse_attention_backward/dsa_bwd_sm100_rank_shard_m64.py#L216-L255) uses the average density and a memory budget to choose a plane count $P$, with a floor of one. The overflow pool keeps even the hottest row within bounds.

With FP32 vectors of width $D$, each extra plane costs $4ND$ bytes, while a single overflow record costs just $4D$ bytes.

```math
\underbrace{4PND}_{\mathrm{dense\ planes}}
\quad + \quad
\underbrace{4WKD}_{\mathrm{record\ pool}}
```

**Even the entire record pool is smaller than a second plane.** It holds 303,104 vectors × 2,304 bytes = **666 MiB**, just 28.9% of a 2,304 MiB plane. The plan picks one dense plane here. The first writer for each row writes directly into that plane. Every additional writer uses a record.

| What the 148 queries select | Distinct rows | Records used | Records reserved |
|---|---:|---:|---:|
| Disjoint lists of 2,048 rows each | 303,104 | 0 | 303,104 |
| All select the same 2,048 rows | 2,048 | 301,056 | 303,104 |

Both extremes fit the same preallocated workspace. Overlap changes how much the next setup must read and reduce. The fixed allocation lets CUDA Graph replays change the indices without resizing the pool.

| Scratch component at 1M KV | GiB |
|---|---:|
| One dense FP32 plane | 2.2500 |
| 148 × 2,048 record slots | 0.6504 |
| Row state, offsets, lists, destination codes and flags | 0.1265 |
| Scaled LSE and O·dO | 0.0078 |
| **Full scratch, rounded** | **3.035** |

Going from eight dense planes to one frees 15.75 GiB. Replacing the relay masks frees another 2 GiB. The record pool and its metadata cost about 0.777 GiB, leaving a **net saving of 16.973 GiB (84.8%)** over the relay. The [published workspace table](https://github.com/NVIDIA/cudnn-frontend/blob/baf7523d94c933b2abc4fbf7c38092506fd42250/docs/operations/sparse_attention/dsa.md#L655-L666) and the host sizing functions agree.

**The saving depends on sparsity.** At fixed wave size, vector width and Top-K, doubling the KV length doubles the size of every dense plane. The record pool stays at 666 MiB. Per-row metadata still grows with KV length. If Top-K grows large enough, the pool can outweigh the planes it replaces, which is why the dispatcher compares both workspace sizes.

## What happens when many queries select the same keys?

The most revealing comparison holds the shape fixed and changes only the indices. In the [B200 measurements from #2313](https://github.com/NVIDIA/cudnn-frontend/pull/2313), the causal mixture includes sink rows, a local window and a pool of popular keys. The dispersed case spreads the selections out. All rows below use H64, Dqk576, Dv512, Q=16,384 and Top-K 2,048.

| KV rows | Top-K distribution | Earlier relay | Records | Speedup |
|---:|---|---:|---:|---:|
| 131,072 | Dispersed | 44.72 ms | 30.39 ms | 1.47× |
| 131,072 | Causal mixture | 98.16 ms | 36.71 ms | 2.67× |
| 524,288 | Dispersed | 102.64 ms | 37.01 ms | 2.77× |
| 524,288 | Causal mixture | 369.98 ms | 40.98 ms | 9.03× |
| 1,048,576 | Dispersed | 99.42 ms | 39.55 ms | 2.51× |
| 1,048,576 | Causal mixture | 320.14 ms | 40.84 ms | 7.84× |

At 1M KV, moving from dispersed indices to the causal mixture added **220.72 ms** to the relay and **1.29 ms** to records. This is consistent with the change in how a hot row is handled. Its writers can deposit their vectors independently, leaving the extra reduction work to the next setup. The timings measure the entire backward pass, so they do not isolate the cost of polling.

The first transition had a different trade-off. In [#1770's separate GB200 comparison](https://github.com/NVIDIA/cudnn-frontend/pull/1770), at Q=4,096 and KV=65,536 the relay cut scratch by 87.3% but took 23.618 ms versus 16.967 ms for private shards. At KV=278,528 the relay won, 27.453 ms versus 43.354 ms. At 1M KV with Q=16,384 the private allocation exceeded the test GPU's memory. Its 288.008 GiB is a sizing result.

## Which kernel runs today?

For the [SM100/SM103 generic M64 dispatcher](https://github.com/NVIDIA/cudnn-frontend/blob/baf7523d94c933b2abc4fbf7c38092506fd42250/python/cudnn/deepseek_sparse_attention/sparse_attention_backward/dsa_bwd_sm100_deterministic.py#L994-L1089), setting `deterministic=True` enables three choices of `deterministic_dkv_mode`.

| Requested mode | Selection rule |
|---|---|
| `records` (default) | Use conflict ranks when the counters fit and the workspace fits within the old layout. Otherwise keep the old layout. |
| `shards` | Use the earlier shape-based choice between private shards and cluster relay. |
| `chain` | Try the ticketed row chains described below, then follow the `records` rule. |

Under the [automatic shard policy](https://github.com/NVIDIA/cudnn-frontend/blob/baf7523d94c933b2abc4fbf7c38092506fd42250/python/cudnn/deepseek_sparse_attention/sparse_attention_backward/dsa_bwd_sm100_deterministic.py#L101-L146), private planes give way to the relay above 16 GiB. The relay prefers clusters of eight below 8,192 queries and four otherwise. If the preferred allocation exceeds 32 GiB, it switches to 16.

An explicit `deterministic_relay_cluster_size` forces the relay and is incompatible with `chain`. The specialized H128 D512 and D576 two-CTA paths also gained conflict-rank storage in #2313. They have separate selection rules and do not accept `chain`. Check the compiled plan's `scratch_workspace_bytes()` for the actual allocation.

### A second use for conflict ranks

The conflict-rank PR also includes a [chain variant](https://github.com/NVIDIA/cudnn-frontend/blob/baf7523d94c933b2abc4fbf7c38092506fd42250/python/cudnn/deepseek_sparse_attention/sparse_attention_backward/dsa_bwd_sm100_rank_chain_m64.py#L4-L36). It stripes a row's ranks over several planes and orders writers within each plane by ticket. This saves the overflow pool. A CTA claims its ticket **after it starts**, and that ticket assigns its logical query position and head block. A predecessor with a lower ticket has therefore already started. This is a different progress guarantee from cluster co-residency.

Chain uses at least three planes and a 19-bit plane-row address. It applies to Top-K widths up to 2,048 and KV extents up to roughly 174K, subject to workspace checks. **At 1M KV, requesting `chain` runs `records`** for the example above.

### What repeatability covers

The [replay tests](https://github.com/NVIDIA/cudnn-frontend/blob/baf7523d94c933b2abc4fbf7c38092506fd42250/test/python/deepseek_sparse_attention/cutedsl/test_DSA_determinism.py#L442-L493) compare output bytes for identical inputs on one GPU and software runtime, including runs with different scratch contents. You can update Top-K indices and lengths between CUDA Graph replays. Repeatability applies when the same inputs recur. Repacking sequences across waves can change the addition tree and the low bits of `dKV`.

Repeated indices inside one query deserve special care. A bitmap has only one bit per query. If a query selects a row twice, `records` gives every occurrence of that row in the wave a private record and folds them in query and slot order. The chain variant handles repeats too. For a guarantee across all fallback layouts, keep the active indices unique within each query.

Return to Q3. In the first kernel it owns plane 3 everywhere. In the second it waits behind Q0 and Q2 on row 7 but goes straight ahead on row 25. In the third it gets an overflow record on row 7 and the first dense slot on row 25. **The same Top-K information that tells a writer when to proceed can also tell it where to write.**
