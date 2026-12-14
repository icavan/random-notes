# Scaling Packed KDA Context Parallelism on SM100: From Rank Summaries to 1.59x

Context parallelism (CP) for linear attention looks deceptively simple on a single uniform document: split the sequence across GPUs, compute each shard's state summary `(H, M)`, scan the summaries across ranks, and run the local chunkwise kernel with the incoming initial state. Real pretraining batches break that symmetry. A 512K-token packed batch may contain one 300K-token document alongside hundreds of 512-token documents, with long documents starting or ending mid-shard on arbitrary ranks.

In [NVIDIA/cudnn-frontend PR #3179](https://github.com/NVIDIA/cudnn-frontend/pull/3179) and [PR #3549](https://github.com/NVIDIA/cudnn-frontend/pull/3549), four complementary optimizations — three in the distributed Context Parallelism runtime and one in the single-GPU SM100 FROST KDA kernels — push 8-GPU **NVIDIA B200 (SM 10.0, 148 SMs)** CP8 latency across a 31-layout packed benchmark (`512K` tokens, `H = 96`, `D = 128`, `BF16`, native safe gate) from **962.11 ms** (the develop rank-summary reference) down to **705.42 ms (`1.364x`)** with pure Context Parallelism changes alone, and **603.93 ms (`1.593x`)** when combined with the kernel optimizations.

![SM100 KDA Optimization Insights: Baseline vs Optimized](pictures/kda-cp-perf-insights.png)

## The End-to-End Picture on 8x NVIDIA B200

All distributed measurements below use the official 31-layout packed CP8 benchmark (`524,288` global tokens, `CP = 8`, `H = 96`, `K = V = 128`, `BF16` Q/K/V, `FP32` native safe-gate logits and beta, checkpoint cadence `16`) on an idle **8x NVIDIA B200 (SM 10.0, 148 SMs)** node (`PyTorch 2.11.0+cu130`, `CUDA 13.0`, `NCCL 2.28.9`, `cuDNN 9.19.0`, `CuTeDSL 4.9.0`).

| Configuration | Scope | Sum of 31-layout p50 | Mean step | Speedup vs Develop | Speedup vs Prior PR #3179 |
| --- | --- | ---: | ---: | ---: | ---: |
| Develop reference (`sample 22`) | 4 rank-summary AllGathers | 962.11 ms | 31.04 ms | 1.000x | — |
| Prior PR #3179 (`c74e895`) | Neighbor exchange + flat `PieceExchange` | 875.87 ms | 28.25 ms | 1.098x | 1.000x |
| Updated PR #3179 (`f990d7e`) | Insights 1–3 (pure CP, zero kernel edits) | **705.42 ms** | **22.76 ms** | **1.364x** | **1.242x (-19.5%)** |
| Combined CP + Kernel stack | Insights 1–4 (+ PR #3549 & kernel opts) | **603.93 ms** | **19.48 ms** | **1.593x** | **1.450x (-31.0%)** |

Every single layout in the 31-layout suite beats the develop reference on p50 (`1.034x` minimum, `1.773x` maximum), all six layouts that previously fell back to `0.999x` rank summaries now run at `1.434x` to `1.536x`, and all 31 layouts pass full-element validation of `(output, dq, dk, dv, dg, dbeta)` with a maximum relative RMS error of `0.00303`.

The rest of this note walks through the four insights behind those gains.

---

## Insight 1: Crossing-Only 2-Level Hierarchical Exchange

### Baseline bottleneck

In a packed shard, documents fall into two completely different categories:

1. **Wholly-local documents** that both start and end inside a single GPU's slab. Their initial state is identically zero, and their final state is never needed by any peer.
2. **Crossing documents** that straddle at least one rank boundary.

Earlier piece-based CP (`PieceExchange`) split every rank's slab into a fixed `P` pieces and gathered all `P` piece rows across the CP group. That coupled two unrelated things:

- **Local SM parallelism (`P`)** — how many pieces you need on one GPU to saturate 148 SMs during `summary` and `summary_bwd`.
- **Collective wire width** — how many `(H, M)` state rows get padded to `max_rank_rows` and transferred across NCCL AllGather.

When a packed batch had many short local documents alongside one or two long crossing documents, padding the flat piece summaries blew past the collective budget. The planner was forced to bail out to the `baseline` rank-summary route — leaving 6 of the 31 layouts (`count-mixed-512-2long-ascending`, `count-mixed-512-2long-descending`, all three `heldout-trimodal-513` seeds, and `heldout-tiny-tail-768-seed20261115`) stuck at **0.999x** (`43.1–43.9 ms`).

### Optimized design (`CrossingPieceExchange`)

`CrossingPieceExchange` cleanly decouples local compute parallelism from wire traffic using a **2-level hierarchical scan**:

1. **Exclude wholly-local documents completely.** Local documents are grouped into `_local_batches` and executed directly by `run_kda_fwd` / `_run_kda_bwd_into` with `initial_state=None` and `d_final_state=None`. They never enter a summary kernel and never touch NCCL.
2. **Split each crossing fragment locally into `P` wave-optimal pieces.** Because a contiguous rank shard can touch at most two crossing documents (one entering from the left boundary and one exiting across the right boundary), any rank has at most **two** crossing fragments. Contiguous crossing fragments with no local documents between them are even merged into a single KDA/summary call.
3. **Level-1 local reduction (`P -> 1` per crossing fragment).** Before touching NCCL, each rank runs a fast local `run_state_chain` reduction over its `P` pieces to collapse each crossing fragment into a **single** `(H_frag, M_frag)` wire row.
4. **Tiny global AllGather (`<= 2` rows per rank).** Because each rank contributes at most one wire row per crossing fragment, the global AllGather payload is bounded by `<= 2` rows per rank regardless of `P` and regardless of how many hundreds of local documents sit on that shard.
5. **Global fold + Level-2 local expansion (`1 -> P`).** After folding the compact rank-level rows across peers to obtain each fragment's exact incoming boundary state `S_in`, a second local `run_state_chain` expands `S_in` across the fragment's `P` pieces to produce the exact per-piece entry states `(s_0, ..., s_{P-1})`:

```math
S_{\mathrm{frag}} = \mathrm{Reduce}_{p=0}^{P-1}(h_p, M_p), \qquad
(s_0, \dots, s_{P-1}) = \mathrm{Expand}\bigl(S_{\mathrm{in}}, (h_0, M_0), \dots, (h_{P-1}, M_{P-1})\bigr)
```

### Measured impact

On 8x B200, all six former `0.999x` rank-summary layouts switch to `CrossingPieceExchange` and drop by **33% to 34.5%** with zero kernel changes:

| Layout | Prior PR #3179 (`c74e895`) | Updated PR #3179 (`f990d7e`) | Delta (CP-only) | Speedup vs Develop |
| --- | ---: | ---: | ---: | ---: |
| `count-mixed-512-2long-ascending` | 43.40 ms (`rank summary`) | **28.08 ms** (`pieces`) | **-35.3%** | **1.536x** |
| `count-mixed-512-2long-descending` | 43.31 ms (`rank summary`) | **28.64 ms** (`pieces`) | **-33.9%** | **1.508x** |
| `heldout-trimodal-513-seed20261114` | 43.36 ms (`rank summary`) | **28.79 ms** (`pieces`) | **-33.6%** | **1.500x** |
| `heldout-trimodal-513-seed20261116` | 43.86 ms (`rank summary`) | **28.94 ms** (`pieces`) | **-34.0%** | **1.491x** |
| `20s2l` | 41.16 ms (flat `pieces`) | **28.41 ms** (`pieces`) | **-31.0%** | **1.520x** |

---

## Insight 2: Collective Compression and Per-Rank Batched Neighbor P2P

### Baseline bottleneck

Even when communication is strictly necessary, the baseline paid avoidable NCCL launch and bandwidth overhead in both AllGather and P2P paths:

- **Four separate AllGathers per step:** Forward launched `AllGather(H)` and then `AllGather(M)` as two separate collectives, and saved only the local `M`. Backward then launched `AllGather(G)` and **re-gathered the exact same `M`** across all ranks a second time — 4 collectives and 4x state-matrix traffic per training step.
- **Over-conservative global P2P unbatching:** In `BoundaryExchange`, `batched` was computed globally as `all((b - 1) // slab - a // slab <= 1 ...)`. If *even a single document* spanned 3 or more ranks (creating one `middle` rank), every *other* rank in the group lost P2P batching too — even non-middle ranks whose left and right boundaries belonged to two completely independent documents.

### Optimized design

1. **Packed forward `[H, M]` AllGather + cached gathered `M`.** Since `H` and `M` share the same `[rows, H, 128, 128]` FP32 layout (`D_v = D_k = 128`), `PieceScan.gather_pair` packs `[H, M]` along dim 0 into a **single** `dist.all_gather_into_tensor` call and saves the already-gathered transition tensor `m_all` in `Saved.piece_transitions`. Backward only runs **one** `AllGather(G)` and reuses `saved.piece_transitions` directly. That cuts piece-exchange collectives from **4 to 2** (`-50%` collective launches) and eliminates the redundant `M` AllGather (**`-33%` total AllGather bytes**).
2. **Per-rank `_batch_pair` P2P submission.** In `BoundaryExchange`, batching a `(irecv, isend)` pair is safe on any rank that has both edge links (`-1` and `+1`) and does **not** carry a `"middle"` role (meaning its left and right edges belong to distinct documents). Checking `self.batched and ("middle" not in self.by_role) and (-1 in self.links) and (1 in self.links)` per rank lets every non-middle rank submit its receive and send together in a single `dist.batch_isend_irecv` even when other ranks in the pack host an interior document, while still preserving `boundary.batched = False` for `--compare-p2p` ablations.

---

## Insight 3: 2-Wave SM100 Piece Sizing and Smart Routing Guards

### Baseline bottleneck

Three scheduling heuristics left substantial performance on the table on 148-SM B200 GPUs:

1. **Power-of-2 piece budget under-filled the GPU.** `_middle_piece_count` previously computed:
   ```python
   budget = max(1, min(8, tokens // 1024, sms // heads))
   return 1 << (budget.bit_length() - 1)
   ```
   For `H = 96` on `148` SMs, `148 // 96 = 1`, which forced `P = 1` piece — leaving **52 of 148 SMs (35.1%) completely idle** during `summary`, `summary_bwd`, and interior KDA runs. For `H = 64`, `148 // 64 = 2` (128/148 SMs = 86.5% over 1 wave, never exploring 4 pieces).
2. **Long-tail interior serialization.** When a document spanned 3+ ranks (`start -> middle -> end`) and its final fragment on the `end` rank was long (for example, `> 35%` of a 64K slab), `doc_boundary` had to finish `bwd(end)` sequentially *before* sending the terminal gradient to `middle` and running `bwd(middle)`. Meanwhile, `CrossingPieceExchange` summarizes all fragments in parallel and runs local backward simultaneously.
3. **Lopsided automatic boundary splits.** In `doc_boundary`, `_auto_boundary_split` picks a global fraction (e.g., `0.5`) to merge local documents into an edge run. On skewed layouts such as `heldout-lognormal-257-seed20261116`, snapping a rank's nearest document boundary to `split * slab` could swallow most of the rank's local documents into a tiny crossing fragment (`< 50%` of the slab), bloating the critical-path edge run past **80%** of the slab and stalling the peer waiting on that edge's state.

### Optimized design

1. **Non-power-of-2, 2-wave efficiency sizing.** `_middle_piece_count` evaluates every integer piece count `p` up to `min(8, tokens // 1024, (2 * sms) // heads)` (capped at `<= 4` for `H >= 64` to keep the local state chain tiny) and picks the largest `p` within 2% of peak wave efficiency:

```math
\mathrm{waves}(p) = \left\lceil \frac{p \cdot H}{\mathrm{SMs}} \right\rceil, \qquad
\mathrm{eff}(p) = \frac{p \cdot H}{\mathrm{waves}(p) \cdot \mathrm{SMs}}
```

On a 148-SM B200 with `H = 96`:
- `p = 1`: `96` tiles, `1` wave → **64.9%** SM utilization.
- `p = 3`: `288` tiles, `2` waves → **97.3%** SM utilization (`288 / 296`).

With `CrossingPieceExchange`'s hierarchical `P -> 1` reduction, increasing `P` from `1` to `3` adds **zero** bytes to NCCL while saturating nearly every SM on the chip (`1m-single` drops from `33.29 ms` to `28.03 ms`, **1.545x** vs develop).

2. **Long-tail interior routing guard.** On slabs `>= 16K`, if any interior document (spanning `>= 3` ranks) has a tail fragment longer than `35%` of the slab, the planner routes to `CrossingPieceExchange` instead of `doc_boundary`, eliminating the `bwd(tail) -> bwd(middle)` critical-path stall (`count-mixed-512-2long`: `37.50 -> 28.16 ms`; `count-mixed-1000-1long`: `37.64 -> 28.73 ms`).
3. **Lopsided boundary-split guard.** On slabs `>= 16K`, if snapping a local document cut to `split * slab` would bloat a crossing fragment shorter than `50%` of the slab into more than `80%` of the rank's tokens, that rank skips the split and keeps its edge fragment isolated (`heldout-lognormal-257-seed20261116` jumps from `1.000x` to **1.149x**).

---

## Insight 4: 128-Bit Warp-Cooperative Steep-Decay Key Scan (PR #3549)

The first three insights live purely in the Python Context Parallelism layer. Once communication and load imbalance are removed, **single-GPU summary kernels (`sumF` and `sumB`)** become the dominant remaining bottleneck — especially when `use_qk_l2norm_in_kernel=False` (the exact mode used when callers normalize Q/K outside the kernel or run unnormalized KDA).

### Baseline bottleneck

To guard against numerical overflow under steep per-channel decay when keys are not L2-normalized inside the kernel, `steep_decay.py` scans every chunk's key tile and computes an upper bound on key magnitudes before deciding whether to apply the steep-decay clamp. On the `l2norm=False` path, the baseline kernel:

- Loaded key values with **scalar `int32` loads** (4x more load instructions than 128-bit vectorized loads).
- Evaluated **per-element `log2(|k|)`** on the special function unit (SFU / XU) for every key element in the chunk, stalling the warp pipe in `fwd`, `sumF`, and `sumB`.

### Optimized design

IEEE `BF16` and `FP16` floating-point representations store the biased exponent in the high bitfield right below the sign bit, making masked unsigned integer comparison **monotonically order-preserving** with respect to magnitude:

1. **128-bit vectorized key loads (`uint128`).** Each thread loads 8 `BF16`/`FP16` keys per instruction (4x fewer load instructions).
2. **Warp-cooperative bitfield max exponent.** Instead of computing `log2(|k|)` per element, lanes mask off the sign bit, take the bitfield maximum across the vector and across the warp via warp shuffle / `vote_sync`, and compare the single warp-wide maximum exponent against the safe threshold.
3. **Zero-SFU fast path with exact fallback.** On normal chunks, the warp immediately proves no key can trigger steep-decay overflow with **zero `log2` instructions**. If any lane sees a large key (or a steep gate), the chunk falls back to the exact per-element path.

Because the fast-path condition is a mathematically sufficient proof that the clamp is inactive for every element in the chunk, the optimization is **100% bitwise identical** to the baseline across `{BF16, FP16} x {D64, D128} x {normal, big_key, steep_gate}` (**120/120 output, gradient, and summary tensors pass `torch.equal`** on B200, plus a dedicated key-dependent fallback discriminator test in `test_kda_execution.py`).

### Single-GPU B200 impact (`H = 96, D = 128, BF16, safe_gate = True`)

| Shape | Kernel | `origin/develop` | PR #3549 | B200 Delta |
| --- | --- | ---: | ---: | ---: |
| `B = 1, T = 65536, l2norm = False` | **`fwd`** | 5.716 ms | **5.169 ms** | **-9.6%** |
| `B = 1, T = 65536, l2norm = False` | **`sumF`** | 6.161 ms | **4.748 ms** | **-22.9%** |
| `B = 1, T = 65536, l2norm = False` | **`sumB`** | 5.313 ms | **3.859 ms** | **-27.4%** |
| `B = 3, T = 21840, l2norm = False` | **`sumF`** | 4.126 ms | **3.180 ms** | **-22.9%** |
| `B = 3, T = 21840, l2norm = False` | **`sumB`** | 3.535 ms | **2.626 ms** | **-25.7%** |
| `B = 1 / B = 3, l2norm = True` | All 4 kernels | identical | identical | **0.0%** |

When combined with the Context Parallelism optimizations in Insights 1–3, the 8x B200 31-layout sum drops another **101.5 ms** (`705.42 -> 603.93 ms`), reaching **1.593x** over the develop reference (`1.450x` over the prior PR #3179 head, and up to **1.91x** on long-tail layouts such as `count-mixed-512-2long-ascending`: `43.40 -> 22.71 ms`).

---

## Takeaways

- **Decouple compute granularity from communication granularity.** A 2-level local reduce / global scan / local expand hierarchy lets each GPU pick whatever piece count saturates its SMs (`P = 3` on 148-SM B200 for `H = 96`) while keeping the NCCL payload strictly bounded to `<= 2` rows per rank and excluding wholly-local documents altogether.
- **Treat transition matrices as forward-saved activations, not re-communicated state.** Packing `[H, M]` into one forward AllGather and caching `M` eliminates half of all collective launches and a third of AllGather bytes for almost no memory overhead (`< 0.15 GiB` peak delta).
- **Drop artificial power-of-2 constraints on irregular SM counts.** Hardware with `148` SMs leaves 35% of the chip idle under power-of-2 piece sizing for `H = 96`; allowing `P = 3` jumps SM utilization to `97.3%`.
- **Replace per-element transcendental guards with warp-wide bitfield proofs.** IEEE float exponent bits make a conservative overflow check nearly free (`uint128` loads + integer max) while guaranteeing exact bitwise equivalence via fallback.

### References

- [NVIDIA/cudnn-frontend PR #3179](https://github.com/NVIDIA/cudnn-frontend/pull/3179) — Explicit KDA Context Parallelism API for packed training on SM100 (Insights 1–3)
- [NVIDIA/cudnn-frontend PR #3549](https://github.com/NVIDIA/cudnn-frontend/pull/3549) — Warp-cooperative 128-bit steep-decay key scan fast path (Insight 4)
