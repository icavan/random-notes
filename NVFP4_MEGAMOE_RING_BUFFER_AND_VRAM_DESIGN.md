# Bounded Ring Buffers and VRAM Architecture in NVFP4 MegaMoE Training

Expert-Parallel (EP) Mixture-of-Experts training has an unforgiving memory-scaling law. When $T$ tokens per rank route to top-$K$ experts across an EP group of size $\mathrm{EP}$, the worst-case number of routed token-expert rows a single rank can receive scales as $T \cdot \mathrm{EP} \cdot K$ — plus per-expert alignment padding for Tensor Core MMA and block-scaled scale factors. If intermediate workspaces, saved activations, and weight-gradient staging buffers are all sized linearly to that worst-case $O(T \cdot \mathrm{EP} \cdot K)$ bound, a single MoE layer easily consumes **multiple gigabytes of transient scratch and tens of gigabytes of saved activations** across a 60-layer model, even in 4-bit NVFP4.

While building the end-to-end NVFP4 MegaMoE training stack for cuDNN Frontend on Blackwell ([PR #3562](https://github.com/NVIDIA/cudnn-frontend/pull/3562), [PR #3626](https://github.com/NVIDIA/cudnn-frontend/pull/3626), [PR #3627](https://github.com/NVIDIA/cudnn-frontend/pull/3627), and [PR #3628](https://github.com/NVIDIA/cudnn-frontend/pull/3628)), we attacked this problem symmetrically across both forward and backward pipelines. This note documents the full memory architecture:

1. **The forward bounded ring buffer** ([PR #3627](https://github.com/NVIDIA/cudnn-frontend/pull/3627)): how a single persistent Blackwell kernel collapses $O(T \cdot \mathrm{EP} \cdot K)$ dispatch and FC1 pools into a constant $O(R)$ L2-warm ring (**70×–94×** workspace cut) with a single waiter, non-wrapping zero-ABA retire counters, and a provably deadlock-free capacity bound.
2. **A complete input, output, and intermediate VRAM tensor atlas**: exact shapes, byte formulas, and measured/calculated footprints for two representative large MoE geometries — **DeepSeek-V4.1** ($H=5120, I=2304, E=384, K=6$) and **Ling-3.2** ($H=4096, I=1280, E=512, K=8$) at $\mathrm{EP}=8, T=4096$.
3. **The forward–backward duality** connecting deduplication, bounded ring/window streaming, and activation bounding across both passes.
4. **The backward outer-window pure-`DENSE` `GroupedWgrad` optimization** ([PR #3628](https://github.com/NVIDIA/cudnn-frontend/pull/3628)): why naive inner-group `DISCRETE` chunking regressed latency by `2.2–3.7 ms`, how outer-window pure-`DENSE` cuts WGrad operands by **82%–84%** and `prepare_training()` peak VRAM by **66%–67%** on NVIDIA B300 (SM 10.3) at `+0.58%` CUDA Graph overhead, and the CUDA Graph guardrails required to keep it zero-sync.

---

## 1. Forward Bounded Ring Workspace: Four Golden Invariants

The forward MegaMoE kernel ([PR #3627](https://github.com/NVIDIA/cudnn-frontend/pull/3627), ported from TensorRT-LLM's persistent Blackwell Swap-AB MegaMoE kernel and extended with bounded ring memory management and training taps) fuses **Dispatch → FC1 + SwiGLU + NVFP4 Re-quant → FC2 → Combine** into a single persistent grid.

In the unbounded baseline, every routed token block $b$ (64 token rows, 128 SF rows for MMA block-scaling alignment) writes to a fresh linear slice of HBM sized to the worst-case padded row count $P_{\mathrm{fwd}}$. That HBM stays cold and grows linearly with $T \cdot \mathrm{EP} \cdot K$. Replacing those linear slabs with a **whole-pipeline ring of $R$ token blocks** cuts transient workspace by nearly two orders of magnitude while remaining **bitwise identical** and keeping the active working set **L2-warm**.

![MegaMoE NVFP4 Forward whole-pipeline bounded ring workspace architecture](pictures/megamoe-fwd-bounded-ring-architecture.png)

Getting a persistent GPU ring buffer to be simultaneously **fast, zero-overhead, ABA-free, and deadlock-free** comes down to four design invariants:

### Invariant 1: One lease per token block across coupled pools

Rather than managing separate ring pointers and separate backpressure gates between Dispatch, FC1, and FC2, token block $b$ holds **one whole-pipeline lease** on physical slot $s = b \bmod R$ across the coupled transient pools:

- **Dispatch In pool**: `[64 R, H/2]` packed FP4 + `[128 R, ceil_16(H/16)]` E4M3 scale factors.
- **FC1 + SwiGLU pool**: `[64 R, I/2]` packed FP4 + `[128 R, ceil_4(I/16)]` E4M3 scale factors.
- **Local FC2 output pool (optional)**: `0 MiB` on the default Blackwell epilogue because `epi_warps` stream FC2 output directly from **SMEM → NVLink** into `pre_reduced_activation[T, K, H]`. Only TMA-staged standalone combine paths enable the third ring track (`fc2_output_ring_blocks`).

### Invariant 2: A single ring waiter (`token_in`)

Because all three tracks share one lease on slot $b \bmod R$, **only Stage 1 (`token_in`) ever waits on the ring**. Before pulling block $b$'s NVFP4 activations and scale factors into slot $b \bmod R$, Warp 0 of `token_in` checks that the previous occupant of that slot — block $b - R$ — has completely drained out of the pipeline:

```cpp
// Warp 0 in token_in (ONLY ring waiter in the entire kernel)
if (b >= R) {
    while (ld_acquire_gpu(&retire[b - R]) < expected_rows[b - R]) {
        // spin until the final consumer of block (b - R) retires it
    }
}
```

Once `token_in` acquires the lease for block $b$, **FC1, FC2, and Combine never check ring availability again**. They only follow their normal forward producer-consumer flags. Stage 4 (the final consumer of block $b$) publishes retirement with a release-ordered atomic increment `atomicAdd(&retire[b], rows)`.

### Invariant 3: Non-wrapping retire counters (structurally impossible ABA)

Wrap-around generation counters and 1-bit barrier phases are a notorious source of subtle GPU races (see [the mbarrier phase ABA postmortem](MEGATRON_HANG_TO_CUDNN_INDEXER_BWD_MBARRIER_ABA.md)). Here, **the data buffers wrap modulo $R$, but the retire counter array does not**:

- `retire[b]` is a flat `int32` array indexed by the **monotonic logical block index $b$** (only `4 bytes` per token block — under `16 KiB` even for 4,000 blocks).
- Block $b$ waits exclusively on `retire[b - R]`, which is written exclusively by block $b - R$ and reset only at kernel tail.
- Two generations of the same physical slot $s = b \bmod R$ never touch the same counter address. **ABA aliasing is structurally impossible.**

### Invariant 4: Provably deadlock-free ring capacity under phase-interleaved scheduling

In a persistent kernel where a fixed pool of $C$ active clusters shares both FC1 and FC2 tiles under a **phase-interleaved scheduler** (`B_fc1 : B_fc2` cadence with an FC1 prologue of $h$ steps and epilogue flag batching `epi_flag_batches = (1, 1)`), a ring that is too small will deadlock: FC1 clusters can fill all $R$ slots before enough FC2 clusters complete and retire block $b - R$.

Bounding the maximum number of simultaneously live token blocks across all $C$ clusters gives the exact deadlock-free lower bound:

```math
R_{\min} = \left\lceil \frac{C \cdot (h + 1)}{B_1} + \frac{C}{B_2} \right\rceil + 2, \qquad R_{\mathrm{auto}} = \max(32,\; R_{\min} + 8)
```

where:
- $C$ is the number of active persistent clusters,
- $h$ is the phase-interleave FC1 prologue (`minimum_safe_hint`, aligned to `fc1_epi_flag_batch`),
- $B_1, B_2$ are the numbers of FC1 and FC2 cluster tiles per token block, and
- $+2$ covers the in-flight dispatch block and retiring tail block.

In practice on Blackwell (SM 10.0 / SM 10.3), $R_{\mathrm{auto}} \approx 40$ (just `2,560` token rows in HBM instead of `200K–270K` rows). The resulting transient workspace formula shrinks from $O(P_{\mathrm{fwd}})$ to constant $O(R)$:

```math
\mathrm{Bytes}_{\mathrm{unbounded}} = \frac{1}{2} P_{\mathrm{fwd}} (H + I) + P_{\mathrm{sf}} \left(\lceil H/16 \rceil_{16} + \lceil I/16 \rceil_{4}\right)
```

```math
\mathrm{Bytes}_{\mathrm{ring}} = \frac{1}{2} (64 R) (H + I) + (128 R) \left(\lceil H/16 \rceil_{16} + \lceil I/16 \rceil_{4}\right)
```

At $T=4096, \mathrm{EP}=8, R=40$:
- **DeepSeek-V4.1**: `796.6 MiB → 11.3 MiB` (**70.3× reduction**).
- **Ling-3.2**: `769.0 MiB → 8.2 MiB` (**93.7× reduction**).

And because `11.3 MiB` / `8.2 MiB` sits comfortably inside Blackwell's L2 cache, the ring eliminates hundreds of megabytes of HBM capacity *and* avoids cold HBM round-trips between Dispatch, FC1, and FC2.

---

## 2. Complete Input, Output, and Intermediate Tensor VRAM Analysis

To see where every megabyte of VRAM actually goes in end-to-end NVFP4 MoE training — and which bottlenecks remain after applying the forward ring — we account for **every single tensor** across both forward and backward pipelines on two production-scale MoE configurations at $T = 4096$ tokens/rank and $\mathrm{EP} = 8$:

| Parameter | DeepSeek-V4.1 | Ling-3.2 | Meaning |
| --- | ---: | ---: | --- |
| Hidden dim $H$ | `5120` | `4096` | Token residual width |
| Expert FFN dim $I$ | `2304` | `1280` | SwiGLU intermediate width (gate+up $= 2I$) |
| Total experts $E$ (local $E_{\mathrm{loc}} = E / \mathrm{EP}$) | `384` (`48`) | `512` (`64`) | Local experts resident on each rank |
| Top-$K$ | `6` | `8` | Active experts per token |
| Raw worst-case routes $T \cdot \mathrm{EP} \cdot K$ | `196,608` | `262,144` | All EP ranks routing to one rank |
| Forward padded rows $P_{\mathrm{fwd}}$ (64-row align) | `199,680` | `266,176` | $\lceil T\cdot\mathrm{EP}\cdot K + 63 E_{\mathrm{loc}} \rceil_{64}$ |
| Scale-factor padded rows $P_{\mathrm{sf}}$ (128-row align) | `202,752` | `270,336` | $\lceil T\cdot\mathrm{EP}\cdot K + 127 E_{\mathrm{loc}} \rceil_{128}$ |
| Backward padded rows $P_{\mathrm{bwd}}$ (256-row tile) | `208,896` (`816` tiles) | `278,528` (`1088` tiles) | $\lceil T\cdot\mathrm{EP}\cdot K + 255 E_{\mathrm{loc}} \rceil_{256}$ |
| Forward ring blocks $R$ ($64 R$ rows) | `40` (`2,560` rows) | `40` (`2,560` rows) | Constant $O(R)$ ring capacity |
| Backward inner streaming group $G$ ($256 G$ rows) | `32` (`8,192` rows) | `32` (`8,192` rows) | Bounded `BackwardWindow` width |
| Backward outer WGrad window $W_{\mathrm{outer}}$ | `128` tiles (`32,768` rows) | `192` tiles (`49,152` rows) | $\lceil \mathrm{expected\_tiles} + \mathrm{ep\_margin} \rceil_G$ |

The figure below maps every tensor across both pipelines, color-coded by role and lifetime (**per-layer persistent** vs. **single shared reusable plan** across all MoE layers):

![Complete MegaMoE NVFP4 Forward and Backward VRAM Tensor Atlas](pictures/megamoe-fwd-bwd-vram-atlas.png)

### Exact Tensor-by-Tensor Breakdown (EP8, T = 4096)

Notice the critical distinction in the **Lifetime** column:
- **Per-Layer** tensors multiply by the number of transformer layers $L$ (e.g., $L = 60$). Any bloat here is catastrophic.
- **Reusable** tensors belong to the execution plan and are allocated **once per model** (shared across all $L$ layers).

| Stage | Tensor | Symbolic Shape & Dtype | Lifetime | DeepSeek-V4.1 | Ling-3.2 | Notes |
| --- | --- | --- | --- | ---: | ---: | --- |
| **FWD In** | `x` | `[T, H]` BF16 | Step | `40.0 MiB` | `32.0 MiB` | Local rank input activations |
| **FWD In** | `ids + probs` | `[T, K]` int32 + FP32 | Step | `0.19 MiB` | `0.25 MiB` | Router indices and weights |
| **FWD In** | `w1 + w1_sf` | `[E_loc, 2I, H]` NVFP4 + E4M3 SF | Per-Layer | `607.5 MiB` | `360.0 MiB` | $9/16$ B/elem (gate + up) |
| **FWD In** | `w2 + w2_sf` | `[E_loc, H, I]` NVFP4 + E4M3 SF | Per-Layer | `303.8 MiB` | `180.0 MiB` | $9/16$ B/elem (down) |
| **FWD Mid** | `wire_x` (symm) | `[T, H]` NVFP4 + aligned SF | Reusable | `11.4 MiB` | `9.2 MiB` | NVLink dispatch pull source |
| **FWD Mid** | Dispatch pool (**Ring**) | `[64R, H]` NVFP4 + SF | Reusable | **`7.8 MiB`** | **`6.2 MiB`** | Was `549.4` / `585.9 MiB` $O(P_{\mathrm{fwd}})$ |
| **FWD Mid** | FC1+SwiGLU (**Ring**) | `[64R, I]` NVFP4 + SF | Reusable | **`3.5 MiB`** | **`2.0 MiB`** | Was `247.2` / `183.1 MiB` $O(P_{\mathrm{fwd}})$ |
| **FWD Mid** | Local FC2 staging | Direct SMEM → NVLink | None | **`0.0 MiB`** | **`0.0 MiB`** | Default epilogue bypasses local HBM |
| **FWD Mid** | `pre_reduced_activation` | `[T, K, H]` BF16 (symm) | Reusable | **`240.0 MiB`** | **`256.0 MiB`** | **#1 remaining FWD workspace (>90%)** |
| **FWD Mid** | Routing + retire meta | `sorted_meta` + `retire[b]` | Reusable | `3.0 MiB` | `4.0 MiB` | Non-wrapping 4 B/block retire counters |
| **FWD → BWD** | `output` | `[T, H]` BF16 | Step | `40.0 MiB` | `32.0 MiB` | Caller layer output |
| **FWD → BWD** | `fc1_a + fc1_sfa` | `[T·EP, H]` NVFP4 + SF | **Per-Layer** | **`90.0 MiB`** | **`72.0 MiB`** | Compact pre-routing (no $\times K$ dup!) |
| **FWD → BWD** | `route_slots + meta` | `[P_bwd]` int64 + `[E_loc]` | **Per-Layer** | `1.6 MiB` | `2.1 MiB` | Gather index map for backward |
| **FWD → BWD** | `fc1_preact` (`!recomp`) | `[P_bwd, 2I]` FP32 | **Per-Layer** | `0.0 MiB` (`3.59 GiB` off) | `0.0 MiB` (`2.66 GiB` off) | **Omitted by `recompute_fc1=True`** |
| **FWD → BWD** | `saved_a + sfa` (`!recomp`) | `[P_bwd, I]` NVFP4 + SF | **Per-Layer** | `0.0 MiB` (`258.2 MiB` off) | `0.0 MiB` (`191.2 MiB` off) | **Omitted by `recompute_fc1=True`** |
| **BWD Mid** | `TileExchange` symm heap | `dy[T,H]` + `dx_slots[T·K,H]` + `comb[T,H]` | Reusable | `320.2 MiB` | `320.3 MiB` | `dy` deduplicated $K\times$ (`40/32 MiB`) |
| **BWD Mid** | `BackwardWindow` ($G=32$) | `2×win.dy` + `da` + `recomp` + `dgu` + `dx` | Reusable | **`961.2 MiB`** | **`623.2 MiB`** | Replaces `12.95` / `10.89 GiB` $O(P_{\mathrm{bwd}})$ |
| **BWD Mid** | `GroupedWgrad` (4× NVFP4) | `x^T, dgu^T, a^T, dy^T` `[dim, W_outer]` | Reusable | **`301.5 MiB`** | **`317.2 MiB`** | **Cut 84.3% / 82.4% from `1.88` / `1.76 GiB`** |
| **BWD Out** | `grad_activation` + `dprob` | `[T, H]` BF16 + `[T, K]` FP32 | Step | `40.1 MiB` | `32.1 MiB` | Upstream activation & router grads |
| **BWD Out** | `dW1 + dW2` | `[E_loc, 2I, H]` + `[E_loc, H, I]` FP32 | Per-Layer* | **`6.33 GiB`** | **`3.75 GiB`** | Caller-owned FP32 weight gradients |

### What Actually Dominates VRAM?

Looking at the table exposes four clear architectural conclusions:

1. **Per-layer saved activations used to be the #1 OOM killer — and are now tiny.** Without `recompute_fc1=True`, saving FP32 `fc1_preact[P_bwd, 2I]` and `saved_a[P_bwd, I]` costs **3.97 GiB/layer** on DeepSeek-V4.1 (**238 GiB across 60 layers** — impossible on a single GPU!). Enabling `recompute_fc1=True` plus compact pre-routing `fc1_a[T·EP, H]` drops saved activations to **131.6 MiB/layer** (`30.9×` cut, or **7.7 GiB across 60 layers**) on DeepSeek-V4.1 and **106.1 MiB/layer** (`28.4×` cut) on Ling-3.2.
2. **In forward internal workspace, the ring shifts the bottleneck to symmetric combine.** Before the ring, Dispatch + FC1 pools dominated at `796.6 / 769.0 MiB`. After the ring shrinks them to `11.3 / 8.2 MiB`, `pre_reduced_activation[T, K, H]` (`240 / 256 MiB`) accounts for **>90%** of the entire reusable forward workspace (`265.8 / 277.5 MiB` total).
3. **In backward internal workspace, bounding both dgrad and WGrad cuts reusable memory by over half.** `BackwardWindow` ($G=32$) collapses `12.95 / 10.89 GiB` of unbounded FP32 intermediate activations down to `961.2 / 623.2 MiB` (`13.8×–17.9×`), and outer-window `GroupedWgrad` cuts the 4× NVFP4 WGrad operands from `1922.1 / 1797.8 MiB` down to `301.5 / 317.2 MiB` (`6.4× / 5.7×`). Total reusable backward workspace falls from **3.13 → 1.55 GiB** (DeepSeek-V4.1) and **2.68 → 1.23 GiB** (Ling-3.2).
4. **The remaining dominant memory consumer is caller-owned FP32 `dW1 + dW2`** (`6.33 GiB` on V4.1, `3.75 GiB` on Ling-3.2), which is required by the optimizer contract and handled at the trainer level via overlapped DP reduce-scatter and gradient bucketing rather than inside the MoE kernel.

---

## 3. Forward–Backward Duality: Deduplication and Bounded Windows

A clean structural property emerges when you align the forward and backward memory optimizations side by side: **every forward communication or workspace optimization has an exact algebraic dual in backward.**

![Forward and Backward Duality Map for Deduplication and Ring/Window Techniques](pictures/megamoe-dedup-ring-duality-atlas.png)

### The Four Dual Pairs

| Dual | Forward (PR #3627) | Backward (PR #3628) | Formula & Cut (V4.1 / L3.2) |
| --- | --- | --- | --- |
| **1. Dispatch Dedup (Input Pull)** | **F2 · Compact `fc1_a`**: save pre-routing `[T·EP, H]` instead of routed `[P_bwd, H]`. | **B1 · `dy` Pull Dedup**: hold single-copy `[T, H]` in symmetric heap; `PeerKernels.receive` pulls on demand. | F2: $\frac{9}{16}(T\cdot\mathrm{EP})H$ (**6.4× / 8.5×**)<br>B1: $2 T H$ vs. $2 T K H$ (**6.0× / 8.0×**) |
| **2. Bounded Ring / Window** | **F1 · FWD Ring ($R=40$)**: single waiter `token_in`, zero-ABA retire counters, $O(R)$ HBM. | **B2 · `BackwardWindow` ($G=32$)**: double-buffered `win.dy` + streaming `dFC2 / Recomp / SwiGLU / dFC1` over $W = 256 G$ rows. | F1: `796.6→11.3` / `769.0→8.2 MiB` (**70× / 94×**)<br>B2: `12.95G→961M` / `10.89G→623M` (**14× / 18×**) |
| **3. Combine Dedup (Local Pre-Reduce)** | **F3 · `combine_dedup`** *(opt-in)*: pre-reduce local expert collisions before NVLink push (`[T,K,H] → [T,EP,H]`). | **B3 · `dx` Pre-Reduce** *(future dual)*: rank-local unweighted sum into `[T,EP,H]` (router `dprob` is only $4 T K$ bytes). | F3 shrinks symm when $\mathrm{EP} < K$, but adds $+2 T \cdot \mathrm{EP} \cdot K \cdot H$ local `order_buf` (`+1.88 / +2.00 GiB` at EP8) — hence **opt-in**. |
| **4. Retained & WGrad Bounding** | **F4 · `recompute_fc1`**: omit `[P_bwd, 2I]` FP32 pre-activations and `[P_bwd, I]` saved inputs. | **B4 · Outer-Window `GroupedWgrad`**: size 4× NVFP4 WGrad operands to $W_{\mathrm{outer}}$ instead of $P_{\mathrm{bwd}}$. | F4: `3.97G→132M` / `2.95G→106M` per layer (**31× / 28×**)<br>B4: `1922→301.5M` / `1798→317.2M` (**6.4× / 5.7×**) |

Notice the asymmetry in **Dual 3**: forward `combine_dedup` has to stage weighted outputs in a local `fc2_order_output_region` of size $2 \cdot T \cdot \mathrm{EP} \cdot K \cdot H$ (`+1.88 GiB` on V4.1 EP8) to preserve deterministic reduction order, which only saves total memory when $\mathrm{EP}$ is small or when NVLink combine bandwidth dominates. In contrast, backward `dx` combine is an **unweighted sum** of each local expert's contribution (the probability scaling already happened inside `dFC2` / `dprob`), making rank-local `dx` pre-reduction a clean future win for multi-node EP without the forward ordering penalty.

---

## 4. Backward Outer-Window Pure-DENSE GroupedWgrad

Before our final optimization in [PR #3628](https://github.com/NVIDIA/cudnn-frontend/pull/3628), **B4 (`GroupedWgrad` operands)** was the single largest remaining workspace bottleneck in the entire stack: **1922.1 MiB** on DeepSeek-V4.1 EP8 and **1797.8 MiB** on Ling-3.2 EP8.

### Why WGrad Had a Ragged-K Sizing Problem

In MoE backward, the two weight gradients are grouped GEMMs with **ragged reduction dimension $K$** — each local expert $e \in \{0, \dots, E_{\mathrm{loc}}-1\}$ has a different number of assigned tokens $m_e$, laid out contiguously along the expert-sorted token axis:

```math
dW_1[e] = \mathrm{dgu}_e^\top \cdot x_e \in \mathbb{R}^{2I \times H}, \qquad
dW_2[e] = dy_e^\top \cdot a_e \in \mathbb{R}^{H \times I}
```

The four packed NVFP4 + scale-factor operands $(x^\top, \mathrm{dgu}^\top, a^\top, dy^\top)$ have total size:

```math
\mathrm{Bytes}_{\mathrm{WGrad}}(M) = M \cdot \left( \frac{2H + 3I}{2} + \frac{\lceil H \rceil_{128} + \lceil 2I \rceil_{128} + \lceil I \rceil_{128} + \lceil H \rceil_{128}}{16} \right) \approx \frac{9}{16} M (2H + 3I)
```

Previously, the `GroupedWgrad` buffer was sized to the worst-case EP receive capacity $M = P_{\mathrm{bwd}}$ (`816` tiles on V4.1, `1088` tiles on Ling-3.2) — **6×–8× larger than what any balanced EP8 rank actually receives**.

### Partitioning Along Expert-Sorted Ragged K

Because rows are sorted by local expert ID $0 \dots E_{\mathrm{loc}} - 1$, partitioning the ragged $K$ axis into contiguous windows of $W_{\mathrm{outer}}$ tiles splits **at most one expert** at each window boundary. By linearity of matrix multiplication:

```math
dW[e] = \sum_{w} A_e^{(w)\top} B_e^{(w)}
```

holds **exactly** across window boundaries. Every expert fully inside window $w$ writes `dW[e]` once; only the single boundary-straddling expert accumulates across two adjacent windows.

![Outer-Window Pure-DENSE GroupedWgrad optimization and B300 benchmark results](pictures/megamoe-outer-window-wgrad-optimization.png)

### The Engineering Trap: Why V1 Inner-Group `DISCRETE` Failed — and V2.2 Pure-`DENSE` Won

Our first prototype (**V1**) tried to chunk WGrad at the inner `BackwardWindow` granularity ($G = 32$ tiles) using a 2-slot ping-pong buffer and `GroupedGemmWgradBlockScaledAPI` in `DISCRETE` mode. On NVIDIA B300 (SM 10.3), V1 hit two harsh realities:

1. **Hidden `DISCRETE` memory tax**: `GroupedGemmWgradBlockScaledAPI` in `DISCRETE` mode internally allocates a `135 MiB` `single_expert_placeholder` per op (`+270 MiB` across `dW1` + `dW2` on DeepSeek-V4.1).
2. **Severe latency regression (`+2.2–3.7 ms`)**: launching tiny 32-tile `DISCRETE` WGrad passes 4–6× per step broke GEMM wave saturation and added repeated `dW` read-modify-write traffic.

Switching to **V2.2 (Outer-Window Pure-`DENSE`)** eliminated both penalties completely:

1. **Right-sized outer window with EP variance headroom**:
   Instead of chunking at $G = 32$ or allocating worst-case $P_{\mathrm{bwd}}$, size the single WGrad staging slot to the expected balanced tile count plus an EP skew margin, rounded up to a multiple of $G$:

   ```math
   \mathrm{expected\_tiles} = \left\lfloor \frac{T \cdot K}{256} \right\rfloor + \left\lfloor \frac{E_{\mathrm{loc}}}{2} \right\rfloor, \qquad
   \mathrm{ep\_margin} = \begin{cases} \max(8,\; \lfloor E_{\mathrm{loc}} / 6 \rfloor) & \text{if } \mathrm{EP} > 1 \\ 0 & \text{if } \mathrm{EP} = 1 \end{cases}
   ```

   ```math
   W_{\mathrm{outer}} = \min\!\left(1024,\; \max\!\left(G,\; \left\lceil \frac{\mathrm{expected\_tiles} + \mathrm{ep\_margin}}{G} \right\rceil \cdot G\right)\right)
   ```

   - **DeepSeek-V4.1 EP8**: $\mathrm{expected\_tiles} = 120$, $\mathrm{ep\_margin} = 8$, $G = 32 \implies W_{\mathrm{outer}} = 128$ tiles (`32,768` rows) vs. $P_{\mathrm{bwd}} = 816$ tiles (**6.38× cut**).
   - **Ling-3.2 EP8**: $\mathrm{expected\_tiles} = 160$, $\mathrm{ep\_margin} = 10$, $G = 32 \implies W_{\mathrm{outer}} = 192$ tiles (`49,152` rows) vs. $P_{\mathrm{bwd}} = 1088$ tiles (**5.67× cut**).

2. **Two pure-`DENSE` ops + zero-byte `meta` descriptor**:
   We instantiate two `DENSE` `GroupedGemmWgradBlockScaledAPI` handles — `op` (`accumulate=False`) for window $w = 0$ and `op_accum` (`accumulate=True`) for spillover windows $w \ge 1$ — passing a zero-byte `device="meta"` `sample_wgrad` descriptor during `prepare_training()`. That alone removes the multi-gigabyte temporary allocation spike previously seen during plan initialization (`prepare_training()` peak dropped **66%–67%**!).

3. **One fast pass for balanced EP8, lossless loop under skew**:
   Under normal or mildly skewed EP8 routing (every rank $\le W_{\mathrm{outer}}$ tiles), the rank runs **one single `DENSE` WGrad pass** — identical to the unchunked fast path. If an extreme hot-expert spike pushes any rank past $W_{\mathrm{outer}}$ tiles, `WindowEnds` clamps `group_ends` to `[start, start + W_outer)` and a device-side `while_true` loop flushes window by window using `op_accum`, with **zero extra VRAM** and **zero host syncs**.

4. **CUDA Graph & zero-sync guardrails**:
   - **No `.item()` D2H sync in eager or graph mode**: `GroupedOperand.bind_ptrs()` writes a 2-word device pointer/bound descriptor consumed directly by the cached `while_true` eager CUDA Graph.
   - **Non-pool capture stream**: prevents PyTorch's CUDA Graph private pool from retaining stale buffers across dynamic shapes.
   - **Event-guarded LRU eviction**: when the eager graph cache evicts an entry, the retired graph is moved to `_retired_graphs` and only calls `.reset()` once its recorded `done_event.query()` confirms GPU completion.

### Measured NVIDIA B300 (SM 10.3) Results (EP8, T = 4096)

| Model Config | `wg_ops` VRAM | Steady Plan VRAM | `prepare_training()` Peak | Eager Latency | CUDA Graph Latency |
| --- | --- | --- | --- | --- | --- |
| **DeepSeek-V4.1 EP8** | `1922.1 → 301.5 MiB` (**−84.3%**, `6.4×`) | `3918.5 → 2296.1 MiB` (**−41.4%**) | `7034.6 → 2296.1 MiB` (**−67.4%**, `3.1×`) | `5.651 → 5.650 ms` (**−0.02%**) | `4.863 → 4.891 ms` (**+0.58%**) |
| **Ling-3.2 EP8** | `1797.8 → 317.2 MiB` (**−82.4%**, `5.7×`) | `3012.3 → 1533.5 MiB` (**−49.1%**) | `4534.0 → 1533.5 MiB` (**−66.2%**, `3.0×`) | `5.062 → 5.070 ms` (**+0.16%**) | `4.494 → 4.520 ms` (**+0.58%**) |

All 26 backward unit/numerical/CUDA-Graph tests plus an 8-GPU heterogeneous EP8 skew torture test (forcing multi-window boundary splits across different experts on different ranks simultaneously) passed cleanly on SM 10.3.

---

## 5. Takeaways for MoE Kernel & Systems Designers

1. **Separate per-layer lifetime from plan-reusable lifetime first.** Saving `fc1_preact` per layer costs `~238 GiB` across 60 layers; recomputing FC1 inside a bounded backward window + saving compact `[T·EP, H]` NVFP4 inputs collapses that to `~7.7 GiB` (`30×`).
2. **In persistent GPU kernels, couple pools under one ring lease with non-wrapping retire counters.** One waiter (`token_in`), monotonic `int32 retire[b]`, and an explicit schedule-derived $R_{\min}$ turn a fragile circular buffer into a bitwise-identical, L2-warm, zero-ABA primitive (`70×–94×` workspace cut).
3. **Never pay worst-case `EP × K` capacity for balanced-case staging.** Sizing `GroupedWgrad` to `expected_tiles + ep_margin` with a device-side `while_true` spillover loop gives you **1-pass `DENSE` performance** on the 99% path and **bounded memory** under arbitrary 8× routing skew.
4. **Measure internal allocator taxes — not just symbolic formulas.** `DISCRETE` placeholder buffers and `prepare_training()` sample descriptors can silently hide hundreds of megabytes to multiple gigabytes; switching to pure-`DENSE` + `device="meta"` descriptors removed `>4.7 GiB` of peak allocation on DeepSeek-V4.1 EP8 in one stroke.
