# NVFP4 F8_128x4 Pre-Swizzling in MegaMoE Forward and Backward

In NVFP4 training on NVIDIA Blackwell (SM 10.0 / SM 10.3), every 16 elements along the reduction dimension $K$ share one 1-byte `FP8 E4M3` block scale factor. Because `tcgen05` block-scaled MMA instructions cannot read scale factors in plain row-major order, those scales must be rearranged into Blackwell's **`F8_128x4`** hardware layout.

Done poorly, that rearrangement turns into a hidden bandwidth tax — copying hundreds of megabytes on every backward pass or suffering up to 32× memory-sector write amplification. Done well — **pre-swizzling weights once at quantization time** and **fusing vectorized swizzle stores into dynamic activation packers** — it costs essentially zero extra time and eliminates redundant staging buffers across both MegaMoE forward and backward.

This short guide explains `F8_128x4` from first principles, why the underlying Blackwell hardware demands it, and the practical pre-swizzling patterns used in MegaMoE training ([NVIDIA/cudnn-frontend PR #3627](https://github.com/NVIDIA/cudnn-frontend/pull/3627) & [PR #3628](https://github.com/NVIDIA/cudnn-frontend/pull/3628)).

---

## 1. What F8_128x4 Means — From First Principles

Take a single `128 × 64` tile of an NVFP4 weight matrix (128 rows along $M$, 64 columns along $K$):

1. **What `4B` means**: Every 16 weights along $K$ share one `1-byte` `FP8 E4M3` scale factor. Across 64 columns, one row has $64 / 16 = 4$ consecutive scale factors (`k0, k1, k2, k3`), which occupy **`4 bytes` (`4B` = one `int32` word)**. Swizzling never splits those 4 bytes — it moves each row's `4B` word as an intact unit.
2. **Why `F8_128x4`**: Across `128` rows and `4` scale columns, one scale tile is **`128 × 4 = 512 bytes`** of `FP8` scales — literally where the name `F8_128x4` comes from.
3. **What `Q0..Q3` (`r0..31`) mean**: The 128 rows (`r = 0..127`) are sliced into **4 quadrants of 32 rows each**:
   - `Q0`: rows `0..31`
   - `Q1`: rows `32..63`
   - `Q2`: rows `64..95`
   - `Q3`: rows `96..127`
4. **What `lane 0`, `lane 1`, ..., `lane 31` mean**: A CUDA warp has **32 threads** (`lane 0` through `lane 31`). In a 128-row Blackwell MMA tile, **`lane t` owns 4 rows spaced 32 apart**: rows `t`, `t + 32`, `t + 64`, and `t + 96`.

In plain row-major memory, those 4 rows sit 32 rows apart. **`F8_128x4` swizzling** simply rearranges the `128` rows inside each 512-byte tile so that **`lane t`'s 4 rows (`4 × 4B = 16 bytes`) sit right next to each other in memory**:

```python
# Exact byte offset inside one 512-byte F8_128x4 tile
# for row r in 0..127 and k_group k in 0..3:
lane = r % 32       # which of the 32 warp lanes (0..31)
quad = r // 32      # which quadrant Q0..Q3 (0..3)
offset = lane * 16 + quad * 4 + k
```

![Blackwell F8_128x4 scale-factor layout and hardware TMA/TMEM wiring](pictures/nvfp4-f8-128x4-hardware-layout.png)

---

## 2. Why the Hardware Needs the 5D Permute (And Why kb Moves to Axis 2)

Consider a full expert scale bank of shape `(E, M, K_groups)` in plain row-major order, where `M = rb * 128 = rb * 4 * 32` (`rb` 128-row tiles) and `K_groups = kb * 4` (`kb` 64-column K-tiles). Folding the innermost 4 contiguous bytes (`k0..k3`) into one `int32` word gives a **5D tensor**:

```text
Axis:       0    1    2    3    4
Linear:    (E,  rb,   4,  32,  kb)   ← int32 (each element = 4B)
                     ╰────┬────╯     ← swap axis 2 (quad=4) and axis 4 (K-tile=kb)
F8_128x4:  (E,  rb,  kb,  32,   4)   = words.permute(0, 1, 4, 3, 2)
```

Why does Blackwell require **both** parts of this permutation?

1. **Why `kb` moves to axis 2 (TMA K-loop contiguity)**:
   A GEMM computes one 128-row output tile (`rb`) by stepping through `K`-tiles `kb = 0, 1, 2, ...` one iteration at a time. If `kb` stayed at axis 4 (for example `K = 5120`, `kb_total = 80`, `320 B/row`), the 128 rows needed for `kb = 0` would be scattered across `40 KB` of HBM — requiring 128 tiny 4-byte strided reads that break cache-line coalescing and prevent TMA bulk copies. Moving `kb` to axis 2 packs every `(rb, kb)` tile into **one contiguous 512-byte slab** (4 consecutive 128B cache lines), so TMA grabs it in one coalesced burst and advances to `kb + 1` by simply adding `+512 B`.
2. **Why `(32, 4, 4)` inside the 512-byte slab (`tcgen05.cp` → TMEM wiring)**:
   Once TMA drops those 512 bytes into SMEM, **`tcgen05.cp.32x128b.warpx4`** streams **32 consecutive 16-byte rows** linearly from SMEM straight into Blackwell's **Tensor Memory (TMEM)** — physically wired as **4 parallel partitions × 32 rows** (`Q0`, `Q1`, `Q2`, `Q3`). Because there is no arbitrary transpose unit on the SMEM → TMEM path, pre-arranging each 16-byte row as `[Q0(4B) | Q1(4B) | Q2(4B) | Q3(4B)]` lets `tcgen05.mma` consume all 128 rows' scale factors in parallel.

---

## 3. Terminology: Pre-Swizzling vs. On-the-Fly Swizzling vs. Un-Swizzling

The hardware layout (`F8_128x4`) is always the same. The prefixes only distinguish **when** or **which direction** you convert:

| Term | Meaning | Direction / Timing |
| --- | --- | --- |
| **Unswizzled (linear)** | Plain row-major scales, not rearranged for Tensor Cores. | `(E, M, K/16)` |
| **Swizzling** | Converting linear scales into Blackwell's `F8_128x4` layout. | `(E, M, K/16)` → `(E, rb, kb, 32, 4, 4)` |
| **Pre-swizzling** | Doing the swizzle **ahead of time** once during weight quantization, so every forward/backward GEMM reads the scales **zero-copy**. | Once per optimizer step (`swizzle_*_scales=True`) |
| **On-the-fly swizzling** | Storing scales linear at quantization time, then running `permute(...).copy_()` right before the GEMM on **every** pass. | Repeated on every microbatch / CUDA Graph replay |
| **Un-swizzling** | The **inverse** transform back to plain row-major (for debugging, CPU reference checks, or linear elementwise ops). | `(E, rb, kb, 32, 4, 4)` → `(E, M, K/16)` |

---

## 4. Practical Pre-Swizzling Skills in MegaMoE Forward & Backward

![Pre-swizzling skills across MegaMoE forward weights, backward transposed weights, and dynamic activation/gradient packers](pictures/nvfp4-megamoe-preswizzle-fwd-bwd.png)

### Skill 1: Pre-swizzle BOTH forward weights and backward transposed weights once

In NVFP4 MoE training, master weights are quantized once per optimizer step (in `from_master_2d` via `nvfp4_weight_2d_quantize_forward`) and read across forward, backward, and gradient-accumulation microbatches:

- **Forward weights (`w1`, `w2`)** already set `swizzle_scales=True`. Inside the quantizer kernel, each CTA computes the 2D `16 × 16` block scales in SMEM and flushes them directly to HBM in `F8_128x4` order using coalesced 16-byte `st_global_v4_u32` stores. `FusedForward` passes `w1_sf` and `w2_sf` directly to `tcgen05` with **zero copy**.
- **Backward transposed weights (`w1^T`, `w2^T`)** suffer a classic trap if quantized with `swizzle_transpose_scales=False`: `bind_dgrad` is forced to launch a 5D strided permute copy (`words.permute(0, 1, 4, 3, 2).copy_()`) into a duplicate `self.expert_sf` staging buffer on **every single backward pass — including inside CUDA Graphs**:

```math
\mathrm{Traffic}_{\mathrm{permute}} = 2 \cdot E_{\mathrm{loc}} \cdot \frac{3 H I}{16}
```

| Model (EP8) | `w1^T + w2^T` Scale Bank | Wasted 5D Permute HBM R+W / Bwd | Estimated Latency Saved (B300) | Staging VRAM Saved |
| --- | ---: | ---: | ---: | ---: |
| **DeepSeek-V4.1** ($E_{\mathrm{loc}}=48, H=5120, I=2304$) | `101.3 MiB` | `202.5 MiB` | **`70–110 µs` / bwd** | **`−101.3 MiB`** |
| **Ling-3.2** ($E_{\mathrm{loc}}=64, H=4096, I=1280$) | `60.0 MiB` | `120.0 MiB` | **`45–75 µs` / bwd** | **`−60.0 MiB`** |

Flipping `swizzle_transpose_scales=True` uses the weight quantizer's existing SMEM → 16-byte `st_global_v4_u32` path (~`0 µs` extra at quantize time) and turns `bind_dgrad` into a **zero-copy pointer bind** on every backward replay.

### Skill 2: Fuse inline swizzle stores into dynamic activation & gradient packers

Activations (`x`, `a`) and gradients (`dy`, `dgu`) change on every step and cannot be pre-swizzled ahead of time. The rule here is **never emit linear scales followed by a separate permute kernel**: compute `scale_index_f8_128x4(row, grp, groups_pad)` directly inside the producer epilogue (`token_in`, FC1 epilogue, `DualPack`, `RepackSaved`, `GatherSwizzleX`) so scales land in HBM already in `F8_128x4` order.

### Skill 3: Pack 4B (`uint32`) or 16B (`v4.u32`) scale stores — avoid 1-byte scatters

A subtle performance pitfall when fusing `F8_128x4` writes into custom kernels is issuing scalar 1-byte `st.global.u8` stores directly at `scale_index_f8_128x4`:

- In a 16-row CTA (`DualPack` or naive SwiGLU colwise packing), adjacent threads write 1 byte at a **16-byte stride** (`lane * 16`), hitting only 1–2 bytes per 32-byte memory sector (**16×–32× write amplification**).
- **The fix**: tile **64–128 rows per CTA** (like `RepackSaved`, which loops over `4 × 16 = 64` rows per CTA to pack 4 consecutive `K` scales into one `uint32`), or stage the tile's scales in SMEM (only `1 KiB` for a `128 × 128` tile) and flush with coalesced 16-byte `st_global_v4_u32` stores (like `_Nvfp4Weight2DQuantKernel`).

### Skill 4: Keep an explicit layout flag for safe linear fallbacks

When supporting zero-copy pre-swizzled weights inside `bind_dgrad`, carry an explicit layout flag (e.g., `scale_swizzled: bool`) on the weight tensor wrapper:
- Callers using `from_master_2d` take the **zero-copy fast path** (`scale_swizzled=True`).
- Custom callers or unit tests that construct unswizzled linear `BlockScaledTensor` weights (`scale_swizzled=False`) transparently fall back to the 5D permute path with zero API breakage.
