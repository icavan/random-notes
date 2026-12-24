# KDA Precision and Feature Matrix: cuDNN SM90 vs. cuDNN SM100 vs. FLA

Comparing **Kimi Delta Attention (KDA)** precision across **cuDNN Frontend** and **Flash Linear Attention (FLA)** is tricky because cuDNN does not have a single KDA implementation. Hopper (**SM90**) and Blackwell (**SM100 FROST**) use completely different kernel architectures, chunk sizes, backward formulations, and context-parallel (CP) summary paths — and several important precision fixes are either freshly merged or currently in flight as open PRs.

This note puts all **three settings side by side** in one quick-view diff table, then walks through what the unmerged PRs fix, which precision gaps genuinely remain on SM100 and SM90, and which apparent downgrades turn out to be harmless in practice.

---

## The Three Settings Compared

| Setting | Codebase / Engines | Merged Baselines Included | Unmerged PRs Included |
| --- | --- | --- | --- |
| **cuDNN SM90 + unmerged fixes** | Hopper CUDA (`kda_hopper_cuda`: `kda_fused_sm90.cu`, `kda_bwd_sm90.cu`) + FP32 Summary (`kda_summary_hopper_cuda`: `kda_summary_sm90.cu`) | `#2473` (FP32 CP summaries), `#2482` (FP32 `P = Q_g^T dO`), `#2510` (`hi+lo` BF16 local `dC`/`dM`), `#2787` (G-only summary), `#3133` / `#3312` (packed reuse) | **#3255** (steep-decay fwd & bwd stabilization), **#3270** (rolling steep `dGate` suffix products), **#3345** (conservative opt-in history truncation) |
| **cuDNN SM100 + unmerged fixes** | Blackwell FROST (`kda_frost`, `kda_summary_frost`: `kda_prefill_f16.py`, `kda_bprop_f16.py`, `kda_summary_f16.py`, `kda_bprop_summary_f16.py`) | `#1124` (blockwise Schur inverse), `#3100` (ping-pong `bprop_summary`), `#3387` (bitwise-identical summary speedup), `#3549` (128b steep-decay fast scan), `#3550` (register gates), **#3564** (FP32 post-sigmoid `beta`) | **#3563** (fused `safe_gate` backward in CG2 — removes BF16 `dG` round-trip), **#3179** (packed CP training API), **#3314** (conservative opt-in private summary decay pruning) |
| **FLA (Triton)** | `flash-linear-attention` `main` (`a59bc5df`: `fla/ops/kda/*`, `fla/ops/cp/*`) | `#1546` (`tf32x3` CP affine state chains), `bf16x3` `safe_gate` intra-chunk backward, causal constant anchor | — |

---

## 1. Quick-View Diff Table

Legend: **Parity / Best** means at or above FLA precision; **Minor gap** means small ULP/regime-dependent difference; **Real gap** means a structural precision or capability gap worth tracking.

| Dimension | cuDNN SM90 (+ #3255, #3270, #3345) | cuDNN SM100 FROST (+ #3563, #3179, #3314) | FLA (`a59bc5df`) | Bottom Line |
| --- | --- | --- | --- | --- |
| **Chunk size (`BT` / `BC`)** | Fwd `BT=16`; Bwd `BT=64, BC=16`; Summary token-wise | All kernels `BT=16` | `BT=64, BC=16` (or `BT=32`) | Different algorithmic geometry; `BT=16` shrinks intra-chunk dynamic range |
| **Supported Q/K/V dtypes** | `BF16` only (`kda_hopper_cuda`) | `BF16` and `FP16` | `BF16` and `FP16` | SM90 CUDA is BF16-only |
| **Fused `safe_gate` forward** | Fused in `kda_fused_sm90.cu`; FP32 `1 / (1 + __expf(-z))` (**no** `tanh.approx` dead-zone) | Fused in CG0; FP32 `tanh.approx.f32` sigmoid (**snaps `g -> 0` for `z <= -17.5`**) | Separate FP32 Triton kernel (`exp` / sigmoid, exact up to FP32 underflow) | **Minor gap on SM100** (`tanh.approx` saturation only triggers at extreme negative logits `z <= -17.5`) |
| **Fused `safe_gate` backward (`dG`, `d_a_log`, `d_dt_bias`)** | **Declined by SM90 bwd** (caller runs external FP32 PyTorch/Triton autograd before `kda_bwd_sm90`) | **Fixed by #3563**: fused into CG2 directly on FP32 reverse-cumsum `dGate` (eliminates BF16 `dG` round-trip; deterministic FP32 partial reductions; uses `tanh.approx` sigmoid) | Separate FP32 Triton kernel (`kda_gate_bwd`) on FP32 `dG` | **Fixed on SM100 (#3563)**; SM90 has a feature gap (no fused bwd) so precision stays FP32 externally |
| **Fused `beta_sigmoid` forward & backward** | Fwd fused in FP32; **Bwd declines** (caller runs external FP32 sigmoid) | **Fixed by #3564 (merged)**: post-sigmoid `beta` stays FP32 in `sBeta_raw` across all 6 FROST kernels (fixes `dBeta` gradient death at `beta_raw >= 6.24`) | Separate FP32 Triton kernels (`fused_beta_sigmoid` / `_bwd`) | **Parity on SM100 (#3564)**; SM90 bwd declines (external FP32) |
| **`allow_neg_eigval=True` (`beta in (0, 2)`)** | **Declined** (fwd & bwd) | Supported (fwd, bwd, summary) | Supported (fwd, bwd, CP) | Feature gap on SM90; on SM100 watch 16-bit inverse & CP `M` when `beta -> 2` |
| **Fused Q/K L2 norm (`eps`)** | Fwd fused (`sq + 1e-6`, FP32); **Bwd declines** | Fused fwd & bwd (`sq + 1e-6`, FP32 with `rsqrt(..., fastmath=True)`) | Fused fwd & bwd (`sq + 1e-6`, IEEE FP32 `rsqrt`) | **Parity** (~1–2 ULP fastmath diff on SM100) |
| **Triangular inverse `(I + L)^{-1}`** | Fwd (`16x16`): **FP32** 4-way FMA fwd-sub -> `BF16`; Bwd (`64x64`): **FP32** `16x16` fwd-sub + **FP32** `16->32->64` merge -> `BF16` | `4x4` exact series + `4->8->16` Schur complement using **16-bit (`io_dtype`) MMA** with FP32 acc -> `io_dtype` (`blockwise_inverse.py`, #1124) | **FP32** `16x16` fwd-sub + **TF32** `16->64` merge -> `io_dtype` | **Minor gap on SM100** (benign for `allow_neg_eigval=False, l2norm=True`; widens if `beta -> 2` or unnormalized `k`) |
| **Forward residual `Y = beta * (V - K S)`** | **FP32** `V - KS` and **FP32** `beta` scaling before BF16 cast | Casts `KS` to **`io_dtype`**, then **`sub_f16x2` + `mul_f16x2`** (`kda_prefill_f16`, `kda_summary_f16`, `kda_recompute_f16`) | **FP32** `V - W S` (FP32 `beta` absorbed into `W`) before single cast | **Easiest remaining SM100 gap** (BF16 cancellation when `V ~= KS` plus 7-bit `beta_pack`) |
| **Intra-chunk decay stability & anchoring** | **Fixed by #3255 + #3270**: detects dangerous steep chunks and uses bounded direct per-token interval products in fwd & bwd (no `0 * Inf = NaN`, no clamp) | Unanchored for `BF16 + safe_gate + l2norm + lb >= -5.0` (max prefix `-115.4`, safe in BF16/FP32, zero future leakage); steeper/FP16/unnormalized auto-switch to `STEEP_FAST` (#3549) -> `STEEP_EXACT` | Causal first-token / constant anchor `C = G_0 - 0.5 (BT - 1) s` (`safe_gate` requires `lb in [-5, 0)`) | **Parity** (all three avoid `0 * Inf = NaN` and future-token leakage) |
| **History / decay truncation** | **Fixed by #3345**: disabled by default; explicit opt-in uses conservative cross-channel bound | **Fixed by #3314**: disabled by default; explicit opt-in uses conservative cross-channel bound on private fwd summaries | Never truncates | **Parity by default** (unsafe fixed-channel truncation removed) |
| **Backward intra-chunk `dA` / `dM` / `P = Q_g^T dO`** | **#2482**: `P` in **FP32**; **#2510**: **`hi + lo` BF16** (~15-bit) for local `dC`/`dM` | **Single `io_dtype` (BF16/FP16)** for `dA` and `dM_strict` tcgen05 GEMMs (`kda_bprop_f16.py`) | **`bf16x3`** (~21-bit) for `safe_gate` intra-bwd + FP32 `dAqk`/`dAkk` | **Main structural SM100 gap** (SM90 #2510 and FLA both carry extra precision on backward intra-chunk derivatives) |
| **State checkpoints (`S` / `dS`)** | Recomputed inside 3-kernel workspace (no external checkpoints) | `io_dtype` (`BF16`/`FP16`) periodic checkpoints (default every 16 tokens) | `io_dtype` (`BF16`/`FP16`) chunk states (`h`, `dh` every 64 tokens) | **Parity** (SM100 & FLA both store `io_dtype` states) |
| **CP intra-rank transition chain `M`** | **#2473 (`kda_summary_sm90.cu`)**: **pure FP32** token recurrence with `expm1(g)` and `fast_math=False` (declines fused `safe_gate`/`beta_sigmoid`/`l2norm`) | Split **FP32 TMEM decay + single-BF16 rank-16 update** (`kda_summary_f16.py`); `0.05%–0.58%` error at 1M context for `beta in (0, 1)` | Multiplicative `M_chunk @ M` in **`tf32x3`** (~24-bit, `#1546`); `~3e-6` error at 1M | **All three accurate at 1M** for `allow_neg_eigval=False` (SM90 & FLA near FP32; SM100 `<= 0.6%` at 1x BF16 speed) |
| **CP cross-rank / cross-piece merge** | **IEEE FP32** (`piece_chain.py`) | **IEEE FP32** (`piece_chain.py`) | **`tf32x3`** (`chunk_cp_merge`) | **cuDNN >= FLA** |
| **Packed CP training API & grouped-KV** | Packed summaries (`#3133`); grouped-KV fwd only (bwd requires `H_q == H_v`); no packed CP orchestrator | **#3179**: full packed CP API (`prepare_kda_cp` / `kda_cp_forward` / `kda_cp_backward`) with crossing-only exchange and grouped-KV fwd/bwd | Packed CP (`chunk_kda` + `FLAContextParallel`) | **SM100 (#3179) & FLA** have full packed CP |

---

## 2. What the Unmerged PRs Close

### SM90 (Hopper): #3255, #3270, #3345

Hopper's KDA stack already received three major precision upgrades on `develop` — **#2473** (pure FP32 CP summaries with `expm1`), **#2482** (FP32 `P = Q_g^T dO` in backward), and **#2510** (`hi + lo` BF16 residuals on `BT=64` local backward derivatives). The three open PRs close the remaining numerical correctness bugs:

- **#3255 & #3270 (steep-decay fwd/bwd stabilization + rolling `dGate`):** Previously, `kda_hopper_cuda` factored intra-chunk decay into prefix and inverse-prefix operands; unfloored steep log gates overflowed the inverse operand to `Inf` and created `0 * Inf = NaN`. `#3255` classifies dangerous chunks and switches them to bounded direct per-token interval products in both forward and backward, while `#3270` rolls the backward suffix products to cut the steep-path overhead.
- **#3345 (conservative opt-in history truncation):** Previously, `kda_fused_sm90.cu` could drop an incoming chunk state using a per-channel decay check that ignores cross-channel energy transfer through the rank-1 Householder term `(I - beta k k^T)` (see [Why GDN Decay Splitting Breaks on KDA](KDA_VS_GDN_DECAY_CROSS_CHANNEL_FIX.md)). `#3345` turns truncation **off by default** and gates explicit opt-in behind a conservative operator-norm bound.

What remains on SM90 is primarily a **feature/fusion gap in backward**, not a silent precision drop: `kda_bwd_sm90.cu` declines `safe_gate=True`, `use_beta_sigmoid_in_kernel=True`, `use_qk_l2norm_in_kernel=True`, `allow_neg_eigval=True`, and grouped-KV (`H_v != H_q`), so callers compute those pre/post transforms externally in FP32.

### SM100 (Blackwell FROST): #3563, #3179, #3314 (on top of merged #3564 & #3549)

With **#3564** already merged (keeping post-sigmoid `beta` in FP32 across all 6 FROST KDA kernels, eliminating `±0.4%` BF16 truncation and complete `dBeta` gradient death for `beta_raw >= 6.24`), the open SM100 PRs finish the major precision and CP work:

- **#3563 (fused `safe_gate` backward in CG2):** On `develop`, when `g` is `BF16` or `FP16` with `safe_gate=True`, `kda_bprop_f16` writes the reverse-cumsummed `dGate` out to global memory in `BF16`/`FP16`, and a separate `channel_gate_bwd` kernel reloads that quantized buffer to compute `d_a_log`, `d_dt_bias`, and final `dG`. `#3563` keeps raw `g` in a small SMEM ring and applies the `safe_gate` chain rule directly on CG2's **FP32** `dGate` registers with deterministic per-work-item FP32 reductions — simultaneously removing the BF16 round-trip and speeding up `D=128` backward.
- **#3179 (packed CP training API):** Adds `prepare_kda_cp` / `kda_cp_forward` / `kda_cp_backward` with crossing-only compact piece exchange, packed `[H, M]` forward gathers, and automatic transition release on non-crossing ranks (see [Scaling Packed KDA Context Parallelism on SM100](SM100_KDA_CONTEXT_PARALLEL_AND_KERNEL_OPTIMIZATIONS.md)).
- **#3314 (conservative opt-in summary pruning):** Same conservative cross-channel bound as `#3345`, off by default, for opted-in private SM100 forward piece summaries.

---

## 3. The Three Genuine Remaining Precision Gaps on SM100 FROST

Once `#3563` lands alongside `#3564`, only **three real precision differences** remain where SM100 FROST is measurably lower precision than FLA (and, on items 1–3, lower precision than SM90 CUDA as well):

### Gap 1 (Structural): Backward intra-chunk `dA` and `dM_strict` in single BF16

In backward, intra-chunk gradients flow through the `BT x BT` score and WY derivative tiles (`dA` / `dM_strict`), which are multiplied by exponential gate ratios before updating `dQ`, `dK`, and `dG`:

```math
\text{FLA (safe\_gate=True): } \mathrm{bf16x3}\;(\approx 21\text{-bit}) \qquad
\text{SM90 (\#2510): } \mathrm{bf16}_{\mathrm{hi}} + \mathrm{bf16}_{\mathrm{lo}}\;(\approx 15\text{-bit}) \qquad
\text{SM100 FROST: } \mathrm{single\ bf16}\;(7\text{-bit}).
```

- **Why it matters:** On long-context `safe_gate=True` training, single-BF16 quantization of `dA` and `dM_strict` is now the primary reason SM100 FROST backward `dG` / `dQ` / `dK` drifts slightly more from FP64 than FLA and SM90.
- **Trade-off:** Splitting `dA` / `dM_strict` into `hi + lo` BF16 tiles on SM100 `tcgen05` doubles those intra-chunk MMAs and adds SMEM/register pressure, so it has a real performance cost and should be measured carefully against actual training loss curves before adopting.

### Gap 2 (Low-effort win): Forward `Y = beta * (V - K S)` in 16-bit (`sub_f16x2` + `mul_f16x2`)

Even after `#3564` kept `sBeta_raw` in FP32 SMEM, the forward state residual in `kda_prefill_f16.py` (as well as `kda_summary_f16.py` and `kda_recompute_f16.py`) still converts TMEM `KS` from FP32 down to `io_dtype` *before* subtracting from `V`, and then multiplies by a BF16/FP16-packed `beta_pack`:

```python
# Current SM100 FROST (kda_prefill_f16.py)
state_k_lo = fp32_to_fp16(state_k_vec_lo[2*i], state_k_vec_lo[2*i + 1], dtype=cfg.io_dtype)
y_lo[i] = mul_f16x2(beta_pack[i], sub_f16x2(raw_v_frag_lo[i], state_k_lo, cfg.io_dtype), cfg.io_dtype)
```

By contrast, both **SM90 CUDA** (`kda_fused_sm90.cu`) and **FLA** compute the residual subtraction and `beta` scaling in **FP32** and perform a **single** cast to `BF16`/`FP16` afterward:

```math
Y_{\mathrm{io}} = \mathrm{cast}_{\mathrm{io}}\!\Bigl(\beta_{\mathrm{fp32}} \cdot \bigl(V_{\mathrm{fp32}} - (KS)_{\mathrm{fp32}}\bigr)\Bigr).
```

- **Why it matters:** When the recurrent state already predicts `V` well (`V ~= KS`, the normal steady state of delta-rule memory), rounding `KS` to 7-bit BF16 before subtraction causes classic catastrophic cancellation, and multiplying by 7-bit `beta_pack` reintroduces `±0.4%` quantization right after `#3564` removed it from `sBeta_raw`.
- **Trade-off:** Very small change (convert `raw_v` pair to FP32, do `fsub2` + `fmul2` with FP32 `beta`, then a single `fp32_to_fp16`), minimal register/latency impact — easily the highest-ROI precision cleanup left on SM100.

### Gap 3 (Regime-dependent): 16x16 triangular inverse in 16-bit MMA (`blockwise_inverse.py`)

SM100 FROST replaced Neumann squaring with a `4x4 -> 8x8 -> 16x16` blockwise Schur complement (`#1124`), which eliminated the catastrophic blow-ups on correlated keys (see [Triangular Inverse in Linear Attention](KDA_TRIANGULAR_INVERSE_FLA_CUDNN_FLASHKDA.md)). However, its 6 warp-level MMAs still cast operands to `io_dtype` (`BF16`/`FP16`), whereas SM90 CUDA and FLA solve the `16x16` diagonal blocks in **FP32** forward substitution.

- **When it matters:** For standard `allow_neg_eigval=False` with L2-normalized keys (`beta in (0, 1)`, `||k|| = 1`), the `16x16` matrix is well-conditioned and error stays at `0.17%` (nearly at the `0.12%` BF16 storage floor). It only becomes noticeable if `allow_neg_eigval=True` (`beta -> 2`) or `l2norm=False`.

---

## 4. Differences That Look Scary on Paper — But Aren't Blockers

Three other differences show up in any static audit of SM100 FROST vs. FLA, and all three were checked carefully:

1. **CP intra-rank `M` chain using BF16 rank-16 updates (`kda_summary_f16.py`):**
   At first glance, packing `M` to 7-bit BF16 every 16 tokens looks far worse than FLA's `tf32x3`. As shown in [Why FLA Needed TF32x3 While cuDNN-FE Survives BF16 at 1M Context](KDA_CP_TRANSITION_CHAIN_PRECISION_FLA_VS_CUDNN.md), the algebraic form matters more than mantissa width: SM100 FROST keeps the `O(1)` diagonal decay `M * 2^{g_last}` in **pure 24-bit FP32 TMEM** and only sends the additive rank-16 Householder correction through BF16. Measured on 1M-token sequences against an exact FP64 GPU oracle, SM100 FROST stays at `0.05%–0.58%` relative error across all `allow_neg_eigval=False` configs (vs. `208%–249%` blow-up for FLA-TF32). It only needs revisiting if training long-context CP with `allow_neg_eigval=True` and `beta -> 2`.
2. **Unanchored intra-chunk `exp2(g)` on `BF16 + safe_gate=True + l2norm=True + lower_bound=-5.0`:**
   With `BT = 16`, the worst-case prefix sum is `16 * (-5.0) * log2(e) = -115.42`, staying >10 binades inside the BF16/FP32 normal exponent range `[-126, +128]`. Because `|k|, |q| <= 1`, `K_inv` cannot overflow and `exp2(g)` cannot FTZ to zero — and any steeper or riskier config (`FP16`, `l2norm=False`, `lower_bound < -5.19`) automatically switches to `STEEP_FAST` (`#3549`) / `STEEP_EXACT`. Avoiding a midpoint anchor also avoids future-token leakage (see [Future-Token Leakage in KDA and Causal Anchors](KDA_FUTURE_TOKEN_LEAKAGE_CAUSAL_ANCHOR.md)).
3. **`tanh.approx.f32` in SM100 `safe_gate`:**
   Blackwell FROST evaluates `sigmoid(z)` via `0.5 + 0.5 * tanh.approx.f32(0.5 * z)`, which saturates to exact `0.0` at `z <= -17.5` (zeroing `g` and gate gradients), whereas SM90 (`__expf`) and FLA (`exp`) remain non-zero until `z ~= -88`. For typical training gate logits (`z in [-10, +10]`), the two agree closely; it is only relevant if a model regularly pushes raw gate logits past `-17.5`.

---

## 5. Practical Summary

- **If you are on Hopper (SM90)** with `#3255` + `#3270` + `#3345`: numerical precision on the supported path (`BF16`, external FP32 `safe_gate`/`beta_sigmoid`/`l2norm` in backward, FP32 CP summaries `#2473`, FP32 `P` `#2482`, `hi+lo` BF16 `dC`/`dM` `#2510`) is **already on par with or tighter than FLA** — the main limits are feature coverage (`BF16`-only, no `allow_neg_eigval`, no fused bwd transforms, no grouped-KV bwd).
- **If you are on Blackwell (SM100 FROST)** with `#3564` (merged) + `#3563` + `#3179` + `#3314`: you get full feature parity (`BF16`/`FP16`, fused `safe_gate` + `beta_sigmoid` + `l2norm`, grouped-KV, `allow_neg_eigval`, and packed CP), and the two major training bugs (`beta_sigmoid` gradient death and `safe_gate` intermediate `dG` BF16 round-trip) are gone.
- **Remaining SM100 precision backlog (ordered by ROI):**
  1. Compute forward `Y = beta * (V - KS)` in **FP32** before the single `io_dtype` cast (`kda_prefill_f16`, `kda_summary_f16`, `kda_recompute_f16`).
  2. *(Only if using `allow_neg_eigval=True` or `l2norm=False`)* Move `16x16` `blockwise_inverse.py` from 16-bit MMA to FP32 forward substitution.
  3. *(Only if long-context backward `dG`/`dQ`/`dK` shows measurable drift)* Add `hi + lo` BF16 split for `dA` / `dM_strict` in `kda_bprop_f16.py` to match SM90 `#2510` and FLA's `bf16x3`.
