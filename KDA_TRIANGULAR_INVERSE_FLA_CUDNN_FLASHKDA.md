# Triangular Inverse in Linear Attention: FLA, cuDNN, and FlashKDA

Chunkwise linear attention kernels — including Kimi Delta Attention (KDA) and Gated DeltaNet (GDN) — rewrite sequential Householder-like state updates into parallel chunk matrix multiplications via the WY representation. At the center of every chunk sits a small, strictly lower-triangular matrix inversion:

```math
T^{-1} = (I + L)^{-1}, \qquad L_{ij} = \begin{cases} \beta_i \langle k_i, k_j \rangle \exp(g_i - g_j), & i > j, \\ 0, & i \le j. \end{cases}
```

Because $T$ is unit lower triangular ($B_T \in \{16, 32, 64\}$), $T^{-1}$ looks tiny and harmless compared to the $O(B_T D^2)$ state GEMMs around it. Yet across **FLA**, **cuDNN Frontend** (SM100 FROST, SM90 Hopper CUDA & CuTeDSL, cuTile, and CAKE), and **FlashKDA**, kernel authors arrived at **four materially different ways** to compute $(I + L)^{-1}$ — spanning FP32 scalar forward substitution, BF16/FP16 blockwise Schur complements, pure-FP16 register-fused Neumann squaring, and TF32 Neumann squaring.

On random L2-normalized keys, all nine kernel paths agree to within `0.06%`. On correlated keys — or when `allow_neg_eigval` pushes $\beta \in (1, 2)$ — the implementations separate by **five orders of magnitude**, including silent `Inf`/`NaN` overflows. **Algorithmic stability matters more than operand mantissa width**: on identical `16x16` keys, 7-bit BF16 blockwise Schur inversion beats 10-bit TF32 Neumann squaring by **58x** (`0.17%` vs `9.7%`), and completely avoids FlashKDA's FP16 exponent cliff.

![Triangular inverse implementations across FLA, cuDNN, and FlashKDA](pictures/kda-triangular-inverse-fla-cudnn-flashkda.png)

## Pinned Sources

All implementation details and line references below were audited directly against the following snapshots:

| Codebase | Pinned revision | Inspected files |
| --- | --- | --- |
| FLA (Triton) | `a59bc5df8c58` | `fla/ops/kda/chunk_intra.py` |
| cuDNN Frontend (`develop`) | `ff762cca0901` | `linear_attention/frost/common/blockwise_inverse.py`, `linear_attention/hopper/cuda/kda_{fused,bwd}_sm90.cu`, `linear_attention/hopper/cutedsl/kda_prefill_sm90.py`, `linear_attention/cutile/kernels/kda.py`, `linear_attention/cake/kernels/cake_flashkda_training_c16_aligned_forward_*.cu` |
| FlashKDA | `784a2100c744` | `csrc/smxx/utils.cuh`, `csrc/smxx/fwd_kernel1.cuh`, `csrc/smxx/fwd_launch.cu` |

## Complete Implementation Matrix

| Implementation | `BT / BC` | Diagonal Solve | Diagonal Op / Acc | Off-Diag Merge | Output Dtype | Correlated / `beta > 1` Behavior |
| --- | --- | --- | --- | --- | --- | --- |
| **FLA** (Triton) | `64 / 16` | Forward substitution | `FP32 / FP32` | `16 -> 64` `TF32 -> FP32` | `io_dtype` (`BF16`/`FP16`) | `0.12%` (16x16) / `0.13–1.28%` (64x64) |
| **cuDNN SM90 CUDA** Fwd | `16 / 16` | Warp-0 4-way FMA fwd-sub | `FP32 / FP32` | — | `BF16` (`sm.tib`) | `0.12–0.14%` (BF16 floor) |
| **cuDNN SM90 CUDA** Bwd | `64 / 16` | Forward substitution | `FP32 / FP32` | `16 -> 32 -> 64` `FP32` | `BF16` (`Amat`) | `0.12–0.15%` (BF16 floor) |
| **cuDNN SM90 CuTeDSL** Fwd | `16 / 16` | Fused `T^{-1} kw, T^{-1} v` | `FP32 / FP32` | Never materializes `T^{-1}` | `BF16` (`wt, ut`) | Exact FP32 solve before `wt/ut` cast |
| **cuDNN SM100 FROST** KDA / GDN-2 | `16 / 4 -> 16` | `4x4` exact series + Schur | `io_dtype / FP32` MMA | `4 -> 8 -> 16` `io_dtype` Schur | `io_dtype` SMEM | `0.17–1.1%` (PR #1124) |
| **cuDNN SM100 FROST** GDN | `64 / 8 -> 64` | `8x8` warp Gauss-Jordan | `FP32 / FP32` | `8 -> 16 -> 32 -> 64` `io_dtype` Schur | `io_dtype` SMEM | `0.29–2.0%` |
| **FlashKDA** (SM90/SMxx) | `16 / 16` | 3-round Neumann squaring | `FP16 / FP16` MMA + `__hadd2` | — | `BF16` (`INV`) | `15.8–42.7%`; **`Inf/NaN`** when `L^8 > 65,504` |
| **cuDNN CAKE** / pre-#1124 FROST | `16 / 16` | 3-round Neumann squaring | `BF16 / FP32` MMA | — | `BF16` | `26.7–79.4%`; `8,660%` at `beta = 1.9` |
| **cuDNN cuTile** (`safe_gate` / `K >= 64`) | `64 / 32` | 4-round Neumann squaring | `TF32 / FP32` MMA | `32 -> 64` `TF32 -> FP32` | `io_dtype` | **`24,200%+`** on correlated keys (`L^{16}`) |

*(Note: cuDNN cuTile falls back to FP32 forward substitution on diagonal tiles when `USE_SAFE_GATE == 0` and `K < 64`.)*

---

## Family 1: Exact FP32 Forward Substitution (and Fused Direct Solve)

Because $T = I + L$ is unit lower triangular, solving $T T^{-1} = I$ row by row has a simple exact recurrence:

```math
t_i = -l_i - \sum_{k=0}^{i-1} L_{ik} \, t_k, \qquad (T^{-1})_{ii} = 1,
```

where $t_i$ is the strictly lower-triangular portion of row $i$ of $T^{-1}$. Crucially, **every partial row $t_k$ is already an exact row of $T^{-1}$**. No high powers of $L$ are ever constructed, so intermediate values stay bounded by $O(\|T^{-1}\|_\infty)$ throughout the solve.

### FLA (`fla/ops/kda/chunk_intra.py`)

FLA uses chunk size `BT = 64` (or `32`) split into `NC = 4` (or `2`) diagonal sub-blocks of size `BC = 16`:

1. **Diagonal `16x16` blocks** (`chunk_intra.py:288-316`, or `791-798` under `safe_gate=True`): exact FP32 forward substitution over the 16 rows.
2. **Off-diagonal `16 -> 64` block merge** (`chunk_intra.py:323-359`): combines the four `16x16` inverses with off-diagonal `L` blocks using `tl.dot(..., input_precision=SOLVE_TRIL_DOT_PRECISION)`, where `SOLVE_TRIL_DOT_PRECISION` defaults to `'tf32'` on NVIDIA GPUs and `'ieee'` elsewhere (`chunk_intra.py:22-25`).
3. **Output cast**: the completed `64x64` inverse `Akk_inv` is cast to `io_dtype` (`BF16`/`FP16`) on store.

### cuDNN SM90 Hopper CUDA and CuTeDSL

- **Hopper CUDA Forward** (`kda_fused_sm90.cu:783-805`, `BT = 16`): Warp 0 runs an unrolled 4-way FMA FP32 forward substitution on the `16x16` matrix and rounds the result to `BF16` (`sm.tib`) before the downstream `T^{-1} W` and `T^{-1} V` GEMMs.
- **Hopper CUDA Backward** (`kda_bwd_sm90.cu:751-867`, `BT = 64, BC = 16`): solves the four `16x16` diagonal tiles in FP32, then runs a 2-level **FP32** block-doubling merge (`16 -> 32 -> 64`) before rounding `Amat` to `BF16` on global memory store.
- **Hopper CuTeDSL Forward** (`kda_prefill_sm90.py:271-295`, `BT = 16`): avoids forming $T^{-1}$ altogether. Instead, it applies forward substitution directly to the right-hand sides $k_w$ and $v$ per channel in FP32 to obtain $w_t = T^{-1} k_w$ and $u_t = T^{-1} v$, casting only `wt` and `ut` to `BF16`.

The trade-off of Family 1 is purely architectural: forward substitution has a serial row dependency of depth `BC` and runs on scalar/SIMT FP32 units rather than tensor cores. On `BT = 16` or `BC = 16`, that serial loop is tiny, but on high-throughput SM100 warp-specialized pipelines, keeping the inversion inside tensor-core MMA registers is attractive — which motivates Families 2 and 3.

---

## Family 2: Blockwise Schur Complement (Tensor-Core Native, O(1) Intermediates)

Any $2m \times 2m$ unit lower-triangular block matrix satisfies the exact Schur-complement inverse identity:

```math
\begin{pmatrix} A & 0 \\ C & D \end{pmatrix}^{-1}
=
\begin{pmatrix} A^{-1} & 0 \\ -D^{-1} C A^{-1} & D^{-1} \end{pmatrix}.
```

Because $A^{-1}$ and $D^{-1}$ are themselves inverses of unit lower-triangular sub-blocks, their entries remain $O(1)$ on correlated keys. Doubling the block size requires only two matrix multiplications — $T_1 = D^{-1} C$ and $T_2 = T_1 A^{-1}$ — which map directly onto warp-level tensor-core MMAs.

### cuDNN SM100 FROST KDA / GDN-2 (`blockwise_inverse.py:154-225`, PR #1124)

Originally, SM100 FROST KDA used 3-round BF16 Neumann squaring, which suffered catastrophic numerical failures (`NaN`/large errors) on correlated keys (**Issue #1051**). **PR #1124** replaced it with `invert_unit_lower_16x16_fragments`:

1. **Exact `4x4` diagonal blocks** (2 MMAs): mask $L$ to its four `4x4` diagonal blocks $L_4$. Since $L_4$ is strictly lower triangular of size 4, $L_4^4 = 0$ identically, so the finite series is algebraically exact:
   ```math
   D_4 = (I + L_4)^{-1} = I - L_4 + S - L_4 S, \qquad S = L_4^2.
   ```
   Even on identical keys with $\beta = 1.9$, $\max |L_4^2| \le 3.61$ and $\max |L_4^3| \le 6.86$ — completely tame.
2. **`4 -> 8` Schur merge** (2 MMAs): extract the `4x4` off-diagonal blocks $C_8$ inside each `8x8` block and compute $D_8 = D_4 - (D_4 C_8) D_4$.
3. **`8 -> 16` Schur merge** (2 MMAs): extract the bottom-left `8x8` block $C_{16}$ and compute $D_{16} = D_8 - (D_8 C_{16}) D_8$.

**A subtle precision detail**: calling Step 1 an "exact `4x4` series" means *algebraically* exact (no truncation error), **not** FP32 multiplication! In `blockwise_inverse.py`, register accumulators and additions (`I - L_4 + S - L_4 S`, `D_4 - T_2`, `D_8 - U_2`) stay in **FP32**, while every single matrix multiplication (`mma_step`) casts both operands to `io_dtype` (`BF16` or `FP16`) for `mma.sync.aligned.m16n8k16.row.col.f32.{bf16|f16}.{bf16|f16}.f32`. All 6 MMAs run inside a single warp in registers with zero shared-memory roundtrips until the final `T_inv` store in `io_dtype`.

### cuDNN SM100 FROST GDN (`blockwise_inverse.py:16-150`)

For `BT = 64` GDN, FROST uses a hybrid Schur hierarchy:

1. **Eight `8x8` diagonal blocks** (`invert_diagonal_NxN`): exact **FP32 Gauss-Jordan** elimination via warp shuffles, then stored in `io_dtype`.
2. **Three Schur doubling levels (`8 -> 16 -> 32 -> 64`)**: computed via `mma_step_k8` / `mma_step` in `io_dtype` (`BF16`/`FP16`) operands with FP32 accumulation, storing each merged block back in `io_dtype`.

---

## Family 3: Neumann Series by Squaring

Since $L$ is strictly lower triangular of size $B_C$, $L^{B_C} = 0$, and the Neumann series factors into $\log_2(B_C)$ squaring steps:

```math
(I + L)^{-1} = \sum_{k=0}^{B_C - 1} (-L)^k = (I - L)(I + L^2)(I + L^4)\cdots\bigl(I + L^{B_C / 2}\bigr).
```

This identity is deeply appealing on GPUs: it has **zero serial row dependencies**, needs only $2(\log_2 B_C - 1)$ dense square matrix multiplications (6 MMAs for `16x16`, 8 MMAs for `32x32`), and uses the exact same `m16n8k16` MMA shape at every stage. Three distinct kernels adopt it — each at a different precision:

### FlashKDA (`csrc/smxx/utils.cuh:189-312`, `fwd_kernel1.cuh:463-496`)

FlashKDA (`CHUNK = 16`) implements one of the tightest single-warp register-resident inversions in the wild (`neumann_inv_fused_1warp`):

- In `fwd_kernel1.cuh:465`, $L = K_{\mathrm{decayed}} K_{\mathrm{inv}}^T$ is computed via `SM80_16x8x16_F32BF16BF16F32_TN` and immediately stored as **FP16** (`L_fp16`). After strictly-lower masking and inline $\beta$ scaling, `INV_fp16 = I - L_fp16`.
- `neumann_inv_fused_1warp` loads `L_fp16` and `INV_fp16` into registers and runs all 3 squaring rounds (`L^2`, `L^4`, `L^8`) using **`SM80_16x8x16_F16F16F16F16_TN`** — **FP16 operands AND FP16 accumulators**!
- Between MMAs, it transposes `L^{2^k}` purely in registers using `SM75_U32x1_MOVM_T` (`movmatrix.sync.aligned.m8n8.trans.b16`) and accumulates `INV += INV @ L^{2^k}` via packed FP16 `__hadd2` (`add_fp16x2_u32x4`).
- Only at the very end (`utils.cuh:305`) does it convert `FP16 -> BF16` and write `INV_bf16_out` to SMEM via `SM90_U32x4_STSM_N`.

Why did FlashKDA choose FP16 over BF16 inside the inverse? FP16 gives **10 mantissa bits** instead of BF16's 7 (8x finer rounding on well-conditioned inputs), enables native `F16F16F16F16` MMA throughput and `__hadd2` register adds, and keeps the entire 3-round squaring loop in half the register footprint of FP32 accumulators. The catch is FP16's **5-bit exponent** (`max = 65,504`).

### cuDNN CAKE and Pre-#1124 FROST

cuDNN CAKE (`cake_flashkda_training_c16_aligned_forward_*.cu:2554-2675`, `BT = 16`) and pre-#1124 FROST KDA run the same 3-round Neumann squaring (`L^2, L^4, L^8`) using `BF16 x BF16 -> FP32` warp MMAs, rounding `L^{2^k}` and `T^{-1}` back to `BF16` after each round. Because BF16 has an 8-bit exponent (`max = 3.4e38`), it rarely overflows to `Inf` on unit-norm keys — instead it silently loses all 7 mantissa bits to catastrophic cancellation.

### cuDNN cuTile (`cutile/kernels/kda.py:764-786`)

Under `safe_gate=True` (or `BT == 64` and `K >= 64`), cuDNN's cuTile KDA kernel selects `BC = 32` (`NC = 2`) and computes the two `32x32` diagonal inverses via **4-round TF32 Neumann squaring** (`N^2, N^4, N^8, N^{16}`) using `safe_matmul` (`TF32 x TF32 -> FP32`, because pure FP32 matmul falls back to SIMT), followed by a `32 -> 64` TF32 block merge (`cutile/kernels/kda.py:1018`).

---

## Why Neumann Squaring Explodes on Correlated Keys

Consider the simplest structured stress case: all keys in a chunk are identical L2-normalized vectors ($k_0 = k_1 = \dots = k_{B_C-1}$, $\|k_t\|_2 = 1$), zero decay ($g = 0$), and uniform step size $\beta = \alpha$. Then $L_{ij} = \alpha$ for every $i > j$.

What is the **true** inverse $(I + L)^{-1}$? By direct substitution:

```math
(I + L)^{-1}_{ij} = -\alpha (1 - \alpha)^{i - j - 1}, \qquad i > j.
```

For every $\alpha \in (0, 2)$ — including standard KDA ($\beta \in (0, 1)$) and `allow_neg_eigval` ($\beta \in (1, 2)$) — the true inverse is **perfectly well-conditioned** and bounded by $\max |(T^{-1})_{ij}| = \max(1, \alpha) \le 2$.

Now compute the intermediate matrix power $L^k$ needed by Neumann squaring. Each entry $(L^k)_{ij}$ counts the number of strictly increasing length-$k$ paths from $j$ to $i$:

```math
(L^k)_{ij} = \alpha^k \binom{i - j - 1}{k - 1}, \qquad i - j \ge k.
```

Every path contributes with the **same positive sign**, so $L^k$ grows combinatorially like Pascal's triangle — only to be cancelled back down to $O(1)$ by alternating signs in $(I - L)(I + L^2)(I + L^4)\cdots$:

| Tile size `BC` | Highest squaring power | Peak binomial factor | Peak entry at `beta = 0.99` | Peak entry at `beta = 1.9` (`allow_neg_eigval`) | Mantissa bits lost before cancellation |
| ---: | --- | ---: | ---: | ---: | --- |
| `16` | `L^8` | `C(15, 8) = 6,435` | `5,938` | **`1.09e6`** (`> 65,504` FP16 max!) | `~12.5` bits (`beta=0.99`) / **`~20` bits** (`beta=1.9`) |
| `32` | `L^{16}` | `C(31, 16) = 3.01e8` | **`2.56e8`** | **`8.65e12`** | **`~28` bits** (`beta=0.99`, wipes out TF32 & even FP32!) |

Two immediate consequences fall right out of that table:

1. **FlashKDA's FP16 Neumann hits a hard exponent wall.** At `BT = 16`, `L^8` already reaches `5,938` for identical keys at $\beta = 0.99$ (surviving FP16's `65,504` limit, but losing >12 bits of precision out of 10 → `42.7%` error). With `allow_neg_eigval` ($\beta = 1.9$) or unnormalized keys ($\|k\| = 2$), `L^8` surpasses `65,504`, producing `+Inf` in `Lpow_c`, and `INV + INV @ L^8` evaluates `(+Inf) + (-Inf) = NaN`.
2. **cuTile's `32x32` TF32 Neumann breaks even on standard `beta = 0.95` correlated keys.** Doubling `BC` from `16` to `32` increases the peak combinatorial factor by **46,700x** (`6,435 -> 3.01e8`). TF32 only has 10 mantissa bits (dynamic cancellation budget `~10^3`), so cancelling a `10^8` intermediate back to `O(1)` leaves pure rounding noise (`24,200%` error at $\rho = 0.9$).

Blockwise Schur inversion sidesteps this completely: `L_4` only ever reaches `L_4^3` (binomial factor `C(3, 3) = 1`), and every subsequent Schur step multiplies already-inverted `O(1)` blocks `D_4` and `D_8`.

---

## Bit-Exact Numerical Comparison

To isolate the inverse algorithm from unrelated kernel differences (gate activation, Q/K L2 normalization, or state precision), we simulated each kernel's exact arithmetic and rounding boundaries in IEEE-754 bit-exact Python (`D = 128`, output cast to `BF16`, measured as relative Frobenius error $\| \hat{T}^{-1} - T^{-1}_{\mathrm{FP64}} \|_F / \| T^{-1}_{\mathrm{FP64}} \|_F$).

### 16x16 Chunk Comparison (`BT = 16`)

| Input Regime (`D = 128, BT = 16`) | `max \|T^{-1}\|` | FP32 Fwd-Sub (FLA / SM90) | BF16 Schur (FROST PR #1124) | TF32 Neumann (16x16) | FP16 Neumann (FlashKDA) | BF16 Neumann (CAKE / pre-#1124) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random L2, `beta=0.5, g=-0.5` | `1.00` | `5.12e-5` | `6.19e-5` | `5.12e-5` | `5.13e-5` | `6.02e-5` |
| Random L2, `beta=0.95, g=-0.01` | `1.00` | `3.58e-4` | `5.98e-4` | `3.58e-4` | `3.61e-4` | `6.04e-4` |
| Correlated (`rho=0.9`), `beta=0.95, g=-0.01` (Issue #1051) | `1.00` | `9.30e-4` | **`4.29e-3`** | `3.83e-2` | `1.58e-1` | `2.67e-1` |
| Identical (`rho=1.0`), `beta=0.99, g=0` | `1.00` | `1.20e-3` | **`1.66e-3`** | `9.71e-2` | `4.27e-1` | `7.94e-1` |
| Correlated (`rho=0.9`), `allow_neg_eigval` (`beta=1.8`) | `1.52` | `1.45e-3` | **`1.15e-2`** | `1.67e+0` | `7.43e+0` | `3.90e+1` |
| Identical (`rho=1.0`), `allow_neg_eigval` (`beta=1.9`) | `1.90` | `1.41e-3` | **`1.09e-2`** | `1.45e+1` | **`Inf/NaN`** | `8.66e+1` |
| Correlated (`rho=0.9`), unnormalized `\|\|k\|\|=2, beta=0.9` | `2.70e4` | `1.21e-3` | **`1.10e-2`** | `8.12e-1` | **`Inf/NaN`** | `4.92e+0` |

### 32x32 Diagonal Tile: Why `BC = 32` Neumann Breaks Even in TF32 (cuTile)

| Input Regime (`D = 128, BC = 32`) | `max \|T^{-1}\|` | FP32 Fwd-Sub (`32x32`) | TF32 Neumann (`32x32`, cuTile `safe_gate`) |
| --- | ---: | ---: | ---: |
| Random L2, `beta=0.5, g=-0.5` | `1.00` | `5.33e-5` | `5.33e-5` |
| Random L2, `beta=0.95, g=-0.01` | `1.00` | `4.44e-4` | `4.45e-4` |
| Correlated (`rho=0.9`), `beta=0.95, g=-0.01` | `1.00` | `8.64e-4` | **`2.42e+2`** (`24,200%`) |
| Identical (`rho=1.0`), `beta=0.99, g=0` | `1.00` | `1.21e-3` | **`5.60e+3`** (`560,000%`) |
| Correlated (`rho=0.9`), `allow_neg_eigval` (`beta=1.8`) | `1.52` | `1.47e-3` | **`1.69e+6`** |

### 64x64 Chunk Comparison: FLA vs SM100 FROST GDN (`BT = 64`)

Both `BT = 64` hierarchical designs avoid high powers of $L$ and remain well-behaved across all regimes:

| Input Regime (`D = 128, BT = 64`) | Ideal FP64 -> BF16 Floor | FLA (`16x16` FP32 + TF32 merge) | FROST GDN (`8x8` FP32 GJ + BF16 Schur) |
| --- | ---: | ---: | ---: |
| Random L2, `beta=0.5, g=-0.5` | `5.11e-5` | `5.11e-5` | `5.50e-5` |
| Random L2, `beta=0.95, g=-0.01` | `5.50e-4` | `5.56e-4` | `9.60e-4` |
| Correlated (`rho=0.9`), `beta=0.95, g=-0.01` | `8.95e-4` | `1.21e-3` | `7.04e-3` |
| Identical (`rho=1.0`), `beta=0.99, g=0` | `1.22e-3` | `1.32e-3` | `2.94e-3` |
| Correlated (`rho=0.9`), `allow_neg_eigval` (`beta=1.8`) | `1.42e-3` | `2.75e-3` | `2.02e-2` |
| Identical (`rho=1.0`), `allow_neg_eigval` (`beta=1.9`) | `1.56e-3` | `1.28e-2` | `1.70e-2` |

---

## Practical Takeaways for Kernel Design

1. **Never use Neumann squaring at `BC >= 16` in low precision (and never at `BC = 32` even in TF32).** Random Gaussian unit tests will pass with `0.05%` error, masking a catastrophic failure mode whenever real tokens repeat (e.g., padding runs, repeated delimiters, code indentation, or attention-sink keys) or when `allow_neg_eigval` pushes $\beta \in (1, 2)$.
2. **Algorithmic conditioning beats raw mantissa bits.** Keeping intermediates $O(1)$ via PR #1124's `4 -> 8 -> 16` blockwise Schur complement makes a **BF16** tensor-core inverse 58x more accurate than a **TF32** Neumann squaring inverse at `16x16` — at the exact same 6-MMA cost per warp.
3. **BF16 Schur is good enough for standard KDA (`beta in (0, 1)`), with a ~1–2% gap at extreme `allow_neg_eigval`.** On standard KDA ($\beta \le 1$, L2-normalized keys), FROST's BF16 Schur stays within `0.17–0.43%` relative error (vs `0.09–0.12%` BF16 output floor). If a workload heavily relies on `allow_neg_eigval` ($\beta \to 2$) with strongly correlated keys and wants to stay at the `0.14%` BF16 floor, the clean upgrade path is either FP32 forward substitution on the `16x16` diagonal (as in FLA and SM90 CUDA) or TF32 Schur merges rather than switching back to Neumann squaring.
4. **If you never need `T^{-1}` explicitly, consider fusing the solve.** cuDNN's SM90 CuTeDSL prefill kernel shows that solving `T^{-1} k_w` and `T^{-1} v` directly in FP32 avoids both the `T^{-1}` BF16 quantization step and its shared-memory footprint altogether when the surrounding pipeline can afford FP32 forward substitution.
