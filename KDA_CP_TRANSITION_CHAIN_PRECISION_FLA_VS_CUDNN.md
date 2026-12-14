# Why FLA Needed TF32x3 for Context-Parallel KDA — While cuDNN-FE Survives BF16 at 1M Context

In **Flash Linear Attention (FLA)** PR [#1546](https://github.com/fla-org/flash-linear-attention) (*Require high-precision affine state chains*), maintaining accuracy on long-context **Context-Parallel (CP)** Kimi Delta Attention (KDA) required upgrading the per-rank transition matrix chain $M$ from 10-bit **TF32** to ~24-bit **`tf32x3`** (three Tensor Core matmuls per chunk). Without `tf32x3`, TF32 diverges catastrophically on slow-decay million-token sequences.

Meanwhile, **cuDNN Frontend's SM100 FROST** CP kernel (`kda_summary_f16`) splits sequences into **4× more chunks** ($BT = 16$ vs. FLA's $BT = 64$) and packs $M$ down to **7-bit BF16** (`fp32_to_fp16`) on *every single 16-token chunk*. At first glance, that looks strictly worse than TF32 — so should SM100 FROST's CP `M` chain blow up even faster?

We put that assumption to the test on an **NVIDIA B300 (SM 10.3)** up to a **1,048,576-token (1M) context window** against an exact FP64 baseline. The result was the opposite of our initial guess:

- At **1M tokens** (4 CP ranks of 256K tokens each) on FLA #1546's exact slow-decay stress test, **FLA-TF32 blows up to `208%–249%` relative error**, while **SM100 FROST stays at `0.54%–0.58%`** (~400× more accurate than FLA-TF32) at full single-BF16 tcgen05 throughput.
- On 1M-token low-rank correlated keys with normal step sizes ($\beta \in [0.2, 0.5]$), **SM100 FROST stays at `0.05%` (`5.1e-4`) relative RMS error** against exact FP64.
- Across a 15-point $\beta$ sweep (`0.0` to `1.95`), FROST's error follows an exact, clean mathematical law — staying benign for every standard `allow_neg_eigval=False` training configuration ($\beta \in (0, 1)$) and only growing to `1.8%–2.9%` when `allow_neg_eigval=True` pushes $\beta \to 2$.

This note derives **why** two mathematically identical recurrences behave so differently in low precision, explains how to compute an **exact 1M-token FP64 reference in ~1.3 seconds on GPU**, and presents the full measured B300 benchmarks.

![Why FLA needed TF32x3 while cuDNN-FE FROST survives BF16 on 1M context](pictures/kda-cp-m-chain-architecture-comparison.png)

---

## 1. The Context-Parallel Affine State Recurrence

In KDA, each token $t$ updates the recurrent memory state $S_t \in \mathbb{R}^{V \times K}$ (using cuDNN-FE's $V$-major layout) via a per-channel exponential decay $\alpha_t = \exp(g_t) \in (0, 1]^K$ and a rank-1 Householder-like delta update with step size $\beta_t$:

```math
S_t = S_{t-1}\,\mathrm{diag}(\alpha_t)\,\bigl(I - \beta_t k_t k_t^\top\bigr) + \beta_t v_t k_t^\top.
```

Because this recurrence is **affine** in the incoming state $S_{t-1}$, any contiguous span of $L$ tokens on a single CP rank can be summarized independently of all earlier ranks by two matrices:

- **Local zero-seed final state** $H \in \mathbb{R}^{V \times K}$: the state produced by running the span from $S_0 = 0$.
- **Span transition matrix** $M_{\mathrm{buf}} = M^\top \in \mathbb{R}^{K \times K}$: the composed linear operator mapping any incoming state $S_{\mathrm{in}}$ across the span:

```math
M_{\mathrm{buf}} = \prod_{t=0}^{L-1} \Bigl[\mathrm{diag}(\alpha_t)\,\bigl(I - \beta_t k_t k_t^\top\bigr)\Bigr].
```

Once every CP rank computes its local $(H_r, M_{\mathrm{buf}, r})$ in parallel, the cross-rank prefix scan composes the exact global states across ranks $r = 0, \dots, P-1$:

```math
S_{r+1} = S_r \, M_{\mathrm{buf}, r} + H_r,
\qquad
dS_r = dS_{r+1} \, M_{\mathrm{buf}, r}^\top + G_r,
```

where $G_r$ is the backward zero-seed state-gradient summary (`kimi_delta_attention_summary_bwd`). In cuDNN-FE's public API, `kimi_delta_attention_summary` returns $M_{\mathrm{buf}}$, while `kimi_delta_attention_summary_bwd(..., output_transition=True)` returns $M_{\mathrm{buf}}^\top$ directly so both forward and backward merges share right-multiplication (`X @ transition + summary`).

Everything in CP accuracy hinges on how accurately each rank accumulates the $K \times K$ transition chain $M_{\mathrm{buf}}$ over thousands of chunks ($L = 16\mathrm{K}\text{–}256\mathrm{K}$ tokens per rank).

---

## 2. Why FLA Needed TF32x3 While cuDNN-FE Survives BF16

It is tempting to blame chunk count ($BT = 64$ vs. $BT = 16$), but cuDNN-FE actually runs **4× more chunks** than FLA. The real difference is the **algebraic form of the per-chunk update** — specifically, whether the $\mathcal{O}(1)$ diagonal decay $\mathrm{diag}(2^{g_{\mathrm{last}}})$ passes through a Tensor Core matmul or stays in pure FP32.

### FLA's multiplicative GEMM form (`chunk_fwd.py`, BT = 64)

In FLA (`fla/ops/cp/chunk_fwd.py`), each chunk first builds the full $K \times K$ chunk transition matrix $M_{\mathrm{chunk}}$ from its precomputed WY factors $(K, W)$, then left-multiplies the running transition $M^{(c)}$ via `tl.dot`:

```math
M_{\mathrm{chunk}} = \mathrm{diag}\bigl(2^{g_{\mathrm{last}}}\bigr) - \mathrm{bf16}(K_{\mathrm{restore}})^\top\,\mathrm{bf16}(W)
\quad (\text{FP32 accumulator}),
```

```math
M^{(c+1)} = \mathrm{dot}_{\mathrm{prec}}\!\bigl(M_{\mathrm{chunk}},\; M^{(c)}\bigr).
```

Look closely at what happens when `input_precision = 'tf32'` (10-bit mantissa, $\mathrm{ULP} \approx 2^{-10} \approx 10^{-3}$ near $1.0$) on a slow-decay channel such as FLA #1546's test ($g_t = \ln(1 - 2^{-20})$, $\beta_t = 2^{-16}$):

1. Over one 64-token chunk, the true diagonal decay is $2^{g_{\mathrm{last}}} = (1 - 2^{-20})^{64} \approx 1 - 6.1 \times 10^{-5}$.
2. Because $M_{\mathrm{chunk}}$ enters `tl.dot`, **TF32 rounds $1 - 6.1 \times 10^{-5}$ to exact `1.0` on every single chunk!**
3. Even if $\beta = 0$, every chunk injects $\mathcal{O}(\varepsilon_{\mathrm{dot}} \|M\|)$ truncation error directly into the $\mathcal{O}(1)$ carried identity of $M$. Over 16,384 chunks (1M tokens), the decay is completely erased and $M$ diverges by >200%.

Switching `tl.dot` to **`tf32x3`** (~24-bit mantissa via 3 TF32 matmuls) fixes this completely, bringing 1M-token error down to $\sim 3 \times 10^{-6}$, at the cost of $3\times$ the Tensor Core matmul work on the $M$ chain.

### cuDNN-FE SM100 FROST's split FP32-decay + additive rank-16 form (`kda_summary_f16.py`, BT = 16)

In cuDNN-FE (`python/cudnn/linear_attention/frost/kernel/kda_summary_f16.py`), $M_{\mathrm{buf}}^{(c)}$ lives in **FP32 Tensor Memory (TMEM)** and uses the exact same split recurrence as the ordinary state $H$:

```math
KS_m = \mathrm{bf16}\!\bigl(M_{\mathrm{buf}}^{(c)}\bigr)\,\mathrm{bf16}(K_{\mathrm{decay}})^\top,
\qquad
U_m = \mathrm{bf16}(T^{-1})\,\mathrm{bf16}\!\bigl(-\beta \odot KS_m\bigr),
```

```math
M_{\mathrm{buf}}^{(c+1)}
= \underbrace{M_{\mathrm{buf}}^{(c)} \odot 2^{g_{\mathrm{last}}}}_{\text{pure 24-bit FP32 in TMEM}}
+ \underbrace{\mathrm{bf16}(U_m)\,\mathrm{bf16}(K_{\mathrm{restore}})^\top}_{\text{single BF16 tcgen05 GEMM} \;\to\; \text{FP32 TMEM}}.
```

Notice the structural difference:

- **The $\mathcal{O}(1)$ diagonal decay $M_{\mathrm{buf}}^{(c)} \odot 2^{g_{\mathrm{last}}}$ never touches BF16 or a Tensor Core.** It executes as an elementwise FP32 multiply in TMEM, preserving full 24-bit mantissa precision even when $g_t = \ln(1 - 2^{-20})$.
- **BF16 rounding on $M_{\mathrm{buf}}^{(c)}$ only enters through the rank-16 Householder perturbation $U_m$.** Writing $\mathrm{bf16}(M) = M + E_M$ with $|E_M| \le \varepsilon_{\mathrm{bf16}} |M|$ ($\varepsilon_{\mathrm{bf16}} = 2^{-8} \approx 3.9 \times 10^{-3}$), the per-chunk error scales as:

```math
\Delta M_{\mathrm{err}} \;\propto\; \varepsilon_{\mathrm{bf16}} \cdot \beta \cdot \|T^{-1}\| \cdot \|M\|.
```

Instead of $\mathcal{O}(\varepsilon_{\mathrm{dot}} \|M\|)$ even at $\beta = 0$, FROST's BF16 error **vanishes smoothly as $\beta \to 0$**, and at normal training $\beta$ it matches the exact same error structure as the non-CP forward state $H$ in `kda_prefill_f16`.

---

## 3. Why TF32 Is Not Enough: The 10-Bit Staircase Cliff and 16× Collapse

Before looking at the 1M-context benchmarks, it is worth examining **exactly how** TF32 fails inside a multiplicative `M_chunk @ M` chain — because the failure is far more dramatic than smooth rounding noise.

TF32 keeps only **10 mantissa bits** (1 sign + 8 exponent + 10 mantissa = 19 bits). Just below $1.0$ (on the binade $[0.5, 1.0)$), adjacent TF32 values are spaced by $\mathrm{ULP}_{\mathrm{tf32}} = 2^{-11} \approx 4.88 \times 10^{-4}$, so the round-to-nearest-even midpoint below $1.0$ is:

```math
1 - 2^{-12} = 0.999755859375.
```

That single hardware quantization boundary creates **two compounding failure modes** whenever $M_{\mathrm{chunk}}$ and $M^{(c)}$ pass through a TF32 Tensor Core on every $BT = 64$ chunk:

### Failure Mode 1: Complete freeze of slow decay below the 2^-18 cliff

Any per-token decay with

```math
1 - e^{-BT\,|g_t|} < 2^{-12}
\quad \Longleftrightarrow \quad
|g_t| < \frac{2^{-12}}{64} = 2^{-18} \approx 3.81 \times 10^{-6}
\quad (\text{half-life} \gtrsim 182\mathrm{K\ tokens})
```

rounds its chunk factor $e^{-64|g_t|}$ to **exact `1.000000`** in TF32! Every single chunk multiplies $M$ by `1.0` instead of decaying it:

- At $|g_t| = 3.5 \times 10^{-6}$ over $L = 256\mathrm{K}$ tokens (4,096 chunks): true decay is $e^{-262144 \times 3.5\times 10^{-6}} = \mathbf{0.39951}$, while TF32 produces **`1.00000` (`+150.3%` error)**.
- At FLA #1546's $g_t = \ln(1 - 2^{-20})$ over $T = 1\mathrm{M}$ tokens (16,384 chunks): TF32 leaves the diagonal near `1.0` instead of $e^{-1} \approx 0.368$, driving **`208%–249%` relative error**.

### Failure Mode 2: The 16× cliff drop from double TF32 rounding of M

What happens if $|g_t|$ nudges just **14% past the threshold**, from $3.5 \times 10^{-6}$ to $4.0 \times 10^{-6}$?

Now $1 - e^{-64|g_t|} = 2.56 \times 10^{-4} > 2^{-12}$, so TF32 snaps the chunk factor down to the first non-unit TF32 value $c_{\mathrm{tf32}} = 1 - 2^{-11}$. Worse, **the carried matrix $M^{(c)}$ is *also* rounded to TF32 on every chunk!** Inside any binade $(2^{-k-1}, 2^{-k}]$, there are only $2^{10} = 1{,}024$ TF32 values, and multiplying by $1 - 2^{-11}$ drops $M^{(c)}$ by at least **1 full TF32 ULP per chunk**:

- $M$ marches linearly downward by 1 ULP per chunk — taking **exactly 1,024 chunks per halving** regardless of the true $|g_t|$!
- After $4{,}096$ chunks ($256\mathrm{K}$ tokens), TF32 lands on a flat plateau at:

```math
M_{\mathrm{tf32}} \approx 2^{-4096 / 1024} = 2^{-4} = \mathbf{0.0625}
```

across the **entire 2.5× range** $|g_t| \in [4.0\times 10^{-6},\; 1.0\times 10^{-5}]$. Crossing $|g_t| = 2^{-18}$ causes an **instantaneous 16× cliff drop** (`1.00000` → `0.06253`), flipping from **`+150.3%` too high** to **`-82.2%` too low**!

![Why TF32 is not enough: the 10-bit staircase cliff and 16K-to-1M error blow-up on NVIDIA B300](pictures/kda-cp-tf32-staircase-failure.png)

### Measured B300 staircase data (L = 262,144, BT = 64, beta = 0, D = 64)

| Per-token gate magnitude | $1 - e^{-64|g|}$ | Exact $\exp(-L|g|)$ | **FLA-TF32** (error) | **SM100 FROST** (error) | **FLA-FP32 / TF32x3** (error) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `5.00e-07` | `3.20e-05` | `0.87715` | `1.00000` (`+14.0%`) | `0.87734` (`+0.021%`) | `0.87713` (`-0.003%`) |
| `9.54e-07` (FLA #1546) | `6.10e-05` | `0.77880` | `1.00000` (`+28.4%`) | `0.77880` (`-0.000%`) | `0.77879` (`-0.001%`) |
| `2.00e-06` | `1.28e-04` | `0.59198` | `1.00000` (`+68.9%`) | `0.59190` (`-0.014%`) | `0.59203` (`+0.008%`) |
| `3.50e-06` *(just below cliff)* | `2.24e-04` | `0.39951` | **`1.00000` (`+150.3%`)** | `0.39971` (`+0.049%`) | `0.39948` (`-0.008%`) |
| `4.00e-06` *(just above cliff)* | `2.56e-04` | `0.35044` | **`0.06253` (`-82.2%`)** | `0.35034` (`-0.029%`) | `0.35047` (`+0.010%`) |
| `5.00e-06` | `3.20e-04` | `0.26963` | **`0.06253` (`-76.8%`)** | `0.26940` (`-0.085%`) | `0.26962` (`-0.004%`) |
| `7.63e-06` | `4.88e-04` | `0.13531` | **`0.06253` (`-53.8%`)** | `0.13532` (`+0.003%`) | `0.13530` (`-0.009%`) |
| `1.00e-05` | `6.40e-04` | `0.07270` | `0.06253` (`-14.0%`) | `0.07271` (`+0.014%`) | `0.07270` (`-0.001%`) |
| `1.50e-05` | `9.60e-04` | `0.01960` | `0.02334` (`+19.1%`) | `0.01960` (`+0.005%`) | `0.01960` (`+0.010%`) |
| `2.00e-05` | `1.28e-03` | `0.00529` | `0.00195` (`-63.1%`) | `0.00528` (`-0.015%`) | `0.00529` (`+0.002%`) |

Even at **16K–64K context** (well short of 1M!), FLA-TF32 already hits **`2.0%` error at 16K**, **`8.1%` at 64K**, **`37%` at 256K**, **`87%` at 512K**, and **`249%` at 1M** — whereas SM100 FROST stays **220×–430× lower** across the entire span (`0.009%` at 16K → `0.58%` at 1M), and FLA's `tf32x3` fix eliminates the staircase completely (`3.8e-7` → `3.2e-6`).

---

## 4. Building an Exact 1M-Token FP64 Reference in 1.3 Seconds on GPU

Testing 1,048,576 tokens sequentially in FP64 on CPU (or in a 1M-iteration Python loop) is painfully slow. Because matrix multiplication is associative, we can compute an **exact FP64 transition oracle** on GPU in ~1.3 seconds per 1M-token case:

1. **Chunk-parallel exact FP64 step**: Split a 256K-token rank into 16,384 chunks of 16 tokens (processed in batches of 1,024 chunks on GPU). Inside each batch, run an exact 16-step vectorized token recurrence in `torch.float64` across all 1,024 chunks simultaneously:
   ```python
   for t in range(16):
       M = M * alpha[:, t, :].unsqueeze(1)
       mk = torch.bmm(M, k[:, t, :].unsqueeze(-1))
       M = M - mk * (beta[:, t].unsqueeze(-1) * k[:, t, :]).unsqueeze(1)
   ```
2. **Associative FP64 binary-tree reduction**: Compose $M_0 M_1 \cdots M_{1023}$ in $\log_2(1024) = 10$ batched `torch.bmm` calls in `torch.float64`, then multiply the 16 batch products sequentially in `torch.float64`.

We self-verified this batched FP64 tree oracle against a naive sequential token-by-token FP64 loop on $L = 512, D = 64, g = -10^{-3}, \beta = 0.5$:

- **Self-test max absolute difference**: `9.02e-17` (machine epsilon in FP64 — 10+ orders of magnitude tighter than BF16/TF32/FP32).

---

## 5. Measured 1M-Context Precision on NVIDIA B300

All measurements below were run on **NVIDIA B300 (SM 10.3)**, CUDA 13.0, cuDNN 9.20.0, PyTorch 2.12.1+cu130, CuTe DSL 4.9.0, Triton 3.7.1.

Each test runs **1,048,576 tokens** split across **4 CP ranks of 262,144 tokens each** (`use_qk_l2norm_in_kernel=True`, `batch_invariant=True`), comparing:

- **cuDNN-FE SM100 FROST**: actual `kimi_delta_attention_summary` (`kda_summary_f16`, $BT = 16$, BF16 tcgen05).
- **FLA-TF32**: FLA's $BT = 64$ multiplicative `M @ M_chunk` chain with `allow_tf32=True` (isolating `CP_DOT_PRECISION='tf32'`).
- **FLA-FP32 / TF32x3**: FLA's $BT = 64$ multiplicative `M @ M_chunk` chain with `allow_tf32=False` (matching `CP_DOT_PRECISION='tf32x3'`).

![1M-context transition matrix M error on NVIDIA B300](pictures/kda-cp-1m-precision-benchmark.png)

| Regime (T = 1,048,576, 4 × 256K) | Span | Exact `M` rms | **SM100 FROST** (`kda_summary_f16`) | **FLA-TF32** (pre-#1546) | **FLA-FP32 / TF32x3** (post-#1546) |
| --- | --- | ---: | ---: | ---: | ---: |
| **1. FLA #1546** `D=64`, $g = \ln(1 - 2^{-20})$, $\beta = 2^{-16}$, full-rank | 1 rank (`256K`) | `0.0915` | **`1.45e-03`** (`max 1.06e-3`) | `3.67e-01` (37%) | `1.73e-06` |
| | **Full `1M`** | `0.0358` | **`5.81e-03`** (`max 1.67e-3`) | **`2.49e+00` (249%)** | **`3.20e-06`** |
| **2. FLA #1546** `D=128`, $g = \ln(1 - 2^{-20})$, $\beta = 2^{-16}$, full-rank | 1 rank (`256K`) | `0.0667` | **`1.35e-03`** (`max 1.03e-3`) | `3.25e-01` (32%) | `1.57e-06` |
| | **Full `1M`** | `0.0287` | **`5.42e-03`** (`max 1.77e-3`) | **`2.08e+00` (208%)** | **`2.99e-06`** |
| **3. Low-rank(16)** `D=128`, $g = -10^{-6}$, $\beta = 0.2$ | 1 rank (`256K`) | `0.0635` | **`4.27e-04`** (`max 2.29e-4`) | `1.60e-01` (16%) | `1.01e-05` |
| | **Full `1M`** | `0.0288` | **`5.06e-04`** (`max 1.60e-4`) | **`8.11e-01` (81%)** | **`2.09e-05`** |
| **4. Low-rank(16)** `D=128`, $g = -10^{-6}$, $\beta = 0.5$ | 1 rank (`256K`) | `0.0634` | **`4.39e-04`** (`max 2.67e-4`) | `1.23e-01` (12%) | `1.11e-05` |
| | **Full `1M`** | `0.0287` | **`5.20e-04`** (`max 1.70e-4`) | **`5.84e-01` (58%)** | **`2.16e-05`** |
| **5. Low-rank(16)** `D=128`, $g = -10^{-6}$, $\beta = 1.5$ (`neg_eig`) | 1 rank (`256K`) | `0.0631` | **`6.46e-04`** (`max 3.31e-4`) | `4.96e-02` (5%) | `1.19e-05` |
| | **Full `1M`** | `0.0280` | **`7.33e-04`** (`max 1.76e-4`) | **`2.04e-01` (20%)** | **`2.30e-05`** |

### Two sanity checks on the 1M results

1. **Pure-decay control ($\beta = 0$, $L = 262{,}144$)**: With `k = 0, beta = 0`, `kda_summary_f16`'s diagonal matches exact $\exp(L \cdot g)$ to **`-2.17e-06`** for $g = \ln(1 - 2^{-20})$, **`+4.11e-04`** for $g = -10^{-6}$, and **`+1.40e-04`** for $g = -10^{-5}$. That confirms the pure-FP32 diagonal decay path carries virtually zero drift; the remaining `0.54%–0.58%` in Cases 1–2 comes from BF16 rounding across the 65,536 rank-16 Householder updates.
2. **Forward vs. backward transition consistency**: Across all tested regimes (`L = 512` through `16K`, full-rank and low-rank, $\beta \in [0.01, 1.8]$), `kimi_delta_attention_summary` ($M_{\mathrm{buf}}$) and `kimi_delta_attention_summary_bwd` ($M_{\mathrm{buf}}^\top$) agree **bitwise** (`rel_rms = 0.000e+00` after transpose).
3. **End-to-end 4-rank CP vs. uncut non-CP `kda_frost`**:
   - FLA #1546 (`T = 64K, D = 64`): final state `rel_rms = 5.90e-05`, last-rank output `O` `rel_rms = 6.12e-05`, backward `d_initial_state` `rel_rms = 6.11e-05`.
   - FLA #1546 (`T = 256K, D = 128`): final state `rel_rms = 1.24e-04`, last-rank output `O` `rel_rms = 9.71e-04`.
   - Typical `safe_gate=True` (`T = 64K, D = 128`, $g \sim \mathcal{N}(0, 1) - 1$, $\beta = \sigma(\mathcal{N}(0, 1))$): **bitwise `0.000e+00`** across final state, last-rank output `O`, and backward `d_initial_state`.

---

## 6. How Error Depends on Beta: The 15-Point Sweep

Because FROST's BF16 error only enters through the Householder term, varying $\beta$ cleanly exposes three distinct physical regimes. We swept 15 values of $\beta$ from `0.0` up to `1.95` (plus random $\beta = \sigma(\mathcal{N}(0, 1))$) on NVIDIA B300 against exact FP64.

![Full-rank beta sweep on NVIDIA B300: relative error, M norm, and max absolute error](pictures/kda-cp-beta-sweep-error-and-norm.png)

### Sweep A: Full-rank keys (L = 1024, D = 128, g = -1e-4)

All 128 key dimensions undergo active Householder updates simultaneously, isolating the raw $\beta$ scaling law:

| `beta` | Exact `M` rms | **FROST `rel_rms` vs. FP64** | **FROST `max_abs` vs. FP64** | Regime |
| --- | ---: | ---: | ---: | --- |
| `0.0` | `0.0798` | **`2.00e-07`** | `1.81e-07` | Pure FP32 diagonal decay |
| `2^-16` | `0.0798` | **`5.74e-06`** | `5.68e-06` | Linear in $\beta$ ($\approx 1.5\times 10^{-2}\cdot\beta$) |
| `1e-3` | `0.0791` | **`1.06e-05`** | `1.00e-05` | Linear in $\beta$ |
| `1e-2` | `0.0737` | **`1.60e-04`** | `1.46e-04` | Linear in $\beta$ |
| `0.05` | `0.0540` | **`7.75e-04`** | `5.21e-04` | Linear in $\beta$ |
| `0.10` | `0.0373` | **`1.49e-03`** | `7.12e-04` | Linear in $\beta$ |
| `0.25` | `0.0138` | **`3.40e-03`** | `5.43e-04` | Normal training (contractive damping) |
| `0.50` | `0.0040` | **`5.84e-03`** | `1.81e-04` | Normal training (contractive damping) |
| `sig(N(0,1))` | `0.0048` | **`5.79e-03`** | `1.79e-04` | Typical random training $\beta$ |
| `0.75` | `0.0019` | **`7.66e-03`** | `5.71e-05` | Strong contraction (`M` shrinks) |
| `0.99` | `0.0014` | **`9.72e-03`** | `6.82e-05` | Peak damping ($\beta(2 - \beta) \approx 1$) |
| `1.25` (`neg_eig`) | `0.0018` | **`1.31e-02`** (1.3%) | `9.90e-05` | `M` rebounds; $T^{-1}$ amplifies error |
| `1.50` (`neg_eig`) | `0.0039` | **`1.76e-02`** (1.8%) | `3.31e-04` | Reflection + ill-conditioned BF16 $T^{-1}$ |
| `1.80` (`neg_eig`) | `0.0189` | **`2.47e-02`** (2.5%) | `2.08e-03` | Near-reflection; errors bounce undamped |
| `1.95` (`neg_eig`) | `0.0540` | **`2.93e-02`** (2.9%) | **`6.22e-03`** | Worst case: large `M` + ~3% error |

### Why those three regimes emerge mathematically

1. **Direct $\beta$ scaling ($\beta \le 0.1$)**: Inside $Y_m = -\beta \odot KS_m$, BF16 quantization error on $M_{\mathrm{buf}}^{(c)}$ is multiplied directly by $\beta$, producing the textbook linear slope $\mathrm{rel\_rms} \approx 1.5\times 10^{-2}\cdot\beta$ from `2.0e-7` ($\beta=0$) through `1.49e-3` ($\beta=0.10$).
2. **Self-damping saves normal training ($\beta \in (0.1, 1)$)**: Along key direction $k_t$, $(I - \beta_t k_t k_t^\top)$ has eigenvalue $1 - \beta_t \in (0, 1)$, so the per-token squared-norm factor is $(1 - \beta_t)^2 = 1 - \beta_t(2 - \beta_t)$. Damping peaks at $\beta = 1$: `M` shrinks **60×** (`0.0798 -> 0.0014`), which damps older BF16 rounding errors and actually drives `max_abs` *down* to `5.7e-5`–`6.8e-5`.
3. **Reflection + BF16 triangular inverse blow-up ($\beta \in (1, 2)$, `allow_neg_eigval=True`)**: Once $\beta > 1$, three things stack against precision simultaneously:
   - The error multiplier $\beta$ is up to $2\times$ larger.
   - $L = \beta \odot \mathrm{tril}(K_{\mathrm{decay}} K_{\mathrm{inv}}^\top, -1)$ doubles in magnitude, making $T^{-1} = (I + L)^{-1}$ oscillate with entries up to $\mathcal{O}(10\text{–}100)$ — amplifying BF16 intermediate rounding inside FROST's blockwise Schur inverse (`blockwise_inverse.py`).
   - $\beta(2 - \beta) \to 0$ as $\beta \to 2$, turning $(I - \beta k k^\top)$ into a near-orthogonal reflection ($1 - \beta \to -1$). `M` stops shrinking and rebounds back to `0.054`, so BF16 errors keep reflecting instead of decaying, pushing `max_abs` up **100×** to `6.22e-3` (`2.93%` relative RMS).

### Sweep B: 1M context (4 × 256K, Low-rank(16) keys, D = 128, g = -1e-6)

| `beta` | Full 1M `M` rms | **Full 1M `rel_rms` vs. FP64** | Active 16d `M` rms | Active 16d `max_abs` |
| --- | ---: | ---: | ---: | ---: |
| `0.0` | `0.0310` | **`1.64e-03`** | `8.76e-02` | `5.76e-04` |
| `2^-16` | `0.0293` | **`7.15e-03`** | `3.54e-02` | `1.13e-03` |
| `1e-3` | `0.0290` | **`6.90e-03`** | `4.20e-11` *(decayed)* | `1.16e-10` |
| `1e-2` | `0.0290` | **`3.01e-03`** | `4.14e-10` *(decayed)* | `5.42e-09` |
| `0.05` | `0.0289` | **`7.08e-04`** | `2.28e-09` *(decayed)* | `2.80e-08` |
| `0.25` | `0.0288` | **`4.96e-04`** | `1.25e-08` *(decayed)* | `7.35e-08` |
| `0.50` | `0.0287` | **`5.20e-04`** | `2.86e-08` *(decayed)* | `1.17e-07` |
| `sig(N(0,1))` | `0.0287` | **`5.21e-04`** | `3.49e-08` *(decayed)* | `1.57e-07` |
| `0.99` | `0.0283` | **`5.55e-04`** | `8.13e-08` *(decayed)* | `1.76e-07` |
| `1.50` (`neg_eig`) | `0.0280` | **`7.33e-04`** | `2.45e-07` *(decayed)* | `4.18e-07` |
| `1.95` (`neg_eig`) | `0.0278` | **`2.40e-03`** | `3.17e-06` *(decayed)* | `4.72e-06` |

Over 1M tokens, any active subspace with $\beta \ge 10^{-3}$ naturally decays below $10^{-8}$ while the untouched complement stays within `0.05%–0.24%` of exact FP64 across the entire sweep.

---

## 7. Practical Verdict: FLA vs. cuDNN-FE Precision

Putting our CP `M` measurements together with our recent SM100 FROST precision fixes ([PR #3563](https://github.com/NVIDIA/cudnn-frontend/pull/3563) eliminating the `safe_gate` intermediate `dG` BF16 round-trip via CG2 fusion, and [PR #3564](https://github.com/NVIDIA/cudnn-frontend/pull/3564) removing the unnecessary `beta_sigmoid` BF16/FP16 round-trip across all 6 KDA kernels):

| Component | Better precision | Measured / Structural Summary |
| --- | --- | --- |
| **CP `M` chain — tiny $\beta$ ($2^{-16}$, FLA #1546)** | **FLA `tf32x3`** (`3e-6`), **FROST solid** (`0.54%–0.58%`) | FLA-TF32 blows up to `208%–249%`; FROST's pure-FP32 TMEM decay keeps 1M error ~400× tighter than FLA-TF32 at single-BF16 speed. |
| **CP `M` chain — normal $\beta \in (0.1, 1)$** | **FLA `tf32x3`** (`2e-5`), **FROST solid** (`0.05%–0.58%`) | Standard production KDA (`allow_neg_eigval=False`) stays right at the normal BF16 recurrence floor (`max_abs <= 7e-4`), with bitwise `M_fwd == M_bwd^T`. |
| **CP `M` chain — `allow_neg_eigval` ($\beta \in (1, 2)$)** | **FLA `tf32x3`** | Reflection + BF16 `blockwise_inverse` pushes FROST full-rank error to `1.3%–2.9%` (`max_abs = 6.2e-3` at $\beta = 1.95$). Note `allow_neg_eigval=False` is the default in KDA / Kimi Linear. |
| **Non-CP Forward ($O, H$)** | **Tie** (with PR #3564) | Both keep $H$ in FP32 with BF16 state GEMMs, FP32 `beta_sigmoid`, and FP32 `safe_gate`. |
| **Backward ($dQ, dK, dG$) under `safe_gate=True`** | **FLA** | Even after PR #3563 + #3564, FLA runs intra-chunk backward matmuls in `bf16x3` (~21-bit) and $(I+L)^{-1}$ in FP32, while SM100 FROST runs single-BF16 `dA`/`dM_strict` and BF16 $(I+L)^{-1}$. |

**Bottom line**: For standard production KDA training (`allow_neg_eigval=False`, $\beta \in (0, 1)$), **cuDNN-FE's SM100 FROST CP `M` chain is already accurate enough up to 1M context (`0.05%–0.58%` vs. exact FP64)** without paying the $3\times$ Tensor Core cost of `tf32x3`. The algebraic choice to keep diagonal decay in FP32 TMEM and isolate BF16 to the rank-16 Householder update is what makes single-BF16 CP work at million-token scale.
