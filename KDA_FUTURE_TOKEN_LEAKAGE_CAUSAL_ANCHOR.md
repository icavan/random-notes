# Future-Token Leakage in KDA — And How Causal Anchors Solve It

In chunked **Kimi Delta Attention (KDA)** kernels, every token multiplies by a cumulative exponential decay $2^{G_t}$ and keys divide by $2^{G_t}$. On a BF16 or FP16 GPU, leaving those exponentials unshifted pushes them dangerously close to underflow or overflow. The standard numerical trick is to subtract a shared **anchor** $C$ inside each chunk: mathematically, $2^{G_i - C} \cdot 2^{C - G_j} = 2^{G_i - G_j}$, so $C$ cancels out completely.

Or does it?

As [Driss Guessous documented in *"KDA Doesn't Care About the Future"*](https://drisspg.github.io/nuggets/KDA-Future-Token-Leakage), **exact cancellation holds in real numbers, not in BF16/FP16**. Because Tensor Cores round the scaled query and key operands to BF16 *before* multiplying them, choosing $C$ from a **future token** inside the chunk (such as the chunk midpoint $G_{BT/2 - 1}$) silently leaks future gate values backward into earlier tokens' outputs — shifting past attention scores by `0.2%–0.8%` and breaking prefill-vs-decode equivalence.

This note explains the bug **from scratch** with a 3-digit calculator intuition, an exact IEEE-754 BF16 step-by-step walkthrough, dependency matrices, and the essence of **Flash Linear Attention's (FLA)** fix: anchoring at the **compile-time midpoint of the worst-case possible gate range** instead of the runtime midpoint of actual future gates.

![Future-token leakage in KDA and how causal anchors fix it](pictures/kda-future-token-leakage-overview.png)

---

## 1. Starting From Scratch: Why Does KDA Need an Anchor at All?

Inside a chunk of $BT$ tokens ($t = 0, 1, \dots, BT - 1$), KDA applies a per-channel forget gate $g_t \in (-\infty, 0]$ (in natural log space) at every step. Defining the base-2 cumulative prefix sum inside the chunk:

```math
G_t = \sum_{u=0}^{t} g_u \cdot \log_2(e),
```

the causal intra-chunk attention score between query token $i$ and past key token $j \le i$ is:

```math
A[i, j] = \sum_{d=0}^{D-1} Q_{i, d} \, K_{j, d} \, 2^{G_{i, d} - G_{j, d}}.
```

To run this as a single fast Tensor Core GEMM (`Q_scaled @ K_scaled^T`), we have to factor $2^{G_i - G_j}$ into a **query-side factor** and a **key-side factor**:

```math
A[i, j]
= \sum_{d=0}^{D-1}
  \underbrace{\bigl(Q_{i, d} \cdot 2^{G_{i, d}}\bigr)}_{\tilde{Q}_{i, d}}
  \cdot
  \underbrace{\bigl(K_{j, d} \cdot 2^{-G_{j, d}}\bigr)}_{\tilde{K}_{j, d}}.
```

### The exponent range problem

With KDA's `safe_gate=True` parameterization (`lower_bound = -5.0`), each token's natural-log gate is bounded in $(-5.0, 0)$, which in base-2 is $(-s, 0)$ where:

```math
s = |\mathrm{lower\_bound}| \cdot \log_2(e) = 5.0 \cdot \frac{1}{\ln 2} \approx 7.2135.
```

Over a $BT = 16$ chunk, the worst-case cumulative decay reaches:

```math
G_t \in (-BT \cdot s,\; 0) \approx (-115.4,\; 0).
```

Compare that against BF16's normal exponent range of $[-126, +126]$:
- $2^{G_t}$ can drop to $2^{-115.4}$ — perilously close to BF16 subnormal flush-to-zero (`-126`), especially once multiplied by a small $Q_i$.
- $2^{-G_t}$ can climb to $2^{+115.4}$ — perilously close to BF16 overflow (`+126`), especially once multiplied by a large $K_j$ (and in FP16, whose max exponent is only `+15`, it overflows immediately!).

### Introducing an anchor

To keep both sides safely centered near $2^0 = 1$, we subtract a chunk-shared **anchor** $C$ from the exponent on the query side and add the same $C$ back on the key side:

```math
A[i, j]
= \sum_{d=0}^{D-1}
  \underbrace{\bigl(Q_{i, d} \cdot 2^{G_{i, d} - C}\bigr)}_{\tilde{Q}_{i, d}}
  \cdot
  \underbrace{\bigl(K_{j, d} \cdot 2^{C - G_{j, d}}\bigr)}_{\tilde{K}_{j, d}}.
```

In exact real arithmetic, $2^{-C} \cdot 2^{+C} = 1$, so **any** choice of $C$ gives the exact same $A[i, j]$. In a low-precision kernel, however, $\tilde{Q}_i$ and $\tilde{K}_j$ are **cast to BF16 (or FP16) before the Tensor Core multiplies them**. That single rounding step changes everything.

---

## 2. The 3-Digit Calculator Intuition: Where the Leak Comes From

Forget GPUs for a moment and imagine a **3-digit decimal calculator** (BF16 keeps 7 mantissa bits, which is roughly 2–3 decimal digits of precision).

Suppose token 2 wants to compute $1 \times 1 = 1$ using a helper scale $A$ (representing $2^{-C}$):

```math
\mathrm{result} = \mathrm{round}_3(1 \times A) \times \mathrm{round}_3(1 / A).
```

Now suppose we pick $A$ by peeking ahead at **future token 7**:
- **Run 1**: future token 7 produces $A = 3$:
  - $\mathrm{round}_3(1 \times 3) = 3.00$
  - $\mathrm{round}_3(1 / 3) = 0.333$
  - Product: $3.00 \times 0.333 = \mathbf{0.999}$
- **Run 2**: change **only** future token 7 so it produces $A = 4$:
  - $\mathrm{round}_3(1 \times 4) = 4.00$
  - $\mathrm{round}_3(1 / 4) = 0.250$
  - Product: $4.00 \times 0.250 = \mathbf{1.000}$

Look at what just happened: **past token 2's output changed from `0.999` to `1.000` solely because we edited future token 7.**

The exact same thing happens in BF16. Because:

```math
2^{G_i - C} = 2^{\lfloor G_i - C \rfloor} \cdot 2^{\mathrm{frac}(G_i - C)},
```

shifting $C$ shifts the **fractional part of the exponent**, which changes the mantissa of $2^{G_i - C}$ and $2^{C - G_j}$. Different mantissas land on different 7-bit BF16 rounding bins (with up to $\pm 0.39\%$ rounding error on each operand), so the rounding residual depends directly on $C$. Whenever $C$ depends on a future token, **future information leaks backward into past tokens' outputs**.

---

## 3. Step-by-Step IEEE-754 BF16 Numeric Walkthrough

Let us trace a real IEEE-754 BF16 example with concrete numbers you can verify by hand.

Take a 4-token chunk ($BT = 4$, tokens $t = 0, 1, 2, 3$), 1 channel, `lower_bound = -5.0` ($s = 5.0 \cdot \log_2(e) = 7.213475$). We compute **past token `t = 1`'s** attention score to **token `t = 0`**, $A[1, 0]$, while changing **only future token `t = 2`'s gate `g_2`**:

- Fixed past inputs: $Q_1 = 1.25$, $K_0 = 1.25$, $g_0 = -1.0$ ($G_0 = -1.442695$), $g_1 = -2.0$ ($G_1 = -4.328085$).
- Exact truth (independent of $g_2$):
  ```math
  A[1, 0] = 1.25 \times 1.25 \times 2^{-2.885390} = 0.211461.
  ```

![Step-by-step IEEE-754 BF16 walkthrough tracing A[1, 0]](pictures/kda-bf16-rounding-leak-walkthrough.png)

### Non-causal midpoint anchor (peeking at future token `t = 2`)

With $C = G_2$:

1. **Run 1 (`g_2 = -1.0`)**:
   - $C = G_2 = (-1 - 2 - 1)\cdot \log_2(e) = -5.770780$
   - $\tilde{Q}_1 = \mathrm{bf16}(1.25 \cdot 2^{+1.442695}) = \mathrm{bf16}(3.397852) = \mathbf{3.390625}$ (`0x4059`, `-0.21%`)
   - $\tilde{K}_0 = \mathrm{bf16}(1.25 \cdot 2^{-4.328085}) = \mathrm{bf16}(0.062234) = \mathbf{0.062256}$ (`0x3D7F`, `+0.04%`)
   - $A[1, 0] = 3.390625 \times 0.062256 = \mathbf{0.211086}$
2. **Run 2 (`g_2 = -4.0`, only future token `t = 2` changed)**:
   - $C = G_2 = (-1 - 2 - 4)\cdot \log_2(e) = -10.098865$
   - $\tilde{Q}_1 = \mathrm{bf16}(1.25 \cdot 2^{+5.770780}) = \mathrm{bf16}(68.24769) = \mathbf{68.00000}$ (`0x4288`, `-0.36%`)
   - $\tilde{K}_0 = \mathrm{bf16}(1.25 \cdot 2^{-8.656170}) = \mathrm{bf16}(3.0984 \times 10^{-3}) = \mathbf{3.0975 \times 10^{-3}}$ (`0x3B4B`, `-0.03%`)
   - $A[1, 0] = 68.00000 \times 3.0975 \times 10^{-3} = \mathbf{0.210632}$

Changing only future token `t = 2` shifted past token `t = 1`'s score from **`0.211086` to `0.210632` (`-0.215%`)**.

### FLA causal anchor (past `G_0` plus worst-case constant)

With $C = G_0 - \tfrac{1}{2}(BT - 1)\cdot s$:

Here $\tfrac{1}{2}(4 - 1)\cdot 7.213475 = 10.820213$, so $C = -1.442695 - 10.820213 = \mathbf{-12.262908}$. Notice $G_2$ never enters $C$:

- **Run 1 (`g_2 = -1.0`) and Run 2 (`g_2 = -4.0`) produce the exact same bits**:
  - $\tilde{Q}_1 = \mathrm{bf16}(1.25 \cdot 2^{+7.934823}) = \mathrm{bf16}(305.8649) = \mathbf{306.0000}$ (`0x4399`)
  - $\tilde{K}_0 = \mathrm{bf16}(1.25 \cdot 2^{-10.820213}) = \mathrm{bf16}(6.9136 \times 10^{-4}) = \mathbf{6.9046 \times 10^{-4}}$ (`0x3A35`)
  - $A[1, 0] = 306.0000 \times 6.9046 \times 10^{-4} = \mathbf{0.211281}$

| Anchor | $A[1, 0]$ when $g_2 = -1.0$ | $A[1, 0]$ when $g_2 = -4.0$ | Future leak $\Delta$ |
| --- | ---: | ---: | ---: |
| **Midpoint ($C = G_2$)** | `0.211086` | `0.210632` | **`-0.000454` (`-0.215%`)** |
| **FLA Causal ($C = G_0 - \tfrac{1}{2}(BT-1)s$)** | `0.211281` | `0.211281` | **`0.000000` (`0.000%`, bitwise)** |

---

## 4. Causal Anchors vs Non-Causal Anchors

The general rule is simple: **for a chunk-shared anchor $C$ to be strictly causal, $C$ must depend only on tokens $\le t$ for every token $t \in [0, BT - 1]$ in the chunk.**

Since $t = 0$ is inside the chunk, the **only** values that satisfy $u \le t$ for all $t \in [0, BT - 1]$ are:
1. **A compile-time constant** (depends on zero tokens), or
2. **Token 0's gate $G_0$** (the earliest token in the chunk) plus a compile-time constant.

Any anchor that reads from $u > 0$ — the chunk midpoint $G_{BT/2 - 1}$, the chunk end $G_{BT - 1}$, or the chunk mean/min-max — crosses the causal wall for earlier tokens and punches **forbidden upper-triangle leak cells** into the chunk's effective dependency matrix:

![Effective 8x8 dependency matrix: causal vs non-causal anchors](pictures/kda-causal-vs-noncausal-anchor-matrix.png)

### Why this matters in real LLM systems

1. **Causal LM integrity**: A causal language model trained with a non-causal anchor can observe small future-token signals inside the same chunk (`t+1 .. BT-1`). Even small numerical leaks can break strict causality tests (`d(loss_t) / d(input_{t+1}) != 0` or finite-difference sensitivity to masked future tokens).
2. **Prefill vs. decode equivalence**: During autoregressive decoding, future tokens in a chunk do not exist yet. If prefill uses a midpoint or chunk-end anchor while decode evaluates token-by-token, **prefill and decode produce different rounding boundaries** and diverge on the exact same prefix.

---

## 5. The Essence of FLA's Solution: Worst-Case Constant Midpoint

Once you see the causal wall, FLA's solution in `fla/ops/kda/chunk_intra.py` (lines 527 and 889) becomes completely obvious:

> **Do not anchor at the *runtime* midpoint of actual gate values; anchor at the *compile-time* midpoint of the worst-case possible gate range.**

Under `safe_gate=True`, every token's base-2 decay is guaranteed to lie in $(-s, 0)$ where $s = |\mathrm{lower\_bound}| \cdot \log_2(e)$. That gives two strictly causal choices:

1. **FLA's first-token + constant anchor** (`fla/ops/kda/chunk_intra.py:527,889`):
   Since $G_0$ is already in the past for every token $t = 0, \dots, BC - 1$, the remaining cumulative drop satisfies $G_t - G_0 \in (-(BC - 1) s,\; 0)$. Subtracting half of that worst-case remaining drop gives:

   ```math
   C_{\mathrm{FLA}} = G_0 - \frac{1}{2}(BC - 1)\, s.
   ```

   For $BC = 16$ and $\mathrm{lower\_bound} = -5.0$ ($s \approx 7.2135$), every token satisfies:

   ```math
   G_t - C_{\mathrm{FLA}} \in (-54.1,\; +54.1).
   ```

2. **Pure compile-time constant anchor**:
   If you want zero token dependence at all (not even reading $G_0$), simply take the midpoint of the full chunk's worst-case range $(-BT \cdot s,\; 0)$:

   ```math
   C_{\mathrm{const}} = -\frac{1}{2} BT \cdot s.
   ```

   For $BT = 16$ and $\mathrm{lower\_bound} = -5.0$, every token satisfies:

   ```math
   G_t - C_{\mathrm{const}} \in (-57.7,\; +57.7).
   ```

Both keep $\exp_2(G_t - C)$ and $\exp_2(C - G_t)$ roughly 70 exponents away from BF16's $\pm 126$ underflow/overflow limits, while guaranteeing **zero future-token leakage**.

| Anchor Strategy | Formula (base-2) | Exponent Span (`BT=16, lb=-5`) | Causal? | Prefill == Decode? |
| --- | --- | --- | --- | --- |
| **Unanchored** | $C = 0$ | $[-115.4,\; 0]$ (close to `-126` FTZ) | Yes | Yes |
| **Runtime Midpoint** | $C = G_{BT/2 - 1}$ | $[-57.7,\; +57.7]$ | **No (leaks)** | **No** |
| **Runtime End / Mean** | $C = G_{BT - 1}$ or $\mathrm{mean}(G)$ | $[-115.4,\; 0]$ / $[-57.7,\; +57.7]$ | **No (leaks)** | **No** |
| **FLA Causal Anchor** | $C = G_0 - \tfrac{1}{2}(BC - 1)s$ | **$[-54.1,\; +54.1]$** | **Yes (bitwise)** | **Yes** |
| **Pure Constant Shift** | $C = -\tfrac{1}{2} BT \cdot s$ | **$[-57.7,\; +57.7]$** | **Yes (bitwise)** | **Yes** |

### Why this relies on `safe_gate=True`

A constant worst-case midpoint only exists because `safe_gate=True` enforces a compile-time-known `lower_bound` on every token's gate. When `safe_gate=False`, raw log gates are unbounded ($s = \infty$), so no fixed constant can bound $G_t - C$ — which is why unbounded-gate paths (such as cuDNN FROST's `STEEP_EXACT` fallback) must detect steep tiles dynamically and evaluate exact bounded interval products instead of relying on a single chunk anchor.

---

## 6. Minimal Self-Contained Reproducer (CPU, Standard Library Only)

You can verify every number in Section 3 locally in Python without a GPU:

```python
import math
import struct

LOG2_E = 1.0 / math.log(2.0)


def to_bf16(x: float) -> float:
    bits = struct.unpack(">I", struct.pack(">f", float(x)))[0]
    lsb = (bits >> 16) & 1
    bits = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", bits))[0]


BT, lower_bound = 4, -5.0
s = abs(lower_bound) * LOG2_E
q1, k0 = 1.25, 1.25
g0, g1 = -1.0, -2.0
G0, G1 = g0 * LOG2_E, (g0 + g1) * LOG2_E

for name, causal in [("Midpoint (C = G2)", False), ("FLA Causal (C = G0 - 0.5*(BT-1)*s)", True)]:
    out = []
    for g2 in (-1.0, -4.0):
        G2 = (g0 + g1 + g2) * LOG2_E
        C = (G0 - 0.5 * (BT - 1) * s) if causal else G2
        q1_bf16 = to_bf16(q1 * (2.0 ** (G1 - C)))
        k0_bf16 = to_bf16(k0 * (2.0 ** (C - G0)))
        out.append(q1_bf16 * k0_bf16)
    rel = abs(out[1] - out[0]) / abs(out[0]) * 100.0
    print(f"{name:36s}: g2=-1 -> {out[0]:.6f}, g2=-4 -> {out[1]:.6f}, leak = {rel:.3f}%")
```

Expected output:

```text
Midpoint (C = G2)                   : g2=-1 -> 0.211086, g2=-4 -> 0.210632, leak = 0.215%
FLA Causal (C = G0 - 0.5*(BT-1)*s)  : g2=-1 -> 0.211281, g2=-4 -> 0.211281, leak = 0.000%
```

---

## References

- Driss Guessous, [*"KDA Doesn't Care About the Future"*](https://drisspg.github.io/nuggets/KDA-Future-Token-Leakage)
- Flash Linear Attention (`fla-org/flash-linear-attention`), `fla/ops/kda/chunk_intra.py` (`GATE_SHIFT` and `b_gn = b_gn - 0.5 * (BC - 1) * GATE_SHIFT`)
- Related note in this repo: [Why GDN Decay Splitting Breaks on KDA — And the Conservative Cross-Channel Fix](KDA_VS_GDN_DECAY_CROSS_CHANNEL_FIX.md)
