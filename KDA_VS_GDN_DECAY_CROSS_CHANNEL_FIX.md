# Why GDN Decay Splitting Breaks on KDA — And the Conservative Cross-Channel Fix

When sequences are long and `B * H` is too small to saturate a modern GPU, persistent linear-attention kernels serialize on a handful of CTAs. For **Gated DeltaNet (GDN)**, cuDNN Frontend solves this with **gate-decay splitting** (warmup split-K): scan the forget gate backward from a candidate cut until the accumulated decay falls below a cutoff, drop all earlier history, and let each piece run in parallel from a zero state after a short local warmup.

Early **Kimi Delta Attention (KDA)** kernels — across SM100 FROST, SM90 Hopper CUDA, and CAKE — ported that exact heuristic from GDN. It looked reasonable on random inputs, and it turned out to be **mathematically unsound**. Because KDA replaces GDN's scalar per-head gate with a per-channel vector gate while keeping the rank-one delta update, state can hop between channels faster than any single channel survives. A sequence can look completely forgotten along every fixed channel (`2^-404` predicted decay) while an order-`10^-5` signal actually survives intact across the entire sequence.

Across three PRs in `NVIDIA/cudnn-frontend` — [PR #1286](https://github.com/NVIDIA/cudnn-frontend/pull/1286) (merged), [PR #3314](https://github.com/NVIDIA/cudnn-frontend/pull/3314) (SM100 FROST), and [PR #3345](https://github.com/NVIDIA/cudnn-frontend/pull/3345) (SM90 Hopper CUDA) — we first disabled the unsafe split by default, then replaced it with a **provably conservative operator-norm bound** that flips the reduction order from fixed-channel summation to per-token channel maximization and tightens the cutoff to `-300` in $\log_2$ space.

![Why GDN decay splitting breaks on KDA and the conservative cross-channel fix](pictures/kda-vs-gdn-decay-cross-channel-fix.png)

*(Note: this post is about **inter-chunk history truncation / gate-decay splitting**, which is distinct from **intra-chunk steep-decay overflow detection** covered in [PR #3549](https://github.com/NVIDIA/cudnn-frontend/pull/3549) and our earlier [SM100 KDA Context Parallelism note](SM100_KDA_CONTEXT_PARALLEL_AND_KERNEL_OPTIMIZATIONS.md).)*

---

## GDN vs KDA: Scalar Commutativity vs Cross-Channel Coupling

Both GDN and KDA update a recurrent matrix state $S_t \in \mathbb{R}^{D \times D}$ via a decay step followed by a Householder-like rank-one delta update:

```math
S_t = M_t S_{t-1} + \beta_t k_t v_t^T.
```

The crucial difference is the shape of the forget gate inside the transition operator $M_t$:

| Property | GDN (`gate: [T, H]`) | KDA (`gate: [T, H, D]`) |
| --- | --- | --- |
| Transition matrix $M_t$ | $\alpha_t (I - \beta_t k_t k_t^T)$ | $(I - \beta_t k_t k_t^T)\,\mathrm{Diag}(\alpha_t)$ |
| Gate $\alpha_t$ | Scalar per `(token, head)` | Vector of $D$ per-channel decays |
| Commutes with $(I - \beta_t k_t k_t^T)$? | **Yes** (scalars commute with every matrix) | **No** (diagonal matrices do not commute with $k_t k_t^T$) |
| Multi-step product $M_{t_2}\cdots M_{t_1}$ | $\bigl(\prod_t \alpha_t\bigr) \prod_t (I - \beta_t k_t k_t^T)$ | Interleaved non-commuting channel mixing and decay |
| Valid fixed-channel bound? | **Yes** (there is only one scalar gate) | **No** — `max_c sum_t` underestimates surviving energy |

### Why GDN's split criterion is exact

In GDN, $\alpha_t \in (0, 1]$ is a scalar, so it factors cleanly out of any multi-step transition product:

```math
M_{t_2} \cdots M_{t_1}
= \Bigl(\prod_{t=t_1}^{t_2} \alpha_t\Bigr) \prod_{t=t_1}^{t_2} \bigl(I - \beta_t k_t k_t^T\bigr).
```

When keys are L2-normalized ($\|k_t\|_2 = 1$) and $\beta_t \in (0, 1]$ (or even $(0, 2]$), the symmetric matrix $I - \beta_t k_t k_t^T$ has eigenvalues $1$ (multiplicity $D - 1$) and $1 - \beta_t \in [-1, 1)$, so its operator 2-norm is at most $1$. By submultiplicativity:

```math
\|M_{t_2} \cdots M_{t_1}\|_2
\le \prod_{t=t_1}^{t_2} \alpha_t
= \exp\!\Bigl(\sum_{t=t_1}^{t_2} g_t\Bigr).
```

Moving state from channel $i$ to channel $j$ buys zero extra survival because channel $j$ suffers the exact same scalar factor $\alpha_t$ on every step. That is why SM100 FROST's GDN splitter (`frost/common/split_k.py`, cutoff $e^{-10} \approx -14.4$ in $\log_2$) and Hopper's scalar-gate path (`kda_fused_sm90.cu` under `#if KDA_FUSED_SCALAR_GATE`, `-20` bits plus `3.5` mixing allowance) work cleanly for GDN.

### Why porting that criterion to KDA breaks

In KDA, $\mathrm{Diag}(\alpha_t)$ does **not** commute with $(I - \beta_t k_t k_t^T)$. Yet early KDA splitters kept GDN's reduction structure and merely added a `max_c` across channels *at the end*:

```math
\text{Broken heuristic:}\qquad \max_{c \in \{0,\dots,D-1\}} \sum_{t=t_1}^{t_2} \log_2 \alpha_{t, c} \le \tau.
```

You can see this exact reduction order directly in upstream Hopper `kda_fused_sm90.cu:591-600` (before PR #3345) and in CAKE KDA's auxiliary splitter `flashkda_training_aux.cu:104-237`: each thread owns a fixed channel `c`, accumulates `sum += g[t, c]` across tokens `t`, and only *after* summing over time does the CTA reduce `max` across channels.

That answers the wrong question. It asks: *"Would history survive if it stayed trapped inside a single fixed channel $c$?"* In KDA, the delta update $(I - \beta_t k_t k_t^T)$ explicitly transfers state between channels at every token.

---

## The Cross-Channel Baton Relay Counterexample

You do not need pathological, unnormalized inputs to break the fixed-channel heuristic. **Even with L2-normalized keys, sigmoid $\beta \in (0, 1)$, and a negative-bounded safe gate (`gate_lower_bound = -5`)**, a simple two-channel baton relay defeats it completely.

In [PR #3345's regression test](https://github.com/NVIDIA/cudnn-frontend/pull/3345) (`test_decay_split_preserves_moving_history`, `T = 129, D = 128`), a single unit impulse is written to channel 0 at token 15, and then each 16-token chunk plays relay between channel 0 and channel 1:

1. **First half of chunk $c$ (`offset = 0..7`)**: the active channel `src = c % 2` has a weak gate (`raw = -8` $\implies g \approx -0.00168$, $\alpha \approx 0.9983$), while all other channels — including `dst = 1 - src` — have a steep gate (`raw = +8` $\implies g \approx -4.9983$, $\alpha \approx 0.00675$, losing `7.21 bits/token`).
2. **Mid-chunk handoff (`offset = 7`)**: a single **unit-norm** key $k = (0.5, 0.5, 0.5, 0.5, 0, \dots)$ with sigmoid $\beta = 0.875$ applies $(I - \beta k k^T)$, copying $-\frac{\beta}{4} = -0.21875$ of channel `src`'s state into channel `dst`.
3. **Second half of chunk $c$ (`offset = 8..15`)**: the gates flip — `dst` switches to `raw = -8` (surviving intact) while `src` switches to `raw = +8` (getting crushed by `-57.7 bits`).

Every chunk hands the surviving baton into the fresh channel right before the old channel is erased. Here is what happens over 7 chunks (`112` tokens, measured directly with an exact FP64 recurrence):

| Quantity | Per 16-token chunk | After 7 chunks (`tok = 128`) | Implication |
| --- | ---: | ---: | --- |
| Fixed-channel reduction $\max_c \sum_t \log_2 \alpha_{t,c}$ | `-57.71 bits` | **`-404.0 bits`** ($2^{-404} \approx 2.4 \times 10^{-122}$) | Declares history dead immediately |
| Actual surviving state $\|S_1\|$ (`\|out[128]\|`) | `~0.21×` per handoff | **`1.74e-5`** (`1.53e-6`) | **117 orders of magnitude larger** than predicted |
| Conservative per-token bound $\sum_t \max_c \log_2 \alpha_{t,c}$ | `-0.0387 bits` | **`-0.27 bits`** ($2^{-0.27} = 0.83$) | Safely bounds the surviving state; refuses to cut |

Two validation results from PR #1286 and PR #3345 hammer home why neither L2 normalization nor a tighter cutoff fixes the wrong reduction order:

- In **PR #1286** (SM100 FROST, `T = 3840, H = 96, K = V = 128`), the old split lost the surviving state completely — relative RMS against FLA was **`1.000000`** on active output rows and `dq`/`dk`/`dg`/`dbeta`, dropping to **`0.007347`** once the split was disabled by default.
- In **PR #3345** (SM90 Hopper CUDA on H20-3e), upstream `develop` lost **97 / 97** checked output rows. Even keeping the old fixed-channel reduction and tightening the threshold all the way from `-23.5` to `-300` **still lost 17 / 97 rows** (because `6 × (-57.71) = -346.3 <= -300`!).

---

## The Conservative Method: Flip the Reduction Order and Bound the Operator Norm

How do you get a bound that **no** sequence of keys can ever defeat, without actually running the full recurrence? Apply operator-norm submultiplicativity **one token at a time**:

```math
\|M_{t_2} \cdots M_{t_1}\|_2
\le \prod_{t=t_1}^{t_2} \|M_t\|_2
\le \prod_{t=t_1}^{t_2} \bigl\|I - \beta_t k_t k_t^T\bigr\|_2 \cdot \bigl\|\mathrm{Diag}(\alpha_t)\bigr\|_2.
```

Under three verifiable kernel preconditions:

1. **L2-normalized keys** (`use_qk_l2norm_in_kernel=True`, $\|k_t\|_2 = 1$),
2. **Sigmoid beta** (`use_beta_sigmoid_in_kernel=True`, $\beta_t \in (0, 1)$, so $\|I - \beta_t k_t k_t^T\|_2 = 1$),
3. **Negative-bounded safe gate** (`safe_gate=True`, `gate_lower_bound < 0`, so $\alpha_{t,c} \in (0, 1]$),

the rank-one factor has operator 2-norm at most $1$ and the diagonal gate has operator 2-norm equal to $\max_c \alpha_{t,c}$. Taking $\log_2$ yields the **per-token conservative bound**:

```math
\log_2 \|M_{t_2} \cdots M_{t_1}\|_2
\le \sum_{t=t_1}^{t_2} \max_{c \in \{0,\dots,D-1\}} \log_2 \alpha_{t, c}.
```

Flipping $\max_c \sum_t$ into $\sum_t \max_c$ allows the least-decayed channel to change arbitrarily at every single token. No matter how cleverly $k_t$ routes energy across channels, the state's 2-norm cannot decay any slower than the product of the single slowest channel at each step.

### Why `-300` in log2 space?

Both PR #3314 and PR #3345 authorize truncating history only when the accumulated per-token bound reaches **`<= -300.0` in $\log_2$ space**. That constant is not heuristic — it is chosen to annihilate **any finite FP32 state** in the ideal recurrence:

```math
\sqrt{128} \cdot \mathrm{max\_finite\_fp32} \cdot 2^{-300}
\approx 2^{3.5} \cdot 2^{128} \cdot 2^{-300}
= 2^{-168.5} < 2^{-149} \quad (\text{FP32 subnormal floor}).
```

Even if an incoming state vector were saturated at `3.4e38` across all 128 channels, attenuating it by $2^{-300}$ pushes it nearly 20 bits below the smallest positive FP32 subnormal. And in PR #3345, the loop guard is written `!(acc <= -300.0f)` rather than `acc > -300.0f`, so even a `NaN` gate conservatively refuses to truncate and walks back to the sequence origin.

### Mandatory safety policy

Because the bound relies on the operator-norm contract — and because weak gates can make segmented replay *slower* than running unsplit — both PR #3314 and PR #3345 enforce the same host policy:

- **Disabled by default**: omitting `enable_gate_decay_split` or passing `False` retains exact full history.
- **Explicit opt-in only**: callers pass `enable_gate_decay_split=True` on PyTorch `kimi_delta_attention`, JAX, or `graph.kda` forward.
- **Strict precondition gating**: the host only activates the probe when `use_qk_l2norm_in_kernel=True`, `use_beta_sigmoid_in_kernel=True`, and `safe_gate=True` (with negative lower bound), and disables it whenever `batch_invariant=True` (since data-dependent cut points break batch-invariant schedules) or on backward / public summary APIs.

---

## Inside the GPU Implementations: PR #1286 -> PR #3314 -> PR #3345

### Stage 1: Stop the bleeding (PR #1286 & PR #1305)

- **[PR #1286](https://github.com/NVIDIA/cudnn-frontend/pull/1286)** (`MERGED`, Sep 2026): made FROST KDA's gate-decay split opt-in (`enable_gate_decay_split=False`), added an independent 2-channel surviving-history regression test (no FLA dependency), and preserved exact piece-chain and `d_v` split schedules.
- **[PR #1305](https://github.com/NVIDIA/cudnn-frontend/pull/1305)** (`MERGED`, Sep 2026): followed up by removing the legacy unsafe split code from FROST KDA / GDN-2 entirely.

### Stage 2: SM100 FROST conservative prefix pruning (PR #3314)

**[PR #3314](https://github.com/NVIDIA/cudnn-frontend/pull/3314)** (`OPEN`, Dec 2026) re-introduces safe, opt-in pruning specifically for **private SM100 forward piece summaries** (`prune_summary_prefix` in `kda_chain_forward_f16.py`), mutating `items[row, 4]` (`compute_start`) in place on the existing per-head work queue with **zero extra workspace**.

Two GPU micro-optimizations make the conservative probe almost free:

1. **The 128-to-1 monotonicity trick.** For `safe_gate` with `gate_lower_bound < 0` and positive rate $\exp(A_{\log}) > 0$, `gate_scale(rate * x)` is strictly **decreasing** in the logit $x$. Therefore:
   ```math
   \max_{c} \log_2 \alpha_{t, c} = \mathrm{gate\_scale}\!\Bigl(\exp(A_{\log}) \cdot \min_{c}\bigl(g_{t, c} + \mathrm{dt\_bias}_c\bigr)\Bigr).
   ```
   Each CTA launches `512` threads (`16 warps x 32 lanes`), mapping **one warp to one token** across a 4-chunk (`64`-token) probe window. Each lane strides over `d_k / 32 = 4` channels, computes `min` locally, reduces across the 32 lanes with a 5-step warp butterfly (`shuffle_sync_bfly`), and calls `gate_scale` **once per token instead of 128 times**.
2. **4-chunk early exit.** After probing the first 4 chunks (`64` tokens), if `log_bound * min(chunks // 2, 64) > -1200.0` (meaning at the observed decay rate, reaching `-300` would consume over half the piece or exceed the 64-chunk cap), the CTA exits immediately without scanning the rest of the piece. Only an actually observed sum `log_bound <= -300.0` authorizes moving `compute_start`.

### Stage 3: SM90 Hopper CUDA fix & conservative opt-in (PR #3345)

**[PR #3345](https://github.com/NVIDIA/cudnn-frontend/pull/3345)** (`OPEN`, Dec 2026) fixes the same bug in Hopper's default prefill engine, `kda_hopper_cuda` (`kda_fused_sm90.cu`):

- By default, Hopper now runs **one full forward chain per sequence and head** (no silent truncation).
- Under `enable_gate_decay_split=True` (with all three preconditions satisfied), `chunk_log_bound` reassigns the CTA's 4 warps to **stride over the 16 tokens** (`for t = warp; t < 16; t += 4`), reduces `fmaxf` across all 128 channels per token via warp butterfly shuffle *before* summing across tokens, and double-buffers `sm.red` so later global-memory probes pay a single barrier per chunk while reusing the already-staged first chunk inside `prep()`.

### Remaining source-level gap: CAKE KDA

As noted in PR #3314's audit, **CAKE KDA** (`python/cudnn/linear_attention/cake/kernels/flashkda_training_aux.cu:104-237`) still uses the old fixed-channel reduction on its C16 split path — sampling 4 tokens per 16-token chunk, accumulating `left_sum` / `right_sum` per fixed channel across up to 32 chunks, and only then taking the cross-channel maximum. Until that kernel flips its reduction order (or disables C16 splitting for KDA), it carries the same cross-channel false-pruning risk.

---

## Measured Performance: What Does Conservatism Cost?

Both PRs report CUDA-event median latency across warmed CUDA Graph replays (`K = V = 128`, packed BF16 `Q/K/V`, FP32 safe-gate logits with `lower_bound = -5`, fused Q/K L2 normalization and beta sigmoid, zero `A_log` and `dt_bias`). All outputs and final FP32 states matched the exact reference.

### SM100 FROST private summary pruning (PR #3314, B300 proxy vs unpruned `develop`)

| Sequence lengths | Heads | Synthetic gate logits | Develop (`us`) | Opt-in PR #3314 (`us`) | Speedup |
| --- | ---: | --- | ---: | ---: | ---: |
| `8,193` | `1` | strong (`0`) | `110.9` | `87.9` | **1.26×** |
| `8,192` | `32` | random `N(0,1)` | `314.4` | `226.4` | **1.39×** |
| `32,768` | `8` | strong (`0`) | `289.5` | `172.4` | **1.68×** |
| `32,768` | `8` | random `N(0,1)` | `289.9` | `218.5` | **1.33×** |
| `32,768` | `8` | weak (`-8`) | `289.5` | `292.3` | **0.99×** |
| `501 + 4963 + 963 + 18695` | `8` | strong (`0`) | `296.8` | `177.9` | **1.67×** |
| `501 + 4963 + 963 + 18695` | `8` | random `N(0,1)` | `296.9` | `223.0` | **1.33×** |
| `501 + 4963 + 963 + 18695` | `8` | weak (`-8`) | `296.9` | `300.2` | **0.99×** |

Because PR #3314's 4-chunk early exit abandons weak gates almost immediately, the worst-case overhead on unprunable weak gates is only **~1%**, while strong and normal gates gain **1.33×–1.68×**.

### SM90 Hopper CUDA segmented prefill (PR #3345, H20-3e)

| Sequence lengths | Heads | Synthetic gate logits | Unsafe `develop` (`us`) | Safe default (`us`) | Opt-in PR #3345 (`us`) | Default / opt-in |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `513` | `1` | `0` | `15.55` | `133.51` | `40.73` | **3.28×** |
| `8,192` | `8` | `0` | `165.03` | `1,968.80` | `233.43` | **8.43×** |
| `32,768` | `8` | `0` | `587.56` | `7,844.70` | `651.09` | **12.05×** |
| `32,768` | `8` | `N(0,1)` | `588.22` | `7,846.79` | `1,052.76` | **7.45×** |
| `8,192` | `32` | `0` | `602.48` | `1,948.11` | `663.59` | **2.94×** |
| `4 x 4,096` | `16` | `0` | `604.09` | `972.41` | `662.56` | **1.47×** |
| `8,192` | `8` | `-8` (weak) | `3,446.39` | `1,971.34` | `4,111.75` | **0.48×** |

On strong gates (`T = 32,768, H = 8`), opting into the conservative `-300` bound recovers **12.05×** over the unsplit default (reaching `90%` of the old unsafe kernel's speed) and **7.45×** on `N(0,1)` gates. On weak gates (`logit = -8`), every segment ends up replaying most of its prefix (`0.48×`), which is precisely why keeping `enable_gate_decay_split=False` as the default is the right API boundary.

---

## Takeaways

1. **Scalar intuition fails on per-channel linear attention.** Any optimization that relies on factoring the forget gate out of the recurrence — like GDN's gate-decay split — breaks silently on KDA because $\mathrm{Diag}(\alpha_t)$ and $(I - \beta_t k_t k_t^T)$ do not commute.
2. **Swap `max_c sum_t` to `sum_t max_c`, and bound the operator 2-norm.** Reducing channels *per token* before accumulating time lets the slowest channel change at every step; paired with L2-normalized keys, sigmoid $\beta$, and a `-300` $\log_2$ threshold, it is mathematically airtight even for worst-case baton-relay sequences.
3. **You do not have to pay 128× gate evaluations to be conservative.** Exploiting safe-gate monotonicity (`min` logit across channels via a 5-step warp butterfly before a single `gate_scale`) plus a 4-chunk early exit makes the conservative bound nearly zero-overhead on SM100.
