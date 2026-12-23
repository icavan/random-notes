# Chasing a 31-vs-1 Megatron Hang Down to a 1-Bit mbarrier Phase ABA in cuDNN-FE Indexer Backward

Large-scale distributed training hangs almost always announce themselves as NCCL timeouts. Thirty-one ranks in a 32-rank Context Parallelism (CP) group enter an `AllReduce`, one rank never arrives, upstream pipeline stages pile up in `send`/`recv`, and every log points straight at collective communication.

In this investigation, that surface symptom hid a far deeper root cause: a **single CTA** inside cuDNN Frontend's SM100 DeepSeek Sparse Attention (DSA) **indexer backward** kernel (`IndexerBackwardSm100`) had deadlocked on a **1-bit `mbarrier` phase ABA race** across ping-pong `Q` buffers.

This note tells the complete story from end to end:

1. Why the Megatron hang first looked like a collective participation bug — and the telltale signal that proved it was actually a device-side kernel deadlock.
2. The practical toolkit for **dumping active CUDA kernels per stream** and inspecting live hung GPUs in Megatron-LM (`PyTorch Flight Recorder`, `py-spy`, per-stream CUPTI/launch ring buffers, and `cuda-gdb` SASS/register forensics).
3. How live `cuda-gdb` disassembly caught all five warp roles in one stuck CTA waiting on phase `0`.
4. The exact 1-bit `mbarrier` phase ABA race condition in `IndexerBackwardSm100`, how [NVIDIA/cudnn-frontend PR #2557](https://github.com/NVIDIA/cudnn-frontend/pull/2557) fixes it with one extra 8-byte barrier and zero performance regression, and how a 100 µs delay-injection test reproduces the deadlock 3/3 times on the unpatched kernel.
5. The companion audit finding in [NVIDIA/cudnn-frontend PR #2559](https://github.com/NVIDIA/cudnn-frontend/pull/2559), which closes a separate multi-participant `ROW_FREE` generation-mixing race on `TopK = 512`.

![End-to-end hang triage funnel from 31-vs-1 Megatron AllReduce stall to five stalled warp roles in one CTA](pictures/megatron-hang-triage-to-cta-pipeline.png)

---

## 1. The Megatron Hang: When a Kernel Deadlock Wears an NCCL Mask

The hang surfaced during long-context Megatron-LM training on NVIDIA B200 (SM100) GPUs with DeepSeek Sparse Attention (`CP = 32`, trainable indexer with KL loss, `TopK = 512`, `H = 32` internally padded to `64`, `D = 128`, running `nvidia-cudnn-frontend == 1.32.1` and `nvidia-cutlass-dsl == 4.8.0`).

When the run stalled, the distributed diagnostics showed a textbook collective-mismatch signature:

- **31 of 32 CP ranks** had entered a CP `AllReduce` and were waiting inside NCCL.
- **1 rank** had never entered that `AllReduce`.
- Neighboring pipeline-parallel (PP) stages were blocked in P2P `send`/`recv` waiting on the stalled stage.

Because each CP rank receives a different slice of packed variable-length sequences, our first hypothesis was a rank-local control-flow divergence around `kl_loss_mask` (where one rank saw `mask is None` and skipped the `AllReduce` while 31 peers entered it). Auditing the attention backend actually uncovered a real collective-safety issue there — making CP valid-token reduction unconditional whenever `cp_size > 1 and torch.is_grad_enabled() and loss_coeff > 0` was genuinely worth fixing.

Yet after closing that collective-branching path, long runs could still freeze with the exact same 31-vs-1 symptom.

### The giveaway: 100% SM utilization on the missing rank

When a rank hangs because of a Python control-flow divergence or a pure CPU/NCCL mismatch, its GPU quickly drains pending work and drops to near-0% compute utilization (or sits inside an NCCL spin-wait kernel on the comm stream). Here, checking the missing rank revealed something very different:

- `nvidia-smi pmon` showed the GPU pinned at **100% SM utilization** indefinitely, with stable memory usage.
- The host Python process was blocked inside a CUDA synchronization/launch boundary, never reaching the next collective call.

One GPU was stuck *inside a compute kernel* ahead of the `AllReduce`. Because that kernel never completed, the rank never reached the collective, and the other 31 CP ranks faithfully waited until watchdog timeout.

---

## 2. How to Dump Active CUDA Kernels Per Stream in Megatron

When a multi-node Megatron run freezes, you want to move from "some rank timed out in NCCL" to "exact kernel, exact stream, exact stuck CTA, exact SASS instruction" **without blindly killing the job or perturbing the failure before capturing evidence**.

In practice, this takes a four-layer toolkit — moving from non-destructive host/collective visibility down to per-stream launch records and live GPU attachment.

### Layer 1: Identify the missing rank with PyTorch Flight Recorder

Before touching any GPU process, find *which* rank failed to reach the collective. PyTorch's built-in **Flight Recorder** maintains an in-memory ring buffer of recent collectives per ProcessGroup and dumps it automatically on watchdog timeout:

```bash
export TORCH_NCCL_TRACE_BUFFER_SIZE=1000
export TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE=/tmp/nccl_trace_rank_
```

Each entry records the ProcessGroup name, sequence ID, collective op, and **CUDA event completion timestamps** (`scheduled` -> `started` -> `completed`) on the NCCL stream. Comparing dumps across the CP group immediately separates:

- **31 ranks**: `AllReduce` seq `N` is `started` on the NCCL stream, waiting for peers.
- **1 rank**: `AllReduce` seq `N` was **never scheduled** (or its stream-wait event on the compute stream never signaled).

### Layer 2: Non-destructive host & GPU triage on the suspect node

Next, collect host stacks and GPU utilization *without* sending signals or attaching a debugger yet. A lightweight shell collector (like a non-destructive hang diagnostics script) gathers all of this in parallel across local worker PIDs:

```bash
# 1. Check whether the suspect GPU is pinned at 100% SM util or idle
nvidia-smi pmon -s um -c 5

# 2. Check Linux kernel wait channel & per-thread CPU activity
cat /proc/<pid>/wchan
ps -L -p <pid> -o pid,tid,stat,%cpu,wchan:32,comm --sort=-%cpu

# 3. Capture Python + native C++/CUDA runtime frames without stopping the process
py-spy dump --pid <pid> --native > py-spy-native.txt
# (or: pystack remote <pid>)
```

Reading `py-spy-native.txt` alongside `nvidia-smi pmon` answers the crucial fork in the road:

| `nvidia-smi pmon` SM Util | `py-spy --native` Main Thread | Likely Hang Class |
| --- | --- | --- |
| `0%` | Blocked in Python lock / dataloader / CPU `futex` | Host-side deadlock or data stall |
| `100%` (comm stream only) | Blocked in `WorkNCCL::wait` / `cudaStreamSynchronize` | True NCCL collective mismatch or network drop |
| `100%` (compute stream stalled) | Blocked in `cudaStreamSynchronize` / `cudaEventSynchronize` / launch throttle before the next collective | **Device-side compute kernel hang** |

### Layer 3: Dumping CUDA kernels per stream (queued vs. head-of-line)

Megatron-LM uses multiple concurrent CUDA streams per rank: the default compute stream, NCCL collective streams (TP/CP/DP/EP), P2P pipeline communication streams, and side streams for overlapped MoE shared experts or gradient copies.

To know **which kernel is executing vs. queued on each `cudaStream_t`**, engineers rely on two complementary mechanisms:

1. **Per-stream launch ring buffer via CUPTI Callbacks (or `LD_PRELOAD` launch hook) + `cudaEventQuery`**:
   - Register a CUPTI callback on `CUPTI_CB_DOMAIN_DRIVER_API` (`cuLaunchKernel`, `cuLaunchKernelEx`) and `CUPTI_CB_DOMAIN_RUNTIME_API` (`cudaLaunchKernel`) — or hook them in a tiny `LD_PRELOAD` library.
   - Maintain a fixed-size per-`cudaStream_t` ring buffer recording `(launch_seq, stream_handle, demangled_kernel_name, gridDim, blockDim, start_event, end_event)` where lightweight `cudaEventRecord` markers bracket launches (or sample every $N$ launches to keep overhead negligible).
   - On a watchdog trigger or signal handler, iterate over every tracked `cudaStream_t`, call `cudaStreamQuery(stream)` and `cudaEventQuery(event)` (both non-blocking), and dump for **each stream**:
     - the last `cudaSuccess` (completed) kernel,
     - the **head-of-line `cudaErrorNotReady` kernel** (the kernel currently stalled on the GPU!), and
     - every queued kernel waiting behind it.
   - This immediately distinguishes *"compute stream is stalled on `IndexerBackwardSm100`, while NCCL comm stream is merely waiting on a `cudaStreamWaitEvent` from compute"* from *"NCCL stream itself is stalled"*.

2. **Live GPU state dump with `cuda-gdb` (`info cuda kernels`)**:
   - Even if you did **not** pre-enable a CUPTI ring buffer before the hang happened (which is the norm in production!), you can attach `cuda-gdb` directly to the live hung rank PID and inspect every active kernel currently resident on the GPU across all contexts and streams:

```bash
# Attach live to the hung worker PID (non-interactive batch dump or interactive shell)
cuda-gdb -p <pid>
```

Inside the `(cuda-gdb)` prompt:

```gdb
set pagination off

# 1. List every active/resident GPU kernel across all contexts & streams
info cuda contexts
info cuda kernels

# 2. Inspect active CTAs (blocks) and warp PCs of the stuck compute kernel
cuda kernel <kernel_id>
info cuda blocks
info cuda sms
info cuda warps

# 3. Inspect host threads to see which stream/API each host thread is parked in
thread apply all bt 15
```

> [!TIP]
> **Why `CUDA_LAUNCH_BLOCKING=1` often fails here:** setting `CUDA_LAUNCH_BLOCKING=1` is great for pinpointing deterministic illegal memory accesses, because it forces a host sync after every kernel launch. For timing-sensitive warp-specialization deadlocks, however, serializing launches eliminates multi-stream SM/TMA/HBM contention and frequently makes the race disappear. Likewise, `CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1` only fires on hardware exceptions (illegal address, misaligned store), not on valid infinite `mbarrier` waits. Live `cuda-gdb` attach (and CUPTI per-stream launch ring buffers) are what catch silent hangs.

---

## 3. Spotting the Indexer Backward Kernel Hang in `cuda-gdb`

Attaching `cuda-gdb` to the guilty rank immediately ended the guesswork.

`info cuda kernels` showed **one** active compute kernel still resident on the GPU — not an NCCL kernel, and not a standard cuDNN precompiled engine, but cuDNN Frontend's CuTe DSL kernel:

```text
kernel_cutlass_kernel_gemm_cudnndeepseek_sparse_attention_
  indexer_backward_indexer_backward_sm100_IndexerBackwardSm100_...
  gridDim  = (148, 1, 1)    # persistent grid: 1 CTA per SM on B200
  blockDim = (512, 1, 1)    # 16 warps, 5 specialized roles
```

And `info cuda blocks` delivered the smoking gun: **147 of the 148 CTAs had already finished and retired.** Only **a single CTA** was still alive on one SM, spinning indefinitely and holding the entire 32-rank CP group hostage.

### Disassembling the five stalled warp roles

In `IndexerBackwardSm100` (512 threads = 16 warps), the CTA is warp-specialized into five active roles (with warps 2–3 idle):

| Warps | Role | Responsibility |
| --- | --- | --- |
| Warp `0` | **Load** | Issues TMA `Q` loads (`Q0`/`Q1`), copies `sTopk`, `sGradSignal`, `sW` |
| Warp `1` | **MMA** | Runs `tcgen05` GEMM1 (`S`), GEMM2 (`dK`), GEMM3 (`dQ`) via 3-stage `sK` and 2-stage TMEM |
| Warps `4–7` | **Compute** | Reads `S` from TMEM, computes `dS` and `dW`, reads `dQ` from TMEM, stores `dQ` via TMA |
| Warps `8–11` | **K-load** | Performs 3-stage TMA Gather4 loads of `K` indexed by `sTopk` |
| Warps `12–15` | **Reduce** | Reads `dK` from TMEM and reduces into FP32 global `dK` |

Inside `cuda-gdb`, inspecting `info cuda warps` on the stuck CTA showed all five active warp groups parked at tight SASS polling loops. Dumping 8 instructions around each stalled PC (`x/8i <pc>`) and reading the barrier address and expected-phase registers (`info registers`) gave the exact live snapshot of the deadlock.

In `v1.32.1`, the CTA's shared-memory `mbarrier` array starts at base address `0x400` (each `mbarrier` is 8 bytes):

- `0x400`, `0x408`: `Q_mbar[0]`, `Q_mbar[1]` (TMA arrival barriers for ping-pong `Q` buffers `Q0` and `Q1`)
- `0x410 + idx * 8`: `mbar[idx]` (`idx = 0..24`), where `MBAR_DK_FULL_0 = 4`, `MBAR_DQ_DONE = 15`, `MBAR_ROW_FREE_0 = 19`, and `MBAR_GW_READY_0 = 23`.

Mapping the live SASS register addresses against `0x410 + idx * 8` matched the Python CuTe DSL source **to the exact byte**:

| Warp Role | Live SMEM Wait Address | Byte Offset Check | `v1.32.1` Barrier Name | Waiting Phase |
| --- | --- | --- | --- | :---: |
| **Load** (Warp 0) | `0x488` | `0x410 + 15 * 8 = 0x488` | `MBAR_DQ_DONE` | `0` |
| **MMA** (Warp 1) | `0x400` | `Q_mbar_ptr + 0 * 8` | `Q_mbar[0]` | `0` |
| **Compute** (Warps 4–7) | `0x4c8` | `0x410 + 23 * 8 = 0x4c8` | `MBAR_GW_READY_0` | `0` |
| **K-load** (Warps 8–11) | `0x4a8` | `0x410 + 19 * 8 = 0x4a8` | `MBAR_ROW_FREE_0` | `0` |
| **Reduce** (Warps 12–15) | `0x430` | `0x410 + 4 * 8 = 0x430` | `MBAR_DK_FULL_0` | `0` |

Every single warp group in the CTA was waiting on **phase `0`**!

Look closely at the top two rows of that table:

- **Load** is waiting on `MBAR_DQ_DONE` (phase `0`) so it can refill `Q0` for the next even row.
- **MMA** is waiting on `Q_mbar[0]` (phase `0`) for Load to publish that exact next even row into `Q0`.
- **Compute** is waiting on `MBAR_GW_READY_0` (which Load publishes right after refilling `Q0`).
- **Reduce** is waiting on `MBAR_DK_FULL_0` (which MMA commits only after `Q_mbar[0]` arrives).
- **K-load** is waiting on `MBAR_ROW_FREE_0` (which needs Compute and Reduce to finish).

Why on earth were **Load** and **MMA** deadlocked on each other with both expecting phase `0`?

---

## 4. The Race Condition: 1-Bit mbarrier Phase ABA Across Ping-Pong Q Buffers

To see how this circular wait forms, recall how PTX `mbarrier.try_wait.parity` works on Hopper and Blackwell GPUs:

- Every `mbarrier` stores a **single phase bit** (`0` or `1`), initialized to `0`.
- Each time the barrier's arrival count (and expected TMA transaction bytes) reaches zero, the hardware flips the phase bit: `0 -> 1 -> 0 -> 1 -> ...`
- Calling `mbarrier_wait(bar, expected_phase)` blocks **while** `bar.phase == expected_phase`, and returns once `bar.phase != expected_phase`.

Because the phase is **1 bit**, a waiter checking `expected_phase = 0` **cannot tell the difference** between:

- **0 completions**: the barrier is still in phase `0` (work not done yet), and
- **2 completions**: the barrier flipped `0 -> 1 -> 0` (work finished *twice* and wrapped back to `0`!).

That is classic **ABA aliasing** on a 1-bit modulo counter.

### How the bug entered `IndexerBackwardSm100`

In `v1.24.0`, `IndexerBackwardSm100` processed **one query row per CTA**. With only one row per CTA, `MBAR_DQ_DONE` could flip at most once, so a single shared slot was completely safe.

In `v1.29.0` (commit `a8175b8d`, PR #730), the kernel introduced `use_cross_row_persistent` for `TopK ∈ {128, 256, 384, 512}` (`H ∈ {32, 64}`, `D = 128`, TMA Gather4): each CTA stays resident on an SM and loops over multiple query rows with **two ping-pong `Q` buffers** (`Q0` for even iterations `it = 0, 2, 4, ...` and `Q1` for odd iterations `it = 1, 3, 5, ...`).

Almost every cross-row barrier in `v1.32.1` was properly split into two per-parity slots (`_0` and `_1`):

```python
Q_mbar[0], Q_mbar[1]          # 2 slots (Q0, Q1)
MBAR_ROW_FREE_0, _1           # 2 slots
MBAR_DQ_FREE_0, _1            # 2 slots
MBAR_GW_READY_0, _1           # 2 slots
MBAR_DQ_DONE = 15             # <--- ONLY ONE SHARED SLOT!
```

`MBAR_DQ_DONE` was left as a **single shared barrier**! Every time MMA finished its final Q-consuming GEMM3 for *any* row (even or odd), it committed that one shared barrier:

```python
# In _mma_warp (both even and odd rows before PR #2557)
with cute.arch.elect_one():
    tcgen05.commit(mbar + MBAR_DQ_DONE)
```

Meanwhile, before refilling `Q0` or `Q1` for iteration `it >= 2`, Load warp waited on the completion of row `it - 2` using the single shared barrier:

```python
# In Load warp (before PR #2557)
if it >= 2:
    cute.arch.mbarrier_wait(
        mbar + MBAR_DQ_DONE,
        Int32((it - 2) & 1),
    )
```

### The exact deadlock schedule

Now trace what happens when Load warp publishes `row 0 -> Q0` and `row 1 -> Q1`, and then experiences a brief scheduling delay (TMA backpressure, L2/HBM latency, or multi-stream contention on the SM) before reaching its `mbarrier_wait` for `it = 2`:

1. **Load** publishes `row 0` into `Q0` and `row 1` into `Q1`. `MBAR_DQ_DONE` starts at `phase = 0`.
2. **MMA** finishes `row 0` (consuming `Q0`) and executes `tcgen05.commit(MBAR_DQ_DONE)` -> phase flips **`0 -> 1`**.
3. Before **Load** reaches `mbarrier_wait` for `it = 2`, **MMA** also finishes `row 1` (consuming `Q1`) and executes `tcgen05.commit(MBAR_DQ_DONE)` -> phase flips **`1 -> 0`** (**ABA wrap!**).
4. **Load** finally executes `mbarrier_wait(MBAR_DQ_DONE, (2 - 2) & 1)` -> waiting for phase `0` to change. It reads `phase == 0`, misinterprets "two rows finished" as "`row 0` is still running", and **blocks forever**.
5. **MMA** advances to `row 2` (`Q0`) and executes `mbarrier_wait(Q_mbar[0], phase=0)`. Only **Load** can publish `Q_mbar[0]`, so **MMA blocks forever**.
6. Downstream warps cascade to a halt: **Compute** blocks on `MBAR_GW_READY_0` (`phase = 0`), **Reduce** blocks on `MBAR_DK_FULL_0` (`phase = 0`), and **K-load** blocks on `MBAR_ROW_FREE_0` (`phase = 0`).

Every single barrier address and every single phase bit (`0, 0, 0, 0, 0`) in that derivation matches the live `cuda-gdb` snapshot from the hung GPU.

![1-bit mbarrier phase ABA deadlock on shared MBAR_DQ_DONE versus the PR #2557 per-parity fix](pictures/indexer-bwd-dq-done-aba-deadlock.png)

---

## 5. How PR #2557 Solves the Issue

Once the ABA wrap is exposed, the right fix is surgical, zero-overhead, and structurally airtight: **give each `Q` ping-pong buffer its own `dQ`-completion barrier** ([NVIDIA/cudnn-frontend PR #2557](https://github.com/NVIDIA/cudnn-frontend/pull/2557), merged into `develop`).

### 1. Split `MBAR_DQ_DONE` into two per-parity barriers

```diff
-MBAR_DQ_DONE = 15
-MBAR_REDUCE_DONE = 16
-MBAR_DS_HALF_0 = 17
-MBAR_DS_HALF_1 = 18
-MBAR_ROW_FREE_0 = 19
-MBAR_ROW_FREE_1 = 20
-MBAR_DQ_FREE_0 = 21
-MBAR_DQ_FREE_1 = 22
-MBAR_GW_READY_0 = 23
-MBAR_GW_READY_1 = 24
-NUM_BARRIERS = 25
+MBAR_DQ_DONE_0 = 15
+MBAR_DQ_DONE_1 = 16
+MBAR_REDUCE_DONE = 17
+MBAR_DS_HALF_0 = 18
+MBAR_DS_HALF_1 = 19
+MBAR_ROW_FREE_0 = 20
+MBAR_ROW_FREE_1 = 21
+MBAR_DQ_FREE_0 = 22
+MBAR_DQ_FREE_1 = 23
+MBAR_GW_READY_0 = 24
+MBAR_GW_READY_1 = 25
+NUM_BARRIERS = 26
```

All three kernel entry points initialize both `MBAR_DQ_DONE_0` and `MBAR_DQ_DONE_1` (serial/non-cross-row paths stay on `MBAR_DQ_DONE_0`). Total SMEM cost: **one extra 8-byte CTA `mbarrier`**.

### 2. Pair Load, MMA, and Compute by `Q` parity and reuse `epoch`

For persistent row iteration `it`, define:

```math
\mathrm{parity} = \mathrm{it} \mathbin{\&} 1, \qquad \mathrm{epoch} = \lfloor \mathrm{it} / 2 \rfloor.
```

- `MBAR_DQ_DONE_0` tracks only `Q0` (`it = 0, 2, 4, ...`). Its phase toggles once per `epoch`: `0 -> 1` after row 0, `1 -> 0` after row 2, `0 -> 1` after row 4.
- `MBAR_DQ_DONE_1` tracks only `Q1` (`it = 1, 3, 5, ...`). Its phase toggles independently: `0 -> 1` after row 1, `1 -> 0` after row 3, `0 -> 1` after row 5.

**Load warp** waits on the matching parity's previous reuse epoch:

```diff
 if it >= 2:
     cute.arch.mbarrier_wait(
-        mbar + MBAR_DQ_DONE,
-        Int32((it - 2) & 1),
+        mbar + MBAR_DQ_DONE_0 + parity,
+        Int32((epoch - 1) & 1),
     )
```

**MMA warp** commits the selected `dq_done_barrier` (`MBAR_DQ_DONE_0` for even rows, `MBAR_DQ_DONE_1` for odd rows):

```diff
 with cute.arch.elect_one():
-    tcgen05.commit(mbar + MBAR_DQ_DONE)
+    tcgen05.commit(dq_done_barrier)
```

**Compute warpgroup** waits on the same `dq_done_barrier` — and critically switches its phase argument from `persistent_row_phase` (`it & 1`) to `gw_ready_phase` (`epoch & 1`):

```diff
 # Wait for MMA warp to finish the final GEMM3 (dQ accumulation).
 cute.arch.mbarrier_wait(
-    mbar + MBAR_DQ_DONE,
-    Int32(persistent_row_phase),
+    dq_done_barrier,
+    Int32(gw_ready_phase),
 )
```

Why does Compute's phase change from `it & 1` to `epoch & 1`? Because when there was a single shared barrier, it flipped on every row (`it = 0, 1, 2, 3, ...`), so its phase parity matched `it & 1`. Once split into `MBAR_DQ_DONE_0` and `MBAR_DQ_DONE_1`, each individual barrier only flips **once every two rows** — on the exact same cadence as `MBAR_GW_READY_0/1` (`epoch & 1`).

### Why ABA is now structurally impossible

Prove it by dependency closure on a single parity `p ∈ {0, 1}`:

1. Suppose Load is about to wait on `MBAR_DQ_DONE_p` for epoch `e - 1` (row `2(e - 1) + p`).
2. MMA can commit `MBAR_DQ_DONE_p` for epoch `e - 1` (flipping the phase **once**).
3. Can MMA advance and commit `MBAR_DQ_DONE_p` a **second** time for epoch `e` (row `2e + p`) before Load wakes up? **No!** To execute row `2e + p`, MMA must first wait on `Q_mbar[p]`, which only **Load** can publish *after* Load finishes waiting on `MBAR_DQ_DONE_p` for epoch `e - 1`.

Therefore, `MBAR_DQ_DONE_p` can transition **at most once** while Load has not yet observed it. Adjacent odd/even rows touch disjoint barriers (`DQ_DONE_0` vs. `DQ_DONE_1`), so row `1` can never erase row `0`'s completion bit. And because the existing `tcgen05.commit` -> `mbarrier_wait` -> `tcgen05.fence::after_thread_sync` chain is preserved verbatim, **zero additional memory fences** are required.

> [!NOTE]
> **Downstream mitigation before upgrading cuDNN-FE:** For training environments pinned to `nvidia-cudnn-frontend 1.32.x` prior to the upstream release carrying PR #2557, there are two clean stopgaps:
> 1. **Targeted hotfix override (preferred):** vendor the patched `IndexerBackwardSm100` module inside Megatron and install it only for affected `1.32.x` releases while keeping compile-cache keys untouched.
> 2. **Zero-code emergency workaround:** pad indexer backward `TopK` from `512` to `640` (with dummy slots `index = -1`, `score = 0`). Because `use_cross_row_persistent` only activates for `TopK ∈ {128, 256, 384, 512}`, padding to `640` routes to the one-query-per-CTA path (numerically equivalent, ~25% extra backward work).

---

## 6. Proving the Race: 20 Million Clean Launches, a 100 µs Delay Repro, and Why 1F1B Masked It

One of the trickiest properties of warp-specialization ABA deadlocks is how rarely they trigger in clean microbenchmarks — and how misleading standard sanitizers can be.

### 1. Natural isolation stress vs. deterministic delay injection

| Experiment | Platform | Configuration | Result |
| --- | --- | --- | --- |
| Unperturbed baseline stress (4 GPUs × 5M launches) | NVIDIA B200 | `TopK=512, H=32->64, D=128` | **20,000,000 / 20,000,000** passed (0 natural hangs) |
| **Injected 100 µs Load-warp delay** (`100 × nanosleep(1000 ns)` at `it == 2`), **unpatched baseline** | NVIDIA B200 | Same shape, cached kernel | **3 / 3 hung on very first launch** (100% SM util until kill) |
| **Same 100 µs Load-warp delay**, **PR #2557 dual `DQ_DONE_0/1`** | NVIDIA B200 | Same shape, cached kernel | **1,000 / 1,000 passed** (`1.629 ms/launch`, bitwise-identical `dQ`/`dW`) |
| 64-cell stress matrix (`develop`, #2557, #2559, combined) | NVIDIA B300 | `TopK={128,256,384,512}`, `H={32,64}`, ordinary & deterministic | **6,400,000 / 6,400,000** passed (0 hangs, bitwise match on all 16 deterministic cells) |

Twenty million isolated kernel launches never hit the race once. Yet adding just **100 µs** of delay to the Load warp right before `it == 2` turned the unpatched kernel into a **100%-reproducible hang on launch #1**, while the dual-barrier fix sailed through 1,000 consecutive launches under the exact same delay.

### 2. Why Compute Sanitizer reported 0 errors on the buggy kernel

Running Compute Sanitizer (`memcheck`, `synccheck`, `racecheck`) on both the unpatched baseline and PR #2557 for `H = 32` and `H = 64` reported **0 errors and 0 hazards** on *both* versions.

That is not a sanitizer bug — it is a fundamental limitation to keep in mind when auditing `mbarrier` protocols. The unpatched single-slot kernel performs completely valid PTX `mbarrier` waits and commits with no shared-memory data race; the bug is a **logical generation ambiguity** in a syntactically legal barrier sequence. A clean `synccheck`/`racecheck` pass is necessary, never sufficient, for liveness.

### 3. Zero measurable performance regression (NVIDIA B300)

| Benchmark (`B=1, Sk=4096, D=128, TopK=512`) | Base (`develop`) | PR #2557 | Delta |
| --- | ---: | ---: | ---: |
| `Sq = 512`, `H = 32` (median, 200 samples) | `41.984 µs` | `41.984 µs` | `0.00%` |
| `Sq = 512`, `H = 64` (median, 200 samples) | `44.032 µs` | `44.032 µs` | `0.00%` |
| `Sq = 16384`, `H = 32` (median, 1,000 samples) | `855.040 µs` | `850.944 µs` | `-0.48%` |
| `Sq = 16384`, `H = 64` (median, 1,000 samples) | `869.600 µs` | `869.472 µs` | `-0.01%` |

In deterministic mode across independent seeds, `dQ`, `dW`, and `dK` are **bitwise identical** (`max_abs = 0`) before and after PR #2557.

### 4. Why switching to plain 1F1B seemed to "fix" the hang

During incident mitigation, teams sometimes observe that switching Megatron from an aggressive overlapped pipeline schedule (e.g., interleaved/fine-grained overlap with concurrent P2P and side-stream MoE kernels) to **plain non-interleaved 1F1B** makes the hang vanish.

It is tempting to conclude the bug lived in the scheduler. In reality, plain 1F1B only changes the **trigger probability**:

- Plain non-interleaved 1F1B executes `forward -> P2P -> backward` sequentially and disables `overlap_p2p_comm`.
- With fewer concurrent NCCL, MoE all-to-all, and side-stream kernels competing for the same SMs, L2 cache, HBM bandwidth, and TMA engine while `IndexerBackwardSm100` runs, Load warp experiences far less scheduling jitter relative to MMA warp.
- Load warp therefore almost always reaches `mbarrier_wait(DQ_DONE)` before MMA finishes *two* consecutive rows.

The single-slot ABA bug is still sitting inside the kernel; 1F1B merely narrows the timing window until a bad jitter spike hits at scale.

---

## 7. Companion Audit Finding: `ROW_FREE` Generation Mixing at `TopK = 512` (PR #2559)

Whenever one barrier bug escapes into production, it pays to audit **every other barrier** in the same persistent loop. Checking the rest of `IndexerBackwardSm100` surfaced a second, independent synchronization race — fixed separately in [NVIDIA/cudnn-frontend PR #2559](https://github.com/NVIDIA/cudnn-frontend/pull/2559) (also merged into `develop`).

### The protocol

`MBAR_ROW_FREE_0` and `MBAR_ROW_FREE_1` guard reuse of the per-parity shared row buffers (`sTopk`, `sGradSignal`, `sW`). Three warpgroups must finish reading those buffers before Load warp may overwrite them for row `i + 2`:

1. **K-load** (Warps 8–11)
2. **Compute** (Warps 4–7)
3. **Reduce** (Warps 12–15)

So each `MBAR_ROW_FREE[parity]` is initialized with an arrival count covering all **3 warpgroups**.

### The gap on 4-block (`TopK = 512`) rows

Because K-load is paced by its own 3-stage `K_CONSUMED` pipeline, K-load for row `i + 2` can finish issuing its gathers and reach its `ROW_FREE` arrival **before** Reduce has finished global `dK` reductions for row `i`.

The existing code already guarded against this for short rows (`1–3` blocks, i.e., `TopK ∈ {128, 256, 384}`), but explicitly exempted 4-block `TopK = 512` rows:

```python
# Before PR #2559
if const_expr(self.num_topk_blocks < 4) and it >= 2:
    cute.arch.mbarrier_wait(
        mbar + MBAR_ROW_FREE_0 + parity,
        Int32((it // 2 - 1) & 1),
    )
cute.arch.mbarrier_arrive(
    mbar + MBAR_ROW_FREE_0 + parity,
)
```

If Reduce for row `i` is delayed by global `dK` atomic contention on a `TopK = 512` row, the arrivals can interleave as:

```text
K-load(row i)    arrives -> 1/3
Compute(row i)   arrives -> 2/3
K-load(row i+2)  arrives -> 3/3  ==> flips ROW_FREE[parity] EARLY!
```

Load(row `i + 2`) wakes up and overwrites `sTopk[parity]` while Reduce(row `i`) is still reading it — and Reduce(row `i`)'s late arrival then leaks into row `i + 2`'s generation!

![Companion finding PR #2559: ROW_FREE multi-participant generation mixing on TopK=512](pictures/indexer-bwd-row-free-generation-mixing.png)

### The fix in PR #2559

Removing the `num_topk_blocks < 4` carve-out makes K-load wait unconditionally for the preceding same-parity `ROW_FREE` generation whenever `it >= 2`:

```diff
-if const_expr(self.num_topk_blocks < 4) and it >= 2:
+if it >= 2:
     cute.arch.mbarrier_wait(
         mbar + MBAR_ROW_FREE_0 + parity,
         Int32((it // 2 - 1) & 1),
     )
 cute.arch.mbarrier_arrive(
     mbar + MBAR_ROW_FREE_0 + parity,
 )
```

Why is waiting and arriving on the **same barrier** in the same loop iteration safe and deadlock-free?

- The `mbarrier_wait` waits on **generation `epoch - 1`** (row `i`), *after* K-load has already issued all `K` gathers for row `i + 2` (so MMA and Reduce for row `i` do not depend on K-load passing this wait).
- Once row `i`'s generation completes (`K-load(i) + Compute(i) + Reduce(i)`), K-load wakes up and immediately publishes its arrival into **generation `epoch`** (row `i + 2`).
- An exhaustive 4-event interleaving check confirms this reduces unsafe orderings from **3** (including `K(i) -> Compute(i) -> K(i+2) -> Reduce(i)`) to **0**.

---

## 8. Engineering Takeaways

1. **Never assume a 31-vs-1 NCCL timeout is an NCCL bug.** Check `nvidia-smi pmon` SM utilization and `py-spy --native` on the missing rank first. One GPU pinned at 100% SM util while peers wait in `AllReduce` is the signature of a device-side kernel hang.
2. **Use `cuda-gdb` + per-stream launch records to close the loop fast.** `info cuda kernels` + `info cuda blocks` immediately tells you whether 147/148 CTAs retired and only one CTA is stuck; `x/8i $pc` and SMEM barrier offsets turn a silent hang into an exact source-line diagnosis.
3. **Never share a 1-bit `mbarrier` across double-buffered slots without explicit backpressure.** If a producer can complete two slots before an observer checks the first, phase `0 -> 1 -> 0` will alias "done twice" with "not done yet". Match barrier multiplicity to buffer multiplicity and derive phase parity from `epoch = it // N_stages`, not raw `it`.
4. **A clean `synccheck`/`racecheck` run does not prove liveness — use delay injection.** Injecting a targeted `nanosleep` inside the suspect warp role turns a 1-in-100-million production deadlock into a 100% deterministic unit reproducer.
5. **Audit multi-participant barriers for cross-generation mixing.** Whenever a barrier counts arrivals from $k$ independent roles, ensure no fast participant from generation $g + 1$ can arrive before generation $g$ has closed.

---

## References

- [NVIDIA/cudnn-frontend PR #2557 — `fix(dsa): prevent potential indexer backward hang from barrier ABA`](https://github.com/NVIDIA/cudnn-frontend/pull/2557)
- [NVIDIA/cudnn-frontend PR #2559 — `fix(dsa): isolate indexer row-release generations`](https://github.com/NVIDIA/cudnn-frontend/pull/2559)
- [Deterministic GPU Row Relays: Why Software Ordering Still Needs a Hardware Cluster](DETERMINISTIC_RELAY_ORDERING_AND_HARDWARE_CLUSTER_LIVENESS.md)
- [Deterministic DSA Backward: Private Shards, Cluster Relays, and Conflict Ranks](DSA_BACKWARD_DETERMINISM_PRIVATE_SHARDS_TO_CLUSTER_RELAYS.md)
