---
template: home.html
hide:
  - navigation
  - toc
---

<div class="hero" markdown>
  <p class="hero__eyebrow">ICAVAN / SYSTEMS NOTES</p>
  <h1>Notes from the edge<br>of GPU systems.</h1>
  <p class="hero__lede">Deep dives into GPU kernels, sparse attention, low-precision training, and the communication layers that connect them.</p>
  <div class="hero__actions">
    <a class="md-button md-button--primary" href="FAST_HADAMARD_TRANSFORM_GPU_OPTIMIZATION/">Start with FHT</a>
    <a class="md-button" href="DEEPSEEK_V41_CED_CSA2_ARCHITECTURE/">Explore attention</a>
  </div>
</div>

<p class="section-kicker">FEATURED NOTES</p>

<div class="grid cards" markdown>

-   :material-butterfly:{ .lg .middle } __Engineering a Fast Hadamard Transform__

    ---

    Butterfly factorization, hierarchical GPU communication, and CTA-dispatch amortization on modern NVIDIA GPUs.

    [:octicons-arrow-right-24: Read the note](FAST_HADAMARD_TRANSFORM_GPU_OPTIMIZATION.md)

-   :material-chart-timeline-variant-shimmer:{ .lg .middle } __DeepSeek V4.1: CED and CSA2__

    ---

    A visual explanation of causal encoding, compressed sparse attention, and cross-layer KV reuse.

    [:octicons-arrow-right-24: Read the note](DEEPSEEK_V41_CED_CSA2_ARCHITECTURE.md)

-   :material-memory:{ .lg .middle } __CUDA VMM and Communication Layers__

    ---

    How virtual memory mappings, fabric handles, NCCL, NVSHMEM, and MoonEP fit into one system view.

    [:octicons-arrow-right-24: Read the note](CUDA_VMM_COMMUNICATION_LAYERS.md)

</div>

<div class="topic-intro" markdown>
<p class="section-kicker">BROWSE BY TOPIC</p>
<h2>Three threads, one systems view.</h2>
<p>The notes move between algorithms, kernel implementation, and system-level data movement—the three layers that usually have to be understood together.</p>
</div>

<div class="topic-grid" markdown>
  <div class="topic-card" markdown>
  <span class="topic-card__number">01</span>
  <h3>GPU Kernels</h3>
  <p>FHT butterfly networks, tensor-core trade-offs, block scaling, memory hierarchy, and launch geometry.</p>
  <a href="FAST_HADAMARD_TRANSFORM_GPU_OPTIMIZATION/">View kernel notes →</a>
  </div>

  <div class="topic-card" markdown>
  <span class="topic-card__number">02</span>
  <h3>Attention</h3>
  <p>DSA backward, CSA2, CAKE KDA, sparse selection, tensor shapes, and production optimization paths.</p>
  <a href="dsa-backward-formula-derivation-and-tensor-shapes/">View attention notes →</a>
  </div>

  <div class="topic-card" markdown>
  <span class="topic-card__number">03</span>
  <h3>Distributed Systems</h3>
  <p>CUDA VMM, GPU-initiated networking, expert-parallel communication, and zero-copy buffer layouts.</p>
  <a href="CUDA_VMM_COMMUNICATION_LAYERS/">View systems notes →</a>
  </div>
</div>

<p class="section-kicker latest-kicker">ALL NOTES (32 ARTICLES · <a href="archive/">ALPHABETICAL ARCHIVE →</a>)</p>

| Note | Topic | Focus |
| --- | --- | --- |
| [How TwoSum Recovers a Rounding Error](twosum.md) | Kernels | An FP32 number line and a runnable NumPy example show where the lost bits went |
| [KDA Precision and Feature Matrix: cuDNN SM90 vs. cuDNN SM100 vs. FLA](KDA_PRECISION_AND_FEATURE_MATRIX_SM90_SM100_FLA.md) | Attention | Side-by-side 16-dimension precision & feature matrix across cuDNN SM90 (+ #3255/#3270/#3345), cuDNN SM100 FROST (+ #1804/#3564/#3563/#3179/#3314), and FLA (`a59bc5df`), plus the remaining SM100 precision gaps |
| [NVFP4 F8_128x4 Pre-Swizzling in MegaMoE Forward and Backward](NVFP4_F8_128X4_PRESWIZZLING_IN_MEGAMOE.md) | Kernels | First-principles `F8_128x4` layout (`4B`, `Q0..Q3`, warp lanes `0..31`), why Blackwell TMA & `tcgen05.cp` TMEM wiring need `(E, rb, kb, 32, 4, 4)`, pre-swizzling `w1^T`/`w2^T` to skip per-backward 5D permutes, and vectorized inline scale stores |
| [Bounded Ring Buffers and VRAM Architecture in NVFP4 MegaMoE Training](NVFP4_MEGAMOE_RING_BUFFER_AND_VRAM_DESIGN.md) | Kernels | Whole-pipeline forward ring buffer (`70×–94×`, zero-ABA `retire[b]`, deadlock-free `R_min`), DeepSeek-V4.1 vs. Ling-3.2 tensor VRAM atlas, forward–backward dedup duality, and outer-window pure-`DENSE` `GroupedWgrad` (`-84%` WGrad, `-67%` peak on B300) |
| [Chasing a 31-vs-1 Megatron Hang Down to a 1-Bit mbarrier Phase ABA in cuDNN-FE Indexer Backward](MEGATRON_HANG_TO_CUDNN_INDEXER_BWD_MBARRIER_ABA.md) | Attention | Flight Recorder + per-stream CUDA kernel dumps, live `cuda-gdb` SASS/register forensics, `MBAR_DQ_DONE` phase ABA (PR #2557), 100 µs delay repro, and `ROW_FREE` generation mixing (PR #2559) |
| [Why FLA Needed TF32x3 for Context-Parallel KDA — While cuDNN-FE Survives BF16 at 1M Context](KDA_CP_TRANSITION_CHAIN_PRECISION_FLA_VS_CUDNN.md) | Attention | Multiplicative `M_chunk @ M` vs. split FP32 TMEM decay + BF16 rank-16 update, exact 1M-token GPU FP64 oracle, B300 1M benchmarks, and 15-point `beta` sweep |
| [Future-Token Leakage in KDA — And How Causal Anchors Solve It](KDA_FUTURE_TOKEN_LEAKAGE_CAUSAL_ANCHOR.md) | Attention | Why BF16 rounding breaks midpoint anchor cancellation, step-by-step IEEE-754 walkthrough, causal vs non-causal matrices, and FLA's worst-case constant anchor |
| [Why GDN Decay Splitting Breaks on KDA — And the Conservative Cross-Channel Fix](KDA_VS_GDN_DECAY_CROSS_CHANNEL_FIX.md) | Attention | Scalar vs per-channel gate commutativity, baton-relay counterexample, per-token `-300` operator-norm bound, and PRs #1286/#3314/#3345 |
| [Triangular Inverse in Linear Attention: FLA, cuDNN, and FlashKDA](KDA_TRIANGULAR_INVERSE_FLA_CUDNN_FLASHKDA.md) | Attention | Forward substitution, blockwise Schur complement, and Neumann squaring across 9 kernel paths, precision trade-offs, and correlated-key blow-up |
| [Scaling Packed KDA Context Parallelism on SM100: From Rank Summaries to 1.59×](SM100_KDA_CONTEXT_PARALLEL_AND_KERNEL_OPTIMIZATIONS.md) | Attention | Crossing-only hierarchical exchange, packed AllGather, 2-wave SM100 piece sizing, and 128b steep-decay fast scan |
| [Which Queries Should Cross a GPU Boundary?](CSA_CONTEXT_PARALLEL_SELECTION.md) | Attention | Causal work, long-document suffix routing, and measured CSA selection speedups |
| [What Does Megatron Gain by Interleaving Its Pipeline?](MEGATRON_VPP_1F1B.md) | Systems | Interleaved 1F1B virtual pipeline schedules, bubble reduction, and activation-memory trade-offs |
| [Mapping Tensor-Core Shape Efficiency on Blackwell and Hopper](BLACKWELL_HOPPER_MMA_SHAPE_MICROBENCHMARKS.md) | Kernels | BF16 tcgen05, weight-stationary reuse, WGMMA SS/RS, and shape-dependent SOL |
| [CUDA Graph Memory: Reuse, Retention, and Capture Granularity](CUDA_GRAPH_MEMORY_REUSE_AND_MEGATRON_OPTIMIZATIONS.md) | Systems | Graph-private memory pools, pointer lifetimes, and Megatron capture granularity |
| [DSpark Attention: From Flexible Masks to a 3.23× Speedup](DSPARK_ATTENTION_KERNEL_SELECTION_AND_OPTIMIZATION.md) | Attention | DSpark/DFlash mask geometry, five matched backends, interval predicates, and joint GQA backward |
| [Deterministic GPU Row Relays: Why Software Ordering Still Needs a Hardware Cluster](DETERMINISTIC_RELAY_ORDERING_AND_HARDWARE_CLUSTER_LIVENESS.md) | Kernels | Producer-consumer relay ordering vs. SM scheduling liveness on hardware clusters |
| [Deterministic DSA Backward: Private Shards, Cluster Relays, and Conflict Ranks](DSA_BACKWARD_DETERMINISM_PRIVATE_SHARDS_TO_CLUSTER_RELAYS.md) | Attention | How per-row writer ranks cut deterministic backward scratch from 288 GiB to 3 GiB at 1M KV |
| [cuDNN-FE Flex Attention vs FA4 Sparse Masks](CUDNN_FE_FLEX_ATTENTION_VS_FA4_SPARSE_MASK.md) | Attention | Interval-endpoint `MaskPlan` compilation vs. FA4 sparse-mask execution |
| [KDA Recompute Memory: FLA vs FROST](KDA_RECOMPUTE_MEMORY_FLA_VS_FROST.md) | Attention | Measured peaks, source-based memory accounting, and gradient-buffer lifetimes |
| [Co-Designing Sparse Attention Backward Around What the GPU Actually Pays For](DSA_BWD_ADAPTIVE_Q_CLUSTER_CODESIGN.md) | Attention | Adaptive query clustering to cut irregular KV gathers and `dKV` global atomics |
| [CUDA Graph Capture: Allowed and Unsafe Patterns](CUDA_GRAPH_CAPTURE_ALLOWED_AND_UNSAFE.md) | Systems | Capturable vs. dynamic control flow, host syncs, and graph-private allocator rules |
| [B200 Locality Domain Probe](B200_LOCALITY_DOMAIN_PROBE.md) | Kernels | Per-SM pointer chasing, topology classification, and domain-aware scheduling |
| [DeepSeek V4.1: CED and CSA2 Architecture Notes](DEEPSEEK_V41_CED_CSA2_ARCHITECTURE.md) | Attention | Causal encoding, compressed sparse attention, and cross-layer KV reuse |
| [CUDA VMM and GPU Communication Layers](CUDA_VMM_COMMUNICATION_LAYERS.md) | Systems | Virtual memory mappings, fabric handles, NCCL, NVSHMEM, and MoonEP |
| [MoonEP Public API Visual Guide](MOONEP_PUBLIC_API_VISUAL_GUIDE.md) | Systems | Buffer layouts and lifecycle |
| [Block-Scaled FP8 and FP4 Quantization](fp8-fp4-weight-quantization.md) | Kernels | Layout, transpose consistency, 1D vs. 2D scaling |
| [Adjacent-Query KV-Index Overlap](DSA_256K_QPAIR_KV_OVERLAP_OBSERVATIONS.md) | Attention | Measured locality at 256K context |
| [DSA Backward Formula and Tensor Shapes](dsa-backward-formula-derivation-and-tensor-shapes.md) | Attention | Forward-to-backward derivation and layout map |
| [Scaling K1 Parallelism for Small B × H](FLASHINFER_CAKE_KDA_SMALL_BH_K1_PARALLELISM.md) | Attention | Owner-helper scheduling and mailboxes |
| [CAKE KDA Prefill Highlights](FLASHINFER_CAKE_KDA_PREFILL_HIGHLIGHTS.md) | Attention | Numerical safety, SMEM reuse, ring buffers |
| [Engineering a Fast Hadamard Transform on Modern NVIDIA GPUs](FAST_HADAMARD_TRANSFORM_GPU_OPTIMIZATION.md) | Kernels | Butterfly factorization, hierarchical GPU communication, and CTA-dispatch amortization |
| [FlashInfer PR #4262 Core Optimizations](FLASHINFER_PR_4262_CORE_OPTIMIZATIONS.md) | Attention | End-to-end optimization summary |
