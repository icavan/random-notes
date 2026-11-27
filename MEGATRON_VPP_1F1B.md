# What does Megatron gain by interleaving its pipeline?

Take one model, two GPUs, and four microbatches. In the example below, ordinary pipeline parallelism (PP) takes 20 ticks to finish a training step. Split each GPU’s layers into two chunks and use Megatron’s virtual pipeline parallelism (VPP), and the step finishes in 18 ticks. Both schedules do 32 GPU-ticks of computation. Where do those two ticks go, and why can smaller chunks require *more* activation memory?

The figure follows Megatron’s scheduling order. The training and forward-only timelines use the same four consecutive layer groups, A through D. A forward or backward pass through one group takes one tick, and transfers take zero time. The bottom panel uses a separate four-GPU example to count the activations still live when rank 0 starts its first backward pass. Select the figure to enlarge it.

[![Megatron pipeline schedules showing layer placement, ordinary and interleaved 1F1B, forward-only execution, and the activation sets held by rank 0.](pictures/megatron-vpp-1f1b.png)](pictures/megatron-vpp-1f1b.png)

## Follow the first activation across GPUs

Every microbatch visits A, B, C, and D in order because each group consumes the previous group’s output. With ordinary PP, rank 0 owns A and B, and rank 1 owns C and D. Rank 1 waits for rank 0 to finish both A and B. With two virtual chunks per GPU, rank 0 owns A and C, and rank 1 owns B and D. Rank 0 can hand off the activation as soon as A finishes. While rank 1 runs B, rank 0 can start A for the next microbatch.

This is what *interleaved* means. Follow one microbatch and it visits each physical rank twice. Follow one rank and it switches between local chunks that process different microbatches. Transformer layer boundaries provide natural split points. A uniform partition requires the layers to divide evenly across the virtual stages. Megatron also supports explicit layouts when some layers are more expensive than others. [Megatron pipeline layout guide](https://github.com/NVIDIA/Megatron-LM/blob/68447eeaae0b8b5300dc5e3ae8d91d8a0753fae6/docs/user-guide/features/pipeline_parallel_layout.md)

## How two 1F1B schedules finish two ticks apart

One forward, one backward (1F1B) describes the order of operations on a single rank in steady state. The rank runs a forward pass, then a backward pass. Those passes can belong to different microbatches. In the figure, F0 and B0 are the forward and backward passes for microbatch 0. Trace that microbatch across both ranks under ordinary PP:

1. **Ticks 1–2.** Rank 0 runs F0 on AB and sends the activation to rank 1.
2. **Ticks 3–4.** Rank 1 runs F0 on CD while rank 0 runs F1 on AB.
3. **Ticks 5–6.** Rank 1 runs B0 on CD. Rank 0 has finished F1 and waits for the gradient.
4. **Ticks 7–8.** Rank 0 receives the gradient, runs B0 on AB, and can release the corresponding saved activations.

Rank 0’s first steady-state pair is therefore F1 followed by B0. Its initial F0 warms up the pipeline, and its final B3 drains it. With VPP, rank 0’s first steady-state pair is F2 on A followed by B0 on C. The pair spans two local chunks, and the downstream rank receives its first activation earlier. [Megatron warmup and interleaved scheduling order](https://github.com/NVIDIA/Megatron-LM/blob/68447eeaae0b8b5300dc5e3ae8d91d8a0753fae6/megatron/core/pipeline_parallel/schedules.py#L878-L992)

Count the orange hatched cells across both ranks. Ordinary PP has **8 idle GPU-ticks** and VPP has **4**. Each elapsed tick accounts for two GPU-ticks on this machine, so removing four idle GPU-ticks shortens the step by two ticks. Two extra ticks of communication or scheduling on the critical path would consume the entire gain.

## Forward only: a finite batch and a continuous stream

Drop the backward passes and keep the same four microbatches. Ordinary PP produces outputs at ticks 4, 6, 8, and 10. VPP produces them at ticks 4, 5, 8, and 9. Both deliver the first result at tick 4. VPP drains the batch one tick earlier.

With a continuous supply of work, rank 0 can start the fifth microbatch as soon as it finishes its part of the fourth. The long pipeline fills once and drains once. When stages have similar compute times, the saving at the ends is spread over many microbatches, while each microbatch still incurs the extra transfers. Synchronous training has a parameter update boundary, so warmup and cooldown recur at every optimizer step.

## How eight layers of weights can leave eleven activation sets in memory

The bottom panel uses four physical pipeline ranks, eight equal-sized layers per rank, eight microbatches per step, and a scheduling group size of four. With VPP, rank 0 owns two four-layer chunks, C0 and C1. At the same precision, equal parameter counts per GPU give the same resident weight footprint.

Saved activations depend on which forward passes are still waiting for backward. A forward pass saves one set of activations for its chunk and microbatch. When a microbatch has visited both local chunks, rank 0 can hold two sets for that microbatch. Here is the count just before rank 0’s first backward pass.

| Forward work completed on rank 0 | Sets added | Sets waiting for backward |
|---|---:|---:|
| C0 processes microbatches 0–3 | 4 | 4 |
| C1 processes microbatches 0–3 | 4 | 8 |
| C0 processes microbatches 4–5, completing warmup | 2 | 10 |
| C0 processes microbatch 6, the forward half of the first 1F1B pair | 1 | **11** |

C0 now holds seven sets and C1 holds four, across seven distinct microbatches. Rank 0 next runs backward on C1 for microbatch 0, bringing the count down to ten. Under ordinary PP, rank 0 runs three warmup forwards and one steady-state forward before its first backward. That leaves four sets, each covering all eight local layers.

Assume every layer saves the same number of bytes per microbatch. Ordinary PP then holds **4 × 8 = 32** layer-activation units, and VPP holds **11 × 4 = 44**. That is **37.5% more saved layer activations** on rank 0 in this example. The GPU’s peak memory also depends on microbatch count, grouping, recomputation policy, and layer composition. For example, with only four microbatches per step, rank 0 has just eight chunk forwards to run under VPP. Both schedules then hold at most 32 layer-activation units. [Megatron training activation memory estimate](https://github.com/NVIDIA/Megatron-LM/blob/68447eeaae0b8b5300dc5e3ae8d91d8a0753fae6/megatron/training/theoretical_memory_usage.py#L310-L366)

## What can consume the two-tick saving?

- **Traffic and transfer latency.** In a standard round-robin layout with P physical pipeline ranks and V nonempty chunks per rank, the number of cross-GPU handoffs per forward pass rises from P − 1 to P × V − 1. In the two-GPU example, that takes one forward transfer to three, or two transfers to six for forward and backward combined. How much communication overlaps compute depends on chunk duration and link speed, particularly across nodes. [Megatron paper on interleaved scheduling and communication](https://arxiv.org/abs/2104.04473)
- **Memory headroom.** Training must accommodate both saved activations and buffers for asynchronous sends and receives. If the extra pressure forces a smaller microbatch or more recomputation, include that cost in step time. A forward-only chunk can release the temporary state that training would retain for backward. [Megatron activation release logic](https://github.com/NVIDIA/Megatron-LM/blob/68447eeaae0b8b5300dc5e3ae8d91d8a0753fae6/megatron/core/pipeline_parallel/schedules.py#L1468-L1486)
- **Chunk size and load balance.** Smaller chunks mean more scheduling calls and less computation to overlap each transfer. Embeddings, the output head, and mixture-of-experts layers can give chunks with equal layer counts very different runtimes. Megatron also requires the microbatch group size to lie between the physical pipeline depth and the total microbatch count. Any nonempty final group must contain at least as many microbatches as there are physical pipeline ranks. [Megatron grouping constraints](https://github.com/NVIDIA/Megatron-LM/blob/68447eeaae0b8b5300dc5e3ae8d91d8a0753fae6/megatron/core/pipeline_parallel/schedules.py#L1253-L1277)

To compare the schedules on hardware, hold the model, global batch size, microbatch size, and recomputation policy fixed. Measure the full training step, peak memory on the most constrained rank, and the time spent waiting for point-to-point transfers on the critical path. The 20-tick and 18-tick schedules show how much idle time this example can recover. Those measurements tell you how much of the saving survives on your system.
