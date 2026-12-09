# Which Queries Should Cross a GPU Boundary?

An early query and a late query take the same number of bytes to send to another GPU. They can take very different amounts of time to process. In compressed sparse attention (CSA), the indexer picks the highest-scoring pooled key blocks visible to each query. Late in a long document, a query may have thousands more blocks to score than one near the start. Split a packed batch evenly by token count and one GPU can still keep the others waiting.

NVIDIA cuDNN Frontend PR #3319 uses that asymmetry to plan context-parallel (CP) selection. On eight B300 GPUs, moving only long-document suffixes beat both fixed layouts on two million-token packs. The more interesting comparison is with the *faster* fixed layout, zigzag. The adaptive plan ran selection **1.12× faster** when the two long documents came first and **1.32× faster** when four long documents were interleaved with short ones. [PR and measurements](https://github.com/NVIDIA/cudnn-frontend/pull/3319)

![A 64-query document starts on rank 7. Zigzag cuts it into 16 pieces of four rows and assigns mirrored pairs to eight ranks. Only pieces 7 and 8 stay, so 56 rows leave. Auto keeps all 64 there and assigns rank 7 a 34,336-row suffix from rank 1. The table sums the long- and short-document moves across the pack.](pictures/csa-cp-causal-selection.png)

## Fixed zigzag and auto on the same pack

Follow the **last 64-token document** in the long-first benchmark. All 64 of its queries start on rank 7. Fixed zigzag divides *each document* into twice as many pieces as there are ranks and pairs the pieces from opposite ends. With eight ranks, this document yields 16 pieces of four tokens each. Rank 0 gets pieces 0 and 15, rank 1 gets 1 and 14, and so on. Rank 7 keeps pieces 7 and 8. **Eight queries stay on their source rank and 56 travel to other ranks.** This rule pairs cheap early queries with expensive late queries even when the document is short. [Fixed zigzag implementation](https://github.com/NVIDIA/cudnn-frontend/blob/af5a9cd2d2b84e9f76bd8b81f0b605a11cf874e9/python/cudnn/csa/selection_cp/_planner.py)

On the same input, `auto` chose its **long-tail** candidate. It starts with the work already assigned to each rank across the *whole pack*. An overloaded rank gives up a block-aligned suffix of a long fragment. The cut depends on how much excess work the sender has and how much work and how many rows the receiver can take. Under that assignment, **all 64 queries of our short document stay on rank 7**. The rows that change hands come from the two 262,144-token documents. [Adaptive layout implementation](https://github.com/NVIDIA/cudnn-frontend/blob/af5a9cd2d2b84e9f76bd8b81f0b605a11cf874e9/python/cudnn/csa/selection_cp/_heuristic.py)

Look at what **enters** rank 7 under long-tail. Rank 1 owns the second half of the first long document. Its final query, at position 262,143, can score 65,536 complete blocks. The final query of our short document can score only 16. The planner counts these visible blocks from the document boundaries. It assigns rank 7 the long document’s final 34,336 queries (positions 227,808 through 262,143). Rank 7 keeps the short document and still relieves rank 1 of a substantial part of its scoring work.

We can account for the whole pack from those same assignments:

- **Fixed zigzag.** Across the two long documents, 458,752 of 524,288 rows change rank. Across the 510 short documents, 458,608 of 524,288 change rank. The 56 rows traced above are part of that second count. The short documents have different lengths and source positions, so each contributes its own count.
- **Auto, long-tail.** Four cross-rank transfers account for every moved row. Rank 1 sends 40,140 rows to rank 4 and 34,336 to rank 7. Rank 3 sends 34,060 to rank 5 and 40,056 to rank 6. Those four counts sum to 148,592. All four transfers come from the two long documents.

| Across the full 1,048,576-token pack | Fixed zigzag | Auto, long-tail |
| --- | ---: | ---: |
| Long-document queries sent to another rank | 458,752 | 148,592 |
| Short-document queries sent to another rank | 458,608 | 0 |
| **Total query rows sent to another rank** | **917,360** | **148,592** |
| **Measured selection forward on B300 CP8** | **42.172 ms** | **37.488 ms** |

The row counts come from replaying the published host layouts and counting each query once when its selection rank differs from its source rank. The last row comes from the PR’s GPU benchmark. Both layouts send the same payload for each migrated query and restore its IDs and scores to the same source row. The long-tail layout moved 84% fewer query rows and ran selection **1.12×** faster in this case. On a single 524,288-token document, auto chose fixed zigzag itself. There the two plans had identical routing and execution windows. [Pack definitions, GPU timings and matched-layout control](https://github.com/NVIDIA/cudnn-frontend/pull/3319)

## What one query costs

The caller supplies one pooled indexer key per four-token block. At zero-based position `p` inside a document, the number of complete visible blocks is `floor((p + 1) / 4)`. Take two queries from positions 7 and 23 in the same document. Both have the same shape. One can score two complete blocks and the other can score six. The count starts over at each document boundary. If a rank receives a fragment beginning at position 8, its first query already sees blocks 0 and 1.

Now consider the bytes exchanged for one migrated row in the benchmark. The outbound BF16 query occupies 64 heads × 128 elements × 2 bytes, plus 64 BF16 weights. Returning 512 pairs, each with an INT32 ID and an FP32 score, adds 4,096 bytes. The total is **20,608 bytes per row** at either position, before local staging and protocol overhead. Late queries therefore offer more compute relief per byte moved. [Indexer and routing implementation](https://github.com/NVIDIA/cudnn-frontend/tree/af5a9cd2d2b84e9f76bd8b81f0b605a11cf874e9/python/cudnn/csa/selection_cp)

## How the planner spends those bytes

The planner starts with contiguous ownership. For each rank it sums the visible block counts and adds a per-query term for Top-K. The mean rank load gives a lower bound on the busiest rank after perfect balancing. If that bound is already at least 90% of the current peak, the planner keeps the original layout. There is too little work to save even before charging for an exchange.

When the imbalance is large enough, the planner considers pairing heavy and light ranks. A mixed pack offers a more selective move. An overloaded rank can give up a block-aligned suffix of a long document, sized to fit both the receiver’s work deficit and its remaining row capacity. Short-document queries keep their source ownership under this layout. For a single sufficiently long document, canonical zigzag can be attractive because pairing early and late queries balances causal work across the whole group.

The candidates compete on peak compute plus a routing cost that accounts for bytes, staging, peer startups and traffic crossing a communication domain. The caller can identify ranks sharing a fast interconnect. A move must clear a 10% modeled improvement over contiguous, and a cross-domain move must also improve on the best admitted local choice by more than 5%. The reported candidate costs use contiguous as 1.0. They are dimensionless, so a score of 0.8 does not predict a 20% reduction in milliseconds. [Planner decision rule](https://github.com/NVIDIA/cudnn-frontend/blob/af5a9cd2d2b84e9f76bd8b81f0b605a11cf874e9/benchmark/csa/selection_cp_planner.md#decision-rule)

## Why the query owner still matters

The PR proposes two Python entry points. The caller pools and gathers indexer keys in original document order. Then it prepares one plan outside the layer loop and passes each layer’s fresh activations to the selector.

```python
import torch
from cudnn.ops import dsa

plan = dsa.prepare_selection_cp(
    global_cu_seqlens_cpu, group=cp_group, policy="auto",
    rank_domain_ids=rank_domain_ids, device=device,
)
workspace = torch.empty(plan.workspace_bytes, dtype=torch.uint8, device=device)

# Inside each layer, after gathering that layer's pooled indexer keys
block_ids, scores = dsa.selection_cp_forward(
    local_qi, global_kbar, local_weights, plan=plan, workspace=workspace,
)
```

Selection can run on another rank, but the IDs and scores return in the query owner’s original row order. IDs are relative to the original document. That lets sparse attention and the indexer loss consume the same selections regardless of which rank scored them. Each layer can retain its results while the next reuses the scratch buffer. The training example uses uncompressed main-attention KV and explicit backward operators. [Selection API](https://github.com/NVIDIA/cudnn-frontend/blob/af5a9cd2d2b84e9f76bd8b81f0b605a11cf874e9/python/cudnn/csa/selection_cp/__init__.py) · [Training example](https://github.com/NVIDIA/cudnn-frontend/blob/af5a9cd2d2b84e9f76bd8b81f0b605a11cf874e9/benchmark/csa/selection_cp_training.py)

## Where the speedup shows up

Both mixed packs contained 512 documents and 1,048,576 tokens. Each entry below is a warmed selection-forward median in milliseconds. Each observation uses the slowest of eight ranks. Pooling, the key gather and plan preparation sit outside this timer. [Benchmark setup and pack definitions](https://github.com/NVIDIA/cudnn-frontend/pull/3319)

| Document order | Contiguous | Zigzag | Auto, long suffixes | Speedup over zigzag |
| --- | ---: | ---: | ---: | ---: |
| Two 262,144-token documents first | 95.723 ms | 42.172 ms | 37.488 ms | 1.12× |
| Four 131,072-token documents interleaved | 29.331 ms | 27.132 ms | 20.620 ms | 1.32× |

The four-layer forward/backward example measures a different scope. On one 196,608-token document, auto chose rank pairing. The four layers took **259.45 ms**, compared with **287.75 ms** for contiguous and **262.71 ms** for zigzag. Host planning took **0.441 ms**. Full preparation, including device metadata and workspace allocation, took **1.128 ms**, or about **0.43%** of one preparation plus the four-layer run. The plan can also serve another microbatch with the same document cuts, rank order and configuration, even when its token contents change. [Four-layer results and reuse](https://github.com/NVIDIA/cudnn-frontend/pull/3319)

A useful control was to let auto pick exactly the same layout as a fixed policy. Three initial comparisons showed a 3–6% gap. Across 20 order-balanced rounds per case, the P50 latency differences were +0.22%, −0.06% and −0.31%. That narrows the performance claim to where the implementation actually changes the work assignment. The GPU measurements cover one B300 node. CP32 and CP64 have host-side layout and routing checks; the crossover on multi-node B200 or GB200 systems remains an open measurement. [Paired timings and larger-group coverage](https://github.com/NVIDIA/cudnn-frontend/blob/af5a9cd2d2b84e9f76bd8b81f0b605a11cf874e9/benchmark/csa/selection_cp_planner.md#paired-timing-of-identical-layouts)
