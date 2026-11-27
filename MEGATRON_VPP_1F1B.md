# Megatron 的虚拟流水线：少等两拍，要付出什么？

同一个模型、两张 GPU、四个 microbatch，普通流水线并行（PP）要 20 拍完成一步训练。把每张卡上的层拆成两个 chunk，虚拟流水线并行（VPP）只要 18 拍。两种调度都做了 32 GPU-拍的计算。省下的两拍从哪里来？为什么切得更细，训练时反而可能需要更多激活显存？

下面的图按 Megatron 的调度顺序推演。前两组时间轴使用相同的两张卡、四个 microbatch 和四组层 A、B、C、D。每组层的前向或反向各用一拍，通信耗时设为零。底部换成四卡，专门数第一次反向前仍在显存里的激活。点图可以放大。

[![Megatron 流水线总图：层组放置、普通和交错 1F1B、纯前向时间轴、首卡激活计数。](pictures/megatron-vpp-1f1b.png)](pictures/megatron-vpp-1f1b.png)

## 从第一个交接点理解 VPP

A、B、C、D 是模型里连续的四组层。任意一个 microbatch 都必须按这个顺序前向，因为 B 需要 A 的输出。普通 PP 把 AB 放在 rank 0，CD 放在 rank 1。rank 1 要等 A 和 B 都算完才能接手。使用两段 VPP 后，rank 0 持有 A 和 C，rank 1 持有 B 和 D。rank 0 算完 A 就能把激活交出去，趁 rank 1 算 B，自己转去算下一个 microbatch 的 A。

这就是 *interleaved* 的含义。沿着一个 microbatch 看，它两次经过同一个物理 rank；沿着一个 rank 看，它在不同 microbatch 的不同本地 chunk 之间切换。按 Transformer 层间边界划分即可。均匀切分时，层数需要能分给全部虚拟 stage；若某些层明显更重，Megatron 也支持显式指定布局。[Megatron 流水线布局文档](https://github.com/NVIDIA/Megatron-LM/blob/68447eeaae0b8b5300dc5e3ae8d91d8a0753fae6/docs/user-guide/features/pipeline_parallel_layout.md)

## 同样是 1F1B，为什么一个要 20 拍，一个只要 18 拍？

1F1B 描述一个 rank 进入稳态后的本地操作顺序：做一次前向，再做一次反向。两次操作可以属于不同 microbatch。读图时，先看一行，再跨行追同一个编号。以普通 PP 的 microbatch 0 为例：

1. 第 1–2 拍，rank 0 在 AB 上做 F0，把激活交给 rank 1。
2. 第 3–4 拍，rank 1 在 CD 上做 F0，同时 rank 0 已经在算 F1。
3. 第 5–6 拍，rank 1 在 CD 上做 B0。rank 0 已经做完 F1，还须等梯度返回。
4. 第 7–8 拍，rank 0 才能在 AB 上做 B0，随后释放相应激活。

因此 rank 0 的第一对稳态操作是 F1、B0。开头的 F0 是预热，结尾单独完成的 B3 是排空。开启 VPP 后，rank 0 的第一对稳态操作变成 A 上的 F2 和 C 上的 B0。两个 chunk 的工作交替安排，后段 rank 也更早拿到第一份激活。[Megatron 的预热与交错顺序](https://github.com/NVIDIA/Megatron-LM/blob/68447eeaae0b8b5300dc5e3ae8d91d8a0753fae6/megatron/core/pipeline_parallel/schedules.py#L878-L992)

把两行橙色斜线加起来，普通 PP 有 **8 个空闲 GPU-拍**，VPP 有 **4 个**。两张卡各运行一拍就提供两个 GPU-拍，因此少空等 4 个 GPU-拍，对应整步缩短 2 拍。在这个算例里，额外通信与调度只要在关键路径上多花 2 拍，理想收益就已经用完了。

## 只有前向时，区分有限批次和连续输入

同样四个 microbatch，去掉反向以后，普通 PP 在第 4、6、8、10 拍给出结果，VPP 在第 4、5、8、9 拍给出结果。第一份结果都在第 4 拍完成；VPP 让整批提前一拍排空。

如果上游持续供数，普通 PP 的 rank 0 做完第四个 microbatch 就可以接第五个。填充和排空只出现在这条长流水线的两端。各 stage 耗时均衡时，VPP 缩短单批排空的优势会被摊薄，而新增的跨卡传输仍发生在每个 microbatch 上。同步训练则有参数更新边界，每个 optimizer step 都会重新经历预热和排空。

## 每卡仍是八层权重，为什么会攒下十一份激活？

换到图底部的算例。物理 PP 深度为 4，每卡 8 个等大的层，每步 8 个 microbatch，调度分组大小为 4。开启 VPP 后，首卡把本地工作分成 C0、C1 两个各含 4 层的 chunk。只要分到每卡的参数量相同，常驻权重的字节数就相同。

训练激活要看另一本账：一次 chunk 前向会留下供对应反向使用的激活。同一个 microbatch 先后经过首卡的两个 chunk，就可能同时留下两份。第一次反向之前，首卡上的执行次序如下。

| 首卡完成的前向 | 新增激活份数 | 累计等待反向 |
|---|---:|---:|
| C0 处理 mb0–3 | 4 | 4 |
| C1 处理 mb0–3 | 4 | 8 |
| C0 处理 mb4–5，至此完成预热 | 2 | 10 |
| 进入 1F1B，C0 先处理 mb6 | 1 | **11** |

这时 C0 留着 7 份，C1 留着 4 份，涉及 7 个不同的 microbatch。随后首卡为 C1 的 mb0 做反向，存量回落到 10。作为对照，普通 PP 首卡做 3 次预热前向，再做 1 次稳态前向，第一次反向前共有 4 份完整的 8 层激活。

假设每层为每个 microbatch 保存同样多的字节，普通 PP 要保存 **4 × 8 = 32** 个单位，VPP 要保存 **11 × 4 = 44** 个单位。这组参数下，首卡保存的逐层激活增加 **37.5%**。这个比例只适用于这里数的激活项。改变 microbatch 数、调度分组、重计算策略或层的组成，整卡实际峰值都会随之变化。比如这个例子每步只有 4 个 microbatch 时，首卡总共只做 8 次 chunk 前向，两种调度最多都保存 32 个逐层激活单位。[Megatron 的训练激活显存估算](https://github.com/NVIDIA/Megatron-LM/blob/68447eeaae0b8b5300dc5e3ae8d91d8a0753fae6/megatron/training/theoretical_memory_usage.py#L310-L366)

## 哪些条件会吃掉这两拍收益？

- **跨卡流量和启动延迟。** 标准轮转布局里，物理 rank 数为 P，每卡有 V 个非空 chunk，每个 microbatch 的前向跨卡次数由 P−1 变为 P×V−1。图中的两卡例子从 1 次增至 3 次，前向和反向合计从 2 次增至 6 次。通信能否被覆盖，取决于 chunk 的计算时间和实际链路。跨节点尤其值得单独看。[Megatron 论文，交错调度与通信](https://arxiv.org/abs/2104.04473)
- **显存余量。** 训练时要同时容纳尚未反向的激活，以及异步收发用到的缓冲区。若因此必须缩小 microbatch 或增加重计算，这部分损失也要计入一步耗时。纯前向的 chunk 一旦完成，就可以释放供反向使用的那部分临时状态。[Megatron 的激活释放](https://github.com/NVIDIA/Megatron-LM/blob/68447eeaae0b8b5300dc5e3ae8d91d8a0753fae6/megatron/core/pipeline_parallel/schedules.py#L1468-L1486)
- **调度粒度和负载均衡。** 更短的 chunk 意味着更多次切换，以及更短的通信重叠窗口。Embedding、输出头和 MoE 层也可能让等层数的 chunk 耗时差别很大。Megatron 的交错调度还要求微批分组大小介于 PP 深度与总 microbatch 数之间，非空尾组至少能容纳一个 PP 深度。[Megatron 的分组约束](https://github.com/NVIDIA/Megatron-LM/blob/68447eeaae0b8b5300dc5e3ae8d91d8a0753fae6/megatron/core/pipeline_parallel/schedules.py#L1253-L1277)

判断一个训练配置是否值得开 VPP，可以固定模型、全局 batch、microbatch 大小和重计算策略，同时记录整步耗时、最吃紧 rank 的峰值显存，以及时间线上暴露出来的 P2P 等待。图里的 20 拍和 18 拍给出了这组假设下能省的时间；实机上能留下多少，要看新增收发和调度有多少落在关键路径上。
