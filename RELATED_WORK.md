# 查新与可证伪对照

核对日期为 2026-12-02。从题目给出的 NeMo RL、DynaPipe、PyTorch DDP 和 Pythia 出发，追踪了直接处理数据并行负载的 ODC、其依赖的 veRL 实现，以及长上下文分层打包工作。这里的实验问题是一个小型设备上的达标预算问题。已有文献已给出先跨设备分配再本地装包的流程，也已使用长度线性项和二次项。本文没有把这两点作为新算法声明。

| 已有工作做了什么 | 本题改变或控制了什么 | 什么结果会推翻对应主张 |
|---|---|---|
| NeMo RL 实现 MFFD、平衡贪心背包等策略，按 token 预算减少填充与动态批开销。[设计文档](https://docs.nvidia.com/nemo/rl/latest/design-docs/sequence-packing-and-dynamic-batching.html) | 在同一已冻结窗口比较密度基线和本地拟合调度。预注册的 NeMo 风格 BFD 是独立实现。补充块单独调用固定版本的官方 MFFD、Balanced Greedy。 | 加入一次独立任务的拟合费后，相对开发集最快基线的卡时差若无法跨过预定 5% 节省界限，便不能声称有实用节省。 |
| DynaPipe 联合考虑样本微批、剖析成本和流水线计划。[EuroSys 2024 论文](https://i.cs.hku.hk/~cwu/papers/cyjiang-eurosys24.pdf) | 给简化版与本法同一套实测系数和校准预算。简化版先 FFD 装袋，再按袋成本分 rank。本法先按样本成本分 rank。 | 如果先分 rank 导致更多袋或更长的实测瓶颈，其成本优势便不能由更低的预测工作量推出。 |
| ODC 的 LB-Mini 对 SFT 批次按成本做多路差分，随后独立装微批并验容量，同时配有按需通信。veRL 已有线性加二次的相对工作量估计。[ICLR 2026，附录 C](https://openreview.net/pdf?id=iIEEgI6WsF) · [veRL 实现](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/utils/seqlen_balancing.py) | ODC 调度适配保留两级差分与本地容量搜索，采用 veRL 的固定系数及本地确定性平局规则。本法采用小设备拟合、贪心分配和本地首次适配。两者共享模型、窗口和容量，均无 ODC 通信层。 | 仅计词元或固定代理已能达到同等时间与质量，或改善仅存在于拟合器的自身预测时，本机证据不足以支持额外校准。 |
| HBP 对长短样本分组、做注意力均衡并切换序列并行度；Zeppelin 联合处理长上下文数据并行中的算子和通信负载。[NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/410bbba8388369d8bb5875544d1d4428-Abstract-Conference.html) · [EuroSys 2026 作者论文](https://spcl.inf.ethz.ch/Publications/.pdf/2025_chang_zeppelin.pdf) | 本题固定并行模式和上下文预算，在一次优化器更新内重排。长尾阶跃和自然文本长度分开跑，没有复现这些完整集群系统。 | 若优势依赖跨节点分片、通信或更长上下文，小模型单卡实验无法支持相应的扩展主张。 |
| Pythia 固定数据顺序并保留训练轨迹，DDP 在真实进程间同步梯度。[Pythia v2](https://arxiv.org/abs/2304.01373v2) · [PyTorch 2.9 设计说明](https://docs.pytorch.org/docs/2.9/notes/ddp.html) | 各方法共享每步窗口与归一化分母，再另外交换相邻完整窗口观察路径。四路回放只估算局部工作与理想并发关键时间。 | 若目标数、域配额、全局归一化或按窗口的质量非劣不成立，便不能把卡时差归因于调度。 |

## 论文版本与可追溯实现

- NVIDIA NeMo RL 使用提交 `f24e44a7dcac984525e615a9381793804ddeb909` 的设计文档及算法文件。补充实验把官方单文件原样保存并校验 SHA-256，调用两种公开打包器的 pack 方法。四个逻辑 rank 条件仅在原版装袋之后以词元负载分配袋。[固定代码](https://github.com/NVIDIA-NeMo/RL/blob/f24e44a7dcac984525e615a9381793804ddeb909/nemo_rl/data/packing/algorithms.py)
- Jiang 等以 EuroSys 2024 定稿为准，预印本 arXiv:2311.10418v1，作者仓库提交 `d8666ad4e112d0241cb7fc025ce9bea72c32b924`。论文对照标作 DynaPipe-lite，未将其等同于原论文的多阶段流水线。[作者代码](https://github.com/awslabs/optimizing-multitask-training-through-dynamic-pipelines/tree/d8666ad4e112d0241cb7fc025ce9bea72c32b924)
- Wan 等以 ICLR 2026 论文附录 C 的 SFT/LB-Mini 为依据，预印本 arXiv:2601.19362v1，作者仓库提交 `13cfbd35c53824b34cef126ee15bce7167debd3e`。veRL 代码固定在 `769b3e600203af5257caad7b7cdb4588b75e4e2e`。本文保留该工作量公式中的 24576，报告这种大模型标定迁移至微型模型的限制。[ODC 作者仓库](https://github.com/sail-sg/odc/tree/13cfbd35c53824b34cef126ee15bce7167debd3e)
- Yao 等采用 NeurIPS 2025 会议版，作者 HBP 仓库提交 `055f9855c0174b2cfd06a2dfbd45bba727cc3b39`。Zeppelin 采用 EuroSys 2026 会议论文，未将其实现纳入运行基线。[HBP 作者仓库](https://github.com/ModelTC/HBP/tree/055f9855c0174b2cfd06a2dfbd45bba727cc3b39) · [Zeppelin 作者出版页](https://spcl.inf.ethz.ch/Publications/index.php?pub=577)
- Pythia 采用 arXiv:2304.01373v2 / ICML 2023；PyTorch 采用 2.9 文档与 v2.9.0 提交。两者用于实验设计和系统边界，没有加载对应权重或框架。[Pythia 固定仓库](https://github.com/EleutherAI/pythia/tree/a19eecb807ec2c79a39ebf18108816e6ffffc1d5) · [PyTorch 固定仓库](https://github.com/pytorch/pytorch/tree/0fabc3ba44823f257e70ce397d989c8de5e362c1)

固定的仓库、提交、检索信息及 CPython 数据提交一并记录在 [source_versions.json](data/source_versions.json)。在核对的这些材料中，未找到相同单卡后端、相同质量门槛及相同一次性校准收费口径的已发表对照。本文的负结果只适用于已执行的资源区间。
