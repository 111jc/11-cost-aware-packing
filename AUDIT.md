# 第 11 题科研终审 / Research audit

**梁家聪（Jiacong Liang） · v1.0.0 · 2026-12-03**

通过终审的主张适用于 Radeon 780M、冻结的字符级任务、单次校准计费和固定的验证门槛。计入校准，双成本法相对开发集选出的 NeMo 风格 BFD 平均多用 9.44% 的卡时，配对 95% 区间为 8.14% 至 10.74%。去重评价复现了十个种子的达标检查点。并发多卡卡时仍待实测。

The release contains two language editions of one author-issued research report. Its scoped finding is a cost increase for a short, single-GPU task with a charged calibration.

## 主张、证据与复查

| 摘要与正文主张 | 对照或假设 | 原始证据及复现 | 状态及终审修订 |
|---|---|---|---|
| 摘要、表 I–II、结论的达标预算 | 单卡长尾阶跃。每四步验证一次，首个不高于 3.10 nats/目标的检查点为达标点，至第 48 步。同种子共享初值、训练窗口和评价。 | [冻结判据](config/preregistered.json) · [冻结散列](config/freeze.json) · [逐步日志](logs/runs/) · 重跑 run.py verify、tools/review_quality.py | 通过。NeMo 风格 366.8、双成本 401.3，单位为百万分之一卡时。绝对配对差 +34.54（29.99 至 39.10），相对差 +9.44%（8.14% 至 10.74%）。430 条主轨迹均达标。区分保持原窗口的方法与换序消融，后者有一个种子的首次达标步不同。 |
| 热态、校准与统计判据 | 共同启动 924.8 ms 加预热 4.5 ms。双成本与简化 DynaPipe 每个独立任务另外计入原始校准 127.4 ms。以相同种子的基线卡时为相对差分母，逐个种子计算后取平均。 | [校准计时](logs/calibration.json) · [共同启动](logs/environment.json) · [独立配对复算](audit/leakage-and-cost.json) · [配对区间](results/paired_contrasts.csv) | 通过。热态差 −3.05 ms（−19.44 至 +13.35 ms）。最终 NLL 的配对差上界 3.63e−9 nat，满足本地冻结的 0.01 nat 非劣界；5% 节省判据落空。95% 区间为种子级双侧 t 区间，以当批启动、拟合和语料为条件。次要对照和学习曲线区间用于描述。预先冻结记录为本地散列。 |
| 数据、表 I 的公平性与防泄漏 | 各方法共享 24 样本窗口，两个域各 12 个。按源文件切分，训练放回抽样。原评价为 72 段、5,531 个监督目标。 | [数据与许可](data/README.md) · [来源散列](data/documents.json) · [窗口记录](data/windows/) · [全长字符重合检查](audit/leakage-and-cost.json) · [独立检查点](audit/quality-replay.csv) | 修订后通过。4 段完整出现在正式训练来源，其中 2 段与实际抽样完全相同。另有 1 段见于开发训练来源。以独立 NumPy FP64 分段前后向、相同 Adam 和初值重训，120 个主条件检查点对 GPU NLL 最大偏差为 1.674e−7。去掉正式训练重合后余 68 段、5,253 目标；同时去掉开发训练重合后余 67 段、5,243 目标。两种过滤均复现全部十个达标步。卡时仍取原 72 段评估时钟，过滤用于检验达标步的敏感性。部分文本或语义重合仍可能存在。 |
| 基线公平性、最快实测基线及补充复运行 | 各方案共享样本、容量、内核与优化器。开发集 NeMo 风格 BFD 在第 24 步的累计更新加必要校准耗时最短。补充块直接调用两个 NVIDIA 原版组件。 | [开发日志](logs/pilot.jsonl) · [调度实现](src/plans.py) · [原版基线脚本](tools/reference_run.py) · [补充时序](logs/reference_runs.jsonl) · [补充对照](results/reference_contrasts.csv) | 通过。初次主条件仅计词元法实测均值最低。双成本法相对原版 MFFD 和均衡贪心多用 9.09% 和 8.91%。README 已更正计费，补充块仅双成本法支付拟合费。单副本的双成本法和仅计词元法给出相同的袋，单副本可以省去拟合。 |
| 四路负载、表 III 和系数诊断 | 四逻辑 rank 在一张卡上串行执行。投影用最长 rank 耗时取代实测串行各 rank 耗时之和，保留其余主机耗时。 | [逐步 rank 计时](logs/runs/) · [机制表](results/mechanism.csv) · [配对区间](results/paired_contrasts.csv) · [五种留出形状](logs/calibration.json) | 通过。相对仅计词元法，97.1% 的窗口改变了四路分配，预测峰值平均变化 −0.65%，实测最长 rank 的 p95 差 −0.36 ms（−1.35 至 +0.64）。初次留出误差中位数 22.8%，最大 43.8%。终审再校准的二次项为零，两版均披露系数在本机上的波动。实际多卡训练耗时仍待实测。 |
| 学习轨迹与归一化 | 监督字符共享全局分母，紧凑及填充方案均屏蔽段末和填充标签。换序在每次验证前保持样本及其次数。 | [模型差分](logs/correctness.json) · [学习曲线](results/learning_curves.csv) · [换序消融](results/order_ablation.csv) · [模型实现](src/model.cl) · [权重独立评价](logs/checkpoint_fp64.json) | 通过。保持窗口时，各方法对原生双成本的最大验证 NLL 差 1.71e−8。换序最大单种子检查点差 0.0185 nat。种子 101 的 12 个检查点复现，最终权重 SHA-256 一致。图 1 两版用同一统计输入。 |
| 分配、容量与可见性 | 证书通过验证，出现项属于同一窗口。每段连续且不交叠，查询处于段内。 | [Lean 源码](proof/Packing.lean) · [证明对应关系](proof/README.md) · [干净构建与反例](audit/clean-run/logs/lean-build.txt) · [公理输出](audit/clean-run/logs/lean-axioms.txt) | 通过。Lean 4.19.0 无外部依赖，lake build 和 lake env lean Axioms.lean 通过。七命题只用 Lean 内建公理。源码无 sorry、admit 或自设未证公理。接受 20,640 个主和 2,880 个补充布局，拒绝 5 个坏证书。浮点值及梯度有独立实测。 |
| 引用、创新与适用范围 | 核对 NeMo RL、DynaPipe、ODC、veRL、HBP、Pythia、DDP 和 CPython 一手材料。 | [逐项查新](RELATED_WORK.md) · [版本与提交](data/source_versions.json) · [共同文献库](paper/references.bib) | 通过。贡献是固定质量门槛下显式计费的实证比较及负结果。双项代理和先分配后打包均有先例，ODC 与 DynaPipe 各自只移植调度组件。原版 NVIDIA 代码使用固定提交及 SHA-256。 |
| 双语终稿及发布信息 | IEEEtran conference 与 IEEEtran BibTeX。独立研究报告，作者梁家聪。 | [公共公式和表格](paper/common.tex) · [统计数值](paper/generated/numbers.tex) · [逐页复核](logs/pdf-review.json) · [编号和引用](logs/bilingual-numbering.json) · [许可](LICENSE-SCOPE.md) · [CFF](CITATION.cff) | 通过。两版的主要数字、图表、公式、引用顺序和定理假设一致。修正了英文版对每域文件数的表述，披露了用户和 Codex 的实际分工。CFF 通过 1.2.0 schema 验证，软件题名、版本和作者与平台元数据一致。 |

## 干净环境

2026-12-03 从旧交付 ZIP 校验解包，建立无用户 site-packages 的 Python 3.13.13 环境，安装 [17 个固定版本](requirements-lock.txt)，禁用 OpenCL 磁盘编译缓存，执行 python run.py reproduce --out <empty-directory>。[干净重跑记录](audit/clean-run/)包括校准、原始训练和 Lean 构建。重训范围含三种负载、十个种子、两个逻辑 rank 数设置下的七种策略、换序消融和两种 NVIDIA 原版组件。

主对照成本增加 14.27%（9.72% 至 18.81%），热态差 −4.84 ms（−259.89 至 +250.20 ms）。此前的第一次全流程重跑为 +9.27%（9.00% 至 9.53%）。三批计时和校准参数均有波动，原始批为论文主结果。此复核检验的是同一台集成 GPU 的短窗口实验。跨设备、并发训练和下游评测仍待验证。

正式版用 python run.py verify 重算原始时钟与验证 NLL，随后用 python run.py paper 从同一数值源编译两版。公开版剔除了无关虚拟显示器条目、编译器主机路径和进程句柄，保留警告摘要。发布树使用 [逐文件 SHA-256](SHA256SUMS)。平台签发的 DOI 对应该版本的软件与证据包。
