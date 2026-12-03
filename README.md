# 相同语言模型质量门槛下的序列打包成本

**梁家聪（Jiacong Liang） · 研究报告与软件复现包 v1.0.0 · 2026-12-03**

[终审报告](AUDIT.md) · [版本引用](CITATION.cff) · [许可范围](LICENSE-SCOPE.md) · [逐文件 SHA-256 清单](SHA256SUMS)

十个训练种子在一张 AMD Radeon 780M 上都达到了冻结的验证门槛。长尾骤增时，双成本调度用了 **0.0004013 卡时**，开发集选出的 NeMo 风格 BFD 基线用了 **0.0003668 卡时**。逐种子配对，双成本法多用 **9.44%**（95% 区间 **8.14% 至 10.74%**）。共同启动与各方法需要的校准分别计入。热态更新加验证的差值为 **−3.05 ms**（−19.44 至 +13.35 ms）。这一结果适用于本文的小模型、短序列和单次短任务。

## 论文与入口

| 内容 | 项目内文件 |
|---|---|
| 中文稿、英文稿 | [中文 PDF](paper/paper_zh.pdf) · [中文 TeX](paper/paper_zh.tex) · [英文 PDF](paper/paper_en.pdf) · [英文 TeX](paper/paper_en.tex) |
| IEEE 排版与数据驱动图表 | [共同公式及表格](paper/common.tex) · [按日志生成的数值](paper/generated/numbers.tex) · [共享 BibTeX](paper/references.bib) |
| 策略、训练及实验执行 | [七种调度方法](src/plans.py) · [分段 OpenCL 内核](src/model.cl) · [训练引擎](src/engine.py) · [运行器](src/experiment.py) |
| 决策和数据 | [预注册判据](config/preregistered.json) · [测试前的配置、代码及开发日志指纹](config/freeze.json) · [数据与许可说明](data/README.md) |
| 实验结果 | [逐方法结果和区间](results/methods.csv) · [逐种子结果](results/runs.csv) · [配对差值](results/paired_contrasts.csv) · [原版 NeMo 对照](results/reference_contrasts.csv) |
| 调度与学习机制 | [预测峰值与分配变化](results/mechanism.csv) · [换序消融](results/order_ablation.csv) · [学习曲线](results/learning_curves.csv) |
| 原始证据 | [逐步计时](logs/runs/) · [校准逐次记录](logs/calibration.json) · [开发日志](logs/pilot.jsonl) · [正式测试环境](logs/test_environment.json) · [参考实现逐步日志](logs/reference_runs.jsonl) |
| 正确性与证明 | [GPU/FP64 差分](logs/correctness.json) · [独立权重验证](logs/checkpoint_fp64.json) · [Lean 说明](proof/README.md) · [构建和证书记录](logs/lean-build.txt) |
| 第二次完整复现 | [空目录重训比对](results/independent_check.json) · [第二次原始日志](replays/independent/logs/runs/) · [第二次配对差值](replays/independent/results/paired_contrasts.csv) |
| 查新与可证伪判据 | [原始论文、仓库版本与研究边界](RELATED_WORK.md) |

## 最小复现

在本目录运行下列命令可从零重新训练，在新的带时间戳的 `replays/` 子目录留下校准、原始日志、统计表、权重与证明检查记录，并重新编译与原档数据对应的两版论文。归档实测数据用于重建原稿，新测量的数值单独保存在新目录的 `results/` 中。

```powershell
python run.py reproduce
```

若只想从归档原始日志重算论文统计、复核独立 FP64 权重验证和全部 Lean 证书，运行 `python run.py verify`。单独重编论文用 `python run.py paper`。逐页渲染和 PDF 文本、边距检查用 `python tools/check_pdfs.py`。从上一级目录执行时可直接调用 `python .\11-cost-aware-packing\run.py verify`。

### 环境

实验主机为 Windows 11 26200、Ryzen 7 8845HS、Radeon 780M。程序选用原生 AMD OpenCL 的 gfx1103 设备，而两个不同平台列出的同一显卡仅算一张物理卡。设备、驱动、编译启动、预分配缓冲区及依赖版本见 [训练环境](logs/environment.json)、[CPU](logs/host_cpu.json) 和 [显示适配器](logs/host_video.json)。算子使用 OpenCL C 2.0 和 FP32，训练不依赖 CUDA 或下载的模型。

全新环境使用 Python 3.13、支持 OpenCL 的真实 GPU、Lean 4.19.0 及 Tectonic 0.17.0。Lean 可由 elan 按项目锁定版本安装，或用环境变量 `LAKE` 指定可执行文件。本机可直接运行。其他机器可用以下命令准备 Python 环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-lock.txt
.\.venv\Scripts\python run.py reproduce
```

系统存在多个 OpenCL GPU 时， `PACKING_DEVICE` 可填设备或平台名的子串。中文稿在 Windows 使用宋体，回退配置为 Noto Serif/Sans CJK SC。Tectonic 第一次运行可能联网获取 IEEEtran 和 TeX Gyre Termes。独立 PDF 质检另需 Poppler 的 `pdftoppm`、PyMuPDF 及 Pillow。代码和权重使用 [MIT 许可](LICENSE)。上游数据和外部实现各自保留原许可。

## 如何读卡时

- **主指标**为一张物理卡运行至首个合格检查点的总预算。它加总共同启动和预热、该方法的一次校准、逐步更新与历次验证实测壁钟，再除以 3,600。共同启动实测一次并分摊到每个独立任务，区间以这次启动和拟合为条件。每四步检查一次，48 步封顶。所有种子均达标。
- **热态时间**只含更新与验证。以一张卡训练时，拟合得到的正系数使双成本和仅计词元给出相同排序与袋，一个直接部署的单副本实现可以跳过拟合。补充块仅向双成本法收取一次拟合费。原版 MFFD 和 Balanced Greedy Knapsack 的拟合费均为零；两个比较均与块内重跑的双成本法配对。
- **机制指标**用全部 48 步。有效目标吞吐是目标总数除以更新秒数。填充率是物理填充槽数除以物理槽总数。每一窗口的有效目标数是各段长度减一之和。p95 先在每个种子的 48 个步内取最长 rank 独立执行耗时的 95 分位，再跨种子取均值。CSV 中 `_lo/_hi` 是种子级双侧 95% t 区间。相对变化先在种子内计算。
- **四逻辑副本**依次在同一物理 GPU 上执行，得到独立的 rank 耗时。表 III 的理想并发投影用每步最长 rank 时间替换串行各 rank 之和，保留额外主机开销。论文中的四路结果没有计为多卡实测卡时。主实验共 430 条轨迹、20,640 步，另有 60 条补充轨迹、2,880 步。
- **证据边界**包括一套固定的 72 条验证文本、微型字符模型、至多 128 字符的上下文，以及一次共同校准。不同 GPU、并发通信、长上下文和下游任务尚待验证。论文给出四张 A100 的后续实验配置与 33 卡时上限，该预算尚未消耗。

[失败与删失记录](logs/failures.md) 说明了已修正的工具问题及训练结局。[PDF 校验](logs/pdf-inspection.json) 和[两版编号对照](logs/bilingual-numbering.json)记录编译结果。发布包内含两版同稿、论文源码、权重、运行日志和证明。论文及自制图表采用 CC BY 4.0。运行 `python tools/verify_release.py` 可核验原始版本清单，再运行 `python tools/review_quality.py` 可复查字符重合和去重后的达标步数。
