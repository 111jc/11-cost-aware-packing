# 证书与内核索引

项目只依赖 Lean 标准库，版本锁定为 `leanprover/lean4:v4.19.0`。在本目录运行 `lake build` 和 `lake env lean Axioms.lean`，或在上一级运行 `python run.py proof`。后者还把所有归档布局送入已编译的可执行检查器，并运行五个应被拒绝的反例。

| 命题 | 真实实现与假设 | 执行对照 |
|---|---|---|
| accepted_in_range、accepted_exactly_once | 全局窗口以 0 至 n−1 标记每个出现项。将所有 rank 中的袋展开，由检查器验证每个所需 ID 的出现次数以及外来 ID。不同位置的相同文本是两个出现项。 | 调度器同时用 Counter 核验。审计重建每个窗口的 ID、域及目标。 |
| accepted_capacity | 紧凑袋占用为各段长度之和，分桶填充袋为段数乘最长段。每袋非空、占用不超过 256 槽。该上界对应实际分配的内核缓存尺寸。 | 计时日志记录物理槽位，真实 GPU 布局再次检查容量。 |
| visits_exact_local_prefix、cross_document_invisible、future_invisible | 每个查询的起止下标属于同一连续段，各段互不重叠。OpenCL 前向循环访问 start 至 query，position ID 从零递增。 | GPU/FP64 logits、扰动邻段与未来词元、每个样本在袋中的孤立梯度均实测。 |
| next_target_count | 长度 ℓ 的 token 列表与尾部 zip 产生 ℓ−1 个相邻标签对。全局损失用各段目标数之和归一化。 | 单词元、段末掩码、填充掩码、逐袋对未打包损失和梯度的差分。 |

证书文件来自原始计时记录中的实际袋成员，先经 Python 对照重建，再经 Lean 独立判定。证明保证通过检查的输出，未声称调度器在任意输入上最优，也未形式化驱动、浮点算子或收敛。[命题](Packing.lean)、[读取 JSON 证书的可执行入口](Main.lean)、[公理输出](../logs/lean-axioms.txt) 和[构建记录](../logs/lean-build.txt) 可独立检查。证明仅用 Lean 自带的 `propext`、`Quot.sound`、`Classical.choice`，每个命题的具体依赖列在输出中。
