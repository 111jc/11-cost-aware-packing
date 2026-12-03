# 语料、切分和权重

使用 CPython 3.13.0 官方源码中 18 篇库参考和 18 篇 HOWTO。每个域有 4 篇开发训练、2 篇开发验证、8 篇正式训练、4 篇正式验证，四个集合的文件路径互不相交。目录中保留原始 reStructuredText 字节，未修改。上游代码提交为 60403a5409ff2c3f3b07dd2ca91a7a3e096839c7。来源和法律条款见 [上游源码](https://github.com/python/cpython/tree/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Doc)、[官方许可](https://docs.python.org/3.13/license.html)和[随附的许可及版权声明](upstream/LICENSE)。

[documents.json](documents.json) 列出每篇文件的原始 URL、域、用途和 SHA-256。在项目根目录运行 `python run.py fetch` 可校验现有原文并获取缺失文件。实验强制核对每篇文档的哈希。原版 NVIDIA 打包器的未修改单文件及 Apache-2.0 许可见 [reference/nemo](reference/nemo/)，对应原始提交 f24e44a7dcac984525e615a9381793804ddeb909。

[预处理和采样实现](../src/corpus.py) 按空行切段、转小写、折叠空白，排除过短、符号单一及以指令标记起首的段落。字符表含空格、字母、数字、部分标点及一个未知符号。控制长度时先选长度，再从足够长的段落等概率选择起点。自然长度时选段落再选不超过 128 字符的块。样本在各自数据域内有放回抽取，因此允许相同正文片段在训练中重复。一个窗口中的 occurrence ID 对应该次抽取在原始顺序中的下标。

[windows](windows/) 保存所有正式训练窗口的有序成员、域、原文段落和起点、长度及含 token ID 的窗口哈希。每个种子和负载有 48 个窗口。源路径、零基段落号、归一化段落内起点及长度组成可追踪的样本键。验证流使用固定种子 51733 和独立文档。整流哈希记录在 [测试环境](../logs/test_environment.json)。更换长度负载会改变正文采样，方法之间在同一负载内严格配对。

模型从随机数种子初始化，不下载第三方权重。[样例最终权重](../results/checkpoint-shift-101.npy) 是种子 101 在长尾骤增、原生单卡、双成本、48 步下的 FP32 扁平参数数组。参数排列见 [训练引擎](../src/engine.py)。本项目生成的权重与原创代码均用 [MIT 许可](../LICENSE)。重跑 `python tools/checkpoint.py train` 可核对 12 个检查点并另存这一小型权重。只做 FP64 独立评价用 `python tools/checkpoint.py check`。
