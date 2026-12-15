# llama.cpp 学习备忘录索引

> 本文件夹存放学习 llama.cpp 的走读/精读备忘录，按数字前缀排序。
> 00/00a = 主流程与预备知识（第一遍必读），01+ = 精读专题。
> 2026-08-17 起全部笔记已扩充为初学者详细版：公式带推导与数值例子、关键代码带设计动机讲解。
> 2026-12-07 起图表统一用 Mermaid（flowchart / sequenceDiagram / stateDiagram-v2），并让具体样例数据贯穿上下文。
> 2026-12-09 起公式统一用 LaTeX（`$$...$$` 块 + 行内 `$...$`），代码/C 语法/流程图保持 ASCII/Mermaid；GUIDELINE 见文末「写作约定」。

## 文档列表

- [00-主流程-推理链路.md](00-%E4%B8%BB%E6%B5%81%E7%A8%8B-%E6%8E%A8%E7%90%86%E9%93%BE%E8%B7%AF.md) - 第一遍：完整推理链路 + 调用关系图（含每步输入/产出）
- [00a-预备知识-张量与计算图.md](00a-%E9%A2%84%E5%A4%87%E7%9F%A5%E8%AF%86-%E5%BC%A0%E9%87%8F%E4%B8%8E%E8%AE%A1%E7%AE%97%E5%9B%BE.md) - 前置：张量形状/ne-nb、计算图、后端与批处理心智模型（精读系列打底）
- [00b-预备知识-数学与信息论.md](00b-%E9%A2%84%E5%A4%87%E7%9F%A5%E8%AF%86-%E6%95%B0%E5%AD%A6%E4%B8%8E%E4%BF%A1%E6%81%AF%E8%AE%BA.md) - 前置：欧拉/旋转(A1)、链式/梯度(A2)、熵/困惑度(A3)、方差(A4)、低秩/特征值(A5)、傅里叶(A6)
- [00c-预备知识-机器学习与NLP思想.md](00c-%E9%A2%84%E5%A4%87%E7%9F%A5%E8%AF%86-%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E4%B8%8ENLP%E6%80%9D%E6%83%B3.md) - 前置：自回归=概率乘积、词嵌入→attention、位置编码、训练vs推理、困惑度/温度、组件地图
- [00d-预备知识-工程与系统.md](00d-%E9%A2%84%E5%A4%87%E7%9F%A5%E8%AF%86-%E5%B7%A5%E7%A8%8B%E4%B8%8E%E7%B3%BB%E7%BB%9F.md) - 前置：C1 访存vs算力、C2 现代C++、C3 零拷贝、C4 CUDA、C5 字节序、C6 并发合批
- [00f-仓库地图与GGUF解剖.md](00f-%E4%BB%93%E5%BA%93%E5%9C%B0%E5%9B%BE%E4%B8%8EGGUF%E8%A7%A3%E5%89%96.md) - 零号篇：目录职责、gguf_dump 逐字段解释、HF→GGUF→mmap→backend 全景
- [00g-符号与术语总表.md](00g-%E7%AC%A6%E5%8F%B7%E4%B8%8E%E6%9C%AF%E8%AF%AD%E6%80%BB%E8%A1%A8.md) - 全系列术语/符号总表：seq vs stream、cell vs slot、cur/inpL/sinfo 等
- [01-精读-LLaMA解码器构图.md](01-%E7%B2%BE%E8%AF%BB-LLaMA%E8%A7%A3%E7%A0%81%E5%99%A8%E6%9E%84%E5%9B%BE.md) - 精读：build_graph 内部，一层 transformer 的逐层构图
- [01b-精读-RoPE实现与长上下文.md](01b-%E7%B2%BE%E8%AF%BB-RoPE%E5%AE%9E%E7%8E%B0%E4%B8%8E%E9%95%BF%E4%B8%8A%E4%B8%8B%E6%96%87.md) - 精读：NORM/NEOX 布局、ggml_rope_ext 参数、YaRN、M-RoPE
- [02-精读-Attention构图.md](02-%E7%B2%BE%E8%AF%BB-Attention%E6%9E%84%E5%9B%BE.md) - 精读：build_attn_mha，Flash-Attention vs 经典路径
- [03-精读-MoE-FFN构图.md](03-%E7%B2%BE%E8%AF%BB-MoE-FFN%E6%9E%84%E5%9B%BE.md) - 精读：build_moe_ffn，路由器 + top-k 专家选择
- [04-精读-KV-cache管理.md](04-%E7%B2%BE%E8%AF%BB-KV-cache%E7%AE%A1%E7%90%86.md) - 精读：llama-kv-cache.cpp，分配/读写/回收
- [04b-精读-Memory家族.md](04b-%E7%B2%BE%E8%AF%BB-Memory%E5%AE%B6%E6%97%8F.md) - 精读：llama_memory_i 契约 + KV/ISWA/DSA/hybrid/recurrent 六种实现
- [05-精读-采样器体系.md](05-%E7%B2%BE%E8%AF%BB-%E9%87%87%E6%A0%B7%E5%99%A8%E4%BD%93%E7%B3%BB.md) - 精读：llama_sampler_i 接口 + 链式组合
- [06-精读-量化系统.md](06-%E7%B2%BE%E8%AF%BB-%E9%87%8F%E5%8C%96%E7%B3%BB%E7%BB%9F.md) - 精读：block 格式 + 量化算法 + 类型编排
- [07-精读-GGML后端调度.md](07-%E7%B2%BE%E8%AF%BB-GGML%E5%90%8E%E7%AB%AF%E8%B0%83%E5%BA%A6.md) - 精读：图切 split + 后端执行 + 显存复用
- [08-精读-模型转换链.md](08-%E7%B2%BE%E8%AF%BB-%E6%A8%A1%E5%9E%8B%E8%BD%AC%E6%8D%A2%E9%93%BE.md) - 精读：HF -> GGUF 转换流程与三段结构
- [08b-精读-模型加载链与架构分发.md](08b-%E7%B2%BE%E8%AF%BB-%E6%A8%A1%E5%9E%8B%E5%8A%A0%E8%BD%BD%E9%93%BE%E4%B8%8E%E6%9E%B6%E6%9E%84%E5%88%86%E5%8F%91.md) - 精读：GGUF -> llama_model，134 个 models/*.cpp 如何选型与分配设备
- [09-精读-CUDA后端内核.md](09-%E7%B2%BE%E8%AF%BB-CUDA%E5%90%8E%E7%AB%AF%E5%86%85%E6%A0%B8.md) - 精读：ggml-cuda，matmul 四策略 + mmq + 图融合
- [09b-精读-CPU后端内核.md](09b-%E7%B2%BE%E8%AF%BB-CPU%E5%90%8E%E7%AB%AF%E5%86%85%E6%A0%B8.md) - 精读：threadpool/n_tasks、vec_dot、repack、BLAS
- [10-精读-GGUF文件格式.md](10-%E7%B2%BE%E8%AF%BB-GGUF%E6%96%87%E4%BB%B6%E6%A0%BC%E5%BC%8F.md) - 精读：gguf-py，三段二进制布局 + 读取
- [11-精读-词表与Tokenizer.md](11-%E7%B2%BE%E8%AF%BB-%E8%AF%8D%E8%A1%A8%E4%B8%8ETokenizer.md) - 精读：llama-vocab.cpp，SPM/BPE/WPM 与 tokenize
- [12-精读-llama-server架构.md](12-%E7%B2%BE%E8%AF%BB-llama-server%E6%9E%B6%E6%9E%84.md) - 精读：HTTP/任务队列/槽位，并发推理引擎
- [12b-精读-server-API与状态管理.md](12b-%E7%B2%BE%E8%AF%BB-server-API%E4%B8%8E%E7%8A%B6%E6%80%81%E7%AE%A1%E7%90%86.md) - 精读：端点与 SSE、prompt cache、slots save/restore、checkpoints
- [13-精读-对话模板与Jinja引擎.md](13-%E7%B2%BE%E8%AF%BB-%E5%AF%B9%E8%AF%9D%E6%A8%A1%E6%9D%BF%E4%B8%8EJinja%E5%BC%95%E6%93%8E.md) - 精读：common/jinja，自研 Jinja 渲染对话
- [13b-精读-autoparser与工具调用解析.md](13b-%E7%B2%BE%E8%AF%BB-autoparser%E4%B8%8E%E5%B7%A5%E5%85%B7%E8%B0%83%E7%94%A8%E8%A7%A3%E6%9E%90.md) - 精读：差分分析模板、生成 PEG/GBNF、三类工具格式与流式解析
- [14-精读-grammar与PEG解析.md](14-%E7%B2%BE%E8%AF%BB-grammar%E4%B8%8EPEG%E8%A7%A3%E6%9E%90.md) - 精读：GBNF 约束采样 + PEG 解析
- [15-Transformer论文与llama.cpp实现对照.md](15-Transformer%E8%AE%BA%E6%96%87%E4%B8%8Ellama.cpp%E5%AE%9E%E7%8E%B0%E5%AF%B9%E7%85%A7.md) - 对照：论文各元素 vs 实现，变与不变
- [16-精读-多序列并行批处理.md](16-%E7%B2%BE%E8%AF%BB-%E5%A4%9A%E5%BA%8F%E5%88%97%E5%B9%B6%E8%A1%8C%E6%89%B9%E5%A4%84%E7%90%86.md) - 精读：n_seq_max/KV bank 划分、ubatch 切分、cell 位集、mask 隔离、per-seq 采样、server slot 映射
- [17-精读-LoRA与适配器.md](17-%E7%B2%BE%E8%AF%BB-LoRA%E4%B8%8E%E9%80%82%E9%85%8D%E5%99%A8.md) - 精读：LoRA 数学、adapter GGUF、加载/校验、构图叠加、server 按请求应用、aLoRA
- [18-精读-多模态mtmd.md](18-%E7%B2%BE%E8%AF%BB-%E5%A4%9A%E6%A8%A1%E6%80%81mtmd.md) - 精读：mmproj、bitmap/chunk/tiles、编码与 embedding 注入、M-RoPE、server 集成
- [19-精读-投机解码与MTP-EAGLE.md](19-%E7%B2%BE%E8%AF%BB-%E6%8A%95%E6%9C%BA%E8%A7%A3%E7%A0%81%E4%B8%8EMTP-EAGLE.md) - 精读：draft/verify、draft-simple、MTP、EAGLE3、n-gram 自投机、回滚
- [20-精读-嵌入与重排.md](20-%E7%B2%BE%E8%AF%BB-%E5%B5%8C%E5%85%A5%E4%B8%8E%E9%87%8D%E6%8E%92.md) - 精读：pooling 五种、embedding 提取/归一化、rerank 分类头与 prompt 拼接
- [开发手册-构建与运行.md](%E5%BC%80%E5%8F%91%E6%89%8B%E5%86%8C-%E6%9E%84%E5%BB%BA%E4%B8%8E%E8%BF%90%E8%A1%8C.md) - 实操：构建/运行 CLI 与 server/常见调试

## 动画 demo

交互式 HTML 动画统一放 [demos/](demos/)，命名 `<章节号>-<主题>.html`，并与对应笔记互相链接。

- [demos/00d-c6-chunk-demo.html](demos/00d-c6-chunk-demo.html) - mul_mat 瓦片调度：矩阵切片 + 动态领取 + 内存布局 + 每线程代码代入（配 00d C6.1）
- [demos/02-attention-demo.html](demos/02-attention-demo.html) - Attention 四步：分数 -> 因果掩码 -> 逐行 softmax -> 加权 V（配 02）
- [demos/03-moe-demo.html](demos/03-moe-demo.html) - MoE 路由：router -> top-k -> 分派图 -> 加权合并（配 03）
- [demos/05-sampler-chain-demo.html](demos/05-sampler-chain-demo.html) - 采样器链：top_k / top_p / temperature 变形与抽签，参数可拖（配 05）
- [demos/16-batch-demo.html](demos/16-batch-demo.html) - 多序列合批：batch 组成、KV cell 归属、跨序列 mask、continuous batching 补位（配 16）

## 读者前置缺口清单
- 针对"LLM 初学者 + 半基础数学"读者的缺口 TODO（数学/理论/工程逐条补强 + 按笔记映射）。当前缺口分析见 [复审报告](%E5%A4%8D%E5%AE%A1%E6%8A%A5%E5%91%8A-%E7%BC%BA%E5%8F%A3%E4%B8%8E%E8%A1%A5%E5%BC%BA%E8%B7%AF%E7%BA%BF.md)

## 待写专题（计划）
- [x] 18-多模态 (src/models/mtmd，vision/audio 输入)
- [x] 19-投机解码与 MTP/EAGLE (common/speculative.cpp)
- [x] 20-嵌入与重排序模型 (embedding/rerank 推理路径)
- [x] 逐篇深抠第一轮（2026-12-08）：02 GQA 映射/mask 判定表、03 ids 数值表、04 cell 状态图/q8_0 例、05 grammar 数据流/server 参数表、07 op->backend 判定表、14 JSON schema->GBNF、15 三列表/变体表、06 工具链、08 名字映射/LoRA 转换、09 选路图、10 坏文件/adapter、11 chat->token 端到端

## 阅读约定
- 每个文件顶部写：学习目标 / 日期 / 状态
- 优先看 .h 接口，再进 .cpp 实现
- 读不懂的算子先标记，不阻塞主线

## 写作约定（2026-12-09 确定）
- **流程图一律 Mermaid**（flowchart / sequenceDiagram / stateDiagram-v2），不再用 ASCII 盒图。
- **公式一律 LaTeX**：块级 `$$...$$`、行内 `$...$`。纯数学（定义、算子、softmax/归一化/旋转矩阵式）都走 LaTeX；**不要**再写 ASCII 数学代码块。
- **代码与伪代码保留 ASCII/C++**：```cpp 代码块、图调用链、形状图（`{d,H,L}` 这类 ggml 记法）不转。
- **数值例子可以留在正文**：逐步手算（sum、scale、输出向量）用行内 `$...$` 标注数字即可，不必强求整块 LaTeX。
- 渲染前提是 MathJax/KaTeX；纯文本阅读时 LaTeX 块可读性下降，重要公式在正文补一句「可读为 xyz」的兜底表述。
- 新写/改写笔记时遵循本约定；旧笔记遇到顺手就改，不必强推全库一次性迁移。
