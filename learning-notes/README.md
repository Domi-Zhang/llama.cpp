# llama.cpp 学习备忘录索引

> 本文件夹存放学习 llama.cpp 的走读/精读备忘录，按数字前缀排序。
> 00/00a = 主流程与预备知识（第一遍必读），01+ = 精读专题。
> 2026-08-17 起全部笔记已扩充为初学者详细版：公式带推导与数值例子、关键代码带设计动机讲解。

## 文档列表

- [00-主流程-推理链路.md](00-%E4%B8%BB%E6%B5%81%E7%A8%8B-%E6%8E%A8%E7%90%86%E9%93%BE%E8%B7%AF.md) - 第一遍：完整推理链路 + 调用关系图（含每步输入/产出）
- [00a-预备知识-张量与计算图.md](00a-%E9%A2%84%E5%A4%87%E7%9F%A5%E8%AF%86-%E5%BC%A0%E9%87%8F%E4%B8%8E%E8%AE%A1%E7%AE%97%E5%9B%BE.md) - 前置：张量形状/ne-nb、计算图、后端与批处理心智模型（精读系列打底）
- [00c-预备知识-数学与信息论.md](00c-%E9%A2%84%E5%A4%87%E7%9F%A5%E8%AF%86-%E6%95%B0%E5%AD%A6%E4%B8%8E%E4%BF%A1%E6%81%AF%E8%AE%BA.md) - 前置：欧拉/旋转(A1)、链式/梯度(A2)、熵/困惑度(A3)、方差(A4)、低秩/特征值(A5)、傅里叶(A6)
- [00d-预备知识-机器学习与NLP思想.md](00d-%E9%A2%84%E5%A4%87%E7%9F%A5%E8%AF%86-%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E4%B8%8ENLP%E6%80%9D%E6%83%B3.md) - 前置：自回归=概率乘积(B1)、词嵌入→attention(B2)、位置编码(B3)、训练vs推理(B4)、困惑度(B5)
- [00e-预备知识-工程与系统.md](00e-%E9%A2%84%E5%A4%87%E7%9F%A5%E8%AF%86-%E5%B7%A5%E7%A8%8B%E4%B8%8E%E7%B3%BB%E7%BB%9F.md) - 前置：访存vs算力(C1)、现代C++/数据结构(C2)、零拷贝(C3)、CUDA(C4)、字节序(C5)、并发合批(C6)
- [01-精读-LLaMA解码器构图.md](01-%E7%B2%BE%E8%AF%BB-LLaMA%E8%A7%A3%E7%A0%81%E5%99%A8%E6%9E%84%E5%9B%BE.md) - 精读：build_graph 内部，一层 transformer 的逐层构图
- [02-精读-Attention构图.md](02-%E7%B2%BE%E8%AF%BB-Attention%E6%9E%84%E5%9B%BE.md) - 精读：build_attn_mha，Flash-Attention vs 经典路径
- [03-精读-MoE-FFN构图.md](03-%E7%B2%BE%E8%AF%BB-MoE-FFN%E6%9E%84%E5%9B%BE.md) - 精读：build_moe_ffn，路由器 + top-k 专家选择
- [04-精读-KV-cache管理.md](04-%E7%B2%BE%E8%AF%BB-KV-cache%E7%AE%A1%E7%90%86.md) - 精读：llama-kv-cache.cpp，分配/读写/回收
- [05-精读-采样器体系.md](05-%E7%B2%BE%E8%AF%BB-%E9%87%87%E6%A0%B7%E5%99%A8%E4%BD%93%E7%B3%BB.md) - 精读：llama_sampler_i 接口 + 链式组合
- [06-精读-量化系统.md](06-%E7%B2%BE%E8%AF%BB-%E9%87%8F%E5%8C%96%E7%B3%BB%E7%BB%9F.md) - 精读：block 格式 + 量化算法 + 类型编排
- [07-精读-GGML后端调度.md](07-%E7%B2%BE%E8%AF%BB-GGML%E5%90%8E%E7%AB%AF%E8%B0%83%E5%BA%A6.md) - 精读：图切 split + 后端执行 + 显存复用
- [08-精读-模型转换链.md](08-%E7%B2%BE%E8%AF%BB-%E6%A8%A1%E5%9E%8B%E8%BD%AC%E6%8D%A2%E9%93%BE.md) - 精读：HF -> GGUF 转换流程与三段结构
- [09-精读-CUDA后端内核.md](09-%E7%B2%BE%E8%AF%BB-CUDA%E5%90%8E%E7%AB%AF%E5%86%85%E6%A0%B8.md) - 精读：ggml-cuda，matmul 四策略 + mmq + 图融合
- [10-精读-GGUF文件格式.md](10-%E7%B2%BE%E8%AF%BB-GGUF%E6%96%87%E4%BB%B6%E6%A0%BC%E5%BC%8F.md) - 精读：gguf-py，三段二进制布局 + 读取
- [11-精读-词表与Tokenizer.md](11-%E7%B2%BE%E8%AF%BB-%E8%AF%8D%E8%A1%A8%E4%B8%8ETokenizer.md) - 精读：llama-vocab.cpp，SPM/BPE/WPM 与 tokenize
- [12-精读-llama-server架构.md](12-%E7%B2%BE%E8%AF%BB-llama-server%E6%9E%B6%E6%9E%84.md) - 精读：HTTP/任务队列/槽位，并发推理引擎
- [13-精读-对话模板与Jinja引擎.md](13-%E7%B2%BE%E8%AF%BB-%E5%AF%B9%E8%AF%9D%E6%A8%A1%E6%9D%BF%E4%B8%8EJinja%E5%BC%95%E6%93%8E.md) - 精读：common/jinja，自研 Jinja 渲染对话
- [14-精读-grammar与PEG解析.md](14-%E7%B2%BE%E8%AF%BB-grammar%E4%B8%8EPEG%E8%A7%A3%E6%9E%90.md) - 精读：GBNF 约束采样 + PEG 解析
- [15-Transformer论文与llama.cpp实现对照.md](15-Transformer%E8%AE%BA%E6%96%87%E4%B8%8Ellama.cpp%E5%AE%9E%E7%8E%B0%E5%AF%B9%E7%85%A7.md) - 对照：论文各元素 vs 实现，变与不变
- [开发手册-构建与运行.md](%E5%BC%80%E5%8F%91%E6%89%8B%E5%86%8C-%E6%9E%84%E5%BB%BA%E4%B8%8E%E8%BF%90%E8%A1%8C.md) - 实操：构建/运行 CLI 与 server/常见调试

## 读者前置缺口清单
- [00b-学习缺口清单-TODO.md](00b-%E5%AD%A6%E4%B9%A0%E7%BC%BA%E5%8F%A3%E6%B8%85%E5%8D%95-TODO.md) - **学习前先读**：针对"LLM 初学者 + 半基础数学"读者的缺口 TODO（数学/理论/工程逐条补强 + 按笔记映射）

## 待写专题（计划）
- [ ] 16-多模态 (src/models/mtmd，vision/audio 输入)
- [ ] 17-投机解码 speculative (common/speculative.cpp)
- [ ] 18-嵌入与重排序模型 (embedding/rerank 推理路径)

## 阅读约定
- 每个文件顶部写：学习目标 / 日期 / 状态
- 优先看 .h 接口，再进 .cpp 实现
- 读不懂的算子先标记，不阻塞主线