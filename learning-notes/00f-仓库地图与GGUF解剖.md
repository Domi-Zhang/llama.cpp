# 00f - 仓库地图与 GGUF 解剖

> 定位：读任何一篇精读之前，先回答两个最朴素的问题：**「我下载的这个 .gguf 里到底有什么？」**和**「仓库里哪个目录是干什么的？」**。本篇只给轮廓，细节分别落在 08/08b/10。
> 前置：无（这是系列真正的零号篇）。读过 00 的主流程更佳。
> 衔接：转换链见 `08`；GGUF 字节布局见 `10`；运行时加载见 `08b`；张量/计算图见 `00a`。
> 日期：2026-12-08 | 状态：完成

---

## 0. 两个先导结论

1. **`.gguf` = 一张「元数据表」+ 一堆「带名字的张量」**。元数据决定「怎么解释张量」（架构、层数、头数、词表），张量就是权重本身。没有元数据，权重只是无意义的字节。
2. **仓库是「分层 + 多后端」结构**：上层（tools/common）不关心硬件，下层（ggml）不关心模型。中间 `src/` 负责把「模型语义」翻译成「张量算子图」。

---

## 1. 仓库地图（按职责，不按字母）

### 1.1 顶层目录

| 目录 | 职责 | 关键入口 | 读它对应的笔记 |
|---|---|---|---|
| `src/` | `libllama`：模型、上下文、构图、KV、采样器、grammar | `llama.cpp` / `llama-context.cpp` / `llama-graph.cpp` | 01-07、11、14、17 |
| `src/models/` | 每个架构一个文件，当前 134 个 `.cpp` | `llama.cpp`（LLaMA 系）、`deepseek.cpp`、`qwen3.cpp`... | 01、03、08b |
| `ggml/` | 张量库 + 计算图 + 所有后端 | `include/ggml.h`、`src/ggml.c`、`src/ggml-cpu/`、`src/ggml-cuda/` | 00a、06、07、09、09b |
| `common/` | CLI/server 共用层：参数、采样、模板、grammar、投机 | `arg.cpp`、`sampling.cpp`、`chat.cpp`、`speculative.cpp` | 05、13、13b、14、19 |
| `tools/` | 可执行程序：server、cli、quantize、imatrix、perplexity、mtmd... | `tools/server/server.cpp` | 12、12b、18 |
| `examples/` | 小型示例/脚本（已不是主路，但工具脚本仍在这） | `json_schema_to_grammar.py`、`gguf/` | 06、14 |
| `gguf-py/` | Python 侧 GGUF 读写库 + `gguf_dump.py` | `gguf_reader.py`、`gguf_writer.py` | 10 |
| `convert_hf_to_gguf.py` | HF safetensors -> GGUF 转换入口 | 根目录脚本 | 08 |
| `convert_lora_to_gguf.py` | PEFT LoRA -> adapter GGUF | 根目录脚本 | 08 附录、17 |
| `docs/` | 开发文档：build、parsing、autoparser、add-model | `docs/development/parsing.md` | 13、14 |

### 1.2 `src/` 内部按文件看

| 文件 | 干什么 | 关键符号 |
|---|---|---|
| `src/llama.cpp` | C API 壳 + 模型加载入口 | `llama_model_load_from_file`、`llama_backend_init` |
| `src/llama-context.cpp` | 运行时：decode、状态、KV 交互 | `llama_context::decode`、`llama_decode` |
| `src/llama-model.cpp` | 加载张量、选架构、`create_memory` | `llama_model_loader`、`llm_arch_from_string` |
| `src/llama-graph.cpp` | 通用构图构件 | `build_attn`、`build_ffn`、`build_moe_ffn`、`build_norm` |
| `src/llama-kv-cache.cpp` / `llama-memory-*.cpp` | KV/记忆实现 | `llama_kv_cache`、`llama_memory_recurrent` |
| `src/llama-vocab.cpp` | 词表 + tokenizer | `llama_vocab::tokenize` |
| `src/llama-sampler.cpp` | 采样器链 | `llama_sampler_chain` |
| `src/llama-grammar.cpp` | GBNF 解析与约束 | `llama_grammar_parser` |
| `src/llama-adapter.cpp` | LoRA/adapter 加载与叠加 | `llama_adapter_lora_init` |
| `src/llama-arch.cpp` | 架构/张量名/元数据键的字符串表 | `LLM_TENSOR_NAMES`、`LLM_KV_*` |
| `src/llama-quant.cpp` | 量化编排（`llama-quantize` 的实现） | `llama_model_quantize` |

### 1.3 `ggml/` 内部

| 子目录/文件 | 职责 |
|---|---|
| `include/ggml.h` | 张量/图/op 的公共 API |
| `src/ggml.c` | 张量创建、图构建、op 元信息 |
| `src/ggml-alloc.c` | 图内存复用（gallocr） |
| `src/ggml-backend.cpp` | 后端注册与调度（split） |
| `src/ggml-cpu/` | CPU 后端（threadpool、vec_dot、repack） |
| `src/ggml-cuda/` | CUDA 后端（mmq/mmvq/fattn） |
| `src/ggml-metal/`、`src/ggml-vulkan/` 等 | 其他 GPU/加速后端 |
| `src/ggml-blas/` | BLAS 作为独立后端 |

一句话记法：**`src/` 决定「算什么」，`ggml/` 决定「在哪算、怎么算快」**。

### 1.4 全景数据流

```mermaid
flowchart LR
    HF["HF safetensors<br/>+ config.json"] -->|"convert_hf_to_gguf.py"| GGUF[".gguf<br/>metadata + tensors"]
    GGUF -->|"mmap 懒加载"| LM["llama_model<br/>权重 + hparams + vocab"]
    LM -->|"create_memory"| MEM["llama_memory<br/>KV / recurrent"]
    LM -->|"build_graph"| G["ggml cgraph<br/>算子图"]
    MEM --> G
    G -->|"ggml_backend_sched"| S["split 到各后端"]
    S --> CPU["CPU"]
    S --> GPU["CUDA / Metal / Vulkan"]
    LORA["adapter.gguf"] -.->|"llama_adapter_lora_init"| LM
```

这张图把系列主线串起来：转换（08）-> 文件（10）-> 加载（08b）-> 记忆（04/04b）-> 构图（01）-> 调度（07）-> 内核（09/09b）。

---

## 2. `.gguf` 里有什么

### 2.1 三段结构（细节见 10）

```
[Header] magic "GGUF" + version + n_tensors + n_kv
[KV 区]  key/value 元数据（架构、超参、词表、对齐、类型...）
[Tensor 信息区] 每个张量的 name / n_dims / shape / type / offset
[对齐 padding]
[数据区] 按 offset 排列的张量字节
```

### 2.2 一份真实模型常见的 metadata

以 Llama-3.2-1B-Instruct 的 GGUF 为例（值来自模型 config，键名来自 `gguf-py/gguf/constants.py`）：

| 键 | 值示例 | 作用 | 谁读它 |
|---|---|---|---|
| `general.architecture` | `llama` | 选 `src/models/llama.cpp` | `llm_arch_from_string`（`src/llama-arch.cpp`） |
| `general.name` | `Llama 3.2 1B Instruct` | 展示用 | server `/props` |
| `llama.block_count` | `16` | 层数 `n_layer` | `llama-hparams` |
| `llama.context_length` | `131072` | 训练上下文长度 | `n_ctx_train` |
| `llama.embedding_length` | `2048` | `n_embd` | 形状推导 |
| `llama.attention.head_count` | `32` | `n_head` | GQA/注意力 |
| `llama.attention.head_count_kv` | `8` | `n_head_kv`（GQA） | KV cache 尺寸（04） |
| `llama.rope.freq_base` | `500000.0` | RoPE 基频 | `ggml_rope_ext`（01b） |
| `tokenizer.ggml.model` | `gpt2` | BPE 类型 | `llama-vocab`（11） |
| `tokenizer.ggml.tokens` | 128256 个字符串 | 词表 | tokenize/detokenize |
| `tokenizer.ggml.token_type` | 每 token 的类型 | 普通/控制/EOS/byte | EOG 判停（11 §7.2） |
| `split.count` | 分片数（单文件无） | 多文件 GGUF | `llama-model-loader` |

**关键认知**：这些键决定「同一堆字节怎么解释」。把 `head_count_kv` 从 8 改成 32，模型能加载但 attention 结果全错——因为张量形状对不上或语义对不上。这也是为什么转换器、加载器、构图三处必须共享同一套键名常量（`src/llama-arch.h` 与 `constants.py`）。

### 2.3 张量命名规律

```
token_embd.weight              # 词嵌入（全模型唯一）
blk.{i}.attn_norm.weight       # 第 i 层 attention RMSNorm
blk.{i}.attn_q.weight          # Q 投影
blk.{i}.attn_k.weight          # K 投影（GQA 时输出维更小）
blk.{i}.attn_v.weight
blk.{i}.attn_o.weight          # 输出投影
blk.{i}.ffn_norm.weight
blk.{i}.ffn_gate.weight        # SwiGLU gate
blk.{i}.ffn_up.weight
blk.{i}.ffn_down.weight
output_norm.weight             # 最终 RMSNorm
output.weight                  # lm_head；缺失时复用 token_embd
```

`blk.{i}` 的 i 从 0 到 `block_count-1`，与 `src/models/llama.cpp` 的层循环一一对应。MoE 模型的专家张量多一维，名字是 `ffn_gate_exps.weight` 等（见 03/08）。

---

## 3. 用 `gguf_dump.py` 解剖一个真实文件

工具在 `gguf-py/gguf/scripts/gguf_dump.py`（需要 `numpy`）：

```bash
python3 gguf-py/gguf/scripts/gguf_dump.py Llama-3.2-1B-Instruct-Q4_K_M.gguf
```

输出分三段（下面是**格式示意**，数值取自上面那份 1B 模型）：

```
* Loading: Llama-3.2-1B-Instruct-Q4_K_M.gguf
* File is little endian, script is running on a little endian host.
* Dumping 24 key/value pair(s)
  general.architecture = 'llama'
  general.name = 'Llama 3.2 1B Instruct'
  llama.block_count = 16
  llama.context_length = 131072
  llama.embedding_length = 2048
  llama.attention.head_count = 32
  llama.attention.head_count_kv = 8
  llama.rope.freq_base = 500000.0
  tokenizer.ggml.model = 'gpt2'
  tokenizer.ggml.tokens = ['<unk>', '<s>', ...]   # 实际会被截断显示
  ...
* Dumping 146 tensor(s)
      0:   1048576 |  2048,   512,    1,    1 | Q4_K   | blk.0.attn_k.weight
      1:   4194304 |  2048,  2048,    1,    1 | Q4_K   | blk.0.attn_q.weight
      ...
    144: 262668288 |  2048, 128256,   1,    1 | Q4_K   | token_embd.weight
    145: 262668288 |  2048, 128256,   1,    1 | Q6_K   | output.weight
```

逐列解释张量行：

| 列 | 含义 | 怎么核对 |
|---|---|---|
| 序号 | 张量在文件里的顺序 | 与 Tensor 信息区顺序一致 |
| `n_elements` | 元素总数 | `shape` 各维乘积（注意 ggml 维序） |
| `shape` | `ne[0..3]`，不足 4 维补 1 | `blk.0.attn_k` 的 `2048` 是输入维，`512` 是 KV 输出维（GQA 8 头 × 64 头维） |
| 类型 | `F32/F16/Q4_K/Q6_K...` | 决定每行字节数与反量化方式（06） |
| 名字 | `blk.i.*` / `token_embd.*` | 加载器按这个名字查表（08b） |

两个立刻能验证的推论：

1. **`token_embd` 是最大的张量**（`2048 × 128256 × ~4.5 bit`），所以量化时通常单独给它更高精度或保持 Q4_K——它在 `06 §6.2` 有专门讨论。
2. **`attn_k/attn_v` 比 `attn_q` 小 4 倍**（`head_count_kv=8` vs `head_count=32`），这正是 GQA 省 KV cache 的物理体现（02 §GQA、04 §2）。

常用选项：

```bash
# 只看元数据，不看张量
python3 gguf-py/gguf/scripts/gguf_dump.py --no-tensors model.gguf
# 机器可读
python3 gguf-py/gguf/scripts/gguf_dump.py --json model.gguf
# 数据区起点 / 对齐
python3 gguf-py/gguf/scripts/gguf_dump.py --data-offset model.gguf
python3 gguf-py/gguf/scripts/gguf_dump.py --data-alignment model.gguf
```

对齐和 offset 的字节级推导见 10 §「手推迷你 GGUF 字节布局」；转换端如何写这些字段见 08。

---

## 4. 从文件到一次推理：谁在什么时候读它

```mermaid
sequenceDiagram
    autonumber
    participant CLI as llama-cli / server
    participant L as llama_model_loader
    participant M as llama_model
    participant C as llama_context
    CLI->>L: gguf_init_from_file(path)
    L->>L: 读 header/KV/tensor info
    L->>L: mmap 整个文件
    L->>M: 按张量名取指针（零拷贝）
    M->>M: hparams/vocab/create_memory
    CLI->>C: llama_init_from_model(model)
    C->>C: sched_reserve / 建后端 buffer
    CLI->>C: llama_decode(batch)
    C->>M: build_graph（读权重 + KV）
    C->>C: graph_compute -> 后端
```

对应阅读顺序：**00f（本篇）-> 00 -> 00a -> 01 -> 02/03/04 -> 05/06 -> 07/09 -> 08/08b/10 -> 11/12/13/14**，其余专题按兴趣插读。

---

## 5. 小练习（读完立刻能做）

1. 用 `gguf_dump.py --no-tensors` 打开任意一个本地模型，找到 `general.architecture`，再到 `src/models/` 里找出对应的 `.cpp`。
2. 从 dump 里算一下 `attn_q` 与 `attn_k` 的元素数比值，验证它是否等于 `head_count / head_count_kv`。
3. 找到 `tokenizer.ggml.token_type` 里值为 3（CONTROL）的 token，想想它们为什么会被 `llama_vocab_is_eog` 当成停止条件（11 §7.2）。
4. 打开 `src/llama-arch.cpp`，搜索 dump 里出现的某个键（如 `attention.head_count_kv`），看 C++ 端如何把它映射成 `LLM_KV_*` 枚举。

---

## 6. 追问方向

- `gguf_dump.py` 的 `--markdown` / `--json` 输出在 CI 里怎么用（可用于模型卡生成）。
- 多分片 GGUF 的 `split.count` 与跨文件 offset 如何统一（10 追问方向、`llama-model-loader.cpp:590-665`）。
- 元数据缺失/错误时加载器的默认值与报错策略（`llama-model.cpp` 的 `ml.get_key(..., required)`）。
- 一个架构从「新增 .cpp」到「可被 `general.architecture` 选中」要改哪些表（08b §2.3）。
