# 01b - RoPE 实现与长上下文

> 定位：00b A1 给了旋转的数学，15 附录 B 给了公式推导，01 只说"对 Q/K 做分组旋转"。本篇补上**参数级实现**：`ggml_rope_ext` 的每个参数、NORM/NEOX 两种布局、YaRN 长上下文、M-RoPE。
> 前置：00b A1（复数/旋转）、00c B3（位置编码直觉）、01 第③步（构图位置）。
> 衔接：读完本篇回 01 看 `inp_pos` 与 Q/K 的数据流；读 09 看后端 kernel 如何逐元素旋转；读 08/10 看 GGUF 里的 rope metadata 与 rope_factors 张量。
> 日期：2026-12-07 | 状态：完成

---

## 0. 一句话回顾：RoPE 在做什么

对每个 head 的 d 维向量，取相邻/成对的维度当作复平面，按 `pos` 旋转一个角度。q 和 k 都旋转后，点积只依赖 `pos_q - pos_k`（相对位置）。

```
angle(i, pos) = pos * freq_scale / theta^(2i/d)
q' = rotate(q, angle)
k' = rotate(k, angle)
```

只转 Q/K，不转 V（15 附录 B §6）。

---

## 1. 两种旋转布局：NORM vs NEOX（最容易踩的坑）

"相邻两维成对"并不唯一。llama.cpp 支持两种排布（`ggml/include/ggml.h:1810-1813`）：

```
GGML_ROPE_TYPE_NORMAL  n_dims=4 --> [c s c s 0 0 0 0]    成对 (0,1), (2,3)
GGML_ROPE_TYPE_NORMAL  n_dims=8 --> [c s c s c s c s]

GGML_ROPE_TYPE_NEOX    n_dims=4 --> [c c s s 0 0 0 0]    成对 (0,d/2), (1,d/2+1)
GGML_ROPE_TYPE_NEOX    n_dims=8 --> [c c c c s s s s]
```

（`c` 表示该维取 `cos` 分量，`s` 取 `sin` 分量；`0` 表示不旋转。）

```mermaid
flowchart LR
    A["原向量 x[0..d-1]"] --> N["NORMAL：相邻配对<br/>(x0,x1),(x2,x3),..."]
    A --> X["NEOX：前后半配对<br/>(x0,xd/2),(x1,xd/2+1),..."]
    N --> R["旋转后写回"]
    X --> R
```

**选错会怎样**：Q/K 的旋转维度对不上模型训练时的排布，attention 打分完全乱，输出退化。它不是"数值精度"问题，而是"转错位置"。

### 1.1 每个架构用哪种（`src/llama-model.cpp:2364-2518`）

| 类型 | 常见架构 | 代码 |
|------|----------|------|
| `NONE`（不用 RoPE） | Mamba、RWKV、GPT2、T5 等 | `:2367-2388` |
| `NORM` | **Llama**、DeepSeek、Baichuan、ChatGLM、Granite... | `:2391-2426` |
| `NEOX` | Qwen2/3、Falcon、BERT、GPT-NeoX... | `:2428-2496` |
| `MROPE` | Qwen2-VL、PaddleOCR | `:2498-2500` |
| `IMROPE`（交错 M-RoPE） | Qwen3-VL、Qwen3.5 | `:2501-2505` |
| 条件选择 | GLM4/Hunyuan-VL：`use_mrope() ? MROPE : NORM/NEOX` | `:2507-2513` |

`hparams.rope_type` 在模型加载时由 `llama_model_rope_type(this)` 填好（`src/llama-model.cpp:1200`）。

---

## 2. 一个完整的旋转数值例子

设 `d = 8, theta = 10000, pos = 3, freq_scale = 1`。

### 2.1 每个维度对的频率与角度

```
inv_freq[i] = 1 / theta^(2i/d)        i = 0..d/2-1
angle[i]    = pos * inv_freq[i]
```

| 对 i | theta^(2i/8) | inv_freq | angle = 3*inv_freq |
|------|--------------|----------|--------------------|
| 0 | 1 | 1.0 | 3.0 rad |
| 1 | 10 | 0.1 | 0.3 rad |
| 2 | 100 | 0.01 | 0.03 rad |
| 3 | 1000 | 0.001 | 0.003 rad |

注意：**低频对（大 i）角度小，高频对（小 i）角度大**。位置越远，低频对转得越多，负责长距离分辨。

### 2.2 两种布局的旋转结果

原向量 `x = [1, 0, 0, 0, 0, 0, 0, 0]`：

```
NORMAL（相邻配对）:
  对 (x0,x1) 用 angle[0]=3.0:
    x0' = 1*cos3 - 0*sin3 = -0.990
    x1' = 1*sin3 + 0*cos3 =  0.141
  其余对 (0,0) 不变
  -> [-0.990, 0.141, 0, 0, 0, 0, 0, 0]

NEOX（前后半配对）:
  对 (x0,x4) 用 angle[0]=3.0 -> x0'=-0.990, x4'=0.141
  -> [-0.990, 0, 0, 0, 0.141, 0, 0, 0]
```

同一个向量、同一个角度，落在完全不同的维度上——这就是布局必须匹配的原因。

---

## 3. `ggml_rope_ext` 参数逐个解释

签名（`ggml/include/ggml.h:1814-1827`）：

```c
ggml_rope_ext(ctx, a, b, c, n_dims, mode, n_ctx_orig,
              freq_base, freq_scale, ext_factor, attn_factor,
              beta_fast, beta_slow);
```

调用点在 `src/models/llama.cpp:146-156`（Qwen2 在 `src/models/qwen2.cpp:86-92`）。

| 参数 | 含义 | 从哪来 |
|------|------|--------|
| `a` | 要旋转的 Q 或 K 张量 | `build_qkv` 的输出 |
| `b` | 位置张量 `inp_pos`（I32） | `build_inp_pos`，M-RoPE 时每 token 4 个位置 |
| `c` | 可选的 rope 缩放因子张量（`rope_factors`） | 从 GGUF 预计算；无则为 null |
| `n_dims` | 旋转多少维（可小于 head_dim） | `hparams.n_rot(il)`（`:1135-1165`，支持 partial rotary） |
| `mode` | NORM/NEOX/MROPE/IMROPE/VISION | `hparams.rope_type` |
| `n_ctx_orig` | 训练时的原始上下文长度（YaRN 用） | `hparams.n_ctx_orig_yarn`（默认 `n_ctx_train`） |
| `freq_base` | `theta`（常见 10000、1e6） | `cparams.rope_freq_base`，默认 `hparams.rope_freq_base_train`（`src/llama-model.cpp:1125`） |
| `freq_scale` | 频率缩放（linear scaling 的核心） | `cparams.rope_freq_scale`（`src/llama-context.cpp:81-82`） |
| `ext_factor` | YaRN 插值/外推混合系数 | `cparams.yarn_ext_factor`（`:140-142`） |
| `attn_factor` | 修正 attention 幅度的系数 | `cparams.yarn_attn_factor`（`:144-178`） |
| `beta_fast`/`beta_slow` | YaRN 修正区间的边界参数 | `cparams.yarn_beta_fast/slow`（`:63-66`） |

### 3.1 参数来源全景

```mermaid
flowchart LR
    GGUF["GGUF metadata:<br/>rope.freq_base<br/>rope.scaling.type/factor<br/>rope.dimension_count"] --> HP["hparams<br/>rope_freq_base_train<br/>rope_freq_scale_train<br/>n_rot_full / n_ctx_orig_yarn"]
    CLI["CLI/API:<br/>--rope-freq-base<br/>--rope-freq-scale<br/>--yarn-*"] --> CP["cparams"]
    HP --> CP
    CP --> GP["llm_graph_params<br/>freq_base/freq_scale/ext/attn/beta"]
    HP --> RT["rope_type（按 arch 选）"]
    RT --> GP
    GP --> OP["ggml_rope_ext 节点"]
    OP --> BK["后端 kernel（CPU/CUDA/...）逐元素旋转"]
```

### 3.2 partial rotary：`n_rot < head_dim`

有些模型只旋转前 `n_rot` 维（例如部分 GLM/Qwen 变体）。`n_rot_full` 默认等于 `n_embd_head_k`，GGUF 的 `rope.dimension_count` 可覆盖；SWA 层另有 `n_rot_swa`（`src/llama-hparams.cpp:85-91`）。未旋转的维度原样保留。

---

## 4. 长上下文：linear scaling 与 YaRN

### 4.1 问题

训练时 `n_ctx_train=4096`，推理想用 8192/32768。直接放大 `pos` 会让低频对的 angle 超出训练分布，效果崩。两类解法：

- **linear scaling**：`freq_scale = 1/factor`，等价于把位置"压缩"回训练范围。简单，但短文本会失真。
- **YaRN**：低频段插值（interpolate）、高频段外推（extrapolate），中间用 ramp 平滑过渡；再乘一个 `attn_factor` 修正 softmax 温度。

### 4.2 YaRN 的修正区间公式

`ggml/src/ggml.c:4330-4342`：

```c
corr_dim(beta) = n_dims * log(n_ctx_orig / (beta * 2π)) / (2 * log(freq_base))
corr_dims = [floor(corr_dim(beta_fast)), ceil(corr_dim(beta_slow))]
```

数值例子：`n_dims=128, n_ctx_orig=4096, freq_base=10000, beta_fast=32, beta_slow=1`

```
corr_dim(32) = 128*ln(4096/(32*6.283))/ (2*ln10000)
             = 128*ln(20.37)/18.42 = 128*3.014/18.42 ≈ 20.9 -> floor = 20
corr_dim(1)  = 128*ln(4096/6.283)/18.42
             = 128*6.480/18.42 ≈ 45.0 -> ceil = 45
=> 修正区间 [20, 45]：维度 0..19 基本外推，20..45 线性 ramp，46..127 基本插值
```

（具体端点随模型参数变，但形状一致。）

### 4.3 `rope_factors` 张量与 long/short 选择

部分模型（Llama3.1、DeepSeek 等）在转换时把 YaRN 的逐维缩放预计算成张量，存进 GGUF：

- `rope_factors_long` / `rope_factors_short`（`gguf-py/gguf/constants.py:1111-1112`）；
- 模型加载时按层创建（如 `src/models/llama.cpp:63` 的 `rope_short`）；
- 推理时按当前上下文长度选择（`src/llama-model.cpp:1988-2001`）：

```cpp
if (layers[il].rope_freqs != nullptr) return layers[il].rope_freqs;   // 模型自带
if (n_ctx_seq > hparams.n_ctx_orig_yarn) return layers[il].rope_long;
return layers[il].rope_short;
```

即：**超过训练长度就用 long 因子，否则用 short**。

### 4.4 attn_factor 的双重应用问题

`src/llama-context.cpp:173-178` 有一段注释：当 `yarn_ext_factor != 0` 时，需要把 `attn_factor` 再乘 `1/(1+0.1*ln(factor))` 抵消一次。原因是 kernel 内部已经按 mscale 缩放了一次，如果不抵消就会重复缩放。这是长上下文"调了参数但效果怪"的常见来源。

---

## 5. M-RoPE：多模态的 4D 位置

### 5.1 n_pos_per_embd = 4

`src/llama-hparams.cpp:232-233`：MROPE/IMROPE 的 `n_pos_per_embd()` 返回 4，其他返回 1。所以 `inp_pos` 的形状是 `[n_tokens * 4]`。

### 5.2 文本 token 的 4D 位置

`src/llama-graph.cpp:146-156`：

```cpp
// 文本 token：前 3 维相同，第 4 维为 0
pos_data[        i] = ubatch->pos[i];
pos_data[  n + i] = ubatch->pos[i];
pos_data[2n + i] = ubatch->pos[i];
pos_data[3n + i] = 0;
```

例子：文本 token 在 pos=7 -> `[7, 7, 7, 0]`。

### 5.3 图像/视频 token：四维坐标直接来自 batch

视觉 token 的 `ubatch->pos` 已经按 `[t, y, x, ?]` 排好（具体顺序由模型/转换决定），直接整段拷贝（`else` 分支 `:158-160`）。

例子（示意）：图像 patch `(t=0, y=3, x=5)` 可能对应 `[0, 3, 5, 0]`。

### 5.4 两种多模态布局

- `MROPE`：段式排布 `[t...t y...y x...x]`（`ggml.h:1847`）；
- `IMROPE`：交错排布 `[t t y x t t y x ...]`（`ggml.h:1848`）。

选用哪个由架构决定（§1.1 表）。**同一模型如果 MROPE/IMROPE 选错，视觉位置会完全错位**——这是多模态输出"答非所问"的常见根因之一。

---

## 6. 常见坑

| 现象 | 原因 | 定位 |
|------|------|------|
| 换模型后输出全是乱码 | NORM/NEOX 选错（架构映射表） | `src/llama-model.cpp:2364-2518` |
| 长上下文效果骤降 | `n_ctx > n_ctx_train` 但没启用 scaling | `:136-142`（类型 NONE 强制 freq_scale=1） |
| YaRN 调了没效果/过强 | `ext_factor` 为 0 或 `attn_factor` 双重缩放 | `:140-178` |
| 只转了部分维度 | `n_rot < head_dim`（partial rotary） | `src/llama-hparams.cpp:85-91` |
| 视觉模型位置错乱 | MROPE/IMROPE 布局与模型不匹配 | §5.4 |
| 超过 yarn 原始长度行为变化 | 自动切到 `rope_long` 因子 | `src/llama-model.cpp:1988-2001` |
| API 传 `rope_freq_base=0` | 表示"用模型自带值" | `src/llama-context.cpp:81` |

---

## 7. 学习路径

1. 用 `llama-cli` 跑一个 Llama 模型和一个 Qwen 模型，开 `LLAMA_LOG_INFO` 看 `rope_type`、`n_rot`、`freq_base` 日志；
2. 用 §2 的 d=8 表手算一遍 NORMAL 与 NEOX 的落点差异；
3. 用 §4.2 的公式手算你手上模型的 YaRN 修正区间；
4. 找一个 Qwen2-VL（MROPE）或 Qwen3-VL（IMROPE）模型，对照 §5 的 `[t,y,x]` 布局看输入位置；
5. 回 01 第③步，把 `inp_pos -> ggml_rope_ext -> Qcur/Kcur` 的图节点串起来；再读 09 看后端 kernel 如何对每个元素取 cos/sin。
