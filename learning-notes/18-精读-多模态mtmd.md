# 18 - 多模态（mtmd / mmproj）

> 定位：多模态不是"另一个 Transformer"，而是"先用一个独立编码器把图像/音频变成 embedding，再当成 token embedding 喂给 LLM"。本篇讲这套管线的代码落点。
> 前置：01（图的输入 embedding 路径）、04/16（KV 与多序列）、12b（server 状态限制）。
> 衔接：读完本篇可看 08b（mmproj 作为独立 GGUF 如何加载）、09/09b（编码器在 GPU/CPU 上跑）、02（非因果 attention）；音频/视频只讲接口差异，不深入各模型预处理。
> 日期：2026-12-07 | 状态：完成

---

## 0. 两张 GGUF：文本模型 + mmproj

多模态模型在 llama.cpp 里被拆成两个文件（`tools/mtmd/README.md:21-29`）：

```
text model GGUF      : 语言模型（llama_context 的主角）
mmproj GGUF          : 视觉/音频编码器 + projector（ViT + 投影层）
```

为什么要拆：

- 视觉模型的预处理与投影差异巨大，放进 `libllama` 会污染核心；
- 编码器可以独立量化/offload/更新；
- `libllama` 只认 embedding，不关心它来自文本还是图像。

```mermaid
flowchart LR
    IMG["RGB 图像 / PCM 音频"] --> BMP["mtmd_bitmap"]
    BMP --> PRE["preprocessor<br/>resize / normalize / patchify / tiles"]
    PRE --> CH["mtmd_input_chunk<br/>text chunk / image chunk"]
    CH --> ENC["clip 编码器（mmproj）<br/>ViT + projector"]
    ENC --> EMB["embedding<br/>[n_embd_inp, n_tokens]"]
    EMB --> LLM["llama_decode<br/>（ubatch.embd 路径）"]
    TXT["文本 token"] --> LLM
```

---

## 1. 术语（`tools/mtmd/README-dev.md:11-16`）

| 术语 | 含义 |
|------|------|
| bitmap | 原始输入：RGB 图像或 PCM 浮点音频 |
| tiles / slices | llava-uhd 类模型把大图切成的小块 |
| chunk | `mtmd_input_chunk`：预处理后可送 `mtmd_encode_chunk` 的一段（文本块或媒体块） |
| marker | prompt 里的占位符（默认 `<__media__>`），被替换成媒体块 |

---

## 2. 端到端：一条带图请求

### 2.1 输入 prompt 与 chunks

`mtmd_tokenize`（`tools/mtmd/mtmd.h:261-281`）要求 marker 数量与 bitmap 数量相等。文档给的例子：

```
prompt: "here is an image: <__media__>\ndescribe it in detail."
=> 3 个 chunk:
   1) "here is an image: <start_of_image>"   （text）
   2) (image/audio tokens)                     （image）
   3) "<end_of_image>\ndescribe it in detail." （text）
```

### 2.2 完整时序（server）

```mermaid
sequenceDiagram
    autonumber
    participant C as 客户端
    participant S as server
    participant MT as mtmd
    participant CL as clip（mmproj）
    participant L as llama_context

    C->>S: POST /v1/chat/completions（含 image_url）
    S->>S: 解码图片 -> mtmd_bitmap
    S->>MT: mtmd_tokenize(prompt, bitmaps)
    MT-->>S: chunks = [text, image, text]
    S->>L: 先把 text chunk 作为普通 token decode
    S->>MT: mtmd_batch_init / add_chunk / batch_encode
    MT->>CL: 预处理 + 视觉编码 + projector
    CL-->>MT: embedding
    S->>L: mtmd_helper_decode_image_chunk(embd, pos, seq)
    S->>L: 后续 text chunk 继续 decode
    S-->>C: SSE/JSON 回答
```

server 的接入点：

- 加载 mmproj：`mtmd_init_from_file(mmproj_path, model, mparams)`（`server-context.cpp:1257`）；
- 每个 slot 的 prompt 里存 chunks（`server_prompt.tokens` 支持 mtmd，12b §4）；
- prefill 时遇到媒体 chunk 调 `slot.process_mtmd_chunk`（`server-context.cpp:696-780`）；
- 媒体编码 + 解码由 `mtmd_batch_encode` + `mtmd_helper_decode_image_chunk` 完成（`:716-779`）。

---

## 3. 预处理与分块（`mtmd.cpp` tokenizer）

`mtmd_tokenize` 内部是一个 `mtmd_tokenizer`（`mtmd.cpp:814-...`）：

1. 扫描 prompt，按 marker 切文本/媒体；
2. 媒体 bitmap -> `clip_image_u8` -> `image_preproc->preprocess()`（`mtmd.cpp:1074-1082`）；
3. 预处理产出可能是**单图**，也可能是 **tiles 网格 + overview**（llava-uhd 风格，`mtmd.cpp:1089-1175`）：

```
原图 -> 网格 n_row x n_col 个 slice + 1 个缩略图
文本侧插入：
  <ov_img_start> overview <ov_img_end>
  <slices_start>
    <sli_img_start> slice(0,0) <sli_img_end> ...
  <slices_end>
每个 slice 是独立的 image chunk
```

4. 视频/多帧：lazy bitmap（`mtmd.h:177-204`）按需回调逐帧，避免一次性载入整个视频；Qwen-VL 类会把连续帧合并成一个 chunk（`README-dev.md:23`）。

数字例子：

```
一张 1024x768 图，tile 大小 336，grid 3x2：
  chunks = 1 overview + 6 slices = 7 个 image chunk
  每个 chunk 的 n_tokens 由 patch size 决定（例如 576）
  -> 总共约 7*576 = 4032 个视觉 token（不是 1 个 token！）
```

这就是为什么多模态请求的 prompt 会突然"变长"很多。

---

## 4. 编码：clip（mmproj）

### 4.1 接口

```cpp
// tools/mtmd/clip.h:83-85
bool clip_image_encode      (clip_ctx * ctx, int n_threads, const clip_image_f32 * img, std::vector<float> & out_vec);
bool clip_image_batch_encode(clip_ctx * ctx, int n_threads, const clip_image_f32_batch * imgs, std::vector<float> & out_batch_embd);
```

mtmd 封装成 `mtmd_encode_chunk`（`mtmd.h:286-295`）：文本 chunk 被忽略，只编码媒体 chunk；输出用 `mtmd_get_output_embd` 取，大小：

```
n_bytes = llama_model_n_embd_inp(model) * n_tokens(chunk) * sizeof(float)
```

### 4.2 两个关键差异

- **非因果 attention**：部分模型（如 Gemma3）编码图像时需要看整张图，`mtmd_decode_use_non_causal` 为 true 时调用 `llama_set_causal_attn(lctx, false)`（`mtmd-helper.cpp:290-294`）；
- **M-RoPE 位置**：视觉 token 的位置不是一维递增，而是 `(t, y, x)`（`mtmd.h:249-259`），由 `mtmd_image_tokens_get_decoder_pos` 给出，helper 里设置 2D 位置（`mtmd-helper.cpp:270-288`）。

---

## 5. 把 embedding 喂回 LLM

### 5.1 走的是 `ubatch.embd` 路径

普通文本走 `ubatch.token`；多模态走 `ubatch.embd`（00 §4.2 的两个字段）。构图时 `llm_build_inp_embd` 直接使用 `inp->embd`，不再查 `token_embd` 表（01 的输入路径）。

### 5.2 helper 的批处理

`mtmd_helper_decode_image_chunk`（`mtmd-helper.cpp:242-...`）：

```
n_img_batches = ceil(n_tokens / n_batch)
for each batch:
  batch_embd_view = get_view(offset, n_tokens_batch)
  llama_decode(lctx, batch_embd_view)
```

位置设置：

- 普通模型：`pos = n_past + i`；
- M-RoPE：按 chunk 的 2D 位置生成。

> TODO 注释（`:293`）：非因果模式下应保证一次只处理一张图，且 `n_ubatch` 要装得下整张图。

---

## 6. server 集成要点

### 6.1 参数

| 参数 | 作用 |
|------|------|
| `--mmproj PATH` | 指定编码器 GGUF |
| `--mmproj-use-gpu` | 编码器是否上 GPU |
| `--image-min/max-tokens` | 动态分辨率模型限制视觉 token 数 |
| `--mtmd-batch-max-tokens` | 编码批上限（默认 1024） |

### 6.2 被禁用的功能

加载 mmproj 后 server 会强制关闭：

- `ctx_shift`（`server-context.cpp:1264-1267`）：图像 chunk 可能包含多个 token，移位会破坏对齐；
- `n_cache_reuse`（`:1269-1272`）：复用检查点对多模态不安全。

所以 12b 的 prompt cache/slot save 对多模态要格外小心（代码里 `check_no_mtmd` 直接拒绝）。

### 6.3 请求例子

```bash
curl -s http://localhost:8080/v1/chat/completions -d '{
  "messages":[{"role":"user","content":[
      {"type":"text","text":"描述这张图"},
      {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,..."}}
  ]}]
}'
```

server 会把 `image_url` 解码成 bitmap，在模板里替换成 media marker，再走 §2 的流程。

---

## 7. mmproj 的获取

```bash
python convert_hf_to_gguf.py <hf_model_dir> --mmproj
# 输出：mmproj-<name>.gguf
```

（`convert_hf_to_gguf.py:117-118`；只有部分视觉模型支持，列表见 `docs/multimodal.md`，旧模型用 `tools/mtmd/legacy-models` 的脚本。）

---

## 8. 常见坑

| 现象 | 原因 | 定位 |
|------|------|------|
| `number of bitmaps not matching markers` | prompt 里 marker 数与图片数不等 | `mtmd.h:273-275` |
| 视觉 token 太多撑爆上下文 | tiles/动态分辨率展开 | §3、`--image-max-tokens` |
| 图像回答错位/乱答 | M-RoPE 位置或 IMROPE 布局不匹配 | §4.2、01b §5 |
| 非因果模型输出异常 | 忘记 `set_causal_attn(false)` | `mtmd-helper.cpp:290-294` |
| 多模态 slot 无法保存/复用 | `check_no_mtmd` / ctx_shift 禁用 | `server-context.cpp:1264`、12b §7 |
| GPU 显存暴涨 | mmproj 编码器也占显存 | `--mmproj-use-gpu`、08b §5 |
| 视频内存爆 | 没用 lazy bitmap 逐帧 | `mtmd.h:177-204` |
| 音频采样率不对 | 没查 `mtmd_get_audio_sample_rate` | `mtmd.h:142-144` |

---

## 9. 学习路径

1. 用 `llama-mtmd-cli` 跑一个 LLaVA/Qwen-VL 小模型，观察 token 数如何随图片尺寸增长；
2. 用 `llama-debug-template-parser`? 不适用；改看 server 日志 `encoding mtmd batch from idx`；
3. 读 `mtmd_tokenize` 的 chunk 切分与 llava-uhd 分支；
4. 读 `mtmd_helper_decode_image_chunk` 的位置设置，对照 01b 的 M-RoPE；
5. 回 08b 看 mmproj 如何被当作独立模型加载，回 09/09b 看编码器在 GPU/CPU 上如何执行。
