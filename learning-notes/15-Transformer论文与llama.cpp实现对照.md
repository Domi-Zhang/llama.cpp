# 精读：Transformer 论文元素 vs llama.cpp 实现对照

> 2026-08-17 修订：补充各对照点的数值例子（2×2 注意力、3 维 LayerNorm/RMSNorm 对比、d=2 RoPE、2 维 SwiGLU vs ReLU FFN、top-k 辨析）。
> 2026-12-08 补强：§9 改 Mermaid、新增「论文元素 -> 函数 -> 小节」三列表与现代变体对照表
> 学习目标：把《Attention Is All You Need》(Vaswani et al. 2017) 里的每个元素，在 llama.cpp 里找到对应实现，看清「什么没变 / 什么变了 / 为什么变」。
> 日期：2026-08-15 | 前置：读过 `00` 主流程与 `01` 解码器构图。
> 数学/思想前置（生疏先读再回）：本文的 RoPE 用 `00b/A1`（欧拉/二维旋转）、梯度消失/Pre-LN 用 `00b/A2`（链式法则）、「自回归=条件概率乘积」用 `00` 的 §1.5；位置编码必要性、训练 vs 推理视角暂无独立预备笔记，正文中现讲。
> 结论先行：**数学骨架几乎 1:1 保留，但为了让「自回归推理」又快又省，工程上做了三件事——改归一化顺序(Pre-LN)、换激活(SwiGLU/RoPE)、加缓存(KV cache/flash-attn)，并砍掉了 encoder。**

---

## 0. 一句话对照

| Transformer 论文 | llama.cpp 实现 |
|---|---|
| Encoder + Decoder(含 Cross-attention) | **Decoder-only**(无 encoder、无 cross-attention) |
| 多头注意力 `softmax(QK^T/√d_k)V` | `build_attn_mha`，公式逐字一致 |
| Add & Norm(Post-LN) | **Pre-LN** + RMSNorm |
| 正弦位置编码(加到嵌入上) | **RoPE**(旋转 Q/K) |
| FFN = 两层线性 + ReLU | **FFN = SwiGLU**(带门控) |
| 输出线性 + softmax | lm_head 线性 → logits → **采样器里 softmax** |

---

## 1. 多头注意力 Multi-Head Attention（几乎没变）

**论文**：`Attention(Q,K,V) = softmax(QK^T/√d_k) V`，拆 h 个头各自算，再 concat + 投影。

**llama.cpp**（`build_attn_mha :2066` 经典路径 `:2132-2176`）：
```cpp
kq  = ggml_mul_mat(k, q);                    // Q·K^T
kq = ggml_soft_max_ext(kq, kq_mask, kq_scale); // softmax(/√d_k + 因果掩码)
kqv = ggml_mul_mat(v, kq);                   // × V
```
- 缩放 `kq_scale = 1/√(n_embd_head)` 就是论文的 `1/√d_k`（`llama.cpp:122` 预算）。
- 多头：`ggml_permute` 把 `{n_embd_head, n_head, n_tokens}` 重排，让每个头在 dim 0/1 上并行。

**手算一遍（2 个 token、d=2、单头）**：让读者第一次真正"算过"一次注意力。取
```
Q = K = [[1, 0], [0, 1]]       # token 0 的查询/键指向第 0 维，token 1 指向第 1 维
V     = [[1, 2], [3, 4]]       # token 0 的值向量 (1,2)，token 1 的值向量 (3,4)
```
1. **Q·K^T**（行 × 列内积）：
   - `(0,0)` = `1·1 + 0·0` = 1　`(0,1)` = `1·0 + 0·1` = 0
   - `(1,0)` = `0·1 + 1·0` = 0　`(1,1)` = `0·0 + 1·1` = 1
   - 得 `QK^T = [[1, 0], [0, 1]]`
2. **缩放** `1/√d_k = 1/√2 ≈ 0.7071`：`[[0.7071, 0], [0, 0.7071]]`
3. **行 softmax**（暂不加掩码）：
   - 行 0：`exp([0.7071, 0]) = [2.028, 1]`，sum=3.028，权重 `α₀ = [0.6697, 0.3303]`
   - 行 1：`exp([0, 0.7071]) = [1, 2.028]`，sum=3.028，权重 `α₁ = [0.3303, 0.6697]`
4. **输出 = α · V**（对 V 的行加权求和）：
   - token 0 输出：`0.6697·[1,2] + 0.3303·[3,4] = [1.6606, 2.6606]`（主要取 V[0]=(1,2)，少量 V[1]）
   - token 1 输出：`0.3303·[1,2] + 0.6697·[3,4] = [2.3394, 3.3394]`（主要取 V[1]=(3,4)）

> 直觉：Q·K^T 算出"token i 对 token j 的关注度"，softmax 归一化为权重，再加权求和 V 得到输出。Q 与 K 越对齐（点积越大），关注度越高。注意第 3 步的 softmax 是**逐行**做的（每行对应一个 query，对它所有 key 的分数归一化）。

**变了什么**：
- **GQA**（`n_head > n_head_kv`）：论文每头一组独立 K/V，llama 让多个 Q 头共享一组 K/V，省缓存省算力，质量损失很小。
- **Flash-attention**（`cparams.flash_attn`）：`ggml_flash_attn_ext` 一个融合算子，分块算、不物化整张 `QK^T`，数学等价但省显存。（见 `02` 专题两条路径对比）

---

## 2. Add & Norm（顺序变了：Pre-LN）

**论文**：`LayerNorm(x + Attention(x))` —— 先算子层、再加残差、**最后归一化**，叫 **Post-LN**。

**llama.cpp**：反过来，**先归一化再算子层**（`01` 的 ①⑥ 步）：
```
inpL ──RMSNorm──▶ 子层(attn/ffn) ──▶ +残差──▶ 下一层
```
叫 **Pre-LN**。这个「小改动」很关键：梯度和激活的尺度更稳，深层可以不用 learning-rate warmup 也能训稳，推理也一致。

**另一个变化**：Llama 用 **RMSNorm** 替代 LayerNorm——只除均方根、不减均值（`build_norm :1162` 的 `ggml_rms_norm`），省一点计算，效果接近。

**手算对比（3 维向量）**：取 `x = [1, 2, 3]`，假设 γ=1、β=0（无仿射变换）。

| 步骤 | LayerNorm | RMSNorm |
|---|---|---|
| 减均值？ | 是：μ=(1+2+3)/3=2 | 否 |
| 除什么？ | 除标准差 σ | 除均方根 RMS |
| 中间量 | σ=√(((1−2)²+(2−2)²+(3−2)²)/3)=√(2/3)≈0.8165 | RMS=√((1²+2²+3²)/3)=√(14/3)≈2.1602 |
| 归一化结果 | `[(1−2)/0.8165, 0/0.8165, (3−2)/0.8165]`<br>= **`[−1.2247, 0, 1.2247]`** | `[1/2.1602, 2/2.1602, 3/2.1602]`<br>= **`[0.4629, 0.9258, 1.3887]`** |

> 直观区别：LayerNorm 把向量"中心化"（和为 0）再缩放，输出有正有负、关于 0 对称；RMSNorm **只缩放、不中心化**，输出的相对大小关系和原向量一致（仍满足 1<2<3），只是尺度被拉到 O(1)。Llama 选 RMSNorm 主要为省一次求和与减法，对推理速度有微弱好处；数值稳定性的讨论见附录 A；**为什么每层必须归一化（残差流幅度漂移）**见 `00c B2.5`。

---

## 3. 位置编码（编码方式变了：RoPE）

**论文**：固定正弦 `sin/cos`，**直接加到输入嵌入**上（绝对位置）。

**llama.cpp**：**RoPE（旋转位置编码）**，`ggml_rope_ext` 把旋转作用在 **Q/K 上**、不是加在输入上（`01` ③步）。结果 Q·K^T 自动带上「相对位置差」，外推性远好于论文的绝对正弦。

> 论文的 sin/cos 和 RoPE 的 sin/cos 是「同族不同用」：前者加在静止的嵌入上，后者旋转在 Q/K 上。

**最小数值例子（d=2，θ_base=10000）**：d=2 时只有一对（i=0），按附录 B 公式 `base_i = freq_base^(−2i/d)`，得 `base_0 = 10000^(−0/2) = 1`，于是旋转角 `θ(p) = p · 1 = p`（弧度，不是度数！）。

| 位置 p | θ(p) | cos θ | sin θ | 旋转矩阵 R(p) | R(p)·[1, 0] |
|---|---|---|---|---|---|
| 0 | 0 rad | 1.0000 | 0.0000 | `[[ 1.0000,  0.0000], [ 0.0000,  1.0000]]`（单位阵） | `[ 1.0000,  0.0000]`（不变） |
| 1 | 1 rad | 0.5403 | 0.8415 | `[[ 0.5403, −0.8415], [ 0.8415,  0.5403]]` | `[ 0.5403,  0.8415]` |
| 2 | 2 rad | −0.4161 | 0.9093 | `[[−0.4161, −0.9093], [ 0.9093, −0.4161]]` | `[−0.4161,  0.9093]` |

> 注意 p=1 时角度是 1 **弧度**（≈57.3°），不是 1°；`cos(1) ≈ 0.5403`、`sin(1) ≈ 0.8415` 都是计算器取弧度模式算出来的。

**验证 `R(1)^T · R(2) = R(1)`**（附录 B 的"相对位置"性质，这里取 q=2、p=1，差 q−p=1）：
```
R(1)^T = [[ 0.5403,  0.8415], [−0.8415,  0.5403]]      # 转置：对角不变、反对角取反

R(1)^T · R(2) 元素逐项算：
  (0,0): 0.5403·(−0.4161) + 0.8415·0.9093  = −0.2248 + 0.7653  ≈  0.5405
  (0,1): 0.5403·(−0.9093) + 0.8415·(−0.4161) = −0.4913 − 0.3502 ≈ −0.8415
  (1,0): −0.8415·(−0.4161) + 0.5403·0.9093 =  0.3502 + 0.4913  ≈  0.8415
  (1,1): −0.8415·(−0.9093) + 0.5403·(−0.4161) = 0.7653 − 0.2248 ≈  0.5405

R(1)^T · R(2) ≈ [[ 0.5403, −0.8415], [ 0.8415,  0.5403]] = R(1) = R(2−1)  ✓
```
（小数第 4 位后有舍入误差，理论上严格相等。）这正说明：query 在位置 1、key 在位置 2 时的内积 `⟨R(1)Q, R(2)K⟩ = Q^T R(1)^T R(2) K = Q^T R(1) K`，等价于 query 在位置 0、key 在位置 1 时的内积--只看相对差，与绝对位置无关。这就是 RoPE 是"相对位置编码"的数值验证。

---

## 4. 前馈网络 FFN（激活变了：SwiGLU）

**论文**：`FFN(x) = max(0, xW1+b1)W2+b2`，两层线性夹一个 **ReLU**。

**llama.cpp**（`build_ffn :1267`，SwiGLU）：
```
tmp = up·x            // 扩到中间维度(通常 4×n_embd)
cur = gate·x          // 并行门控分支
cur = swiglu_split(cur, tmp)  // = SiLU(gate(x)) ⊙ up(x)
cur = down·cur        // 缩回 n_embd
```
- 门控让网络能「选通」信息，比 ReLU 表达力强、效果更好。
- 中间维度 4× 与论文一致。
- **MoE 分支**：有 `ffn_gate_inp` 的层改走 `build_moe_ffn`（专家路由，见 `03`）。

**手算对比（2 维输入，SwiGLU vs ReLU FFN）**：取 `x = [1, 2]`，为方便对比设三个权重都为 2×2 恒等映射外加偏置，让 `up`、`gate` 输出可控：`up(x) = [1, 2]`（即 up 是恒等），`gate(x) = [−1, 3]`（线性映射，有正有负才能看出激活差异），`down` 恒等。

SwiGLU 路径（4 步）：
1. `up(x) = [1, 2]`，`gate(x) = [−1, 3]`
2. `SiLU(gate(x)) = gate(x) ⊙ σ(gate(x))`，其中 `σ` 是 sigmoid、`SiLU(z) = z·σ(z) = z / (1+e^{−z})`：
   - `SiLU(−1) = −1 · σ(−1) ≈ −1 · 0.2689 = −0.2689`
   - `SiLU( 3) =  3 · σ( 3) ≈  3 · 0.9526 =  2.8577`
   - 得 `SiLU(gate(x)) = [−0.2689, 2.8577]`
3. 逐元素乘：`SiLU(gate(x)) ⊙ up(x) = [−0.2689·1, 2.8577·2] = [−0.2689, 5.7154]`
4. `down`：输出 `[−0.2689, 5.7154]`

ReLU FFN 路径（同输入、W1 产生与 gate 相同的预激活 `[-1, 3]`、W2 恒等）：
1. `W1·x = [−1, 3]`
2. `ReLU([−1, 3]) = [0, 3]`（负数硬置零）
3. `W2`：输出 `[0, 3]`

| 输出 | 第 0 维 | 第 1 维 | 备注 |
|---|---|---|---|
| SwiGLU | −0.2689 | 5.7154 | 第 0 维漏一点负值过去，第 1 维被 up 路径放大 |
| ReLU FFN | 0 | 3 | 第 0 维硬归零，第 1 维原样通过 |

> 直观差异：ReLU 对负数**硬归零**（门完全关死），SiLU 是**软门控**（`z·σ(z)` 在 z<0 时是非零小负数，门"半开"）。再加上 SwiGLU 有 `up`、`gate` 两路并行（信息流不被门完全掐断，第 1 维 2.8577 × 2 = 5.7154 就是 up 路径放大的结果），整体表达力比单路 ReLU FFN 强。论文的 ReLU FFN 只有一路 `W1 → ReLU → W2`，参数量也更少（2 个矩阵 vs SwiGLU 的 3 个）。

---

## 5. 输出层与 softmax（位置变了：softmax 挪到采样器）

**论文**：输出线性 → **softmax** → 概率分布。

**llama.cpp**：`lm_head` 线性 → `t_logits`（原始分数，`01` 输出头）。**softmax 不在图里**，放到了采样器 `llama_sampler_softmax`（`05` 专题）——因为采样要保留原始分数做 temperature、top-k、top-p 等操作，softmax 太早做会丢信息。

**追问：top-k 在 logits 上做和在概率上做等价吗？** 因为 softmax 是**严格单调函数**（保序，大的 logits 仍对应大的概率），所以"挑 logits 最大的 k 个"和"挑概率最大的 k 个"得到的是**同一组 token**--仅筛选这一步完全等价。区别在后续：
- 在 logits 上做：先取 top-k logits，再 softmax 这 k 个（分母只含 k 项，剩下的概率重新分配给这 k 个）。
- 在概率上做：先 softmax 全部 logits，再取 top-k 概率（分母含全部词表，剩下的概率直接丢弃）。

两种做法选出的 token 集合相同，但**绝对概率值不同**（分母不同），所以温度、top-p 等后续操作如果接在后面，结果会有差异。这就是为什么工程上习惯"先在 logits 上裁 top-k，再 softmax"：省一次大词表的 exp 计算。详见 `05` 采样器专题。

---

## 6. 注意力掩码（没变）

**论文**：masked self-attention，防止某位置看到未来。

**llama.cpp**：`kq_mask`（经典路径 `ggml_soft_max_ext` 的 mask 参数）或 flash-attn 的 causal 标志。因果掩码 = 上三角置 -∞。

> 一个 3×3 因果掩码的逐行手算例子（query 0 只能看 key 0、query 1 看 0+1、query 2 看 0+1+2，配上原始分数和 softmax 后的权重）放在 `02-精读-Attention构图.md` 的"3x3 因果掩码例子"小节，这里不重复。

---

## 7. 论文没有、llama.cpp 新增的（推理优化三件套）

| 新增物 | 作用 | 对应专题 |
|---|---|---|
| **KV cache** | 缓存历史 K/V，自回归每步只算新 token 的 Q | `04` |
| **Flash-attention** | 融合算子，省显存、不物化 QK^T | `02` |
| **GQA / MQA** | 共享 K/V 头，省缓存省算力 | `01` |
| **量化**(GGUF/Q4 等) | 权重低比特存储，省显存省带宽 | `06` |
| **采样器**(top-k/top-p/temp) | 从 logits 挑下一个 token（论文是训练，不涉及） | `05` |

> 论文是**训练**视角（一次过整个序列、关注梯度）；llama.cpp 是**推理**视角（自回归逐 token、关注延迟与显存），所以这些优化论文里都没有。

---

## 8. 论文有、llama.cpp 没有的（架构差异）

- **Encoder**：原文 6 层 encoder 双向编码。llama 是 decoder-only，没有 encoder。
- **Cross-attention**（encoder-decoder attention）：decoder 每层要 attend 到 encoder 输出。llama 没有，只有自注意力。
- **编码器端位置编码**：随之消失。

> 为什么 decoder-only？生成式语言模型核心是「根据上文预测下一个 token」，self-attention + 因果掩码就够；去掉 encoder 参数更省、训练更简单。这也是 GPT 血脉与原文架构最大的分岔。

---

## 9. 一张图总结「变与不变」

```mermaid
flowchart LR
    subgraph P["论文（Attention Is All You Need）"]
        P1["多头注意力<br/>softmax(QK^T/sqrt(d))V"]
        P2["Add & Norm<br/>Post-LN"]
        P3["正弦位置编码<br/>加到 embedding"]
        P4["FFN = ReLU 两层线性"]
        P5["输出线性 + softmax"]
        P6["Encoder + Decoder<br/>+ cross-attention"]
    end
    subgraph I["llama.cpp"]
        I1["build_attn_mha<br/>公式不变"]
        I2["Pre-LN + RMSNorm"]
        I3["RoPE 旋转 Q/K"]
        I4["SwiGLU FFN"]
        I5["lm_head -> logits<br/>采样器里 softmax"]
        I6["Decoder-only"]
        I7["KV cache / Flash / GQA / 量化"]
    end
    P1 --> I1
    P2 --> I2
    P3 --> I3
    P4 --> I4
    P5 --> I5
    P6 --> I6
    I1 -.-> I7
```

✓ = 原样保留　▲ = 改了但理念同源　▪ = 工程优化　+ = 新增

### 9.1 论文元素 -> 函数 -> 本系列小节

| 论文元素 | llama.cpp 对应（file:line） | 本系列小节 |
|---|---|---|
| Scaled dot-product attention | `llm_graph_context::build_attn_mha`（`src/llama-graph.cpp:2066`） | `02` 全文 |
| 多头拆分 / concat / W_o | `build_qkv`（`src/llama-graph.cpp:1190`）、`build_lora_mm(wo)`（`:2264`） | `01` §3 |
| 因果掩码 + padding mask | `llama_kv_cache::set_input_kq_mask`（`src/llama-kv-cache.cpp:1715`） | `02` §因果掩码 |
| Add & Norm（Post-LN） | `build_norm`（`src/llama-graph.cpp:1154`），类型 `LLM_NORM_RMS` | `01` §4、`15` 附录 A |
| 正弦位置编码 | `ggml_rope_ext`（`src/models/llama.cpp:146/152`） | `01b` 全文、`15` 附录 B |
| FFN = Linear-ReLU-Linear | `build_ffn`（`src/llama-graph.cpp:1267`），`LLM_FFN_SILU`/`SWIGLU` | `01` §5 |
| Token embedding | `build_inp_embd(model.tok_embd)`（`src/models/llama.cpp:108`） | `01` §2、`11` |
| 输出线性 + softmax | `lm_head`（`src/models/llama.cpp:239`）+ `llama_sampler_softmax_impl`（`src/llama-sampler.cpp:289`） | `05` §7 |
| Weight tying | `output` 权重缺省复用 `tok_embd`（`08b §3`） | `08b` |
| Encoder / cross-attention | 无（decoder-only） | `15` §8 |
| （论文无）KV cache | `llama_kv_cache`（`src/llama-kv-cache.cpp`） | `04`、`04b` |
| （论文无）Flash-Attention | `ggml_flash_attn_ext`（`src/llama-graph.cpp:2106`） | `02` §在线 softmax |
| （论文无）采样策略 | `llama_sampler_chain`（`src/llama-sampler.cpp`） | `05`、`14` |

读这张表的方式：论文给的是**数学定义**，llama.cpp 给的是**图节点 + 内核**。同一行左边到右边不是「翻译」，而是「在推理约束下重新选型」——例如 softmax 从输出层搬到采样器，是因为推理要的是「下一个 token 的分布」而不是「整段输出的归一化」。

### 9.2 现代变体对照（论文之后发生了什么）

| 变体 | 改了什么 | llama.cpp 对应 | 笔记 |
|---|---|---|---|
| MHA | 论文原版：每头独立 K/V | `n_head_kv == n_head` | `02` |
| MQA | 所有 query 头共享 1 组 K/V | `n_head_kv == 1` | `02` §GQA |
| GQA | 每 `r = n_head/n_head_kv` 个 query 头共享一组 K/V | 隐式广播 `i02 = i12 / r2`（`ggml-cpu.c:1176`） | `02` §GQA、`04` §3 |
| MLA | K/V 压成低秩 latent，再解压 | `v_mla`/`llama_kv_cache_dsa` | `04b` §3.3、`02` §关键细节 6 |
| MoE | FFN 换成 top-k 专家 | `build_moe_ffn`（`src/llama-graph.cpp:1454`） | `03` |
| SWA | 只看最近 W 个 token | `set_input_kq_mask` 的窗口分支、`llama_kv_cache_iswa` | `02`、`04b` §3.2 |
| 线性注意力 / RNN | 固定大小状态替代 KV | `llama_memory_recurrent` | `04b` §3.5 |
| 长上下文外推 | RoPE 频率缩放 / YaRN | `ggml_rope_ext` 的 `ext_factor`/`beta_fast/slow` | `01b` |
| 多 token 预测 | 一次预测多个位置 | MTP/EAGLE 投机解码 | `19` |

一句话：**论文的骨架（attention + FFN + 残差 + 归一化）没变，变的是「K/V 怎么存、位置怎么编码、FFN 怎么稀疏、输出怎么采」。** 这四件事恰好就是本系列 02/03/04/05/14 五篇的主题。

---

## 附录 A：为什么 Pre-LN 训得比 Post-LN 稳（数值稳定性）

### 两种写法的区别
设一个 transformer 子层（attention 或 FFN）为函数 `F`，输入为 `x`：
```
Post-LN：y = LN( x + F(x) )        ← 先算子层、加残差、最后归一化（原论文）
Pre-LN ：y = x + F( LN(x) )        ← 先归一化、算子层、再加残差（llama.cpp）
```

### 关键在「残差捷径」是否被归一化稀释
深层网络能训稳，靠的是残差 `x + F(x)` 里的**恒等路径 `x`**——它像一条高速通道，让信号和梯度能「直通」很多层而不被放大/缩小。

**Post-LN 的问题**：`LN` 在残差相加**之后**，把整条和 `x + F(x)` 重新缩放。于是恒等路径 `x` 也被这个缩放顺便乘了。`LN` 的缩放因子近似 `1/σ`（σ 是残差流的均方根）。训练早期各层输出还没校准，残差流的 σ 忽大忽小：
- σ 很小时 → `1/σ` 很大 → 经过 LN 的梯度被放大 → **梯度暴涨**，发散
- 这就是论文必须用 **learning-rate warmup** 的原因——先用小学习率熬过前几百步的梯度不稳定期

**Pre-LN 为什么稳**：`LN` 放在 F **里面**、残差相加**之前**。恒等路径 `x → x + F(LN(x))` 完全**不经过** LN，它对梯度的贡献是恒等矩阵 I（导数是 1）。于是：
- 从输出往回穿过 L 层残差时，梯度沿恒等路径的乘积 ≈ 1，**不随层数衰减**（不会梯度消失）
- 同时 `LN(x)` 把 F 的**输入**归一化到 O(1)，F 内部数值也可控，不会中途爆掉
- 结果：深层无需 warmup 也能训稳。这就是 Llama/GPT 血脉几乎全用 Pre-LN 的原因

### 代价与后续
- Pre-LN 的归一化离输出更远，理论上同深度下表达略逊于 Post-LN（所以有些近作又在重新审视，或用「sandwich LN」等变体）
- 但 llama.cpp 是**推理**，用的是训练好、已 Pre-LN 的权重，只需按模型对应的位置照做即可（`build_graph` 里就是先 norm 后子层）

---

## 附录 B：RoPE 旋转矩阵怎么构造（公式拆解）

RoPE 出自 *RoFormer: Enhanced Transformer with Rotary Position Embedding*（Su et al. 2021）。

### 1) 把每头向量拆成二维对
Q/K 的每头维度是 `d = n_embd_head`。把相邻两维当成一个二维点（复平面）：
```
(x_{2i}, x_{2i+1})  →  z_i = x_{2i} + i·x_{2i+1}      i = 0,1,...,d/2-1
```
即共有 `d/2` 个「对」。llama 里 `n_rot == n_embd_head`（`src/models/llama.cpp:103` 断言），所以**所有维度都参与旋转**。

### 2) 每个对定义一个旋转角
位置 p 处、第 i 对的角度：
```
θ_i(p) = p · base_i        base_i = freq_base^( -2i/d )
```
`freq_base` 默认 10000（与论文正弦编码同一套几何频率思路）。于是：
- **低维度（i 小）**：base_i 大 → 周期长 → 旋转慢 → 捕捉粗粒度/长程位置
- **高维度（i 大）**：base_i 小 → 周期短 → 旋转快 → 捕捉细粒度/短程位置

### 3) 施加旋转
对第 i 对做 2D 旋转：
$$
x'_{2i} = x_{2i}\cos\theta_i(p) - x_{2i+1}\sin\theta_i(p), \qquad
x'_{2i+1} = x_{2i}\sin\theta_i(p) + x_{2i+1}\cos\theta_i(p)
$$
写成块对角矩阵，每个块是 2x2 旋转阵：
$$
R(p) = \mathrm{diag}\big(R_0(p), \ldots, R_{d/2-1}(p)\big), \qquad
R_i(p) = \begin{pmatrix} \cos\theta_i(p) & -\sin\theta_i(p) \\ \sin\theta_i(p) & \cos\theta_i(p) \end{pmatrix}
$$
作用在 Q/K 上：`Q' = R(p)·Q`，`K' = R(p)·K`（同一套 R，同一位置）。

### 4) 为什么是「相对位置」（核心性质）
两个旋转阵的乘积仍是旋转，且角度相减：
```
R(p)^T · R(q) = R(q − p)
```
于是 query（位置 p）和 key（位置 q）的内积：
```
⟨R(p)Q, R(q)K⟩ = Q^T R(p)^T R(q) K = Q^T R(q−p) K
```
**只依赖相对位置差 (q−p)**，与绝对位置无关。这就是 RoPE 是「相对位置编码」的原因，也是它比论文「绝对正弦 + 加在嵌入上」外推性更好的数学根源。

> **直观版：a、b、ω 三者的分工**。设 query 在位置 `a`、key 在位置 `b`、某对特征的步频 `ω`，则两个 token 各自被旋转 `a·ω`、`b·ω`，进入内积的却只有 `(b−a)·ω`——`a`、`b` 的绝对值被消掉了，剩下的只有「位置差 × 步频」。步频 ω 就是把「位置差」换算成「参与点积的旋转角」的那个系数；为什么需要一整套由小到大的 ω，也是因为单个 ω 覆盖不了从近邻到远方的所有尺度。用度数举例：ω=30°/步时，同位置(b−a=0)→0°，差 2 步→−60°；无论 `a`、`b` 本身是 (3,1) 还是 (10,8)，只要差 2 步结果就相同。

### 5) 为什么 RoPE 能和谐共存、不干扰向量语义？

这是「旋转编码位置」最关键也最反直觉的一点：位置被"焊"进向量，为什么语义不被打乱？

**核心是"正交旋转（isometry）"——它只改方向、不改长度**，两个性质叠加：
- 旋转保范数：`‖R v‖ = ‖v‖`；
- 旋转保内积：`⟨R u, R v⟩ = ⟨u, v⟩`（两个向量**一起转同一个角**，点积完全不变）。

再看 attention 的核心内积（沿用上面符号 `R(a·ω)q`、`R(b·ω)k`）：

```
Q_a·K_b = qᵀ R((b−a)·ω) k
```

于是注意力的分数被拆成**两个彼此正交的自由度**：
- **语义** 落在向量的「长度」和「模型学出来的方向结构」上——对任意共同旋转都不变；
- **位置** 只在那个「相对旋转角 `(b−a)·ω`」里。

两者互不覆盖，就像极坐标系里「模（语义）」与「辐角（位置）」是两个独立的量。**直觉验证**：取 ω=30°/步，`q=k=[1,2]`，各自转 90° 后 `q'=R90q=[−2,1]`、`k'=R90k=[−1,3]`，点积 `(−2)(−1)+1·3=5`，与未旋转 `1·1+2·2=5` 完全相同——**这是"同位置"（差 0 步）的情况：无论绝对位置是 0、3 还是 100，自己 attend 自己 的分数恒等于纯词义点积**。不同的只是差模旋转：`q=[1,0]`、`k=[1,0]` 时，差 0 步=1、差 1 步(30°)=0.866、差 3 步(90°)=0——距离越远分数越低，而这正是"相对角"单独加的几何因子，`[1,0]` 这个词义本身没变。

### 6) 为什么只转 Q/K、不转 V？

注意力输出是：`output = softmax(Q·Kᵀ) · V`。分工不同：
- **Q、K 决定"该不该看、看多用力"**——需要比位置，所以要转，位置差通过 `Q·K` 变成分数；
- **V 决定"搬什么内容过去"**——它只是被 `softmax(QKᵀ)` 当系数做加权求和，**位置已经编码进权重里了，V 自己再带位置反而多余**。

把 V 也旋转是"有害"的：V 加权求和后**直接进残差流、一路流向后续各层与 logits**，如果 V 也带位置角，就等于把「相对位置差」写进内容向量本身，和真正的语义特征抢信息、互相覆盖——这正是"位置只进对齐平面、不进累积平面"的职责分离。

**工程收益正好对上 `04` 的 K-shift**：位置平移(`seq_add`)后只有 K 需要反着转回去(K-shift)，V 原封不动，省一半重算；若 V 也转，滑窗就得 K、V 一起重转，贵得多。

### 7) 在 llama.cpp 里对应
| 概念 | 代码/参数 |
|---|---|
| 位置 p | `inp_pos`（每个 token 一个位置号） |
| 基频 `freq_base` | `hparams.freq_base`（Llama 默认 10000） |
| 缩放 `freq_scale` | `hparams.freq_scale_train/freq_scale` |
| 长文本因子 | `rope_factors`（Llama3 系列，`model.get_rope_factors`，对 base 频率做 YaRN 式缩放以扩展上下文） |
| 旋转实现 | `ggml_rope_ext`（`src/models/llama.cpp:146-156` 对 Q/K 各调一次） |

> 细节：`ggml_rope_ext` 实际按`对`逐对算 `cos/sin` 再乘，与上面公式逐字一致；`n_rot` 控制参与旋转的维度数（llama 全参与）。

---

## 追问方向
- 逐行把 `build_attn_mha` 经典 vs flash 两条路径的数学等价性算一遍（`02`）
- RoPE 的 Llama3 长文本 `rope_factors` 具体怎么缩放基频（可查 YaRN / `llama_get_rope_factors`）