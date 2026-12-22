<div align="center">

# `comfyui-moss-accel`

**面向 MOSS-Image 的零训练 DiT 跳步加速节点 & 精简 Qwen3.5-9B 文本编码器加载器。**

[English](README.md) · **简体中文** · [Hugging Face（工作流与对比图）](https://huggingface.co/kefallrain/comfyui-moss-accel)

<a href="#快速上手">快速上手</a> · <a href="#示例工作流">示例工作流</a> · <a href="#预设档位">预设档位</a> · <a href="#实测数据">实测数据</a> · <a href="#局限与边界">局限与边界</a> · <a href="#测试">测试</a>

<br>

<a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-1f2328?style=flat-square"></a>
<img alt="ComfyUI v0.46+ V3 API" src="https://img.shields.io/badge/ComfyUI-v0.46%2B%20V3%20API-e8590c?style=flat-square">
<img alt="无需额外 pip 依赖" src="https://img.shields.io/badge/deps-%E6%97%A0%E9%A2%9D%E5%A4%96%20pip-0f766e?style=flat-square">
<a href="README.md"><img alt="双语文档" src="https://img.shields.io/badge/docs-EN%20%7C%20%E4%B8%AD%E6%96%87-1f2328?style=flat-square"></a>

</div>

<br>

<table>
  <tr>
    <td width="25%" valign="top">
      <b><code>+53.1%</code> 吞吐</b><br>
      <sub><b>耗时 <code>-34.7%</code></b> · RTX 5080</sub><br><br>
      双段 <code>1024 → 1456</code>：原版 <code>25+9</code> <code>16.20 s</code> 压到 <code>fast+refine 25+7</code> <code>10.58 s</code>，锐度比 <code>0.985×</code>。
    </td>
    <td width="25%" valign="top">
      <b>Base 免训练参考</b><br>
      <sub><b>20 步 · 33 NFE</b> 对照 50 步 Base</sub><br><br>
      <code>tcfg_20</code> 前 13 步用完整 CFG，后 7 步只算正向，无需加速 LoRA。
    </td>
    <td width="25%" valign="top">
      <b><code>36.3 s</code> 出 2 MP</b><br>
      <sub><b>RTX 4060 Ti 16 GB</b> · 32 GB 内存</sub><br><br>
      两遍 <code>fast_50</code> + <code>refine</code>（<code>1728×1152</code>）比单跑不加速 1 MP（<code>45.5 s</code>）<b>反快 20.3%</b>。
    </td>
    <td width="25%" valign="top">
      <b><code>4.93–7.94 GB</code> 编码器</b><br>
      <sub><b>瘦身 Qwen3.5-9B</b> 加载节点</sub><br><br>
      <code>aimdo</code> MMAP W8A16（<code>0.73 s</code> 组装、<code>+0.13 GB</code> 内存增量，绕开 <a href="https://github.com/Comfy-Org/ComfyUI/issues/18019">#18019</a>）及 <code>4.93 GB</code> W4A8/FP8。
    </td>
  </tr>
</table>

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/assets/02-benchmark-and-limits-zh.png" alt="双段实测与边界" width="880">
</p>

**原理简述**：当 `CFG > 1` 时，常规采样每步需要正、负向两次 DiT 前向；**MOSS-Image Accelerate** 在前段完整 CFG 热身后，让后续排程步只算正向（`C` 步复用引导差，局部重绘 `N` 步省略引导），或在去噪 `x0` 空间按 `sigma` 线性外推整步跳过（`S` 步）。2× 放大下水粉厚涂与 90s 赛璐璐风格 LoRA 笔触保留完整（同种子 `RGB rel-L2 0.0645`，并非逐像素一致）。

---

## 快速上手

除 ComfyUI 本体外**无需安装任何额外 `pip` 包**（基于 ComfyUI `v0.46.0` V3 节点接口编写）。

### 1. 克隆到 `ComfyUI/custom_nodes/` 并重启

```bash
git clone https://github.com/lepetitprince716-prog/comfyui-moss-accel.git ComfyUI/custom_nodes/comfyui-moss-accel
```

重启 ComfyUI 完成节点注册。

### 2. 接在采样器前的 `MODEL` 连线上（或直接拖入示例工作流）

```text
UNETLoader -> (MOSSQuantLoRADelivery) -> ModelSamplingAuraFlow -> MOSS-Image Accelerate -> KSampler
```

> [!TIP]
> [`workflows/`](workflows/) 中的示例工作流文件名均为占位符（`moss_image.safetensors`、`qwen3.5_9b.safetensors`、`flux2_vae.safetensors`、`style_lora.safetensors`），拖入画布后请在加载器节点里选择本机实际模型文件。

### 3. 附带瘦身 Qwen3.5-9B 文本编码器加载节点

针对已剔除 T2I 无用 `lm_head` / `visual` / `mtp` 权重的瘦身版 Qwen3.5-9B：
- **`Load MOSS Row-W8A16 Slim Text Encoder`**（`MOSSRowW8A16CLIPLoader`）：加载无 `comfy_quant` 元数据的 `7.94 GB` 未旋转每行 INT8 权重 + BF16 激活版本；在 ComfyUI `v0.46+` 下原生接入 `aimdo` `ModelMMAP` 与 `ModelPatcherDynamic`（冷组装仅 `0.73 s`、CPU 私有内存增量 `+0.13 GB`，老版本自动回退流式零 `mmap` 读取），并绕开 `layer.load_state_dict(..., strict=False)` 在 `v0.46` 下触发的 22 GB FP32 补零内存泄漏（见 [Comfy-Org/ComfyUI#18019](https://github.com/Comfy-Org/ComfyUI/issues/18019)）。遇到官方 `int8_convrot` / `w4a8_gptq` 等含 `comfy_quant` 的权重时会在加载前直接报错拦截，避免静默跳过 ConvRot 旋转导致出图花屏。
- **`Load MOSS Slim Text Encoder (W4A8 / FP8)`**（`MOSSSlimCLIPLoader`）：`<1 ms` 仅读文件头识别键位，直接加载 `4.93 GB` 瘦身 W4A8/FP8 版本（适合 8–12 GB 显卡）。

本仓库不单独托管 `qwen3.5_9b_row_w8a16_slim.safetensors`。若使用 [`Comfy-Org/MOSS-Image`](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) 提供的官方文本编码器（`qwen3.5_9b_w4a8_gptq.safetensors` `7.34 GB`、`qwen3.5_9b_int8_convrot.safetensors` `9.75 GB` 或 `qwen3.5_9b_bf16.safetensors` `19.31 GB`），请将示例工作流中的 `MOSSRowW8A16CLIPLoader` 替换为 ComfyUI 原生 `CLIPLoader`（`type` 选 `moss_image`）或 `MOSSSlimCLIPLoader`。

每次采样输出一行日志，例如：
`MOSS-Image Accelerate: preset fast, 25 steps (coverage 1.00, 25.00 equivalent steps), plan FFFFFFFFFCSFCSFCSFCSFCSFF, forwards 35 of 50 (plan 35), served F15 C5 S5`。
其中 `coverage` 表示本次采样覆盖完整噪声曲线的比例，见下文「局部去噪与等效步数密度」。

### 可选：量化底模的 LoRA 和 LoKr 加载节点

在 `MODEL` 连线上使用 **MOSS Quant LoRA Delivery**（`MOSSQuantLoRADelivery`），代替 `LoraLoaderModelOnly` 加载同一批适配器。`style`、`speed`、`character` 三槽从 ComfyUI 的 `loras` 目录读取 `.safetensors`，各自可设正、负强度。选 `(none)` 或强度为 `0` 时跳过该槽。节点只处理扩散模型的线性层，跳过文本编码器张量，对不支持或找不到目标的扩散模型张量报错。

所有模式都能在同一层或同一 QKV 切片上混用 LoRA 和 LoKr。LoKr 需要两个完整矩阵（`lokr_w1`、`lokr_w2`），只按槽位强度缩放。三种残差模式直接将这两个矩阵作用于激活值，不改写底模权重。

`reference_fp32` 用 FP32 计算残差，求和后只转回一次模型输出的精度。两种 BF16 模式都会拼接 LoRA 的秩，并用 BF16 计算 LoKr。默认是 `packed_bf16`：RTX 5080、ComfyUI 0.46、24 NFE、`832 × 1248`，挂一个或两个适配器采样都是 `5.4 s`；`reference_fp32` 挂一个约 `10 s`，挂两个 `38`～`48 s`。在互不重叠的 BF16 输出切片上，`packed_bf16_addmm` 还会融合 LoRA 上投影与加法。在原生 MOSS INT8 ConvRot 块中，上投影的适配器在 SiTU 前生效。下投影的适配器和底模共用舍入后的激活值，只有底模做 ConvRot 旋转。其他挂钩层走常规模块前向。BF16 缓冲在第一步之前拼好，显存不够时会先卸下文本编码器等闲置模型。适配器缓冲留在执行设备上，ComfyUI 卸载钩子时释放，不计入 DynamicVRAM 的权重预算。

选择 `fast_convrot_bake` 后，常驻显存的 INT8 ConvRot 层在注入时合并全部适配器。每个投影在旋转前叠加权重增量，只重新量化一次，推理时无需前向钩子。分时载入或不支持的层仍用 `packed_bf16`。重新量化可能改变画面细节。

如果 DynamicVRAM 按需调入权重，可用 `--disable-dynamic-vram` 启动 ComfyUI，并为模型预留足够显存。`backup_device=gpu` 在显存中保留一份原始 INT8 权重和缩放因子。显存紧张时可选 `cpu_pinned`，代价是换用适配器时要在内存和显存之间传输数据。ComfyUI 解除注入时逐字节恢复原值。合并期间请勿并行运行共享同一底模的其他副本。

---

## 示例工作流

拖入画布用 `.json`，Prompt API 用 `.api.json`；NFE 为实际 DiT 前向次数，非步数。

**MOSS-Image-Base** 先用 `tcfg_20`（Euler 20 步，33 NFE）作为免训练参考。要快就用 17 NFE 画布：比 20 NFE 更省时间，[能直接用的图也更多](#rtx-5080-上的-17-nfe)。20 NFE 重启 AB2 仅供速度对照，即便种子相同，手部结构和招牌文字也可能变形。

| 方案 | 画布 UI | API | 内置预设与步数 |
|---|---|---|---|
| MOSS-Image 双段 | [JSON](workflows/moss_accel_two_pass.json) | [JSON](workflows/moss_accel_two_pass.api.json) | `fast` (25) → `refine` (7) |
| Base-50 双段 2 MP | [JSON](workflows/moss_base50_fast50_two_pass.json) | [JSON](workflows/moss_base50_fast50_two_pass.api.json) | `fast_50` (50) → `refine` (9) |
| OPD 海报（仅 SFT 旧版） | [JSON](workflows/moss_opd12_refine7_poster.json) | [JSON](workflows/moss_opd12_refine7_poster.api.json) | 12 步 CFG 1 蒸馏 → `refine` (7) |
| **Base 免训练参考** | [JSON](workflows/moss_base_tcfg20.json) | [JSON](workflows/moss_base_tcfg20.api.json) | `tcfg_20`，20 步 / 33 NFE（约 3.0×） |
| **Turbo v1.3 模板** | [JSON](workflows/moss_base_turbo_v13_8nfe.json) | [JSON](workflows/moss_base_turbo_v13_8nfe.api.json) | Euler 8 步 / 8 NFE，`tail_dense`，shift 5，幂次 1.4 |
| Base 重启 AB2（4× 甜点） | [JSON](workflows/moss_base_ab2_24nfe.json) | [JSON](workflows/moss_base_ab2_24nfe.api.json) | `tcfg_15`，15 步 / 24 NFE（约 4.0×） |
| Base 重启 AB2（速度对照） | [JSON](workflows/moss_base_ab2_20nfe.json) | [JSON](workflows/moss_base_ab2_20nfe.api.json) | `tcfg_15_reuse20`，15 步 / 20 NFE（约 5.0×） |
| Base 重启 AB2，10 步 | [JSON](workflows/moss_base_ab2_17nfe.json) | [JSON](workflows/moss_base_ab2_17nfe.api.json) | `exact` 配 `FFFFFFFNNN`，10 步 / 17 NFE（约 5.9×） |
| Base CFG 复用 + 重启 AB2（5.3× 极速） | — | [JSON](workflows/moss_base_ab2_19nfe.api.json) | `tcfg_15_reuse19`，15 步 / 19 NFE（约 5.3×） |
| 全家桶：量化 LoRA + 重启 AB2 | [JSON](workflows/moss_base_quant_lora_ab2_24nfe.json) | — | `MOSSRowW8A16CLIPLoader` + `MOSSQuantLoRADelivery` + `tcfg_15`（24 NFE） |
| Base Turbo v1 独立底模（10 NFE） | [JSON](workflows/moss_base_turbo_10nfe.json) | [JSON](workflows/moss_base_turbo_10nfe.api.json) | 10 步 / 10 NFE（`BasicGuider`、`euler` + `MOSSTailDenseScheduler(tail_power=1.4)`，独立 INT8/BF16 底模，可叠原生风格 LoRA） |
| Base Turbo v1 加速 LoRA（10 NFE） | [JSON](workflows/moss_base_turbo_lora_10nfe.json) | [JSON](workflows/moss_base_turbo_lora_10nfe.api.json) | 10 步 / 10 NFE（`BasicGuider`、`MOSSTailDenseScheduler(tail_power=1.4)`，经 `MOSSQuantLoRADelivery` `speed` 槽加载，可叠原生风格 LoRA） |

**v1.3** 模板不含权重。使用预合并的 v1.3 底模时，`speed` 应留空；使用原版 Base 时，需在 `speed` 选择 v1.3 Split-QKV 加速 LoRA，强度 1.0。两条路径都只用 `BasicGuider` 编码一次正向提示词，不加 SLG；风格和角色 LoRA 与 INT8 底模并行计算。

自写推理代码时，可在固定形状的模型块中使用 [compile_int8.py](compile_int8.py) 的 `int8_linear`（ConvRot-256）和 `sage_nhd`，再用 `compile_block(block)` 编译，保留中间 BF16 舍入。需要兼容的 PyTorch、Comfy Kitchen 和 SageAttention，示例工作流均不启用。

`workflows/moss_base_turbo_10nfe.json`（UI）与 `workflows/moss_base_turbo_10nfe.api.json`（API）用于独立蒸馏版 **MOSS-Image-Base Turbo v1** 底模（`moss_base_turbo_v1_int8_convrot.safetensors` 或 `moss_base_turbo_v1_bf16_stochastic.safetensors`）：`1024 × 1024`、10 步（草图可用 `8` 步）、`BasicGuider`（单正向编码，免空负向提示词）、`euler` + `MOSSTailDenseScheduler(steps=10, shift=5.0, tail_power=1.4)`（设 `tail_power=1.0` 可对比旧版 `simple`）、`shift 5.0`，无需 SLG 或负向引导（全程仅 `10 NFE`），并直接兼容现有 MOSS-Image-Base 风格 LoRA（INT8 走 `MOSSQuantLoRADelivery` `packed_bf16`，BF16 可直接用原生 `LoraLoaderModelOnly`）。`1024 × 1024` 实测端到端耗时：**RTX 5080（16 GB）** 独立 INT8 裸图 10 步 `2.07 s`（8 步 `1.91 s`）、叠风格 LoRA `5.18 s`，挂载 `moss_base_turbo_v1_split_qkv.safetensors`（`workflows/moss_base_turbo_lora_10nfe.json`）裸图 `6.48 s` / 叠风格 LoRA `6.64 s`；**RTX 4060 Ti（16 GB）** 独立 INT8 裸图 10 步 `5.29 s`（对比原版 50 步 INT8 `48.89 s`），独立 BF16 裸图 `16.46 s` / 叠风格 LoRA `16.79 s`。

> **MOSS-Image-Base INT8 挂载 LoRA：两条加载路径二选一。**
> - **通用 / 不用 Triton：** `MOSSQuantLoRADelivery`（`packed_bf16`）→ `ModelSamplingAuraFlow` → SLG → `MOSSImageAccelerate`。全家桶 24 NFE 画布默认用这条路径。
> - **RTX 50 系 + [Blackwell Triton](https://github.com/lepetitprince716-prog/comfyui-blackwell-accel)：** 将 `MOSSQuantLoRADelivery` 换成 ComfyUI 内置的 `LoraLoaderBypassModelOnly` → `BlackwellPhaseOne`（`bypass=True`、`moss_situ=True`、`epilogue_mode="auto"`）。保留下游流采样和引导节点。不要串联两条 LoRA 路径。
> - [v2.0 发布实测](https://civitai.com/models/3072907?modelVersionId=3500854)的 **7.41 秒**对应 RTX 5080、**896×1600**、风格 LoRA 强度 **0.85** 和 `tcfg_15_reuse20`（**20 NFE**），不适用于默认的 24 NFE 画布。

> **从 OPD v1（`#3063613`）升级 / 社区融合模（`reahoshi`、`kromoss`）/ `896×1600` 兼容说明：**
> OPD v1（`moss_opd_fast12_v1.safetensors`）仅针对 `MOSS-Image-SFT` 的 `CFG 1.0` 蒸馏，用于 `MOSS-Image-Base`、社区融合底模（`reahoshi`、`kromoss`）或 `896×1600` 竖长画幅时容易崩图。
> Base 请先用 `moss_base_tcfg20.json`，无需蒸馏 LoRA。

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/assets/01-workflow-architecture-zh.png" alt="双段工作流" width="880">
</p>

`workflows/moss_accel_two_pass.json`（UI 格式）与 `workflows/moss_accel_two_pass.api.json`（API 格式）对应同一张图：`1024 × 1024` 25 步底图后经 Lanczos 放大到 `1456 × 1456`，在 `denoise 0.35` 下跑 7 步放大段。底图采样器前接 `fast`，放大采样器前接专为局部去噪设计的 `refine`。两段末尾均带预览或保存；设为 `off` 即恢复该段原生采样。

UI 工作流另带一组默认旁路的同种子 A/B 对照模块（跑 `25 + 9` 原生采样并接入对比节点），日常出图无额外开销，按需开启即可逐段核对。模型文件名均为占位符（`moss_image.safetensors`、`qwen3.5_9b.safetensors`、`flux2_vae.safetensors`、`style_lora.safetensors`），加载后请替换成本机实际文件名。

`workflows/moss_base50_fast50_two_pass.json`（UI）与 `workflows/moss_base50_fast50_two_pass.api.json`（API）演示 **MOSS-Image-Base 50 步 200 万像素消费级套件**：`MOSSRowW8A16CLIPLoader`（`7.94 GB` 瘦身编码器）+ `MOSS-Image-Base` INT8 + `SkipLayerGuidanceDiTSimple`（block 22）+ 一段 `fast_50`（`1248 × 832`，50 步 `euler / simple`，CFG 3.0，`48/100` 次前向）→ `1.4×` Lanczos（`1728 × 1152`）→ 二段 `refine`（9 步 `denoise 0.35`，`12/18` 次前向）。RTX 4060 Ti 16 GB（32 GB 内存）实测两遍 200 万像素均速 **`36.3 s`**（叠加 Base 原生风格 LoRA 为 `37.2–39.0 s`）——比不加速单跑一百万像素原图（`45.5 s`）**反快 20.3%**，像素翻倍。

`workflows/moss_opd12_refine7_poster.json`（UI）与 `workflows/moss_opd12_refine7_poster.api.json`（API）演示快速海报双段组合：一段跑 `832 × 1216` 12 步 `CFG 1.0`（`euler / normal`）OPD 蒸馏加速 LoRA（`moss_opd_fast12_v1.safetensors`），经 Lanczos 放大到 `1152 × 1680` 后，二段在未蒸馏底模上接 `refine` 跑 7 步 `denoise 0.35`（`CFG 2.5`，`er_sde / simple`，RTX 5080 端到端 `6.10 s`）。

## 预设档位

`F` 为完整 CFG 步（2 次前向），`C` 为只算正向并复用上一次引导差（1 次前向），`S` 为跳过模型并在 `x0` 空间按 `sigma` 线性外推（0 次前向），`N` 为只算正向且不加引导（1 次前向，仅 `refine` 与 `custom` 使用）：

| 预设 | 热身比例 | 循环排程 | 8 步 | 15 步 | 20 步 | 25 步 | 30 步 | 50 步 |
|---|---|---|---|---|---|---|---|---|
| `light` | 0.32 | `CF` | 16/16, 0% | 25/30, 17% | 34/40, 15% | 42/50, 16% | 50/60, 17% | 83/100, 17% |
| `balanced`（默认） | 0.32 | `CCF` | 16/16, 0% | 24/30, 20% | 32/40, 20% | 39/50, 22% | 47/60, 22% | 78/100, 22% |
| `fast` | 0.36 | `CSF` | 16/16, 0% | 22/30, 27% | 29/40, 28% | 35/50, 30% | 42/60, 30% | 69/100, 31% |
| `fast_50` | 0.24 | 分段（`SSCSSF` → `SCSCSCSF` → `CNNNNF`） | 回退 `fast` | 回退 `fast` | 回退 `fast` | 回退 `fast` | 31/60, 48% | **48/100, 52%** |
| `tcfg_20` | 0.65 | 截断 CFG（前 65% 全量 + 尾段 `N`，≥16 步） | 回退 `fast` | 回退 `fast` | **33/40, 18%**（相对 50 步 3.0×） | 42/50, 16% | 50/60, 17% | 83/100, 17% |
| `tcfg_15` | 0.60 | 15 步截断 CFG（配合重启 AB2，前 60% 全量 + 尾段 `N`，≥12 步） | 回退 `fast` | **24/30, 20%**（相对 50 步 4.0×） | 32/40, 20% | 40/50, 20% | 48/60, 20% | 80/100, 20% |
| `tcfg_15_reuse20` | 0.13 | 前段稳锚速度空间 CFG 复用 + 6 步重启 AB2 尾段（`FFCFCFCCFNNNNNN`，≥15 步） | 回退 `tcfg_15` | **20/30, 33%**（相对 50 步 5.0×） | — | — | — | — |
| `tcfg_15_reuse19` | 0.13 | 激进 19 NFE 复用（`FFCFCCFCCNNNNNN`，≥15 步） | 回退 `tcfg_15` | **19/30, 37%**（相对 50 步 5.3×） | — | — | — | — |
| `refine` | 0.2 | `N` | 仅用于局部去噪段 | | | | | |

20 NFE、24 NFE 两档 AB2 分别使用 `tcfg_15_reuse20` 和 `tcfg_15`，在 `SamplerCustomAdvanced` 中搭配 `MOSSPinnedTCFGScheduler(steps=15, guided_steps=9, cutoff_sigma=0.701, shift=5.0)` 和 `MOSSRestartedAB2Sampler(cfg_cutoff_sigma=0.701, ratio_cap=0.50)`。比较构图与细节时，以 `tcfg_20`（33 NFE）为参考。

17 NFE 工作流走 7 个引导步加 3 个无引导步：`MOSSImageAccelerate` 选 `exact`，`pattern` 填 `FFFFFFFNNN`（一步一个字母）；步点写在 ComfyUI 自带的 `ManualSigmas` 里；采样器为 `MOSSRestartedAB2Sampler(cfg_cutoff_sigma=0.7532, ratio_cap=0.25, late_ratio_cap=1.0, tail_ratio_cap=0.5)`。这几项是一套，不要单独改。

`late_ratio_cap` 和 `tail_ratio_cap` 是可选上限，给 `0.95` 以下步子越走越宽的短网格用：前者替换从 `0.95` 以下出发的引导步的 `ratio_cap`，后者替换引导结束之后的。默认都是 `-1`，即全程沿用 `ratio_cap`。

相同排程下，若 `S` 步只做零阶保持（`hold`），底图锐度会跌至 `0.951`；改为 `x0` 空间按 `sigma` 线性外推（`linear`）后，锐度回到 `1.006`，耗时与漂移不变。

### `refine`（二段局部重绘专用）

`refine` 用于底图已定好构图的低去噪放大段：前 20% 步数跑完整 CFG，中间全部跑只算正向的 `N` 步，最后一步跑完整 CFG。在每步注入随机噪声的 `er_sde` 下，相邻步引导差相关性很低（`r ≈ 0.15`），局部重绘中段直接省去负向引导比复用旧引导漂移更小。**切勿用于第一段满去噪**：满去噪中段仍靠引导决定人物与构图，省去引导会导致换人（见下图第 `12` 格）。

## 实测数据

RTX 5080 + ComfyUI 0.46.0，MOSS-Image `int8` ConvRot，`er_sde` / `simple`，CFG 2.5，shift 5，14 格提示词前后夹测（`A` 与 `A2` 重复计时噪声 `0.1%`）：

- **单独 9 步放大段（`denoise 0.35`）**：`refine` 提速 **46.2%**，图像 RGB 相对 L2 漂移 **`0.0094`**（仅为 EasyCache 0.2 `0.0176` 的一半），锐度比 **`0.999`**（EasyCache 为 `0.974`）。
- **双段端到端（对比 `25 + 9` 不加速基线 `16.20 s`）**：

| 组合 | 步数 | 端到端中位耗时 | 吞吐提速 | 图像漂移 (RGB L2) | 锐度比 |
|---|---|---|---|---|---|
| `fast` + `refine` | 25 + 9 | 11.36 s | 42.7 % | 0.0615 | 1.004 |
| `fast` + `refine`（示例工作流默认） | 25 + 7 | 10.58 s | 53.1 % | 0.0645 | 0.985 |
| `fast` + `refine` | 25 + 6 | 10.18 s | 59.2 % | 0.0675 | 0.970 |
| Spectrum M1 + `refine` | 25 + 9 | 10.64 s | 52.5 % | 0.0858 | 0.952 |

![同种子局部放大](https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/assets/03-visual-crops-and-pitfalls-zh.png)

### 风格 LoRA 保真（2× 放大）

在水粉厚涂与 90 年代手绘赛璐璐两款风格 LoRA 上各测 6 格：`fast` + `refine`（`11.4 s`，+42.7%）锐度比保持 **`1.000`** 与 **`0.988`**，刮刀笔触与排线颗粒保留完整；叠加社区 `8 + 3` 步 DMD 蒸馏 LoRA（`3.3 s`）时，锐度比跌至 **`0.473`** 与 **`0.452`**，画风肌理明显被抹平。

![风格 LoRA 局部放大](https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/assets/04-style-lora-2x-zoom-zh.png)

### MOSS-Image-Base 50 步（`fast_50`）与 200 万像素消费级套件实测

在 **RTX 4060 Ti 16 GB（32 GB 内存，ComfyUI `v0.46.0`）** 上基于 50 步 **MOSS-Image-Base**（`moss_image_base_int8_convrot.safetensors`，`euler / simple`，CFG 3.0，shift 5.0，`SkipLayerGuidanceDiTSimple` block 22）实测：

| 流程（RTX 4060 Ti 16 GB，MOSS-Image-Base INT8 + Row-W8A16 瘦身 TE） | 分辨率 | DiT 前向次数 | 耗时 | 对比 1MP 原版 |
|---|---|---:|---:|---|
| 原生 50 步（`preset=off`，单段暖机） | `1248 × 832`（1.04 MP） | 100 | 44.4–45.5 s | 基线 |
| `fast_50` 50 步分段（`FFFFFFFFFFFF` + `SSCSSF`×4 + `SCSCSCSF` + `CNNNNF`） | `1024 × 1024`（1.05 MP） | **48** | **21.67 s** | **2.05× 提速**（`rel-L2 0.114`，锐度 `1.024×`） |
| 两遍 `fast_50` + `1.4× Lanczos` + `refine`（9 步 `denoise 0.35`，无 LoRA） | `1728 × 1152`（2.0 MP） | 48 + 12 | **36.3–36.8 s** | **像素翻倍仍快 20.3%** |
| 两遍 `fast_50` + `refine` + Base 原生风格 LoRA（`LoraLoaderModelOnly`） | `1728 × 1152` / `1152 × 1728`（2.0 MP） | 48 + 12 | **37.2–39.0 s** | **像素翻倍仍快 14–18%** |

- **32 GB 内存 Windows 实测**：`MOSSRowW8A16CLIPLoader` 接入 `v0.46+` 原生 `aimdo` `ModelMMAP` 并采用点对点叶参数赋值后，32 层编码器冷组装仅需 **`0.73 s`**、CPU 私有提交增量仅 **`+0.13 GB`**（全流程峰值 `16.8 GB`，32 GB 内存整机仍余 `21.3 GB` 虚拟内存；绕开 [Comfy-Org/ComfyUI#18019](https://github.com/Comfy-Org/ComfyUI/issues/18019)）。
- **风格 LoRA 搭配提示**：在 **MOSS-Image-Base**（50 步 + SLG 22）上优先搭配 Base 原生训练的风格 LoRA；纯 SFT 训练的 LoRA 在 Base 上可能出现肢体漂移。复现上表应使用 `LoraLoaderModelOnly`，不应换成原生 `LoraLoaderBypassModelOnly`。上表未使用可选的量化 LoRA 加载节点。

### MOSS-Image-Base 3× / 4× 零训练实测

两个档位都是标定，不是蒸馏：不加 LoRA、不缓存老师状态、无需新权重。`tcfg_20` 在 20 步排程上前 13 步跑完整 CFG、后 7 步只算正向且不带引导；`tcfg_15` 在 15 步排程上前 9 步跑完整 CFG、后 6 步无引导，切点钉在 `sigma 0.701`，尾段由 `MOSSRestartedAB2Sampler` 承担。两者均对比 50 步原生基线（100 NFE），模型为 `MOSS-Image-Base`（`euler`，CFG 3.0，SLG 22，shift 5，BF16 H100）。

48 组 `1024 × 1024` 多画风与高难手脚测试样本（动画、厚涂油画、水粉、35 mm 胶片、水彩、高难手脚）：

| 方案 | NFE | 耗时 | 提速 | 相对基线相似度 | 锐度变化 | 饱和度 | 对比度 | 跨种子相关性 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 步原生基线 | 100 | 15.82 s | 1.0× | — | — | — | — | 0.2192 |
| `tcfg_20` | 33 | — | 约 3.0× | 0.8836 | +4.14 % | +6.21 % | -4.96 % | 0.2459 |
| `tcfg_15` + 重启 AB2 | 24 | 3.98 s | 约 4.0× | 0.8604 | +9.65 % | +0.92 % | +1.48 % | 0.2092 |
| `tcfg_15_reuse20`（`[0,1,3,5,8]`） | **20** | **3.36 s** | **约 4.7×** | **0.8333** | **+11.55 %** | **+7.25 %** | **+2.70 %** | **0.2454** |
| `tcfg_15` + Euler（同排程，不用 AB2） | 24 | 4.01 s | — | 0.8292 | — | — | -8.41 % | 0.2728 |

`832 × 1248` 竖构图场景 12 组样本（叠加风格 LoRA）：

| 方案 | NFE | 耗时 | 提速 | 相对基线相似度 | 缺陷 |
|---|---:|---:|---:|---:|---|
| 50 步原生基线 | 100 | 21.56 s | 1.0× | — | 0/12 |
| `tcfg_20` | 33 | 7.41 s | 2.91× | 0.9482 | 0/12 |
| `tcfg_15` + 重启 AB2（`ratio_cap=0.50`） | 24 | 5.50 s | 3.92× | 0.9011 | 0/8（裸模型与 90s OVA 风格 LoRA） |
| `tcfg_15_reuse20` | **20** | **4.75 s**（常规）/ **1.89 s**（BF16 `torch.compile`） | **4.54×** / **11.4×** | **0.8642**（对 24 NFE `0.931`） | **0/8**（裸模型与 90s OVA 风格 LoRA；总 11/12 干净） |
| `tcfg_15_reuse19` | **19** | **4.48 s**（常规） | **4.81×** | **0.8618**（对 24 NFE `0.928`） | **0/8**（裸模型与 90s OVA 风格 LoRA；总 11/12 干净） |

24 NFE 方案为 `MOSSRestartedAB2Sampler(ratio_cap=0.50)` 配钉住的 15 步网格；`tcfg_15_reuse20` 在 `[0, 1, 3, 5, 8]` 步跑完整 CFG（保留第 `1` 步锁构图，跳过第 `1` 步会让归一化拉普拉斯锐度飙至 `+44.6%`）、在 `[2, 4, 6, 7]` 步复用速度空间引导差，尾段走 6 步无引导重启 AB2。叠加纯 BF16 `torch.compile(mode="default", dynamic=True)` 可额外获得 **1.78×** 单步提速（`90.3 ms/NFE`，对原生相似度 `0.984–0.990`），将 `832 × 1248` 压到 **`2.21 s`**（24 NFE）与 **`1.89 s`**（20 NFE）。在高调厚涂类强风格 LoRA 下，24 NFE 与 20 NFE 同为 4 张里 1 张道具扭转；强风格 LoRA 下以稳健为先时请切回 `tcfg_20`。另有 `1024 × 1024` 12 组近景手脚测试：四个方案共 24/24 张五指手势干净；`tcfg_15` + 重启 AB2（`ratio_cap=0.50`）将 512 px 裁剪锐度过冲从 `+17.55%` 降至 `+5.75%`，实际耗时 `4.32 s` 对 `16.61 s`，提速 `3.84×`。

与同一底模上的其他方案相比：Apache-2.0 且零训练，不需要在显存里保留隐藏状态缓存（Spectrum 为 GPL-3.0，靠缓存隐藏状态拿到 2–2.5×）；也没有模式塌缩与照片化（Base 上的 SFT DMD LoRA 相对基线相似度降至 `0.515`，锐度下降 `60.8%`，跨种子相关性升至 `0.506`）。对应工作流为 `workflows/moss_base_tcfg20.api.json`、`workflows/moss_base_ab2_24nfe.api.json` 与 `workflows/moss_base_ab2_20nfe.api.json`。

#### RTX 5080 上的 17 NFE

ComfyUI 0.46，INT8 底模，32 条提示词各一个种子，100 万到 140 万像素。耗时取采样节点的中位数。图片隐去工作流名称，按原尺寸逐张查看。

| 工作流 | NFE | 采样 | 挂两个 LoRA 时采样 | 不用修就能用 | 画坏的手 |
|---|---:|---:|---:|---:|---:|
| `moss_base_ab2_24nfe` | 24 | 4.1 s | 5.9 s | 22/32 | 10/60 |
| `moss_base_ab2_20nfe` | 20 | 3.4 s | 4.9 s | 10/32 | 23/62 |
| `moss_base_ab2_17nfe` | 17 | 2.9 s | 4.1 s | 18/32 | 14/63 |

17 NFE 的细节比 24 NFE 略软，小字也可能在 17 NFE 下写坏，而 24 NFE 读得出来。当前版本每张图都会重新准备一次适配器，挂 LoRA 时会比表里多花 0.3 到 1 秒。

## 局部去噪与等效步数密度

局部去噪（img2img / hires-fix）不能只按面板步数判断是否可加速：`denoise 0.35` 下跑 7 步，实际截取的是 20 步完整网格（`int(7 / 0.35)`）的最后 7 步，步间距与 20 步完整采样同样细密。节点根据首个 `sigma` 在模型自身的 `percent_to_sigma` 曲线上二分反查覆盖比例 `coverage`，当等效步数 `steps / coverage >= 11.75` 且实际步数 `>= 6` 时启用排程；而从头跑的 8 步蒸馏流（`coverage = 1.0`，等效 `8` 步）会自动保持全算。

## 自动旁路条件（何时不介入）

- 等效步数少于 `11.75` 或实际步数少于 `6`（如 8 步蒸馏流）。
- 非 Flow-Matching 采样模型。
- 单步多次求值的二阶采样器（`heun`、`dpm_2` 等）：首次检测到重复或偏离 `sigma` 起自动切回全算。
- `CFG = 1` 或无引导采样器（`BasicGuider`）：本身无负向分支可省，自动全算并记录日志。

## 局限与边界

- **非逐像素一致**：同种子下耳环、衣扣、轻微偏头角度等细部会有位移（`RGB rel-L2 ≈ 0.065`）；需严格复现原图基线时请设为 `off` 或开启工作流内置 A/B 对照。
- **后半程负面提示词变弱**：`C` 步复用早期负向引导，`N` 步不跑负向分支，采样后半段依赖负面词修手或压瑕疵的权重会减弱。
- **`refine` 仅限局部去噪段**：在第一段满去噪上使用 `refine`（`N` 步）会导致人物或主体改变。
- **标定范围与异常值**：预设基于 MOSS-Image（`int8` ConvRot）+ `er_sde` 标定，其他模型或采样器未单独调参；节点不做 `NaN` 检查，若某步出现异常值会传播到后续复用步。

## 测试

```sh
./check
COMFYUI_PATH=/path/to/ComfyUI MOSS_ACCEL_PYTHON=/path/to/comfy/venv/bin/python ./check
```
