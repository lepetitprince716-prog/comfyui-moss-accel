# comfyui-moss-accel

[![HF Accel Suite](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fcomfyui-moss-accel%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20Accel%20Suite&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/comfyui-moss-accel) [![GitHub Releases](https://img.shields.io/github/downloads/lepetitprince716-prog/comfyui-moss-accel/total?label=GitHub%20Releases&color=blue)](https://github.com/lepetitprince716-prog/comfyui-moss-accel/releases) [![HF Base Turbo](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fmoss-turbo-z3%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20Base%20Turbo&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/moss-turbo-z3) [![HF SFT Turbo](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fmoss-sft-turbo-v1%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20SFT%20Turbo&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/moss-sft-turbo-v1) [![HF LatentSR](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fcomfyui-moss-sr%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20LatentSR&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/comfyui-moss-sr) [![MOSS HF Collection](https://img.shields.io/badge/HF%20Collection-MOSS%20Suite-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/collections/kefallrain/moss-and-fast-image-gen-suite-6b1e1b23429ea80612c70a82)

在 ComfyUI 中以更少的 DiT forward 运行 MOSS-Image，直接使用原版模型文件。\
一条命令即可装好节点、模型和现成的工作流。

[English](README.md) · [安装](#快速上手) · [给 agent](AGENT_SETUP.md) · [示例工作流](#示例工作流) · [实测数据](#实测数据) · [Hugging Face 上的对比图](https://huggingface.co/kefallrain/comfyui-moss-accel) · [Apache-2.0](LICENSE)

**RTX 5080，MOSS-Image-Base INT8：16.4 s → 2.9 s**，采样耗时中位数，分别为原版 50 步与 [17 NFE + Guide LoRA](#17-nfe--guide-lora)。与 24 NFE 工作流盲评对比，64 票中有 49 票选择它。它需要一个额外文件：149 MB 的 LoRA。

**RTX 5080，MOSS-Image 两段式：16.20 s → 10.58 s**，中位耗时，取自 ComfyUI v0.46.0 下 14 组提示词与 seed 相同的对照。两段式 `fast` + `refine` 工作流（25 + 7 步）比原版采样（25 + 9 步）**耗时减少 34.7%**，相当于**吞吐提高 53.1%**。解码后图像的锐度为 baseline 的 **0.985×**，同 seed 的 RGB 相对 L2 为 **0.0645**。

## 快速上手

需要 ComfyUI `0.46.0` 或更新版本、NVIDIA 显卡和约 20 GB 可用磁盘空间。所有文件均可公开下载。

### 一键安装

- **Windows：** 将 [moss_image_setup.zip](https://github.com/lepetitprince716-prog/comfyui-moss-accel/releases/latest/download/moss_image_setup.zip) 解压到 ComfyUI 文件夹，双击 `install.bat`。
- **Linux 或任意终端：** 在 ComfyUI 文件夹中，用运行 ComfyUI 的 Python 执行：

```bash
curl -fL -o install_moss.py https://raw.githubusercontent.com/lepetitprince716-prog/comfyui-moss-accel/main/install.py && python install_moss.py
```

安装脚本会添加本节点包，下载四个文件（15.6 GB）并逐个校验，再将工作流放入 Workflows 列表。重启 ComfyUI，打开 `moss_base_guide_17nfe`，点击 **Run**。下载中断后重新运行即可续传。脚本不会覆盖任何已有文件。

需要其他工作流时加 `--workflow` 和名称，下载全部文件用 `--all`。模型放在别处时加 `--models` 和路径。`HF_ENDPOINT` 可指定 Hugging Face 镜像。

### 交给 agent

复制以下内容，发给同一台电脑上的 Claude Code、Codex 或其他 agent。完整步骤见 [AGENT_SETUP.md](AGENT_SETUP.md)。

```text
在我的 ComfyUI 中装好 MOSS-Image 17 NFE + Guide LoRA。

1. 阅读 https://raw.githubusercontent.com/lepetitprince716-prog/comfyui-moss-accel/main/AGENT_SETUP.md，按其中的步骤操作。
2. 找到我的 ComfyUI 文件夹。如有多个，先问我用哪一个。
3. 先用 --dry-run 运行安装脚本，告诉我下载大小，等我同意。
4. 再用 --yes 运行，重启 ComfyUI，运行一次工作流 moss_base_guide_17nfe。
5. 给我看生成的图。不要改动 sampler、CFG、sigma、负向提示词和 Guide LoRA 强度。
```

### 手动安装

在 `ComfyUI/` 所在的目录中运行：

```bash
git clone https://github.com/lepetitprince716-prog/comfyui-moss-accel.git ComfyUI/custom_nodes/comfyui-moss-accel
```

| 文件 | 文件夹 | 大小 |
|---|---|---:|
| [moss_image_base_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss_image_base_int8_convrot.safetensors) | `ComfyUI/models/diffusion_models` | 5.41 GB |
| [qwen3.5_9b_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_int8_convrot.safetensors) | `ComfyUI/models/text_encoders` | 9.75 GB |
| [flux2-vae_small.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae_small.safetensors) | `ComfyUI/models/vae` | 0.25 GB |
| [moss_base_guide_r32.safetensors](https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/loras/moss_base_guide_r32.safetensors) | `ComfyUI/models/loras` | 0.15 GB |

重启 ComfyUI，打开 [moss_base_guide_17nfe.json](workflows/moss_base_guide_17nfe.json)。其他工作流所需的文件名已写在加载节点中，全部下载地址、大小和 SHA-256 见 [models.json](models.json)。

### 接入已有的工作流

将 **MOSS-Image Accelerate** 放在 `MODEL` 连线上，紧挨采样器之前：

```text
UNETLoader -> (LoraLoaderModelOnly) -> ModelSamplingAuraFlow -> MOSS-Image Accelerate -> KSampler
```

### 可选：精简版 Qwen3.5-9B text encoder 加载节点

示例工作流使用 ComfyUI 自带的 `CLIPLoader` 加载官方 INT8 text encoder，无需以下节点。这两个节点用于加载已去除 `lm_head`、`visual` 和 `mtp` 等无用权重的 Qwen3.5-9B checkpoint：
- **`Load MOSS Row-W8A16 Slim Text Encoder`**（`MOSSRowW8A16CLIPLoader`）：加载 `7.94 GB`、未旋转、不含 `comfy_quant` 元数据的 per-row INT8 权重 + BF16 激活的 checkpoint。在 ComfyUI `v0.46+` 上使用基于文件的 `aimdo` `ModelMMAP` + `ModelPatcherDynamic`（组装 `0.73 s`，CPU private commit `+0.13 GB`）；在更早的版本上自动改用不依赖 mmap 的缓冲流式读取。节点直接为未量化的叶子参数赋值，不调用 `layer.load_state_dict(..., strict=False)`，从而避开 ComfyUI `v0.46` 中约 22 GB 的 FP32 补零内存峰值（[Comfy-Org/ComfyUI#18019](https://github.com/Comfy-Org/ComfyUI/issues/18019)）。遇到含 `comfy_quant` 的 checkpoint（例如官方的 `int8_convrot` 和 `w4a8_gptq`），节点会在加载前报错，以免 ConvRot 权重被错误使用而没有任何提示。
- **`Load MOSS Slim Text Encoder (W4A8 / FP8)`**（`MOSSSlimCLIPLoader`）：只读取 safetensors 文件头来识别 key，用时 `<1 ms`；用于 `4.93 GB` 的精简版 W4A8/FP8 checkpoint，适合 8–12 GB 显存的显卡。

`qwen3.5_9b_row_w8a16_slim.safetensors` 不提供下载。若使用 [`Comfy-Org/MOSS-Image`](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) 的官方 checkpoint，即 `qwen3.5_9b_w4a8_gptq.safetensors`（`7.34 GB`）、`qwen3.5_9b_int8_convrot.safetensors`（`9.75 GB`）或 `qwen3.5_9b_bf16.safetensors`（`19.31 GB`），请使用 ComfyUI 自带的 `CLIPLoader`，`type` 选 `moss_image`。

每次采样输出一行日志，例如：
`MOSS-Image Accelerate: preset fast, 25 steps (coverage 1.00, 25.00 equivalent steps), plan FFFFFFFFFCSFCSFCSFCSFCSFF, forwards 35 of 50 (plan 35), served F15 C5 S5`。
其中 `coverage` 是本次采样占模型完整 schedule 的比例，见[低 denoise 采样](#低-denoise-采样)。

### 在量化底模上加载 LoRA 与 LoKr

加载 LoRA 或 LoKr 请使用 ComfyUI 自带的 `LoraLoaderModelOnly`，每个文件一个节点。17、20、24、33 NFE 的 Base Canvas UI 工作流已包含该节点，默认 bypass。在 RTX 5080 上以 17 NFE 加载两个 LoRA，采样耗时为 `2.9 s`；使用下文的节点为 `3.9 s`。12 组画面的盲评中，画质没有变差。更换 LoRA 后的第一张图最多多花约 3 s。

**MOSS Quant LoRA Delivery**（`MOSSQuantLoRADelivery`）在量化权重之外应用最多三个文件，不改动底模权重。需要这一点时，将它接在 `MODEL` 连线上；速度较慢。文件中若有缺少对应矩阵的 `alpha` 条目，它会报错，请改用 `LoraLoaderModelOnly`。`style`、`speed`、`character` 三个槽位从 ComfyUI 的 `loras` 目录读取 `.safetensors` 文件，强度各自独立，可正可负。选择 `(none)` 或将强度设为 `0` 时，该槽位完全跳过。节点只作用于 diffusion 模型的 linear 层，忽略 text encoder 的张量；遇到不支持或无法对应的 diffusion 张量时报错。

所有模式都支持在同一层或同一 QKV 切片上混用 LoRA 与 LoKr。LoKr 须包含两个完整矩阵（`lokr_w1`、`lokr_w2`），且只按槽位强度缩放。三种 residual 模式将它们直接作用于激活值，不改动底模权重。

`reference_fp32` 以 FP32 计算 residual，求和后只做一次类型转换。两种 BF16 模式都会合并 LoRA 的 rank，并使用 BF16 的 LoKr 矩阵。默认模式为 `packed_bf16`：在 RTX 5080、ComfyUI 0.46、24 NFE（NFE 指模型 forward 的次数）、`832 × 1248` 下，使用一个或两个 LoRA 时采样均为 `5.4 s`；`reference_fp32` 使用一个时约 `10 s`，使用两个时为 `38`–`48 s`。当 BF16 输出互不重叠时，`packed_bf16_addmm` 还会将 LoRA 的 up projection 与加法合为一次运算。在原版 MOSS INT8 ConvRot block 中，up projection 上的 LoRA 在 SiTU 之前生效；down projection 上的 LoRA 与底模使用同一份舍入后的激活值，取自 ConvRot 旋转之前。其他挂有 hook 的层走常规的 module forward。BF16 buffer 在第一步之前准备完毕；显存不足时，先卸载 text encoder 等闲置模型。LoRA buffer 保留在运行设备上，直到 ComfyUI 卸下模型为止，且不计入 DynamicVRAM 的权重预算。

`fast_convrot_bake` 在每次注入时，将全部 LoRA 一次性合并到常驻显存的 INT8 ConvRot 层。LoRA 在旋转之前加入，每个 projection 只重新量化一次，因此这些层不再需要 forward hook。已 offload 或不支持的层使用 `packed_bf16`。重新量化可能改变画面细节。

如果 DynamicVRAM 对权重做分页调度，请以 `--disable-dynamic-vram` 启动 ComfyUI，并为模型留足显存。`backup_device=gpu` 在显存中保留一份原始 INT8 权重与 scale；选择 `cpu_pinned` 可节省显存，代价是增加数据传输。ComfyUI 卸下模型时，权重逐字节恢复原状。合并生效期间，请勿运行同一模型的其他 clone。

---

## 示例工作流

在编辑器中使用 Canvas UI 的 `.json`，通过 prompt API 调用时使用 `.api.json`。NFE 是 DiT forward 的次数，不是采样步数。

使用 **MOSS-Image-Base** 时，请从 [17 NFE + Guide LoRA](#17-nfe--guide-lora) 开始。它与 17 NFE 一样快，细节比 24 NFE 更精细。如需自定义负向提示词，或不想增加权重文件，请使用 17 NFE。`tcfg_20`（Euler 20 步，33 NFE）是免训练方案的参考。20 NFE 的 restarted AB2 仅用于速度对比：即使 seed 相同，手部和文字也可能改变。

| 方案 | Canvas UI | API | 内置预设与步数 |
|---|---|---|---|
| MOSS-Image 两段式 | [JSON](workflows/moss_accel_two_pass.json) | [JSON](workflows/moss_accel_two_pass.api.json) | `fast` (25) → `refine` (7) |
| Base-50 两段式，2 MP | [JSON](workflows/moss_base50_fast50_two_pass.json) | [JSON](workflows/moss_base50_fast50_two_pass.api.json) | `fast_50` (50) → `refine` (9) |
| OPD 海报（旧版，仅限 SFT） | [JSON](workflows/moss_opd12_refine7_poster.json) | [JSON](workflows/moss_opd12_refine7_poster.api.json) | CFG 1 蒸馏 12 步 → `refine` (7) |
| **Base 17 NFE + Guide LoRA** | [JSON](workflows/moss_base_guide_17nfe.json) | [JSON](workflows/moss_base_guide_17nfe.api.json) | `moss_base_guide_r32.safetensors`，13 步 / 17 NFE（约 5.9×） |
| **Base 免训练参考** | [JSON](workflows/moss_base_tcfg20.json) | [JSON](workflows/moss_base_tcfg20.api.json) | `tcfg_20`，20 步 / 33 NFE（约 3.0×） |
| Turbo v1.3 模板，**权重未发布** | [JSON](workflows/moss_base_turbo_v13_8nfe.json) | [JSON](workflows/moss_base_turbo_v13_8nfe.api.json) | Euler 8 步 / 8 NFE，`tail_dense`，shift 5，power 1.4 |
| Base restarted AB2（4×，速度与画质均衡） | [JSON](workflows/moss_base_ab2_24nfe.json) | [JSON](workflows/moss_base_ab2_24nfe.api.json) | `tcfg_15`，15 步 / 24 NFE（约 4.0×） |
| Base restarted AB2（速度对比） | [JSON](workflows/moss_base_ab2_20nfe.json) | [JSON](workflows/moss_base_ab2_20nfe.api.json) | `tcfg_15_reuse20`，15 步 / 20 NFE（约 5.0×） |
| Base restarted AB2，10 步 | [JSON](workflows/moss_base_ab2_17nfe.json) | [JSON](workflows/moss_base_ab2_17nfe.api.json) | `exact` 配 `FFFFFFFNNN`，10 步 / 17 NFE（约 5.9×） |
| Base CFG 复用 + restarted AB2（5.3×，eager） | — | [JSON](workflows/moss_base_ab2_19nfe.api.json) | `tcfg_15_reuse19`，15 步 / 19 NFE（约 5.3×） |
| 量化 LoRA + restarted AB2 整合版 | [JSON](workflows/moss_base_quant_lora_ab2_24nfe.json) | — | `MOSSQuantLoRADelivery` + `tcfg_15`（24 NFE） |
| Base Turbo v1 独立 checkpoint（10 NFE） | [JSON](workflows/moss_base_turbo_10nfe.json) | [JSON](workflows/moss_base_turbo_10nfe.api.json) | 10 步 / 10 NFE（`BasicGuider`、`euler` + `MOSSTailDenseScheduler(tail_power=1.4)`，独立 INT8/BF16 checkpoint，可加 Base 风格 LoRA） |
| Base INT8 + Turbo v1 LoRA（10 NFE） | [JSON](workflows/moss_base_turbo_lora_10nfe.json) | [JSON](workflows/moss_base_turbo_lora_10nfe.api.json) | 10 步 / 10 NFE（`BasicGuider`、`MOSSTailDenseScheduler(tail_power=1.4)`、`MOSSQuantLoRADelivery` 的 `speed` 槽位，可加 Base 风格 LoRA） |

**v1.3** 模板目前无法运行，配套权重尚未发布。取得配套权重后，可在 `UNETLoader` 中选择预先合并的 checkpoint，并将 `speed` 留空；也可使用原版 Base，在 `speed` 中加载 v1.3 Split-QKV LoRA，强度 1.0。两种方式都通过 `BasicGuider` 只使用一条正向提示词，不使用 SLG。风格与角色 LoRA 和 INT8 模型并行计算。

自行编写推理代码时，[compile_int8.py](compile_int8.py) 提供 opaque 的 ConvRot-256 与 NHD SageAttention 算子。在固定 shape 的 block 中使用 `int8_linear` 和 `sage_nhd`，再调用 `compile_block(block)`，可保留中间的 BF16 舍入。该功能需要相互兼容的 PyTorch、Comfy Kitchen 和 SageAttention 版本，在所有示例工作流中均未启用。

`workflows/moss_base_turbo_10nfe.json`（UI）与 `workflows/moss_base_turbo_10nfe.api.json`（API）运行独立的蒸馏 checkpoint **MOSS-Image-Base Turbo v1**（`moss_base_turbo_v1_int8_convrot.safetensors` 或 `moss_base_turbo_v1_bf16_stochastic.safetensors`）。设置为 `1024 × 1024`、10 步（草图可用 `8` 步）、`BasicGuider`（只编码一次正向提示词，无负向提示词）、`euler` + `MOSSTailDenseScheduler(steps=10, shift=5.0, tail_power=1.4)`（设 `tail_power=1.0` 可与旧的 `simple` 对比）、`shift 5.0`，不使用 SLG，也没有 guidance forward，共 `10 NFE`。现有的 MOSS-Image-Base 风格 LoRA 无需改动即可使用：INT8 通过 `MOSSQuantLoRADelivery`（`packed_bf16`）加载，BF16 通过标准的 `LoraLoaderModelOnly` 加载。`1024 × 1024` 的实测总耗时如下。**RTX 5080（16 GB）**，独立 INT8 checkpoint：10 步不加 LoRA `2.07 s`，加风格 LoRA `5.18 s`，8 步不加 LoRA `1.91 s`；改用 `workflows/moss_base_turbo_lora_10nfe.json` 与 `moss_base_turbo_v1_split_qkv.safetensors`：不加风格 LoRA `6.48 s`，加风格 LoRA `6.64 s`。**RTX 4060 Ti（16 GB）**：独立 INT8 不加 LoRA `5.29 s`（50 步 Base INT8 为 `48.89 s`）；独立 BF16 不加 LoRA `16.46 s`，加风格 LoRA `16.79 s`。

> **在 MOSS-Image-Base INT8 上使用 LoRA：两条加载路径任选其一。**
> - **通用，不使用 Triton：** `MOSSQuantLoRADelivery`（`packed_bf16`）→ `ModelSamplingAuraFlow` → SLG → `MOSSImageAccelerate`。24 NFE 整合版工作流采用这条路径。
> - **RTX 50 系列，配合 [Blackwell Triton](https://github.com/lepetitprince716-prog/comfyui-blackwell-accel)：** 将 `MOSSQuantLoRADelivery` 换成 ComfyUI 的 `LoraLoaderBypassModelOnly` → `BlackwellPhaseOne`（`bypass=True`、`moss_situ=True`、`epilogue_mode="auto"`）。保留下游的 flow 与 guidance 节点。请勿串联两条 LoRA 路径。
> - [v2.0 发布时的 benchmark](https://civitai.com/models/3072907?modelVersionId=3500854) 为 **7.41 s**，条件是 RTX 5080、**896×1600**、风格 LoRA 强度 **0.85**、`tcfg_15_reuse20`（**20 NFE**）。该耗时不适用于默认的 24 NFE 工作流。

> **从 OPD v1（`#3063613`）升级 / 社区融合模型（`reahoshi`、`kromoss`）/ `896×1600`：**
> OPD v1（`moss_opd_fast12_v1.safetensors`）只按 `CFG 1.0` 的 `MOSS-Image-SFT` 调校，用于 `MOSS-Image-Base`、社区融合模型（`reahoshi`、`kromoss`）或 `896×1600` 等竖长画幅时画面可能崩坏。
> 在 Base 上请从 `moss_base_tcfg20.json` 开始，它不需要蒸馏 LoRA。

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/assets/01-workflow-architecture-zh.png" alt="两段式工作流" width="880">
</p>

`workflows/moss_accel_two_pass.json`（ComfyUI 的 UI 格式）与 `workflows/moss_accel_two_pass.api.json`（API 格式）是同一个工作流，即两段式 MOSS-Image：先以 25 步生成 `1024 × 1024` 底图，再用 Lanczos 放大到 `1456 × 1456`，以 `denoise 0.35` 采样 7 步。工作流包含两个加速节点：底图采样器前的节点设为 `fast`，放大采样器前的节点设为 `refine`，后者是专为低 denoise 采样制作的预设。每一段末尾都有预览或保存节点，因此可以先查看底图，再决定是否放大。修改任一节点的 `preset` 可尝试其他预设；设为 `off` 时，该段使用原版采样。

UI 文件还包含一个 A/B 模块：用相同的 seed 运行 `25 + 9` 原版采样，并在图像对比节点中将每一段与加速结果并排显示。这些节点默认处于 bypass 状态，不增加日常出图的耗时；需要对比时再启用。风格 LoRA 节点默认 bypass，其中的文件名为占位符。

`workflows/moss_base50_fast50_two_pass.json`（UI）与 `workflows/moss_base50_fast50_two_pass.api.json`（API）是**面向消费级显卡的 MOSS-Image-Base 50 步 2 MP 方案**：`MOSS-Image-Base` INT8 + `SkipLayerGuidanceDiTSimple`（block 22）+ 第一段 `fast_50`（`1248 × 832`，50 步 `euler / simple`，CFG 3.0，`48/100` 次 forward）→ `1.4×` Lanczos（`1728 × 1152`）→ 第二段 `refine`（9 步，`denoise 0.35`，`12/18` 次 forward）。在 RTX 4060 Ti 16 GB（32 GB 内存）上使用精简版 text encoder，完整的两段式 2 MP 出图平均 **`36.3 s`**（加 Base 原生风格 LoRA 为 `37.2–39.0 s`），**比不加速的单段 1 MP 出图（`45.5 s`）快 20.3%**，像素数量为后者的两倍。

`workflows/moss_opd12_refine7_poster.json`（UI）与 `workflows/moss_opd12_refine7_poster.api.json`（API）的第一段使用 on-policy 蒸馏 LoRA（`moss_opd_fast12_v1.safetensors`），以 `CFG 1.0`、`euler / normal` 在 `832 × 1216` 下采样 12 步；经 Lanczos 放大到 `1152 × 1680` 后，第二段使用未蒸馏的模型与 `refine` 采样 7 步（`CFG 2.5`，`er_sde / simple`，`denoise 0.35`）。RTX 5080 上端到端耗时 `6.10 s`。

## 预设档位

`F` 是完整 CFG 步（两次 forward）；`C` 只计算正向提示词，并复用上一次的 guidance（一次 forward）；`S` 跳过模型（零次 forward）；`N` 只计算正向提示词，不使用 guidance（一次 forward，见[无 guidance 的步](#无-guidance-的步)），用于 `refine`，也可在 `custom` 中使用。下表为每张图的 forward 次数，斜线后为原版采样的次数，百分比为节省的比例：

| 预设 | Warmup | Pattern | 8 步 | 15 步 | 20 步 | 25 步 | 30 步 | 50 步 |
|---|---|---|---|---|---|---|---|---|
| `light` | 0.32 | `CF` | 16/16, 0% | 25/30, 17% | 34/40, 15% | 42/50, 16% | 50/60, 17% | 83/100, 17% |
| `balanced`（默认） | 0.32 | `CCF` | 16/16, 0% | 24/30, 20% | 32/40, 20% | 39/50, 22% | 47/60, 22% | 78/100, 22% |
| `fast` | 0.36 | `CSF` | 16/16, 0% | 22/30, 27% | 29/40, 28% | 35/50, 30% | 42/60, 30% | 69/100, 31% |
| `fast_50` | 0.24 | 分段（`SSCSSF` → `SCSCSCSF` → `CNNNNF`） | 改用 `fast` | 改用 `fast` | 改用 `fast` | 改用 `fast` | 31/60, 48% | **48/100, 52%** |
| `tcfg_20` | 0.65 | truncated CFG（前 65% 为完整 CFG，之后为 `N`，≥16 步） | 改用 `fast` | 改用 `fast` | **33/40, 18%**（相对 50 步 3.0×） | 42/50, 16% | 50/60, 17% | 83/100, 17% |
| `tcfg_15` | 0.60 | 用于 15 步 restarted AB2 的 truncated CFG（前 60% 为完整 CFG，之后为 `N`，≥12 步） | 改用 `fast` | **24/30, 20%**（相对 50 步 4.0×） | 32/40, 20% | 40/50, 20% | 48/60, 20% | 80/100, 20% |
| `tcfg_15_reuse20` | 0.13 | 开头保留完整 CFG，随后在 velocity 空间复用 CFG，末尾 6 步为无 guidance 的 AB2（`FFCFCFCCFNNNNNN`，≥15 步） | 改用 `tcfg_15` | **20/30, 33%**（相对 50 步 5.0×） | — | — | — | — |
| `tcfg_15_reuse19` | 0.13 | 同上，复用更多（`FFCFCCFCCNNNNNN`，≥15 步） | 改用 `tcfg_15` | **19/30, 37%**（相对 50 步 5.3×） | — | — | — | — |
| `refine` | 0.2 | `N` | [仅用于低 denoise 采样](#refine) | | | | | |

Warmup 列是各预设的内置值。节点上的 `warmup` 输入只对 `custom` 有效，取值 0.2–0.9；在 API 工作流中使用内置预设时，请勿设置该项。

20 NFE 与 24 NFE 的 Base 工作流分别使用 `tcfg_15_reuse20` 和 `tcfg_15`，在 `SamplerCustomAdvanced` 中搭配 `MOSSPinnedTCFGScheduler(steps=15, guided_steps=9, cutoff_sigma=0.701, shift=5.0)` 与 `MOSSRestartedAB2Sampler(cfg_cutoff_sigma=0.701, ratio_cap=0.50)`。如果 AB2 预设在强风格 LoRA 下偏移较大，请改用 `tcfg_20`（33 NFE）。耗时见 [Base benchmark](#moss-image-base-3x-与-4x-免训练-benchmark)。

17 NFE 工作流包含 7 个有 guidance 的步和 3 个无 guidance 的步：`MOSSImageAccelerate` 设为 `exact`，`pattern` 为 `FFFFFFFNNN`；sigma 写在 ComfyUI 的 `ManualSigmas` 中；采样器为 `MOSSRestartedAB2Sampler(cfg_cutoff_sigma=0.7532, ratio_cap=0.25, late_ratio_cap=1.0, tail_ratio_cap=0.5)`。这些设置须一同修改，否则请保持原样。

`late_ratio_cap` 和 `tail_ratio_cap` 是可选的上限，用于 sigma `0.95` 以下步长逐渐变大的短 schedule。对起点低于 `0.95` 的有 guidance 的步，前者取代 `ratio_cap`；guidance 结束之后，后者取代 `ratio_cap`。两者默认均为 `-1`，即全程使用 `ratio_cap`。

### 17 NFE + Guide LoRA

`moss_base_guide_17nfe` 共 13 步，17 次 forward。使用 CFG 时，每步需要两次 forward。Guide LoRA（[moss_base_guide_r32.safetensors](https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/loras/moss_base_guide_r32.safetensors)，149 MB）自带 CFG 3.0 加 block 22 SLG 的效果，因此 13 步中有 9 步只需一次 forward。其余 4 步位于前段，正是构图确定的位置，另加 1.45 的 CFG。

- Guide LoRA 的强度与 `CFGGuider` 均保持 1.0，不要接入 `MOSSImageAccelerate`。
- `CFGOverride(cfg=1.45, start_percent=0.07, end_percent=0.336)` 按 `ManualSigmas` 中的数值选中这 4 步，两者不可单独修改。它是 ComfyUI 自带的节点；如果缺少，请更新 ComfyUI。
- 保留工作流中的负向提示词。LoRA 以这段文字训练，换成其他内容只会影响使用 CFG 的 4 步。
- 在 MOSS-Image-Base 上训练的风格 LoRA 接在 Guide LoRA 之后。Canvas UI 工作流备有两个加载节点，默认 bypass。使用 API 文件时，将其插入节点 `2` 与 `10` 之间。加载后仍为 17 NFE。

采样中的每一步几乎全部用于 forward，因此采样耗时与 forward 次数基本成正比。耗时与图像检查结果见[实测数据](#实测数据)。

`light` 与 `balanced` 不含 `S` 步。`fast` 的跳步方式为 `linear`：`S` 步在 `x0` 空间中，根据最近两次实际计算的结果按 sigma 外推，而不是重复上一次的结果。在相同的 plan 下，`hold` 的锐度为不加速时的 `0.951`，`linear` 为 `1.006`；两者的提速幅度以及与不加速图像的偏移相同。

`off` 保持模型不变，并移除同一连线上之前添加的加速节点。

### Refine

`refine` 用于放大或 hires fix 的第二段，即 denoise 较低、底图已确定构图的一段。前五分之一的步数为 warmup，此后除最后一步外，每一步都只计算正向提示词，不使用 guidance。请勿将它用于 denoise 为 1 的第一段：此时画面内容仍由 guidance 决定，省去 guidance 会改变画面（见[无 guidance 的步](#无-guidance-的步)）。与其他预设相同，`refine` 按所截取 schedule 的密度制定 plan（见[低 denoise 采样](#低-denoise-采样)），因此少于 6 步，或截取自少于 12 步的 schedule 时，全部步都完整计算。下表为每段的 forward 次数，斜线后为原版采样的次数：

| 设置 | 步数 | Coverage | 等效步数 | `refine` 的 plan | Forward 次数 |
|---|---|---|---|---|---|
| `denoise` 0.6 | 15 | 0.6 | 25 | `FFFNNNNNNNNNNNF` | 19/30, 37% |
| `denoise` 0.35 | 9 | 0.36 | 25 | `FFNNNNNNF` | 12/18, 33% |
| `denoise` 0.35 | 7 | 0.35 | 20 | `FFNNNNF` | 10/14, 29% |
| `denoise` 0.25 | 6 | 0.25 | 24 | `FFNNNF` | 9/12, 25% |
| `denoise` 0.2 | 5 | 0.2 | 25 | `FFFFF` | 10/10, 0% |

表中的 plan 是 `plan_steps` 在对应步数与 coverage 下的输出。`denoise` 0.25、6 步对应 24 步 schedule 的最后六步；`denoise` 0.35、7 步（`FFNNNNF`）对应示例工作流的第二段。

## 实测数据

在 14 组提示词与 seed 上（12 组 `1024 × 1024`，2 组 `832 × 1248`），以相同 seed 与原版采样对比。底图段为 25 步、CFG 2.5、`er_sde` / `simple`、shift 5；放大段为 9 步、`denoise 0.35`（`1456 × 1456`）。EasyCache 是 ComfyUI 自带的节点，列出以供参考。

| | 提速，底图 / 放大 | 偏移（latent），底图 / 放大 | 锐度，底图 / 放大 |
|---|---|---|---|
| `light` | 18.7 % / 18.5 % | 0.135 / 0.044 | 1.003 / 1.002 |
| `balanced` | 28.1 % / 25.9 % | 0.160 / 0.049 | 1.001 / 1.001 |
| `fast` | 42.5 % / 26.6 % | 0.154 / 0.047 | 1.006 / 1.002 |
| EasyCache 0.2 | 29.7 % / 45.2 % | 0.116 / 0.067 | 0.954 / 0.980 |

提速为原版耗时除以加速后耗时再减 1，取各组的中位数。此处的偏移是最终 latent 与同 seed 原版结果的相对 L2 距离；原版重复运行的偏移为 0。锐度为解码后图像亮度的平均绝对 Laplacian 与原版图像之比。EasyCache 的细节位移平均较小，但会使细节变软，在底图段偶尔还会破坏人像面部（见下图 `11` 号格）；本节点的预设将锐度保持在 `1.00` 附近。

### 第二段使用 `refine` 及端到端结果

测试环境为 RTX 5080 与 ComfyUI 0.46.0，使用同样的 14 组。原版（`A`）在测试前后各运行一次（后一次为 `A2`），重复计时的噪声为 `0.1%`。此处的偏移是解码后 RGB 图像与原版结果的相对 L2 距离。

只看 9 步、`denoise 0.35` 的放大段，`refine`（`warmup 0.2`，pattern `N`）**提速 46.2%**，RGB 偏移为 **`0.0094`**（约为 EasyCache 0.2 的 `0.0176` 的一半），锐度为 **`0.999`**（EasyCache 为 `0.974`）。两段合计，对比原版 `25 + 9` baseline（中位耗时 `16.20 s`）：

| 底图段预设，放大段使用 `refine` | 步数 | 端到端 | 提速 | 偏移 (RGB) | 锐度 |
|---|---|---|---|---|---|
| `fast` + `refine` | 25 + 9 | 11.36 s | 42.7 % | 0.0615 | 1.004 |
| `fast` + `refine`（示例工作流） | 25 + 7 | 10.58 s | 53.1 % | 0.0645 | 0.985 |
| `fast` + `refine` | 25 + 6 | 10.18 s | 59.2 % | 0.0675 | 0.970 |
| Spectrum M1 + `refine` | 25 + 9 | 10.64 s | 52.5 % | 0.0858 | 0.952 |

![同 seed 局部对比](https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/assets/03-visual-crops-and-pitfalls-zh.png)

### 风格 LoRA 的还原度

选用两个差异较大的风格 LoRA（水粉厚涂，以及 20 世纪 90 年代手绘描线的赛璐璐动画），各测试 6 条提示词。`fast` + `refine`（`11.4 s`，+42.7%）的锐度分别为 **`1.000`** 和 **`0.988`**，放大 2× 查看，笔触与赛璐璐颗粒保持完整。使用社区 DMD LoRA 的 `8 + 3` 步方案（`3.3 s`）锐度降至 **`0.473`** 和 **`0.452`**，风格质感被抹平。

![风格 LoRA 2× 局部放大](https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/assets/04-style-lora-2x-zoom-zh.png)

### MOSS-Image-Base 50 步（`fast_50`）与 2 MP 消费级显卡方案

直接按 50 步 **MOSS-Image-Base** 调校（`moss_image_base_int8_convrot.safetensors`，`euler / simple`，CFG 3.0，shift 5.0，`SkipLayerGuidanceDiTSimple` block 22），在 **RTX 4060 Ti 16 GB（32 GB 内存，ComfyUI `v0.46.0`）** 上按 A-B-A 顺序交错测试：

| 流程（RTX 4060 Ti 16 GB，MOSS-Image-Base INT8 + Row-W8A16 精简版 text encoder） | 分辨率 | Forward 次数 | 耗时 | 对比 1 MP 原版 |
|---|---|---:|---:|---|
| 原版 50 步（`preset=off`，单段，模型已加载） | `1248 × 832`（1.04 MP） | 100 | 44.4–45.5 s | baseline |
| `fast_50` 50 步（`FFFFFFFFFFFF` + `SSCSSF`×4 + `SCSCSCSF` + `CNNNNF`） | `1024 × 1024`（1.05 MP） | **48** | **21.67 s** | **提速 2.05×**（`rel-L2 0.114`，锐度 `1.024×`） |
| 两段式 `fast_50` + `1.4× Lanczos` + `refine`（9 步，`denoise 0.35`，无 LoRA） | `1728 × 1152`（2.0 MP） | 48 + 12 | **36.3–36.8 s** | **像素为 2×，快 20.3%** |
| 两段式 `fast_50` + `refine` + Base 原生风格 LoRA（`LoraLoaderModelOnly`） | `1728 × 1152` / `1152 × 1728`（2.0 MP） | 48 + 12 | **37.2–39.0 s** | **像素为 2×，快 14–18%** |

- **32 GB 内存 Windows 上精简版 text encoder 的内存占用（`ComfyUI v0.46+`）**：`MOSSRowW8A16CLIPLoader` 使用原生 `aimdo` `ModelMMAP` 并直接为叶子参数赋值，32 层 text encoder 的组装耗时为 **`0.73 s`**，CPU private commit 为 **`+0.13 GB`**。进程 commit 峰值为 `16.8 GB`，32 GB 内存的系统仍有 `21.3 GB` 可用虚拟内存；调用 `layer.load_state_dict(..., strict=False)` 时则达到 `38.7 GB` 并 OOM（[Comfy-Org/ComfyUI#18019](https://github.com/Comfy-Org/ComfyUI/issues/18019)）。
- **风格 LoRA 兼容性**：运行 **MOSS-Image-Base**（`50` 步，`CFG 3.0`，`SLG 22`）时，请搭配直接在 `MOSS-Image-Base` 上训练的 LoRA；只在 `MOSS-Image-SFT` 上训练的 LoRA 用于 Base 时，人体结构可能出现偏移。复现本 benchmark 请使用 `LoraLoaderModelOnly`，而非自带的 `LoraLoaderBypassModelOnly`。本测试未使用可选的量化 LoRA 加载节点。

### MOSS-Image-Base 3x 与 4x 免训练 benchmark

这两个方案只调校采样设置，不是蒸馏：没有 LoRA，不缓存 teacher 状态，也没有新权重。`tcfg_20` 在 20 步 schedule 上运行 13 个完整 CFG 步和 7 个只计算正向提示词、无 guidance 的步；`tcfg_15` 在切换点固定于 `sigma 0.701` 的 15 步 schedule 上运行 9 个完整 CFG 步和 6 个无 guidance 的步，末段由 `MOSSRestartedAB2Sampler` 完成。两者均与 50 步不加速的 baseline（100 NFE）对比，模型为 `MOSS-Image-Base`（`euler`，CFG 3.0，SLG 22，shift 5，BF16，H100）。

48 组提示词与 seed，`1024 × 1024`（动画、厚涂油画、水粉、35 mm 胶片、水彩，以及高难度手脚姿势）：

| 配置 | NFE | 耗时 | 提速 | 与 baseline 的相似度 | 锐度变化 | 饱和度 | 对比度 | 跨 seed 相关性 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 步 baseline | 100 | 15.82 s | 1.0× | — | — | — | — | 0.2192 |
| `tcfg_20` | 33 | — | 约 3.0× | 0.8836 | +4.14 % | +6.21 % | -4.96 % | 0.2459 |
| `tcfg_15` + restarted AB2 | 24 | 3.98 s | 约 4.0× | 0.8604 | +9.65 % | +0.92 % | +1.48 % | 0.2092 |
| `tcfg_15_reuse20`（`[0,1,3,5,8]`） | **20** | **3.36 s** | **约 4.7×** | **0.8333** | **+11.55 %** | **+7.25 %** | **+2.70 %** | **0.2454** |
| `tcfg_15` + Euler（相同 schedule，不使用 AB2） | 24 | 4.01 s | — | 0.8292 | — | — | -8.41 % | 0.2728 |

12 组 `832 × 1248` 竖构图测试，叠加风格 LoRA：

| 配置 | NFE | 耗时 | 提速 | 与 baseline 的相似度 | 缺陷 |
|---|---:|---:|---:|---:|---|
| 50 步 baseline | 100 | 21.56 s | 1.0× | — | 0/12 |
| `tcfg_20` | 33 | 7.41 s | 2.91× | 0.9482 | 0/12 |
| `tcfg_15` + restarted AB2（`ratio_cap=0.50`） | 24 | 5.50 s | 3.92× | 0.9011 | 0/8（不加 LoRA 与 90s OVA 风格 LoRA） |
| `tcfg_15_reuse20` | **20** | **4.75 s**（eager）/ **1.89 s**（BF16 `torch.compile`） | **4.54×** / **11.4×** | **0.8642**（对比 24 NFE 为 `0.931`） | **0/8**（不加 LoRA 与 90s OVA 风格 LoRA；总计 11/12 无缺陷） |
| `tcfg_15_reuse19` | **19** | **4.48 s**（eager） | **4.81×** | **0.8618**（对比 24 NFE 为 `0.928`） | **0/8**（不加 LoRA 与 90s OVA 风格 LoRA；总计 11/12 无缺陷） |

24 NFE 配置将 `MOSSRestartedAB2Sampler(ratio_cap=0.50)` 与固定的 15 步 schedule 搭配使用。`tcfg_15_reuse20` 在第 `[0, 1, 3, 5, 8]` 步运行完整 CFG，在第 `[2, 4, 6, 7]` 步复用 velocity 空间的 guidance，最后 6 步为无 guidance 的 AB2。构图在第 `1` 步确定，因此该步必须保留：跳过它会使归一化 Laplacian 锐度升至 `+44.6%`。在纯 BF16 下加入 PyTorch `torch.compile(mode="default", dynamic=True)`，每次 NFE 再提速 **1.78×**（`90.3 ms/NFE`，与 eager 的相似度为 `0.984–0.990`），`832 × 1248` 的出图耗时降至 **`2.21 s`**（24 NFE）和 **`1.89 s`**（20 NFE），同样无需训练。使用效果强烈的 high-key 水粉 LoRA 时，24 NFE 与 20 NFE 同样都是 4 张中有 1 张出现道具扭曲；如果强风格 LoRA 下的稳定性比最后约 1.5× 的提速更重要，请改用 `tcfg_20`。在 12 组 `1024 × 1024` 手脚近景测试中，四种配置均为 24/24 只手五指正常；`tcfg_15` + restarted AB2（`ratio_cap=0.50`）将 512 px 局部的锐度过冲从 `+17.55%` 降至 `+5.75%`，总耗时提速 `3.84×`（`4.32 s` 对 `16.61 s`）。

与同一底模上的其他方案相比：本方案采用 Apache-2.0 许可，无需训练，不在显存中保留 hidden state 缓存（Spectrum 为 GPL-3.0，通过缓存 hidden state 达到 2–2.5×），也没有 mode collapse 或画面照片化的问题（SFT DMD LoRA 用于 Base 时明显偏离 baseline 并损失锐度：相似度 `0.515`，锐度 `-60.8%`，跨 seed 相关性 `0.506`）。对应的工作流为 `workflows/moss_base_tcfg20.api.json`、`workflows/moss_base_ab2_24nfe.api.json` 和 `workflows/moss_base_ab2_20nfe.api.json`。

#### RTX 5080 上的 17 NFE

ComfyUI 0.46，INT8 底模，32 组画面，每组一个 seed，1.0 至 1.4 MP。耗时仅为采样节点的中位数，LoRA 由 `LoraLoaderModelOnly` 加载。提示词由精简版 text encoder 编码，编码和解码不计入耗时。

| 工作流 | NFE | 采样 | 加两个风格 LoRA | 无需修图即可使用 | 画坏的手 |
|---|---:|---:|---:|---:|---:|
| 原版 50 步 | 100 | 16.4 s | 16.3 s | 17/32 | 20/123 |
| `moss_base_ab2_24nfe` | 24 | 4.0 s | 4.0 s | 12/32 | 31/117 |
| `moss_base_ab2_17nfe` | 17 | 2.9 s | 2.9 s | 13/32 | 36/123 |
| **`moss_base_guide_17nfe`** | 17 | **2.9 s** | **2.9 s** | **18/32** | 29/123 |

每张图由两位视觉模型评委按原尺寸评判，评委不知道图片来自哪个工作流。两位都认为可用才计入「可用」；手的数量为两位评委计数之和。32 组画面中有 12 组使用两个风格 LoRA。

只留一张时选哪张，每组对比 64 票：

| 17 NFE + Guide LoRA 对比 | 更好 | 相当 | 更差 |
|---|---:|---:|---:|
| 原版 50 步 | 47 | 0 | 17 |
| 24 NFE | 49 | 1 | 14 |
| 17 NFE | 50 | 0 | 14 |

32 组画面中有 17 组在调校方案时使用过。在其余 15 组中它仍然领先：对原版 50 步为 20 比 10，对 24 NFE 为 23 比 6。另一项测试使用 40 条新提示词，每条两个 seed，在其他硬件上使用 BF16 text encoder 生成：与 24 NFE 对比，80 组中 65 组更好；与原版 50 步对比 21 组，两者基本持平，10 组更好，4 组相当，7 组更差。在含文字的画面中，132 次字词判定有 117 次正确，24 NFE 为 95 次，17 NFE 为 80 次。

## Custom

`preset` 设为 `custom` 时，以下四个可选输入生效。`exact` 将 `pattern` 视为整个采样过程，每步对应一个字母，共 6 至 32 个，并忽略 `warmup`；如果采样器的实际步数与之不符，则每一步都运行完整 CFG。其他预设忽略全部四项。

| 输入 | 取值 | 含义 |
|---|---|---|
| `warmup` | 0.2 至 0.9 | 从开头算起，始终运行完整 CFG 的步数比例。至少两步。 |
| `pattern` | 最多 16 个 `F`、`C`、`N`、`S` | 在 warmup 之后循环。不允许两个 `S` 相邻，首尾相接处也不允许。`N` 与 `S` 不能混用。 |
| `skip_mode` | `hold`、`linear` | `S` 步重复上一次的预测，或根据最近两次的预测按 sigma 外推。 |
| `cache_space` | `x0`、`v` | 以 denoised 预测（`x0`）或 flow velocity（`v`）的形式缓存并复用 guidance。 |

`custom` 的 plan 始终完整计算最后一步，倒数第二步也不会跳过。输入无效时，节点在运行时拒绝执行，并在报错中说明原因。

默认值为 `x0`。在 `euler` 这类确定性一阶采样器下，缓存 `x0` 与缓存 `v` 得到相同的轨迹。`er_sde` 每一步都会加入噪声，缓存的 `v` 会将该噪声带入预测，缓存的 `x0` 则不会。

### 无 guidance 的步

`N` 步只计算正向提示词，完全不使用 guidance：负向分支取与正向分支相同的值，因此该步的 CFG 输出就是正向预测。它与 `C` 一样只需一次 forward，既不影响 `C` 步复用的 guidance，也不影响 `S` 步用于外推的预测。正因如此，`N` 与 `S` 不能出现在同一个 pattern 中，否则 `S` 步会根据从未计算过的负向分支外推。

如果采样器每一步都注入新噪声（`er_sde`），相邻步的 guidance 只有微弱的相关性（`r ≈ 0.15`）；在低 denoise 采样中，沿用上一次的 guidance 比直接省去 guidance 引入更多误差。但 denoise 为 1 时，人物身份仍由 guidance 决定：warmup 为 `0.32` 时，pattern `NF`、`NNF` 和 `NNNF` 都使画面中的人物变成了另一个人（见上图 `12` 号格）。在 `custom` 中，`N` 应只用于低 denoise 采样。

## 低 denoise 采样

当 `denoise` 小于 1（img2img、hires fix 的第二段）时，节点按实际运行的步制定 plan；是否启用加速取决于这些步的密度，而不是数量。

KSampler 在 `denoise` 0.35、7 步时，截取 20 步 schedule（`int(7 / 0.35)`）的最后 7 步，因此相邻两步的间距与完整的 20 步采样相同。节点根据本次采样的首个 sigma，在模型的 `percent_to_sigma` 曲线上用二分查找求出 `coverage`；当 `steps / coverage` 达到 `11.75`（即 12 减去 scheduler 截取的容差）且 `steps >= 6` 时启用 plan。完整的 8 步采样 `coverage` 为 `1.0`（等效 `8` 步），不做改动。

## 不生效的情况

- 等效步数少于 `11.75`，或实际步数少于 `6`：每一步都完整计算，因此 8 步蒸馏流程不受影响。
- 模型的采样方式不是 flow matching：节点写入日志，不做任何处理。
- 采样器每步多次调用模型（`heun`、`dpm_2` 等）：从首次出现重复的 sigma 起，每次调用都完整计算。
- CFG 为 1，或 guider 不含 CFG（`BasicGuider`）：ComfyUI 本身已不计算负向提示词，因此每一步都完整计算，日志中会说明原因。
- 在本节点之后接入的节点替换了 `sampler_calc_cond_batch_function` 且未继续调用原函数：日志会提示加速节点从未被调用。

## 局限

- **并非逐像素一致**：同 seed 的图像在细小处会有位移（`RGB rel-L2 ≈ 0.065`，例如衣扣、耳环、头部的轻微倾斜）。如需精确复现 baseline，请将 `preset` 设为 `off`，或启用工作流中的 A/B 模块。
- **采样后段负向提示词减弱**：`C` 步降低负向提示词的作用，`N` 步则完全不使用。因此，在采样后段才起作用的负向提示词（手部、细小瑕疵）在 warmup 之后影响较小。
- **`refine` 仅用于低 denoise 采样**：在 denoise 为 1 的第一段使用 `refine`（`N` 步）会改变画面中的人物或内容。
- **适用范围与 NaN**：预设按 MOSS-Image（`int8` ConvRot）与 `er_sde` 调校；其他 flow matching 模型或采样器使用相同的 plan，未做单独调整。节点不检查输出中的 `NaN`；某一步出错后，会扩散到复用其结果的后续步。

- **Guide LoRA**：仅适用于 MOSS-Image-Base，未在 MOSS-Image-SFT、img2img 与放大段上测试。guidance 强度和负向提示词是固定的。相同 seed 下，构图与其他工作流不同。画坏手的比例与 24 NFE 接近，高于原版 50 步。加两个风格 LoRA 时，相对 24 NFE 的优势较小：人物可能离镜头更近，动作偶尔与提示词不符。

## 恢复原状

将 `preset` 设为 `off`，或 bypass 该节点即可。采样结束后不保留任何内容。

## 致谢

Guide LoRA 沿用 [Efficient Distillation of Classifier-Free Guidance using Adapters](https://arxiv.org/abs/2503.07274)（Adapter Guidance Distillation）的思路，即训练一个小型 adapter 来承载 guidance，并参考了 [LongLive-Plug](https://arxiv.org/abs/2609.38154)。底模为 OpenMOSS 的 [MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)，许可证为 Apache-2.0。

## 测试

```sh
./check
COMFYUI_PATH=/path/to/ComfyUI MOSS_ACCEL_PYTHON=/path/to/comfy/venv/bin/python ./check
```

plan 测试与 MOSS 工作流 widget 测试只需要 Python。设置 `COMFYUI_PATH` 后，测试还会将内置的 widget 值与 ComfyUI 注册的输入 schema 对照，并在 CPU 上用随机初始化的小型 MOSS-Image 模型采样。测试无需下载任何模型。
