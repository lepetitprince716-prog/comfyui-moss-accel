# comfyui-moss-accel

[![HF Accel Suite](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fcomfyui-moss-accel%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20Accel%20Suite&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/comfyui-moss-accel) [![GitHub Releases](https://img.shields.io/github/downloads/lepetitprince716-prog/comfyui-moss-accel/total?label=GitHub%20Releases&color=blue)](https://github.com/lepetitprince716-prog/comfyui-moss-accel/releases) [![HF Base Turbo](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fmoss-turbo-z3%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20Base%20Turbo&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/moss-turbo-z3) [![HF SFT Turbo](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fmoss-sft-turbo-v1%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20SFT%20Turbo&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/moss-sft-turbo-v1) [![HF LatentSR](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkefallrain%2Fcomfyui-moss-sr%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20LatentSR&logo=huggingface&logoColor=black&color=FFD21E)](https://huggingface.co/kefallrain/comfyui-moss-sr) [![MOSS HF Collection](https://img.shields.io/badge/HF%20Collection-MOSS%20Suite-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/collections/kefallrain/moss-and-fast-image-gen-suite-6b1e1b23429ea80612c70a82)

Run MOSS-Image in ComfyUI with fewer DiT forwards, on the original model files.\
One command installs the nodes, the models and a ready workflow.

[简体中文](README.zh-CN.md) · [Install](#quickstart) · [For agents](AGENT_SETUP.md) · [Workflows](#example-workflows) · [Benchmarks](#measured) · [Figures on Hugging Face](https://huggingface.co/kefallrain/comfyui-moss-accel) · [Apache-2.0](LICENSE)

**RTX 5080, MOSS-Image-Base INT8: 16.4 s → 2.9 s** median sampling time, from the original 50 steps to [17 NFE + Guide LoRA](#17-nfe--guide-lora). In a blind comparison against the 24-NFE workflow it was preferred in 49 of 64 votes. It needs one extra file, a 149 MB LoRA.

**RTX 5080, MOSS-Image two-pass: 16.20 s → 10.58 s** median over 14 matched prompt/seed cases in ComfyUI v0.46.0. The two-pass `fast` + `refine` workflow (25 + 7 steps) took **34.7% less time** than the plain sampler (25 + 9 steps), equivalent to **53.1% higher throughput**. Decoded images retained **0.985×** baseline sharpness; same-seed RGB relative L2 was **0.0645**.

## Quickstart

You need ComfyUI `0.46.0` or newer, an NVIDIA GPU and about 20 GB of free disk space. All files are public.

### One step

- **Windows:** unpack [moss_image_setup.zip](https://github.com/lepetitprince716-prog/comfyui-moss-accel/releases/latest/download/moss_image_setup.zip) into your ComfyUI folder and double-click `install.bat`.
- **Linux, or any terminal:** run this in the ComfyUI folder, with the Python that runs ComfyUI.

```bash
curl -fL -o install_moss.py https://raw.githubusercontent.com/lepetitprince716-prog/comfyui-moss-accel/main/install.py && python install_moss.py
```

The installer adds these nodes, downloads the four files (15.6 GB), checks each one and puts the workflow in the Workflows list. Restart ComfyUI, open `moss_base_guide_17nfe` and press **Run**. If a download stops, run it again and it continues. It never overwrites a file.

For another workflow add `--workflow` and its name, for every file `--all`. If your models are in another folder, add `--models` and its path. `HF_ENDPOINT` sets a Hugging Face mirror.

### With an agent

Copy this into Claude Code, Codex or another agent on the same computer. The steps are in [AGENT_SETUP.md](AGENT_SETUP.md).

```text
Set up MOSS-Image 17 NFE + Guide LoRA in my ComfyUI.

1. Read https://raw.githubusercontent.com/lepetitprince716-prog/comfyui-moss-accel/main/AGENT_SETUP.md and follow it.
2. Find my ComfyUI folder. If there are several, ask me which one.
3. Run the installer with --dry-run, tell me the download size and wait for my yes.
4. Run it with --yes, restart ComfyUI and run the workflow moss_base_guide_17nfe once.
5. Show me the picture. Do not change the sampler, CFG, sigmas, negative prompt or Guide LoRA strength.
```

### By hand

From the directory containing `ComfyUI/`, run:

```bash
git clone https://github.com/lepetitprince716-prog/comfyui-moss-accel.git ComfyUI/custom_nodes/comfyui-moss-accel
```

| File | Folder | Size |
|---|---|---:|
| [moss_image_base_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss_image_base_int8_convrot.safetensors) | `ComfyUI/models/diffusion_models` | 5.41 GB |
| [qwen3.5_9b_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_int8_convrot.safetensors) | `ComfyUI/models/text_encoders` | 9.75 GB |
| [flux2-vae_small.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae_small.safetensors) | `ComfyUI/models/vae` | 0.25 GB |
| [moss_base_guide_r32.safetensors](https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/loras/moss_base_guide_r32.safetensors) | `ComfyUI/models/loras` | 0.15 GB |

Restart ComfyUI and open [moss_base_guide_17nfe.json](workflows/moss_base_guide_17nfe.json). The other workflows name their files in the loader nodes, and [models.json](models.json) has every address, size and SHA-256.

### In your own graph

Place **MOSS-Image Accelerate** on the `MODEL` line just before the sampler:

```text
UNETLoader -> (LoraLoaderModelOnly) -> ModelSamplingAuraFlow -> MOSS-Image Accelerate -> KSampler
```

### Optional slim Qwen3.5-9B text encoder loaders

You do not need these for the example workflows, which load the official INT8 encoder with ComfyUI's `CLIPLoader`. They are for Qwen3.5-9B checkpoints stripped of unused `lm_head`, `visual`, and `mtp` weights:
- **`Load MOSS Row-W8A16 Slim Text Encoder`** (`MOSSRowW8A16CLIPLoader`): loads unrotated `7.94 GB` per-row INT8 + BF16-activation checkpoints (without `comfy_quant` metadata) via ComfyUI `v0.46+` file-backed `aimdo` `ModelMMAP` + `ModelPatcherDynamic` (`0.73 s` assembly, `+0.13 GB` CPU private commit; automatically falls back to buffered zero-mmap streaming on older ComfyUI). Directly assigns non-quantized leaf parameters instead of calling `layer.load_state_dict(..., strict=False)` to avoid ComfyUI `v0.46`'s ~22 GB FP32 zero-fill RAM spike ([Comfy-Org/ComfyUI#18019](https://github.com/Comfy-Org/ComfyUI/issues/18019)). Rejects `comfy_quant` checkpoints (such as official `int8_convrot` and `w4a8_gptq`) before loading so ConvRot weights are never silently misapplied.
- **`Load MOSS Slim Text Encoder (W4A8 / FP8)`** (`MOSSSlimCLIPLoader`): header-only `<1 ms` safetensors key inspection for `4.93 GB` stripped W4A8/FP8 checkpoints on 8–12 GB GPUs.

`qwen3.5_9b_row_w8a16_slim.safetensors` is not available for download. For the official checkpoints from [`Comfy-Org/MOSS-Image`](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) — `qwen3.5_9b_w4a8_gptq.safetensors` (`7.34 GB`), `qwen3.5_9b_int8_convrot.safetensors` (`9.75 GB`), or `qwen3.5_9b_bf16.safetensors` (`19.31 GB`) — use ComfyUI's built-in `CLIPLoader` with `type="moss_image"`.

Each sampling logs one line, for example:
`MOSS-Image Accelerate: preset fast, 25 steps (coverage 1.00, 25.00 equivalent steps), plan FFFFFFFFFCSFCSFCSFCSFCSFF, forwards 35 of 50 (plan 35), served F15 C5 S5`.
`coverage` is the share of the model's whole schedule the run covers; see [Partial denoise](#partial-denoise).

### LoRA and LoKr on quantized models

For LoRA and LoKr files, use ComfyUI's `LoraLoaderModelOnly`, one node per file. The Base canvases at 17, 20, 24 and 33 NFE include it, bypassed by default. With two LoRAs at 17 NFE on an RTX 5080, sampling takes `2.9 s`, against `3.9 s` with the node below. In a blind comparison on 12 scenes the pictures were no worse. The first picture after a change of LoRAs can take up to 3 s longer.

**MOSS Quant LoRA Delivery** (`MOSSQuantLoRADelivery`) applies up to three files beside the quantized weights, which stay unchanged. Use it on the `MODEL` line when you want that; it is slower. It rejects files with leftover `alpha` entries that have no matrices; load those with `LoraLoaderModelOnly`. The `style`, `speed`, and `character` slots take `.safetensors` files from ComfyUI's `loras` folder, each with its own signed strength. `(none)` and strength `0` skip the slot entirely. The node targets diffusion linear layers, ignores text-encoder tensors and reports unsupported or unmapped diffusion tensors as errors.

All modes can mix LoRA and LoKr on the same layer or QKV slice. LoKr requires two full matrices (`lokr_w1`, `lokr_w2`). Only the slot strength scales them. The three residual modes apply them directly to activations without changing the base weights.

`reference_fp32` computes residuals in FP32 and casts the sum back once. Both BF16 modes pack LoRA ranks and use BF16 LoKr factors. `packed_bf16` is the default: at 24 NFE and `832 × 1248` on an RTX 5080 with ComfyUI 0.46, sampling took `5.4 s` with one or two adapters, against about `10 s` with one and `38`–`48 s` with two in `reference_fp32`. On disjoint BF16 outputs, `packed_bf16_addmm` also fuses LoRA up-projection and addition. On stock MOSS INT8 ConvRot blocks, the up-projection adapters run before SiTU. The down-projection adapters use the same rounded activation as the base, before ConvRot rotates it. Other hooked layers use the normal module forward. The BF16 buffers are packed before the first step; if VRAM is short, idle models such as the text encoder are unloaded first. Adapter buffers stay on the execution device until ComfyUI ejects the model and are outside DynamicVRAM's weight budget.

Use `fast_convrot_bake` to merge the stack once per injection on resident INT8 ConvRot layers. It adds the adapters before rotation and requantizes once per projection, so those layers need no forward hooks. Offloaded or unsupported layers use `packed_bf16`. Requantization can change image details.

If DynamicVRAM pages the weights, start ComfyUI with `--disable-dynamic-vram` and allow enough VRAM for the model. `backup_device=gpu` keeps a copy of the original INT8 codes and scales on the device. Choose `cpu_pinned` to save VRAM at the cost of transfers. ComfyUI restores the original bytes on ejection. Do not run another clone of the same model while the merge is active.

---

## Example workflows

Use the canvas JSONs in the editor and the `.api.json` files with the prompt API. NFE counts DiT forwards, not sampler steps.

For **MOSS-Image-Base**, start with [17 NFE + Guide LoRA](#17-nfe--guide-lora). It is as fast as plain 17 NFE and draws finer detail than 24 NFE. Use plain 17 NFE if you want your own negative prompt or no extra weights. `tcfg_20` (20 Euler steps, 33 NFE) is the training-free reference. Restarted AB2 at 20 NFE is a speed comparison: hands and lettering can change even at the same seed.

| Recipe | Canvas | API | Bundled preset and steps |
|---|---|---|---|
| MOSS-Image two-pass | [JSON](workflows/moss_accel_two_pass.json) | [JSON](workflows/moss_accel_two_pass.api.json) | `fast` (25) → `refine` (7) |
| Base-50 two-pass, 2 MP | [JSON](workflows/moss_base50_fast50_two_pass.json) | [JSON](workflows/moss_base50_fast50_two_pass.api.json) | `fast_50` (50) → `refine` (9) |
| OPD poster (SFT-only legacy) | [JSON](workflows/moss_opd12_refine7_poster.json) | [JSON](workflows/moss_opd12_refine7_poster.api.json) | 12-step distilled pass at CFG 1 → `refine` (7) |
| **Base 17 NFE + Guide LoRA** | [JSON](workflows/moss_base_guide_17nfe.json) | [JSON](workflows/moss_base_guide_17nfe.api.json) | `moss_base_guide_r32.safetensors`, 13 steps / 17 NFE (~5.9×) |
| **Base training-free reference** | [JSON](workflows/moss_base_tcfg20.json) | [JSON](workflows/moss_base_tcfg20.api.json) | `tcfg_20`, 20 steps / 33 NFE (~3.0×) |
| Turbo v1.3 template, **weights not released** | [JSON](workflows/moss_base_turbo_v13_8nfe.json) | [JSON](workflows/moss_base_turbo_v13_8nfe.api.json) | 8 Euler steps / 8 NFE, `tail_dense`, shift 5, power 1.4 |
| Base restarted AB2 (4× sweet spot) | [JSON](workflows/moss_base_ab2_24nfe.json) | [JSON](workflows/moss_base_ab2_24nfe.api.json) | `tcfg_15`, 15 steps / 24 NFE (~4.0×) |
| Base restarted AB2 (speed comparison) | [JSON](workflows/moss_base_ab2_20nfe.json) | [JSON](workflows/moss_base_ab2_20nfe.api.json) | `tcfg_15_reuse20`, 15 steps / 20 NFE (~5.0×) |
| Base restarted AB2, 10 steps | [JSON](workflows/moss_base_ab2_17nfe.json) | [JSON](workflows/moss_base_ab2_17nfe.api.json) | `exact` with `FFFFFFFNNN`, 10 steps / 17 NFE (~5.9×) |
| Base CFG reuse with restarted AB2 (5.3× eager) | — | [JSON](workflows/moss_base_ab2_19nfe.api.json) | `tcfg_15_reuse19`, 15 steps / 19 NFE (~5.3×) |
| All-in-one Quant LoRA + restarted AB2 | [JSON](workflows/moss_base_quant_lora_ab2_24nfe.json) | — | `MOSSQuantLoRADelivery` + `tcfg_15` (24 NFE) |
| Base Turbo v1 standalone (10 NFE) | [JSON](workflows/moss_base_turbo_10nfe.json) | [JSON](workflows/moss_base_turbo_10nfe.api.json) | 10 steps / 10 NFE (`BasicGuider`, `euler` + `MOSSTailDenseScheduler(tail_power=1.4)`, standalone INT8/BF16 + optional Base style LoRA) |
| Base Turbo v1 LoRA over Base INT8 (10 NFE) | [JSON](workflows/moss_base_turbo_lora_10nfe.json) | [JSON](workflows/moss_base_turbo_lora_10nfe.api.json) | 10 steps / 10 NFE (`BasicGuider`, `MOSSTailDenseScheduler(tail_power=1.4)`, `MOSSQuantLoRADelivery` `speed` slot + optional Base style LoRA) |

The **v1.3** template cannot run yet: its weights are not released. With matching weights, select a pre-merged checkpoint in `UNETLoader` and leave `speed` empty, or use stock Base with a v1.3 Split-QKV adapter in `speed` at 1.0. Both use a single positive prompt through `BasicGuider`, without SLG. Style and character adapters run in parallel with the INT8 model.

For custom inference code, [compile_int8.py](compile_int8.py) provides opaque ConvRot-256 and NHD SageAttention operations. Use `int8_linear` and `sage_nhd` in a fixed-shape block, then call `compile_block(block)` to preserve intermediate BF16 rounding. This requires compatible PyTorch, Comfy Kitchen and SageAttention builds and is off in all workflows.

`workflows/moss_base_turbo_10nfe.json` (UI) and `workflows/moss_base_turbo_10nfe.api.json` (API) run the standalone **MOSS-Image-Base Turbo v1** distilled checkpoint (`moss_base_turbo_v1_int8_convrot.safetensors` or `moss_base_turbo_v1_bf16_stochastic.safetensors`) at `1024 × 1024`, 10 steps (`8` for drafts), `BasicGuider` (single positive text encode, no negative prompt), `euler` + `MOSSTailDenseScheduler(steps=10, shift=5.0, tail_power=1.4)` (set `tail_power=1.0` to compare with legacy `simple`), `shift 5.0` with no SLG or guidance pass (`10 NFE` total). Unmodified MOSS-Image-Base style LoRAs attach directly through `MOSSQuantLoRADelivery` (`packed_bf16`) on INT8 or standard `LoraLoaderModelOnly` on BF16. Measured `1024 × 1024` wall time: **RTX 5080 (16 GB)** `2.07 s` bare / `5.18 s` with a style LoRA at 10 steps (`1.91 s` bare at 8 steps) on standalone INT8, or `6.48 s` bare / `6.64 s` styled using `workflows/moss_base_turbo_lora_10nfe.json` with `moss_base_turbo_v1_split_qkv.safetensors`; **RTX 4060 Ti (16 GB)** `5.29 s` bare INT8 (vs `48.89 s` 50-step Base INT8) and `16.46 s` bare / `16.79 s` styled on standalone BF16.

> **MOSS-Image-Base INT8 with an active LoRA: choose one loading path.**
> - **Portable / no Triton:** `MOSSQuantLoRADelivery` (`packed_bf16`) → `ModelSamplingAuraFlow` → SLG → `MOSSImageAccelerate`. The all-in-one 24-NFE canvas ships with this path.
> - **RTX 50 series with [Blackwell Triton](https://github.com/lepetitprince716-prog/comfyui-blackwell-accel):** replace `MOSSQuantLoRADelivery` with ComfyUI's `LoraLoaderBypassModelOnly` → `BlackwellPhaseOne` (`bypass=True`, `moss_situ=True`, `epilogue_mode="auto"`). Keep the downstream flow and guidance nodes. Do not chain the two LoRA paths.
> - The [v2.0 release benchmark](https://civitai.com/models/3072907?modelVersionId=3500854) reported **7.41 s** on an RTX 5080 at **896×1600** with a style LoRA at **0.85** and `tcfg_15_reuse20` (**20 NFE**). That timing does not apply to the default 24-NFE canvas.

> **Upgrading from OPD v1 (`#3063613`) / Community Merges (`reahoshi`, `kromoss`) / `896×1600`:**
> OPD v1 (`moss_opd_fast12_v1.safetensors`) is calibrated strictly for `MOSS-Image-SFT` at `CFG 1.0` and can collapse on `MOSS-Image-Base`, community merges (`reahoshi`, `kromoss`), or tall aspect ratios such as `896×1600`.
> Start with `moss_base_tcfg20.json` on Base. It needs no distillation LoRA.

<p align="center">
  <img src="https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/assets/01-workflow-architecture-en.png" alt="Two-pass workflow" width="880">
</p>

`workflows/moss_accel_two_pass.json` (ComfyUI UI format) and `workflows/moss_accel_two_pass.api.json` (API format) are the same graph: a two-pass MOSS-Image run, a `1024 × 1024` base image at 25 steps followed by a lanczos upscale to `1456 × 1456` and a 7-step pass at `denoise 0.35`. It carries two acceleration nodes: the base sampler runs behind one set to `fast`, the upscale sampler behind a second one set to `refine`, the preset made for a partial-denoise pass. Each pass ends in a preview or save, so the base image can be judged before the upscale spends its steps. Change `preset` on either node to try the others; set a node to `off` to get the plain sampler for that pass.

The UI file also holds an A/B module that runs the same seeds through the plain `25 + 9` sampler and puts each stage next to the accelerated one in an image compare node. Those nodes are bypassed, so a normal run costs nothing extra; enable them to compare. The style LoRA node is bypassed by default, and its file name is a placeholder.

`workflows/moss_base50_fast50_two_pass.json` (UI) and `workflows/moss_base50_fast50_two_pass.api.json` (API) demonstrate the **MOSS-Image-Base 50-step 2-Megapixel consumer stack**: `MOSS-Image-Base` INT8 + `SkipLayerGuidanceDiTSimple` (block 22) + Pass 1 `fast_50` (`1248 × 832`, 50 steps `euler / simple`, CFG 3.0, `48/100` forwards) → `1.4×` Lanczos (`1728 × 1152`) → Pass 2 `refine` (9 steps `denoise 0.35`, `12/18` forwards). On an RTX 4060 Ti 16 GB (32 GB RAM) with the slim text encoder, full 2-pass 2 MP renders average **`36.3 s`** (`37.2–39.0 s` with a Base-native style LoRA) — **20.3% faster than a single unaccelerated 1 MP render (`45.5 s`)**, at double the pixel count.

`workflows/moss_opd12_refine7_poster.json` (UI) and `workflows/moss_opd12_refine7_poster.api.json` (API) pair a 12-step `CFG 1.0` (`euler / normal`) on-policy distilled Pass 1 (`832 × 1216`, `moss_opd_fast12_v1.safetensors`) with a Lanczos upscale to `1152 × 1680` and a 7-step un-distilled `refine` Pass 2 (`CFG 2.5`, `er_sde / simple`, `denoise 0.35`, `6.10 s` end-to-end on an RTX 5080).

## Presets

`F` is a full-CFG step (two forwards), `C` a positive-only step that reuses the guidance (one forward), `S` a skipped step (none). `N` is a positive-only step with no guidance (one forward, [Unguided steps](#unguided-steps)); `refine` uses it, and `custom` takes it. Forwards per image against the plain sampler, with the share saved:

| Preset | Warmup | Pattern | 8 steps | 15 | 20 | 25 | 30 | 50 |
|---|---|---|---|---|---|---|---|---|
| `light` | 0.32 | `CF` | 16/16, 0% | 25/30, 17% | 34/40, 15% | 42/50, 16% | 50/60, 17% | 83/100, 17% |
| `balanced` (default) | 0.32 | `CCF` | 16/16, 0% | 24/30, 20% | 32/40, 20% | 39/50, 22% | 47/60, 22% | 78/100, 22% |
| `fast` | 0.36 | `CSF` | 16/16, 0% | 22/30, 27% | 29/40, 28% | 35/50, 30% | 42/60, 30% | 69/100, 31% |
| `fast_50` | 0.24 | phased (`SSCSSF` → `SCSCSCSF` → `CNNNNF`) | — (`fast`) | — (`fast`) | — (`fast`) | — (`fast`) | 31/60, 48% | **48/100, 52%** |
| `tcfg_20` | 0.65 | truncated CFG (`N` after 65% full warmup, ≥16 steps) | — (`fast`) | — (`fast`) | **33/40, 18%** (3.0× vs 50st) | 42/50, 16% | 50/60, 17% | 83/100, 17% |
| `tcfg_15` | 0.60 | truncated CFG for 15-step restarted AB2 (`N` after 60% full warmup, ≥12 steps) | — (`fast`) | **24/30, 20%** (4.0× vs 50st) | 32/40, 20% | 40/50, 20% | 48/60, 20% | 80/100, 20% |
| `tcfg_15_reuse20` | 0.13 | front-anchored v-space CFG reuse + 6 unguided AB2 tail (`FFCFCFCCFNNNNNN`, ≥15 steps) | — (`tcfg_15`) | **20/30, 33%** (5.0× vs 50st) | — | — | — | — |
| `tcfg_15_reuse19` | 0.13 | aggressive front-anchored v-space reuse (`FFCFCCFCCNNNNNN`, ≥15 steps) | — (`tcfg_15`) | **19/30, 37%** (5.3× vs 50st) | — | — | — | — |
| `refine` | 0.2 | `N` | [partial denoise only](#refine) | | | | | |

The table shows each preset's built-in warmup. The `warmup` widget is for `custom` only and accepts 0.2–0.9; leave it unset in API workflows using a built-in preset.

The 20- and 24-NFE Base workflows use `tcfg_15_reuse20` and `tcfg_15`, respectively, with `MOSSPinnedTCFGScheduler(steps=15, guided_steps=9, cutoff_sigma=0.701, shift=5.0)` and `MOSSRestartedAB2Sampler(cfg_cutoff_sigma=0.701, ratio_cap=0.50)` in `SamplerCustomAdvanced`. Use `tcfg_20` (33 NFE) if the AB2 presets drift under a strong style LoRA. See the [Base benchmarks](#moss-image-base-3x--4x-zero-training-benchmarks) for measured times.

The 17-NFE workflow runs 7 guided and 3 unguided steps: `MOSSImageAccelerate` on `exact` with `FFFFFFFNNN`, the sigmas in ComfyUI's `ManualSigmas`, and `MOSSRestartedAB2Sampler(cfg_cutoff_sigma=0.7532, ratio_cap=0.25, late_ratio_cap=1.0, tail_ratio_cap=0.5)`. Change them together or not at all.

`late_ratio_cap` and `tail_ratio_cap` are optional bounds for short grids whose steps widen below sigma `0.95`. The first replaces `ratio_cap` on guided steps that start below `0.95`, the second after guidance ends. Both default to `-1`, which keeps `ratio_cap` for the whole run.

### 17 NFE + Guide LoRA

`moss_base_guide_17nfe` runs 13 steps in 17 forwards. With CFG, a step costs two forwards. The Guide LoRA, [moss_base_guide_r32.safetensors](https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/loras/moss_base_guide_r32.safetensors) (149 MB), carries the effect of CFG 3.0 with SLG on block 22, so nine of the 13 steps need only one. The other four, early in the run where the composition is set, add a CFG of 1.45.

- Keep the Guide LoRA at strength 1.0 and `CFGGuider` at 1.0. Leave out `MOSSImageAccelerate`.
- `CFGOverride(cfg=1.45, start_percent=0.07, end_percent=0.336)` picks its four steps from the values in `ManualSigmas`. Change neither alone. The node ships with ComfyUI; update ComfyUI if it is missing.
- Keep the negative prompt of the workflow. The LoRA was trained with it, and another text only reaches the four CFG steps.
- Add style LoRAs trained on MOSS-Image-Base after the Guide LoRA. The canvas has two loader nodes for them, bypassed by default. In the API file, insert them between nodes `2` and `10`. The run stays at 17 NFE.

Sampling time follows the forward count closely, since a forward is almost all of a step. [Measured](#measured) has the times and the image checks.

`light` and `balanced` have no `S` step. `fast` skips by `linear`: an `S` step extrapolates the last two evaluated predictions over sigma in `x0` space instead of repeating the last one. On the same plan, `hold` left the images at `0.951` of the unaccelerated sharpness and `linear` at `1.006`, with the same speed-up and the same drift from the unaccelerated image.

`off` leaves the model as it is, and also removes an accelerator applied earlier on the same line.

### Refine

`refine` is for the second, low-denoise pass of an upscale or hires fix, where the base image already holds the composition. After a warmup of a fifth of the steps every step runs the positive prompt only, with no guidance, except the last. Do not use it on a full-denoise first pass: there the guidance still decides the content, and leaving it out changes what the image shows ([Unguided steps](#unguided-steps)). Like every preset it plans by the density of the schedule the run was cut from ([Partial denoise](#partial-denoise)), so a pass of fewer than 6 steps, or one cut from fewer than 12, runs in full. Forwards per pass against the plain sampler:

| Run | Steps | Coverage | Equivalent | Plan with `refine` | Forwards |
|---|---|---|---|---|---|
| `denoise` 0.6 | 15 | 0.6 | 25 | `FFFNNNNNNNNNNNF` | 19/30, 37% |
| `denoise` 0.35 | 9 | 0.36 | 25 | `FFNNNNNNF` | 12/18, 33% |
| `denoise` 0.35 | 7 | 0.35 | 20 | `FFNNNNF` | 10/14, 29% |
| `denoise` 0.25 | 6 | 0.25 | 24 | `FFNNNF` | 9/12, 25% |
| `denoise` 0.2 | 5 | 0.2 | 25 | `FFFFF` | 10/10, 0% |

The plans are `plan_steps` output at those steps and coverages. `denoise` 0.25 at 6 steps is the six-step tail of a 24-step grid; `denoise` 0.35 at 7 steps (`FFNNNNF`) is the tail of the example workflow.

## Measured

Same-seed runs against the plain sampler on 14 prompt and seed cells (twelve at `1024 × 1024`, two at `832 × 1248`): the base pass at 25 steps, CFG 2.5, `er_sde` / `simple`, shift 5, and a 9-step `denoise 0.35` upscale tail (`1456 × 1456`). EasyCache is ComfyUI's own node, for reference.

| | Speed-up, base / tail | Drift (latent), base / tail | Sharpness, base / tail |
|---|---|---|---|
| `light` | 18.7 % / 18.5 % | 0.135 / 0.044 | 1.003 / 1.002 |
| `balanced` | 28.1 % / 25.9 % | 0.160 / 0.049 | 1.001 / 1.001 |
| `fast` | 42.5 % / 26.6 % | 0.154 / 0.047 | 1.006 / 1.002 |
| EasyCache 0.2 | 29.7 % / 45.2 % | 0.116 / 0.067 | 0.954 / 0.980 |

Speed-up is the plain time over the accelerated time, minus 1, as the median over the cells. Drift here is the relative L2 distance of the final latent from the plain run of the same seed; the plain run repeated gives 0. Sharpness is the mean absolute Laplacian of the decoded image's luma as a ratio to the plain image's: EasyCache moves details less on average and softens them (and occasionally smears portrait faces on the base pass, see cell `11` below), whereas the presets keep sharpness near `1.00`.

### Second pass with `refine` and end-to-end results

Measured on an RTX 5080 with ComfyUI 0.46.0 across the same 14 cells, with the plain run (`A`) measured before and after (`A2`, repeat timing noise `0.1%`). Here drift is the relative L2 distance of the decoded RGB image from the plain run.

On the 9-step `denoise 0.35` tail alone, `refine` (`warmup 0.2`, pattern `N`) gives **46.2% speed-up**, RGB drift **`0.0094`** (half of EasyCache 0.2's `0.0176`), and sharpness **`0.999`** (vs EasyCache `0.974`). Over both passes against the plain `25 + 9` baseline (`16.20 s` median):

| Base pass, then `refine` on the tail | Steps | End-to-end | Speed-up | Drift (RGB) | Sharpness |
|---|---|---|---|---|---|
| `fast` + `refine` | 25 + 9 | 11.36 s | 42.7 % | 0.0615 | 1.004 |
| `fast` + `refine` (example workflow) | 25 + 7 | 10.58 s | 53.1 % | 0.0645 | 0.985 |
| `fast` + `refine` | 25 + 6 | 10.18 s | 59.2 % | 0.0675 | 0.970 |
| Spectrum M1 + `refine` | 25 + 9 | 10.64 s | 52.5 % | 0.0858 | 0.952 |

![Same-seed crops](https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/assets/03-visual-crops-and-pitfalls-en.png)

### Style LoRA fidelity

Tested across 6 prompts each on two contrasting style LoRAs (thick painterly gouache and 1990s hand-inked cel animation). `fast` + `refine` (`11.4 s`, +42.7%) kept sharpness at **`1.000`** and **`0.988`** with brushwork and cel grain intact at 2× zoom; an `8 + 3` community DMD LoRA run (`3.3 s`) dropped sharpness to **`0.473`** and **`0.452`**, smoothing out the style texture.

![Style LoRA at 2x zoom](https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/assets/04-style-lora-2x-zoom-en.png)

### MOSS-Image-Base 50-step (`fast_50`) & 2-Megapixel Consumer Suite

Calibrated directly on 50-step **MOSS-Image-Base** (`moss_image_base_int8_convrot.safetensors`, `euler / simple`, CFG 3.0, shift 5.0, `SkipLayerGuidanceDiTSimple` block 22) across interleaved A-B-A sweeps on an **RTX 4060 Ti 16 GB (32 GB RAM, ComfyUI `v0.46.0`)**:

| Pipeline (RTX 4060 Ti 16 GB, MOSS-Image-Base INT8 + Row-W8A16 Slim TE) | Resolution | Forwards | Time | vs 1 MP Plain |
|---|---|---:|---:|---|
| Plain 50-step (`preset=off`, 1-pass warm) | `1248 × 832` (1.04 MP) | 100 | 44.4–45.5 s | baseline |
| `fast_50` 50-step (`FFFFFFFFFFFF` + `SSCSSF`×4 + `SCSCSCSF` + `CNNNNF`) | `1024 × 1024` (1.05 MP) | **48** | **21.67 s** | **2.05× faster** (`rel-L2 0.114`, sharp `1.024×`) |
| Two-pass `fast_50` + `1.4× Lanczos` + `refine` (9 steps, `denoise 0.35`, No-LoRA) | `1728 × 1152` (2.0 MP) | 48 + 12 | **36.3–36.8 s** | **20.3% faster at 2× pixels** |
| Two-pass `fast_50` + `refine` + Base-native Style LoRA (`LoraLoaderModelOnly`) | `1728 × 1152` / `1152 × 1728` (2.0 MP) | 48 + 12 | **37.2–39.0 s** | **14–18% faster at 2× pixels** |

- **Slim TE memory on 32 GB RAM Windows (`ComfyUI v0.46+`)**: Using `MOSSRowW8A16CLIPLoader` with native `aimdo` `ModelMMAP` + direct leaf assignment keeps 32-layer TE assembly at **`0.73 s`** and **`+0.13 GB`** CPU private commit (peak process commit `16.8 GB`, leaving `21.3 GB` free virtual memory on a 32 GB RAM system, vs `38.7 GB` OOM when calling `layer.load_state_dict(..., strict=False)` — [Comfy-Org/ComfyUI#18019](https://github.com/Comfy-Org/ComfyUI/issues/18019)).
- **Style LoRA compatibility note**: When running **MOSS-Image-Base** (`50` steps, `CFG 3.0`, `SLG 22`), pair with LoRAs trained natively on `MOSS-Image-Base`; LoRAs trained strictly on `MOSS-Image-SFT` can show anatomy drift on Base. Use `LoraLoaderModelOnly`, not the stock `LoraLoaderBypassModelOnly`, to reproduce this benchmark. The optional quantized delivery node was not used here.

### MOSS-Image-Base 3x & 4x Zero-Training Benchmarks

These two recipes are calibration, not distillation: no LoRA, no cached teacher states, no new weights. `tcfg_20` runs 13 full-CFG steps and 7 unguided positive-only steps on a 20-step schedule; `tcfg_15` runs 9 full-CFG steps and 6 unguided steps on a 15-step schedule pinned at `sigma 0.701`, with `MOSSRestartedAB2Sampler` carrying the tail. Both are measured against the 50-step unaccelerated baseline (100 NFE) on `MOSS-Image-Base` (`euler`, CFG 3.0, SLG 22, shift 5, BF16 H100).

48 prompt/seed test cases at `1024 × 1024` (anime, impasto oil, gouache, 35 mm film, watercolor, and challenging hand/foot poses):

| Configuration | NFE | Time | Speed-up | Similarity vs baseline | Sharpness delta | Saturation | Contrast | Cross-seed correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50-step baseline | 100 | 15.82 s | 1.0× | — | — | — | — | 0.2192 |
| `tcfg_20` | 33 | — | ~3.0× | 0.8836 | +4.14 % | +6.21 % | -4.96 % | 0.2459 |
| `tcfg_15` + Restarted AB2 | 24 | 3.98 s | ~4.0× | 0.8604 | +9.65 % | +0.92 % | +1.48 % | 0.2092 |
| `tcfg_15_reuse20` (`[0,1,3,5,8]`) | **20** | **3.36 s** | **~4.7×** | **0.8333** | **+11.55 %** | **+7.25 %** | **+2.70 %** | **0.2454** |
| `tcfg_15` + Euler (same schedule, no AB2) | 24 | 4.01 s | — | 0.8292 | — | — | -8.41 % | 0.2728 |

12 portrait test cases at `832 × 1248` with stacked style LoRAs:

| Configuration | NFE | Time | Speed-up | Similarity vs baseline | Defects |
|---|---:|---:|---:|---:|---|
| 50-step baseline | 100 | 21.56 s | 1.0× | — | 0/12 |
| `tcfg_20` | 33 | 7.41 s | 2.91× | 0.9482 | 0/12 |
| `tcfg_15` + Restarted AB2 (`ratio_cap=0.50`) | 24 | 5.50 s | 3.92× | 0.9011 | 0/8 (bare and 90s OVA style LoRA) |
| `tcfg_15_reuse20` | **20** | **4.75 s** (eager) / **1.89 s** (BF16 `torch.compile`) | **4.54×** / **11.4×** | **0.8642** (`0.931` vs 24 NFE) | **0/8** (bare and 90s OVA style LoRA; 11/12 overall) |
| `tcfg_15_reuse19` | **19** | **4.48 s** (eager) | **4.81×** | **0.8618** (`0.928` vs 24 NFE) | **0/8** (bare and 90s OVA style LoRA; 11/12 overall) |

The 24-NFE configuration pairs `MOSSRestartedAB2Sampler(ratio_cap=0.50)` with the pinned 15-step grid; `tcfg_15_reuse20` keeps full CFG on `[0, 1, 3, 5, 8]` (crucially preserving step `1` where composition locks — skipping step `1` inflated normalized Laplacian sharpness to `+44.6%`) and reuses velocity-space guidance on `[2, 4, 6, 7]` before the 6-step unguided AB2 tail. Adding PyTorch `torch.compile(mode="default", dynamic=True)` in pure BF16 yields an additional **1.78×** per-NFE speedup (`90.3 ms/NFE`, similarity `0.984–0.990` vs eager), bringing `832 × 1248` generation down to **`2.21 s`** (24 NFE) and **`1.89 s`** (20 NFE) with zero training. Under an aggressive high-key gouache LoRA, both 24-NFE and 20-NFE show the same 1-of-4 prop twist; step up to `tcfg_20` when stability under strong style LoRAs matters more than the last ~1.5× speed gain. Across 12 `1024 × 1024` close-up hand and foot test cases, all four configurations produced 24 of 24 clean five-finger hands, and `tcfg_15` + Restarted AB2 (`ratio_cap=0.50`) cuts 512 px crop sharpness overshoot from `+17.55%` to `+5.75%` at `3.84×` wall speed-up (`4.32 s` against `16.61 s`).

Against the alternatives on the same base: Apache-2.0 and zero-training, with no hidden-state cache held in VRAM (Spectrum, GPL-3.0, reaches 2–2.5× by caching them), and no mode collapse or photo-washing (SFT DMD LoRAs on Base show severe baseline drift and sharpness loss: similarity `0.515`, sharpness `-60.8%`, cross-seed correlation `0.506`). The recipes are `workflows/moss_base_tcfg20.api.json`, `workflows/moss_base_ab2_24nfe.api.json`, and `workflows/moss_base_ab2_20nfe.api.json`.

#### 17 NFE on an RTX 5080

ComfyUI 0.46, INT8 base, 32 scenes at one seed each, 1.0 to 1.4 megapixels. Times are medians for the sampler node alone, with LoRAs in `LoraLoaderModelOnly`. The prompts were encoded with the slim text encoder; encoding and decoding are not in these times.

| Workflow | NFE | Sampling | With two style LoRAs | Usable without repair | Broken hands |
|---|---:|---:|---:|---:|---:|
| Original, 50 steps | 100 | 16.4 s | 16.3 s | 17 of 32 | 20 of 123 |
| `moss_base_ab2_24nfe` | 24 | 4.0 s | 4.0 s | 12 of 32 | 31 of 117 |
| `moss_base_ab2_17nfe` | 17 | 2.9 s | 2.9 s | 13 of 32 | 36 of 123 |
| **`moss_base_guide_17nfe`** | 17 | **2.9 s** | **2.9 s** | **18 of 32** | 29 of 123 |

Two vision-model judges rated each picture at full size without knowing its workflow. A picture counts as usable when both agree. Hand counts add up both judges. 12 of the 32 scenes use two style LoRAs.

Which picture would you keep? 64 votes for each pair:

| 17 NFE + Guide LoRA against | Better | Same | Worse |
|---|---:|---:|---:|
| Original, 50 steps | 47 | 0 | 17 |
| 24 NFE | 49 | 1 | 14 |
| 17 NFE | 50 | 0 | 14 |

17 of the 32 scenes were also used while the recipe was being tuned. On the other 15 it still led: 20 to 10 against 50 steps and 23 to 6 against 24 NFE. A second test used 40 new prompts at two seeds, drawn on other hardware with the BF16 text encoder. There it won 65 of 80 pairs against 24 NFE. Against 50 steps, compared on 21 pairs, the two were about even: 10 better, 4 the same, 7 worse. Of 132 word checks in the pictures with lettering, 117 were correct, against 95 at 24 NFE and 80 at 17 NFE.

## Custom

With `preset` set to `custom`, four optional inputs take effect. `exact` reads `pattern` as the whole run, one letter per step and 6 to 32 letters, and ignores `warmup`; if the sampler runs another number of steps, every step runs full CFG. Any other preset ignores all four.

| Input | Values | Meaning |
|---|---|---|
| `warmup` | 0.2 to 0.9 | Share of the steps, from the start, that always run full CFG. At least two steps. |
| `pattern` | up to 16 of `F`, `C`, `N`, `S` | Repeated after the warmup. No two `S` in a row, also across the end of the pattern. `N` and `S` do not mix. |
| `skip_mode` | `hold`, `linear` | An `S` step repeats the last prediction, or extrapolates the last two over sigma. |
| `cache_space` | `x0`, `v` | Hold and reuse guidance on the denoised prediction, or on the flow velocity. |

A `custom` plan always keeps the last step full and never skips the step before it. Invalid input is refused when the node runs, with the reason in the error.

`x0` is the default. Under a deterministic first-order sampler such as `euler`, holding `x0` and holding `v` give the same trajectory. Under `er_sde`, which adds noise at every step, a held velocity carries that noise into the prediction and a held `x0` does not.

### Unguided steps

`N` is a positive-only step with no guidance at all: the negative branch is taken equal to the positive one, so the step's CFG output is the positive prediction. It costs one forward, like `C`, and touches neither the guidance a `C` step reuses nor the predictions an `S` step extrapolates from. For that reason `N` and `S` cannot share a pattern: an `S` step would extrapolate from negative branches that were never evaluated.

Under a sampler that injects fresh noise at every step (`er_sde`), the guidance of neighbouring steps is only weakly related (`r ≈ 0.15`), and carrying the last one forward on a partial-denoise pass adds more error than leaving guidance out. On a full-denoise pass, however, guidance still decides subject identity: with warmup `0.32`, patterns `NF`, `NNF` and `NNNF` swapped the person in the image (cell `12` above). In `custom`, keep `N` for partial-denoise passes only.

## Partial denoise

A partial `denoise` (img2img, a hires-fix pass) is planned on the steps that actually run, and whether it is planned at all is judged by how dense those steps are, not by how many there are.

KSampler at `denoise` 0.35 and 7 steps cuts the last 7 steps of a 20-step grid (`int(7 / 0.35)`), so each step is as close to the next as in a full 20-step run. The node finds `coverage` by binary search on the model's `percent_to_sigma` curve from the run's first sigma, and plans the run when `steps / coverage` reaches `11.75` (12 less scheduler cut tolerance) and `steps >= 6`. A full 8-step run has `coverage 1.0` (`8` equivalent steps) and stays untouched.

## When it does nothing

- Fewer than `11.75` equivalent steps or fewer than `6` steps: every step runs in full, so an 8-step distilled run is untouched.
- A model whose sampling is not flow matching: the node logs that and steps aside.
- A sampler that evaluates the model more than once per step (`heun`, `dpm_2`, and similar): from the first repeated sigma on, every evaluation runs in full.
- CFG 1, or a guider with no CFG (`BasicGuider`): ComfyUI already leaves the negative prompt out, so every step runs in full and the log says why.
- A node applied after this one that replaces `sampler_calc_cond_batch_function` without chaining to it: the log says the accelerator was never called.

## Limits

- **Not pixel-identical**: Same-seed images shift minor details (`RGB rel-L2 ≈ 0.065`: coat clasps, earrings, slight head tilt). Set `preset` to `off` (or enable the workflow's A/B group) when exact baseline reproduction is required.
- **Weaker late negative prompt**: `C` steps give the negative prompt less say, and `N` steps none, so negative prompt terms that matter late in sampling (hands, fine defects) carry less weight after the warmup.
- **Partial denoise only for `refine`**: Using `refine` (`N` steps) on a full-denoise first pass changes who or what appears in the image.
- **Calibration scope & NaNs**: The presets were calibrated on MOSS-Image (`int8` ConvRot) with `er_sde`; other flow-matching models or samplers run the same plan without separate tuning. The node does not check outputs for `NaN`; a bad step spreads to the steps that reuse it.

- **Guide LoRA**: for MOSS-Image-Base only. MOSS-Image-SFT, img2img and upscale passes are untested. Guidance strength and the negative prompt are fixed. The same seed gives a different composition from the other workflows. Hands break about as often as at 24 NFE and more often than at 50 steps. With two style LoRAs the lead over 24 NFE is smaller: figures can come closer to the camera and an action can be missed.

## Going back

Set `preset` to `off`, or bypass the node. Nothing is stored outside the sampling run.

## Acknowledgements

The Guide LoRA follows [Efficient Distillation of Classifier-Free Guidance using Adapters](https://arxiv.org/abs/2503.07274) (Adapter Guidance Distillation), which trains a small adapter to carry the guidance, and takes ideas from [LongLive-Plug](https://arxiv.org/abs/2609.38154). The base model is [MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) by OpenMOSS, Apache-2.0.

## Tests

```sh
./check
COMFYUI_PATH=/path/to/ComfyUI MOSS_ACCEL_PYTHON=/path/to/comfy/venv/bin/python ./check
```

The plan and MOSS workflow widget tests need only Python. With `COMFYUI_PATH` set, the suite also checks bundled widget values against ComfyUI's registered input schemas and samples a small randomly initialized MOSS-Image model on the CPU. No model downloads are needed for the tests.
