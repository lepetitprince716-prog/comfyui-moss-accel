# Set up MOSS-Image in ComfyUI: instructions for an agent

Goal: the `moss_base_guide_17nfe` workflow runs in the user's ComfyUI and has made one picture.

Needs: ComfyUI 0.46.0 or newer, an NVIDIA GPU and about 20 GB of free disk space. It was tested on Windows with a 16 GB RTX 4060 Ti and 32 GB of RAM: up to 13.7 GB of VRAM and about 9 s per picture after the first. The installer uses Python 3.9 or newer and no packages.

## 1. Look first

Find the ComfyUI folder: it contains `custom_nodes` and `models`. If there are several, ask the user which one.

Download the installer into that folder and list what is missing. This step adds only `install_moss.py`.

```bash
cd /path/to/ComfyUI
curl -fL -o install_moss.py https://raw.githubusercontent.com/lepetitprince716-prog/comfyui-moss-accel/main/install.py
python install_moss.py --dry-run
```

In every step, `python` means the Python that runs ComfyUI: often `venv/bin/python` on Linux, `..\python_embeded\python.exe` on the Windows portable build. In PowerShell write `curl.exe`, because `curl` is another command there.

If ComfyUI reads its models from another folder (see `extra_model_paths.yaml`), add `--models` and that folder to every command. It must hold `diffusion_models`, `text_encoders`, `vae` and `loras`. If they are mapped to different places, ask the user.

**Tell the user the download size and wait for a yes.** With nothing installed yet it is 15.56 GB.

## 2. Install

```bash
python install_moss.py --yes
```

This adds the nodes, downloads the four files below, checks their SHA-256 and puts the workflow in the Workflows list. It can take a long time: run it in the background and read its output. If it stops, run it again and it continues. It never overwrites a file. If it reports an older copy of the nodes or a file that differs, show the user the message and ask before you move anything.

If huggingface.co cannot be reached, ask the user for a mirror and set `HF_ENDPOINT` to its address. The SHA-256 check still applies.

## 3. Restart ComfyUI

New nodes load only at start. The address is usually `http://localhost:8188`; use the port of this ComfyUI. Read `/queue` there first. If anything is running or pending, ask the user before you restart. Start ComfyUI again the way it was started before.

## 4. Make the first picture

With ComfyUI running, save this as `moss_first_picture.py` in the ComfyUI folder and run it there with the same Python:

```python
import json, time, urllib.error, urllib.request

server = "http://localhost:8188"
flow = json.load(open("custom_nodes/comfyui-moss-accel/workflows/moss_base_guide_17nfe.api.json", encoding="utf-8"))
request = urllib.request.Request(server + "/prompt", json.dumps({"prompt": flow}).encode(), {"Content-Type": "application/json"})
try:
    job = json.load(urllib.request.urlopen(request))["prompt_id"]
except urllib.error.HTTPError as error:
    raise SystemExit(error.read().decode())
while job not in (history := json.load(urllib.request.urlopen(f"{server}/history/{job}"))):
    time.sleep(2)
print(history[job]["status"]["status_str"], history[job]["outputs"])
```

It must print `success` and a file name. The file is in `output`. Open it: a woman with chestnut hair and an ochre jacket sketches on a wooden deck above a bay. Show it to the user.

## What may be changed

| In the API file | Change |
|---|---|
| Node `7`, `text` | The prompt: plain sentences in three short paragraphs (who and what, camera and light, medium and colour) |
| Node `9`, `width` and `height` | Size, 1.0 to 1.4 megapixels |
| Node `14`, `noise_seed` | Seed |

Leave the negative prompt, the Guide LoRA at 1.0, CFG, sigmas, sampler and the model files as they are. The Guide LoRA was trained with exactly these settings.

To add a style LoRA trained on MOSS-Image-Base, add a `LoraLoaderModelOnly` whose `model` is `["2", 0]` and set the `model` of node `10` to the new node. The canvas has two of them ready, bypassed.

## If something fails

| Message | Do |
|---|---|
| `MOSSRestartedAB2Sampler` not found | ComfyUI was not restarted, or the nodes are not in `custom_nodes/comfyui-moss-accel`. Read the start of the ComfyUI log. |
| `moss_image` is not in the list of `type` | ComfyUI is too old. Ask the user, then update it. |
| `value_not_in_list` for a file name | The file is in another folder, or ComfyUI uses another models folder. |
| `CFGOverride` not found | ComfyUI is too old. Ask the user, then update it. |
| Out of memory | Ask the user to close other programs that use the GPU. |

## By hand

Without the installer, clone `https://github.com/lepetitprince716-prog/comfyui-moss-accel` into `custom_nodes` and put these files into `models`:

| File | Folder | Bytes | SHA-256 |
|---|---|---:|---|
| [moss_image_base_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss_image_base_int8_convrot.safetensors) | `diffusion_models` | 5413698958 | `f601c1e1161915fb3fea003da0c1782e374dd960fbb3978bc0e4e3fa1f2d8e6f` |
| [qwen3.5_9b_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_int8_convrot.safetensors) | `text_encoders` | 9748121532 | `32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a` |
| [flux2-vae_small.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae_small.safetensors) | `vae` | 249521340 | `d8d52ba036475f5fb07c8b435e176d3d97ebfa82f0d1a1c317f9cc1e25bd013b` |
| [moss_base_guide_r32.safetensors](https://huggingface.co/kefallrain/comfyui-moss-accel/resolve/main/loras/moss_base_guide_r32.safetensors) | `loras` | 148697696 | `6462ea80f8de820389b5e2553578456a7b4272ea275b1e922665fca1c2d6c31c` |

## Other workflows

Add `--workflow NAME` in steps 1 and 2 to prepare another one, or `--all` for every file.

| Name | Use | Extra files |
|---|---|---|
| `moss_base_ab2_17nfe` | Your own negative prompt, 17 NFE | none |
| `moss_base_ab2_19nfe` | 19 NFE, API file only | none |
| `moss_base_ab2_20nfe` | 20 NFE | none |
| `moss_base_ab2_24nfe` | 24 NFE | none |
| `moss_base_quant_lora_ab2_24nfe` | 24 NFE with LoRAs beside unchanged INT8 weights | none |
| `moss_base_tcfg20` | 33 NFE, strong style LoRAs and merges | none |
| `moss_base50_fast50_two_pass` | 1728 x 1152 in two passes | none |
| `moss_base_turbo_10nfe` | Turbo v1 checkpoint, 10 NFE | `moss_base_turbo_v1_int8_convrot.safetensors` (5.41 GB) |
| `moss_base_turbo_lora_10nfe` | Turbo v1 LoRA, 10 NFE | `moss_base_turbo_v1_split_qkv.safetensors` (1.19 GB) |
| `moss_accel_two_pass` | MOSS-Image SFT, two passes | `moss_image_sft_int8_convrot.safetensors` (5.41 GB) |
| `moss_opd12_refine7_poster` | MOSS-Image SFT, OPD v1 poster | `moss_image_sft_int8_convrot.safetensors` (5.41 GB), `moss_opd_fast12_v1.safetensors` (0.31 GB) |

`moss_base_turbo_v13_8nfe` cannot run: its weights are not released.

Every address, size and SHA-256 is in [models.json](models.json).
