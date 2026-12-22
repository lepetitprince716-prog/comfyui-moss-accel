"""The MOSSImageAccelerate node: a model patch that runs fewer DiT forwards per image."""

from __future__ import annotations

from comfy_api.latest import ComfyExtension, io
import folder_paths

from . import ab2, runtime, slim_te
from .plan import PRESET_NAMES, PRESETS, WARMUP_RANGE, CacheSpace, Settings, SkipMode

DEFAULT_CUSTOM = PRESETS["balanced"]
DEFAULT_PATTERN = "".join(a.value for a in DEFAULT_CUSTOM.pattern)


class MOSSImageAccelerate(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MOSSImageAccelerate",
            display_name="MOSS-Image Accelerate",
            category="advanced/model",
            description=(
                "Runs fewer DiT forwards per image on flow-matching models: after a full-CFG warmup, scheduled steps "
                "evaluate the positive prompt only and reuse the last guidance, or skip the model and hold the last "
                "prediction. Inactive below 12 steps, where a partial-denoise run counts at the density of the full "
                "schedule it was cut from and needs at least 6 steps, on models that are not flow matching, and at CFG 1. "
                "The refine preset is for the second, low-denoise pass of an upscale or hires fix; it leaves guidance out of "
                "most steps and changes the content of a full-denoise first pass, so do not use it there."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("preset", options=list(PRESET_NAMES), default="balanced",
                               tooltip="off: unchanged. light, balanced, fast: about 16, 22 and 30 percent fewer forwards at 25 steps. fast_50: phased 50-step Base schedule (48/100 forwards, ~2x speedup, falls back to fast below 30 steps). tcfg_20: truncated-CFG 20-step Base schedule (13 full + 7 unguided = 33/40 forwards, 3.0x faster than 50-step Base, falls back to fast below 16 steps). tcfg_15: truncated-CFG 15-step Base schedule (9 full + 6 unguided = 24/30 forwards, ~4.0x faster when paired with MOSSRestartedAB2Sampler and MOSSPinnedTCFGScheduler, falls back to fast below 12 steps). tcfg_15_reuse20: 20-NFE front-anchored velocity-space CFG reuse + 6 unguided AB2 tail (FFCFCFCCFNNNNNN, ~5.0x vs 50-step Base, falls back to tcfg_15 below 15 steps). tcfg_15_reuse19: 19-NFE aggressive reuse (FFCFCCFCCNNNNNN, ~5.3x vs 50-step Base). refine: for the second, partial-denoise pass of an upscale or hires fix only (about 33 percent fewer forwards at 9 steps, denoise 0.35); it changes the content of a full-denoise first pass, so do not use it there. custom: the four inputs below. exact: pattern holds the whole run, one letter per step."),
                io.Float.Input("warmup", optional=True, default=DEFAULT_CUSTOM.warmup, min=WARMUP_RANGE[0], max=WARMUP_RANGE[1], step=0.01,
                               tooltip="custom only. Share of the steps, from the start, that always run full CFG."),
                io.String.Input("pattern", optional=True, default=DEFAULT_PATTERN,
                                tooltip="custom: repeated after the warmup. exact: one letter per step, 6 to 32; at any other step count every step runs full CFG. F full CFG, C positive prompt only with reused guidance, N positive prompt only with no guidance, S no model call. No two S in a row; custom does not mix N and S."),
                io.Combo.Input("skip_mode", optional=True, options=SkipMode, default=DEFAULT_CUSTOM.skip_mode,
                               tooltip="custom and exact. hold: an S step repeats the last prediction. linear: extrapolates the last two over sigma."),
                io.Combo.Input("cache_space", optional=True, options=CacheSpace, default=DEFAULT_CUSTOM.cache_space,
                               tooltip="custom and exact. x0: hold and reuse guidance on the denoised prediction. v: on the flow velocity."),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, preset: str, warmup: float = DEFAULT_CUSTOM.warmup, pattern: str = DEFAULT_PATTERN,
                skip_mode: str = DEFAULT_CUSTOM.skip_mode.value, cache_space: str = DEFAULT_CUSTOM.cache_space.value) -> io.NodeOutput:
        if preset == "custom":
            settings = Settings.parse(warmup, pattern, skip_mode, cache_space)
        elif preset == "exact":
            settings = Settings.parse_exact(pattern, skip_mode, cache_space)
        elif preset in PRESETS:
            settings = PRESETS[preset]
        else:
            raise ValueError(f"preset must be one of {list(PRESET_NAMES)}, got {preset!r}")
        return io.NodeOutput(runtime.apply(model, preset, settings))


class MOSSRowW8A16CLIPLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        files = folder_paths.get_filename_list("text_encoders")
        default_name = (
            "qwen3.5_9b_row_w8a16_slim.safetensors"
            if "qwen3.5_9b_row_w8a16_slim.safetensors" in files
            else (files[0] if files else "qwen3.5_9b_row_w8a16_slim.safetensors")
        )
        return io.Schema(
            node_id="MOSSRowW8A16CLIPLoader",
            display_name="Load MOSS Row-W8A16 Slim Text Encoder",
            category="advanced/loaders",
            description=(
                "Streams a stripped per-row INT8 + BF16-activation Qwen3.5-9B text encoder (~7.94 GB) "
                "for MOSS-Image without memory-mapping the full file, keeping full GPU encode speed and "
                "automatic VRAM offload on 16 GB cards."
            ),
            inputs=[
                io.Combo.Input("clip_name", options=files or [default_name], default=default_name),
            ],
            outputs=[io.Clip.Output()],
        )

    @classmethod
    def execute(cls, clip_name: str) -> io.NodeOutput:
        return io.NodeOutput(slim_te.load_row_w8a16_clip(clip_name))


class MOSSSlimCLIPLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        files = folder_paths.get_filename_list("text_encoders")
        default_name = (
            "qwen3.5_9b_w4a8_slim.safetensors"
            if "qwen3.5_9b_w4a8_slim.safetensors" in files
            else (files[0] if files else "qwen3.5_9b_w4a8_slim.safetensors")
        )
        return io.Schema(
            node_id="MOSSSlimCLIPLoader",
            display_name="Load MOSS Slim Text Encoder (W4A8 / FP8)",
            category="advanced/loaders",
            description=(
                "Loads a slim W4A8/FP8 Qwen3.5-9B text encoder (~4.93 GB) for MOSS-Image using header-only "
                "key inspection and drops unused vision/lm_head/mtp weights."
            ),
            inputs=[
                io.Combo.Input("clip_name", options=files or [default_name], default=default_name),
                io.Boolean.Input("drop_vision_tower", default=True),
            ],
            outputs=[io.Clip.Output()],
        )

    @classmethod
    def execute(cls, clip_name: str, drop_vision_tower: bool = True) -> io.NodeOutput:
        return io.NodeOutput(slim_te.load_slim_clip(clip_name, drop_vision_tower=drop_vision_tower))


class MOSSQuantLoRADelivery(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        choices = ["(none)"] + [name for name in folder_paths.get_filename_list("loras")
                                if name.lower().endswith(".safetensors")]
        inputs = [io.Model.Input("model")]
        for slot in ("style", "speed", "character"):
            inputs.extend([
                io.Combo.Input(slot, options=choices, default="(none)"),
                io.Float.Input(f"{slot}_strength", default=1.0, min=-10.0, max=10.0, step=0.001),
            ])
        return io.Schema(
            node_id="MOSSQuantLoRADelivery",
            display_name="MOSS Quant LoRA Delivery",
            category="advanced/loaders",
            description=(
                "Mixes up to three linear LoRA or full-factor LoKr adapters on the diffusion model. Only "
                "fast_convrot_bake requantizes weights. Text-encoder keys and zero-strength slots are ignored."
            ),
            inputs=inputs + [io.Combo.Input(
                "mode", options=["reference_fp32", "packed_bf16", "packed_bf16_addmm", "fast_convrot_bake"], optional=True,
                default="packed_bf16",
                tooltip="reference_fp32: FP32 residuals and accumulation, several times slower with stacked adapters. "
                        "packed_bf16: BF16 LoKr factors and packed LoRA ranks "
                        "with fused LoKr and matching LoRA updates on supported CUDA devices with Triton. "
                        "Overlaps within a pass or non-BF16 outputs use FP32 accumulation. "
                        "packed_bf16_addmm: fuses LoRA up-projection and accumulation via BF16 addmm_. "
                        "fast_convrot_bake: temporarily merges into resident INT8 ConvRot weights without forward "
                        "hooks. Other layers use packed_bf16. Requantization can change image details.",
            ), io.Combo.Input(
                "backup_device", options=["gpu", "cpu_pinned"], optional=True, default="gpu",
                tooltip="fast_convrot_bake only. Keep original INT8 weights and scales on the device for faster "
                        "swaps, or use pinned CPU memory to save VRAM.",
            ), io.Combo.Input(
                "compile_mode", options=["off", "default", "reduce-overhead", "max-autotune-no-cudagraphs"],
                optional=True, default="off",
                tooltip="fast_convrot_bake only. Compile hook-free MOSS blocks with torch.compile. "
                        "The first run takes longer. CUDA requires a compatible Triton build.",
            )],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, style: str = "(none)", style_strength: float = 1.0,
                speed: str = "(none)", speed_strength: float = 1.0,
                character: str = "(none)", character_strength: float = 1.0,
                mode: str = "packed_bf16", backup_device: str = "gpu", compile_mode: str = "off") -> io.NodeOutput:
        from .lora_delivery import build_stack

        slots = (("style", style, style_strength), ("speed", speed, speed_strength),
                 ("character", character, character_strength))
        adapters = [(slot, folder_paths.get_full_path_or_raise("loras", name), strength)
                    for slot, name, strength in slots if name != "(none)" and strength != 0.0]
        return io.NodeOutput(build_stack(model, adapters, mode, backup_device=backup_device, compile_mode=compile_mode))


class MOSSRestartedAB2Sampler(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MOSSRestartedAB2Sampler",
            display_name="MOSS Restarted AB2 Sampler",
            category="sampling/custom_sampling/samplers",
            description=(
                "Variable-step Adams-Bashforth-2 flow sampler that resets history to Euler at the CFG truncation "
                "cutoff so guided velocity does not leak into the unguided tail. Pair with MOSSImageAccelerate "
                "(tcfg_15) and MOSSPinnedTCFGScheduler for 24-NFE (~4x) MOSS-Image-Base generation."
            ),
            inputs=[
                io.Float.Input("cfg_cutoff_sigma", default=0.701, min=0.0, max=1.0, step=0.001,
                               tooltip="Fallback restart sigma. With an active TCFG plan, AB2 restarts on its first unguided step."),
                io.Float.Input("ratio_cap", default=0.50, min=0.0, max=1.0, step=0.05,
                               tooltip="Upper bound on AB2 extrapolation ratio h_k / (2 * h_{k-1}). 0.50 balances crispness and line weight; 0.0 is Euler."),
                io.Float.Input("late_ratio_cap", optional=True, default=-1.0, min=-1.0, max=1.0, step=0.005,
                               tooltip="Bound for guided steps that start below sigma 0.95. Short grids whose steps widen there need up to 1.0 to keep mid-size contrast. -1: same as ratio_cap."),
                io.Float.Input("tail_ratio_cap", optional=True, default=-1.0, min=-1.0, max=1.0, step=0.005,
                               tooltip="Bound for the steps after guidance ends. -1: same as ratio_cap."),
            ],
            outputs=[io.Sampler.Output()],
        )

    @classmethod
    def execute(cls, cfg_cutoff_sigma: float = 0.701, ratio_cap: float = 0.50,
                late_ratio_cap: float = -1.0, tail_ratio_cap: float = -1.0) -> io.NodeOutput:
        return io.NodeOutput(ab2.make_restarted_ab2_sampler(
            cfg_cutoff_sigma=cfg_cutoff_sigma,
            ratio_cap=ratio_cap,
            late_ratio_cap=late_ratio_cap if late_ratio_cap >= 0.0 else None,
            tail_ratio_cap=tail_ratio_cap if tail_ratio_cap >= 0.0 else None,
        ))


class MOSSPinnedTCFGScheduler(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MOSSPinnedTCFGScheduler",
            display_name="MOSS Pinned TCFG Scheduler",
            category="sampling/custom_sampling/sigmas",
            description=(
                "Pins sigmas[guided_steps] to cutoff_sigma. The TCFG preset determines when guidance ends "
                "and AB2 restarts (tcfg_15: 9 guided steps + 6 unguided steps = 24 NFE)."
            ),
            inputs=[
                io.Int.Input("steps", default=15, min=2, max=100, step=1),
                io.Int.Input("guided_steps", default=9, min=1, max=99, step=1),
                io.Float.Input("cutoff_sigma", default=0.701, min=0.05, max=0.99, step=0.001),
                io.Float.Input("shift", default=5.0, min=0.5, max=20.0, step=0.1),
            ],
            outputs=[io.Sigmas.Output()],
        )

    @classmethod
    def execute(cls, steps: int = 15, guided_steps: int = 9, cutoff_sigma: float = 0.701, shift: float = 5.0) -> io.NodeOutput:
        return io.NodeOutput(
            ab2.make_pinned_tcfg_sigmas_tensor(steps=steps, guided_steps=guided_steps, cutoff_sigma=cutoff_sigma, shift=shift)
        )


class MOSSTailDenseScheduler(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MOSSTailDenseScheduler",
            display_name="MOSS Tail-Dense Scheduler",
            category="sampling/custom_sampling/sigmas",
            description=(
                "Builds a tail-dense AuraFlow shifted discrete sigma schedule for MOSS-Image-Base Turbo "
                "(default 10 steps, shift 5.0, tail_power 1.4). Warps time toward zero to refine low-noise "
                "high-frequency detail without extra DiT forwards; set tail_power=1.0 to match ComfyUI's simple schedule."
            ),
            inputs=[
                io.Int.Input("steps", default=10, min=1, max=100, step=1),
                io.Float.Input("shift", default=5.0, min=0.5, max=20.0, step=0.1),
                io.Float.Input("tail_power", default=1.4, min=1.0, max=4.0, step=0.05),
                io.Combo.Input(
                    "mode", options=["tail_dense", "nested_aligned"], optional=True, default="tail_dense",
                    tooltip="tail_dense: direct power-warped schedule. nested_aligned: subsamples the 10-step "
                            "tail-dense grid at 4/6/8 steps to anchor the terminal sigma at 0.1724.",
                ),
            ],
            outputs=[io.Sigmas.Output()],
        )

    @classmethod
    def execute(cls, steps: int = 10, shift: float = 5.0, tail_power: float = 1.4,
                mode: str = "tail_dense") -> io.NodeOutput:
        return io.NodeOutput(
            ab2.make_tail_dense_sigmas_tensor(steps=steps, shift=shift, tail_power=tail_power, mode=mode)
        )


class MOSSImageAccelerateExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            MOSSImageAccelerate,
            MOSSRestartedAB2Sampler,
            MOSSPinnedTCFGScheduler,
            MOSSTailDenseScheduler,
            MOSSRowW8A16CLIPLoader,
            MOSSSlimCLIPLoader,
            MOSSQuantLoRADelivery,
        ]
