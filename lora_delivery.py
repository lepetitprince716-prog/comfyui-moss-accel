"""Parallel linear LoRA delivery; the base weight is never patched or requantized."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import re

from safetensors.torch import load_file
import torch
import torch.nn.functional as F


_LOG = logging.getLogger(__name__)
_INJECTION_KEY = "moss_quant_lora_delivery"
_MISSING = object()
_FACTOR = re.compile(r"(.+)\.(lora_[AB](?:\.default)?\.weight|lora_[AB]|lora_(?:down|up)\.weight)$")
# Ignore only explicit non-diffusion namespaces. Unknown bare stems can be typos
# in MOSS layer names and must still be checked against the UNet key map.
_NON_DIFFUSION = re.compile(
    r"lora_(?:(?:prior_)?te\d*|clip(?:_[lgh])?|vae)_"
    r"|(?:base_model\.model\.)?(?:text_encoders?|text_encoder_\d+|text_model|clip(?:_[lgh])?|"
    r"t5xxl|hydit_clip|cond_stage_model|vae|first_stage_model)\."
)


@dataclass(frozen=True)
class Term:
    slot: str
    stem: str
    a: torch.Tensor
    b: torch.Tensor
    scale: float
    start: int


def _convert_lora(weights):
    try:
        import comfy.lora_convert as lora_convert
    except ModuleNotFoundError as exc:
        if exc.name not in {"comfy", "comfy.lora_convert"}:
            raise
        return weights
    convert = getattr(lora_convert, "convert_lora", None)
    return convert(weights) if convert is not None else weights


def read_terms(path, slot, strength, keymap, shapes):
    """Resolve a CPU safetensors file against logical linear shapes before attaching any hooks."""
    if not math.isfinite(strength):
        raise ValueError("nonfinite LoRA strength")
    weights = load_file(str(path), device="cpu")
    if not weights:
        raise ValueError(f"empty adapter: {path}")
    # Some converters prepend a diffusion prefix to every key they see. Filter
    # the known text/other-model namespaces before calling them.
    model_weights = {name: value for name, value in weights.items() if not _NON_DIFFUSION.match(name)}
    if len(model_weights) != len(weights):
        _LOG.warning("Ignoring %d non-diffusion LoRA tensors in %s", len(weights) - len(model_weights), Path(path).name)
    if not model_weights:
        return {}

    pairs = defaultdict(dict)
    for name, value in _convert_lora(model_weights).items():
        match = _FACTOR.fullmatch(name)
        if match:
            stem, kind = match.groups()
            part = "a" if kind.startswith(("lora_A", "lora_down")) else "b"
        elif name.endswith(".alpha"):
            stem, part = name[:-len(".alpha")], "alpha"
        else:
            raise ValueError(f"unsupported LoRA tensor: {name}")
        if part in pairs[stem]:
            raise ValueError(f"duplicate LoRA {part}: {stem}")
        pairs[stem][part] = value

    groups = defaultdict(list)
    for stem, pair in pairs.items():
        if not {"a", "b"} <= pair.keys():
            raise ValueError(f"incomplete LoRA pair: {stem}")
        destination = keymap.get(stem)
        if destination is None:
            raise KeyError(f"unmapped LoRA stem: {stem}")
        key, offset = destination if isinstance(destination, tuple) else (destination, None)
        if key not in shapes or not key.endswith(".weight"):
            raise ValueError(f"unknown linear target: {destination}")
        rows, cols = shapes[key]
        axis, start, length = (0, 0, rows) if offset is None else offset
        a, b = pair["a"], pair["b"]
        if (a.ndim != 2 or b.ndim != 2 or not a.is_floating_point() or not b.is_floating_point()
                or a.shape[0] < 1 or a.shape[1] != cols or b.shape != (length, a.shape[0])
                or axis != 0 or start < 0 or length < 1 or start + length > rows):
            raise ValueError(f"bad linear factors or output slice: {stem} -> {destination}")
        if not torch.isfinite(a.float()).all() or not torch.isfinite(b.float()).all():
            raise ValueError(f"nonfinite LoRA factors: {stem}")
        alpha = pair.get("alpha")
        if alpha is not None and (alpha.numel() != 1 or alpha.is_complex()):
            raise ValueError(f"LoRA alpha must be a real scalar: {stem}")
        scale = strength * (alpha.item() / a.shape[0] if alpha is not None else 1.0)
        if not math.isfinite(scale):
            raise ValueError(f"nonfinite LoRA alpha/scale: {stem}")
        groups[key.removesuffix(".weight")].append(Term(slot, stem, a, b, scale, start))
    return groups


class Residual:
    """Evaluate B(A(x)) on the original input, accumulate in FP32, then cast once."""

    def __init__(self, terms):
        self.terms = terms
        self.device = None
        self.factors = []

    def clear(self):
        self.device = None
        self.factors = []

    def wide(self, x, base):
        if x.device != self.device:
            self.factors = [(t.a.to(x.device, torch.float32), t.b.to(x.device, torch.float32)) for t in self.terms]
            self.device = x.device
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = base.to(torch.float32, copy=True)
            x32 = x.float()
            for term, (a, b) in zip(self.terms, self.factors):
                update = F.linear(F.linear(x32, a), b)
                out.narrow(-1, term.start, b.shape[0]).add_(update, alpha=term.scale)
        return out

    def __call__(self, _module, args, output):
        return self.wide(args[0], output).to(output.dtype)


def _can_reuse_output(output, x):
    return (
        type(output) is torch.Tensor
        and output.is_contiguous()
        and output.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    )


def _is_disjoint_slices(factors):
    prev_end = -1
    for start, b in factors:
        if start < prev_end:
            return False
        prev_end = start + b.shape[0]
    return True


class PackedResidual(Residual):
    """Pack ranks into one BF16 down projection and one up projection per output slice."""

    def __init__(self, terms):
        super().__init__(terms)
        self.down = None
        self._disjoint = False

    def clear(self):
        super().clear()
        self.down = None
        self._disjoint = False

    def _ensure_packed(self, device):
        if device == self.device:
            return
        ordered = sorted(self.terms, key=lambda term: (term.start, term.b.shape[0]))
        down = torch.cat([term.a.to(torch.bfloat16) for term in ordered], dim=0).contiguous()
        by_slice = defaultdict(list)
        for term in ordered:
            by_slice[(term.start, term.b.shape[0])].append(term)
        factors = [
            (start, torch.cat([(t.b.to(torch.float32) * t.scale).bfloat16() for t in terms], dim=1).contiguous())
            for (start, _), terms in by_slice.items()
        ]
        if device != down.device:
            down = down.to(device)
            factors = [(start, b.to(device)) for start, b in factors]
        self.down, self.factors, self.device = down, factors, device
        self._disjoint = _is_disjoint_slices(factors)

    def wide(self, x, base):
        self._ensure_packed(x.device)
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_bf16 = x if x.dtype == torch.bfloat16 else x.bfloat16()
            rank_input = F.linear(x_bf16, self.down)
            out = base.to(torch.float32, copy=True)
            rank_start = 0
            for start, b in self.factors:
                update = F.linear(rank_input.narrow(-1, rank_start, b.shape[1]), b)
                out.narrow(-1, start, b.shape[0]).add_(update)
                rank_start += b.shape[1]
        return out

    def __call__(self, _module, args, output):
        x = args[0]
        if (type(output) is torch.Tensor and output.dtype == torch.bfloat16
                and not (torch.is_grad_enabled() and output.requires_grad)):
            self._ensure_packed(x.device)
            if self._disjoint:
                dst = output if _can_reuse_output(output, x) else output.clone()
                with torch.autocast(device_type=x.device.type, enabled=False):
                    x_bf16 = x if x.dtype == torch.bfloat16 else x.bfloat16()
                    rank_input = F.linear(x_bf16, self.down)
                    rank_start = 0
                    for start, b in self.factors:
                        update = F.linear(rank_input.narrow(-1, rank_start, b.shape[1]), b)
                        dst.narrow(-1, start, b.shape[0]).add_(update)
                        rank_start += b.shape[1]
                return dst
        return super().__call__(_module, args, output)


class AddmmPackedResidual(PackedResidual):
    """Fused BF16 GEMM accumulation into disjoint output slices via addmm_."""

    def __call__(self, _module, args, output):
        x = args[0]
        if (type(output) is torch.Tensor and output.dtype == torch.bfloat16
                and output.ndim >= 2 and output.numel() > 0
                and not (torch.is_grad_enabled() and output.requires_grad)):
            self._ensure_packed(x.device)
            if self._disjoint:
                dst = (output if _can_reuse_output(output, x)
                       else output.clone(memory_format=torch.contiguous_format))
                with torch.autocast(device_type=x.device.type, enabled=False):
                    x_bf16 = x if x.dtype == torch.bfloat16 else x.bfloat16()
                    rank_input = F.linear(x_bf16, self.down)
                    dst_2d = dst.view(-1, dst.shape[-1])
                    low_2d = rank_input.reshape(-1, rank_input.shape[-1])
                    rank_start = 0
                    for start, b in self.factors:
                        dst_2d.narrow(1, start, b.shape[0]).addmm_(
                            low_2d.narrow(1, rank_start, b.shape[1]), b.T, beta=1.0, alpha=1.0
                        )
                        rank_start += b.shape[1]
                return dst
        return super().__call__(_module, args, output)


class Hooks:
    """One forward hook per physical linear, active only while the patcher is injected."""

    def __init__(self, groups, branch_cls=Residual):
        self.groups = groups
        self.branch_cls = branch_cls
        self.active = []
        self.called = set()

    def inject(self, patcher):
        if self.active:
            raise RuntimeError("duplicate MOSS LoRA hook injection")
        self.called.clear()
        try:
            for name, terms in self.groups.items():
                module = patcher.model.get_submodule(name)
                residual = self.branch_cls(terms)

                def hook(layer, args, kwargs, output, r=residual, key=name):
                    self.called.add(key)
                    return r(layer, args or (kwargs["input"],), output)

                # Comfy's fused dispatch can bypass Module.__call__. Honor its
                # opt-out flag on hooked ops, including plain MOSS down projections.
                force = hasattr(module, "comfy_force_forward") or ("." + name).endswith(".proj.ffn_down")
                prior = vars(module).get("comfy_force_forward", _MISSING)
                handle = module.register_forward_hook(hook, with_kwargs=True)
                self.active.append((handle, residual, module, force, prior))
                if force:
                    module.comfy_force_forward = True
        except Exception:
            self.eject(patcher)
            raise

    def eject(self, _patcher):
        for handle, residual, module, force, prior in reversed(self.active):
            handle.remove()
            residual.clear()
            if force:
                if prior is _MISSING:
                    vars(module).pop("comfy_force_forward", None)
                else:
                    module.comfy_force_forward = prior
        self.active.clear()


def _linear_shapes(model):
    shapes = {}
    for name, module in model.named_modules():
        rows = getattr(module, "out_features", None)
        cols = getattr(module, "in_features", None)
        if name and isinstance(rows, int) and isinstance(cols, int) and rows > 0 and cols > 0:
            shapes[f"{name}.weight"] = (rows, cols)
    return shapes


def _fix_moss_qkv_slices(keymap, shapes):
    # Comfy derives MOSS q/k/v offsets from state_dict rows, which can include
    # padding on packed layouts. Only correct its existing split aliases.
    for key, (rows, _) in shapes.items():
        if not key.startswith("diffusion_model.") or not key.endswith(".proj.qkv.weight") or rows % 3:
            continue
        width = rows // 3
        for index, part in enumerate("qkv"):
            stem = key.removesuffix("qkv.weight") + part
            bare = stem.removeprefix("diffusion_model.")
            for alias in (stem, bare, "lora_unet_" + bare.replace(".", "_")):
                destination = keymap.get(alias)
                if isinstance(destination, tuple) and destination[0] == key:
                    keymap[alias] = (key, (0, index * width, width))


def build_stack(model, adapters, mode="reference_fp32"):
    """Clone a ComfyUI model patcher and attach nonzero (slot, path, strength) adapters."""
    adapters = [entry for entry in adapters if entry[2] != 0.0]
    if not adapters:
        return model.clone()
    if _INJECTION_KEY in model.injections:
        raise ValueError("use the three slots on a single MOSS Quant LoRA Delivery node")
    branch_cls = {
        "reference_fp32": Residual,
        "packed_bf16": PackedResidual,
        "packed_bf16_addmm": AddmmPackedResidual,
    }.get(mode)
    if branch_cls is None:
        raise ValueError(f"unknown MOSS LoRA delivery mode: {mode!r}")

    import comfy.lora
    from comfy.patcher_extension import PatcherInjection

    keymap = comfy.lora.model_lora_keys_unet(model.model, {})
    shapes = _linear_shapes(model.model)
    _fix_moss_qkv_slices(keymap, shapes)
    groups = defaultdict(list)
    for slot, path, strength in adapters:
        for name, terms in read_terms(path, slot, strength, keymap, shapes).items():
            groups[name].extend(terms)
    clone = model.clone()
    if groups:
        hooks = Hooks(groups, branch_cls)
        clone.set_injections(_INJECTION_KEY, [PatcherInjection(inject=hooks.inject, eject=hooks.eject)])
    return clone
