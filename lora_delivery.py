"""Linear LoRA and LoKr delivery by parallel residuals or reversible ConvRot baking."""

from __future__ import annotations

from collections import ChainMap, defaultdict
from dataclasses import dataclass, replace
import logging
import math
from pathlib import Path
import re
from types import MethodType

from safetensors.torch import load_file
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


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
    lokr: bool = False

    @property
    def length(self):
        return self.a.shape[0] * self.b.shape[0] if self.lokr else self.b.shape[0]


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
        elif ".lokr_" in name:
            stem, part = name.rsplit(".", 1)
            if part not in {"lokr_w1", "lokr_w2"}:
                raise ValueError(f"unsupported LoKr tensor (expected full lokr_w1/lokr_w2): {name}")
        elif name.endswith(".alpha"):
            stem, part = name[:-len(".alpha")], "alpha"
        else:
            raise ValueError(f"unsupported LoRA tensor: {name}")
        if part in pairs[stem]:
            raise ValueError(f"duplicate LoRA {part}: {stem}")
        pairs[stem][part] = value

    groups = defaultdict(list)
    for stem, pair in pairs.items():
        lokr = "lokr_w1" in pair or "lokr_w2" in pair
        kind = "LoKr" if lokr else "LoRA"
        keys = ("lokr_w1", "lokr_w2") if lokr else ("a", "b")
        if pair.keys() - {"alpha"} != set(keys):
            raise ValueError(f"incomplete {kind} pair or mixed factors: {stem}")
        destination = keymap.get(stem)
        if destination is None:
            raise KeyError(f"unmapped {kind} stem: {stem}")
        key, offset = destination if isinstance(destination, tuple) else (destination, None)
        if key not in shapes or not key.endswith(".weight"):
            raise ValueError(f"unknown linear target: {destination}")
        rows, cols = shapes[key]
        axis, start, length = (0, 0, rows) if offset is None else offset
        a, b = pair[keys[0]], pair[keys[1]]
        if (a.ndim != 2 or b.ndim != 2 or not a.is_floating_point() or not b.is_floating_point()
                or not a.numel() or not b.numel()
                or axis != 0 or start < 0 or length < 1 or start + length > rows):
            raise ValueError(f"bad linear factors or output slice: {stem} -> {destination}")
        if lokr:
            valid = a.shape[0] * b.shape[0] == length and a.shape[1] * b.shape[1] == cols
        else:
            valid = a.shape[1] == cols and b.shape == (length, a.shape[0])
        if not valid:
            raise ValueError(f"bad linear factors for {kind}: {stem} -> {destination}")
        if not torch.isfinite(a.float()).all() or not torch.isfinite(b.float()).all():
            raise ValueError(f"nonfinite {kind} factors: {stem}")
        alpha = pair.get("alpha")
        if alpha is not None and (alpha.numel() != 1 or alpha.is_complex()):
            raise ValueError(f"{kind} alpha must be a real scalar: {stem}")
        # ComfyUI applies alpha/rank only to decomposed LoKr factors.
        scale = strength
        if alpha is not None:
            value = alpha.item()
            if not lokr:
                scale *= value / a.shape[0]
            if not math.isfinite(value) or not math.isfinite(scale):
                raise ValueError(f"nonfinite {kind} alpha/scale: {stem}")
        groups[key.removesuffix(".weight")].append(Term(slot, stem, a, b, scale, start, lokr))
    return groups


def _lokr(x, w1, w2):
    # Row-major features: W1 @ X @ W2.T, with only activation-sized intermediates.
    blocks = x.unflatten(-1, (w1.shape[1], w2.shape[1]))
    return (w1 @ F.linear(blocks, w2)).flatten(-2)


if triton is not None:
    @triton.jit
    def _bake_kron(W, A, B, scale, count, COLS: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                   BLOCK: tl.constexpr):
        # Form only a tile of kron(A, B). Round the scaled FP32 delta to the
        # patcher's merge dtype *before* adding it, just like the dense path.
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row, col = i // COLS, i % COLS
        a = tl.load(A + (row // N) * (COLS // K) + col // K, i < count, 0.)
        b = tl.load(B + (row % N) * K + col % K, i < count, 0.)
        base = tl.load(W + i, i < count, 0.)
        delta = (a * b * scale).to(base.dtype)
        tl.store(W + i, base + delta, i < count)

    @triton.jit
    def _situ_kernel(Y, H, G, OUT, count, width: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        pos = i + (i // width) * width
        h = tl.load(Y + pos, i < count, 0.).to(tl.uint16, bitcast=True)
        g = tl.load(Y + pos + width, i < count, 0.).to(tl.uint16, bitcast=True)
        hidden = tl.load(H + h.to(tl.int32)).to(tl.float32)
        gate = tl.load(G + g.to(tl.int32)).to(tl.float32)
        tl.store(OUT + i, gate * hidden, i < count)

    @triton.jit
    def _lora_up(L, B, tokens, low_stride, first, col, N: tl.constexpr, RANK: tl.constexpr, BN: tl.constexpr):
        # One row per token, with the same column tile from each of the eight groups.
        t = first + tl.arange(0, 16)
        c = tl.arange(0, 8 * BN)
        rows = c // BN * N + col + c % BN
        acc = tl.zeros((16, 8 * BN), tl.float32)
        for start in range(0, RANK, 16):
            r = start + tl.arange(0, 16)
            low = tl.load(L + t[:, None] * low_stride + r[None, :],
                          (t[:, None] < tokens) & (r[None, :] < RANK), 0.)
            b = tl.load(B + rows[:, None] * RANK + r[None, :], r[None, :] < RANK, 0.)
            acc = tl.dot(low, tl.trans(b), acc)
        return tl.reshape(acc.to(tl.bfloat16), (128, BN))

    @triton.jit(do_not_specialize=["tokens"])
    def _joint_add(X, W1, W2, D, U, B, tokens, stride, up_stride,
                   K: tl.constexpr, N: tl.constexpr, RANK: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        row = pid // (N // BN) * BM
        col = pid % (N // BN) * BN
        i = row + tl.arange(0, BM)
        j = col + tl.arange(0, BN)
        valid = i[:, None] < tokens * 8
        acc = tl.zeros((BM, BN), tl.float32)
        for start in range(0, K, BK):
            k = start + tl.arange(0, BK)
            xp = X + i[:, None] * K + k[None, :]
            wp = W2 + j[:, None] * K + k[None, :]
            if K % BK == 0:
                x = tl.load(xp, valid, 0.)
                w2 = tl.load(wp)
            else:
                x = tl.load(xp, valid & (k[None, :] < K), 0.)
                w2 = tl.load(wp, k[None, :] < K, 0.)
            acc = tl.dot(x, tl.trans(w2), acc)

        # Round like two BF16 linears. A block diagonal pair of W1 factors
        # contracts two tokens at a time, without writing the W2 result out.
        h = tl.reshape(acc.to(tl.bfloat16), (BM // 16, 16, BN))
        pairs = tl.reshape(tl.permute(h, (1, 0, 2)), (16, BM // 16 * BN))
        r = tl.arange(0, 16)
        w = tl.load(W1 + (r[:, None] % 8) * 8 + r[None, :] % 8,
                    r[:, None] // 8 == r[None, :] // 8, 0.)
        v = tl.reshape(tl.dot(w, pairs).to(tl.bfloat16), (16, BM // 16, BN))
        delta = tl.reshape(tl.permute(v, (1, 0, 2)), (BM, BN))

        offsets = (i % 8)[:, None] * N + j[None, :]
        if B is not None:
            up = _lora_up(U, B, tokens, up_stride, row // 8, col, N, RANK, BN)
        elif U is not None:
            up = tl.load(U + (i // 8 * up_stride)[:, None] + offsets, valid, 0.)
        pos = (i // 8 * stride)[:, None] + offsets
        base = tl.load(D + pos, valid, 0.).to(tl.float32)
        if U is not None:
            base += up.to(tl.float32)
        tl.store(D + pos, base + delta.to(tl.float32), valid)


def _lokr_add(x, w1, w2, target, up=None, up_weight=None):
    """Add LoKr and optionally a projected update or a (low, up_weight) pair."""
    n, k = w2.shape
    tokens = x.numel() // (8 * k)
    rank = up_weight.shape[1] if up_weight is not None else 0
    if rank:
        # 16 tokens for the up MMA; 32 FP32 elements per accumulator per thread.
        bm, bn, bk, warps, stages = 128, 64, 32, 8, 2
    elif n >= 1024:
        bm, bn, bk, warps, stages = 64, 128, 32, 4, 3
    else:
        bm, bn, bk, warps, stages = 64, 64, 64, 4, 3
    grid = (triton.cdiv(tokens * 8, bm) * (n // bn),)
    with torch.cuda.device(x.device):
        _joint_add[grid](x.contiguous(), w1, w2, target, up, up_weight, tokens,
                         target.view(tokens, -1).stride(0), up.view(tokens, -1).stride(0) if up is not None else 0,
                         k, n, rank, bm, bn, bk, num_warps=warps, num_stages=stages, enable_fp_fusion=False)


class Residual:
    """Evaluate adapters on the original input, accumulate in FP32, then cast once."""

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
                update = _lokr(x32, a, b) if term.lokr else F.linear(F.linear(x32, a), b)
                out.narrow(-1, term.start, term.length).add_(update, alpha=term.scale)
        return out

    def __call__(self, _module, args, output):
        return self.wide(args[0], output).to(output.dtype)


def _can_reuse_output(output, x):
    return (
        type(output) is torch.Tensor
        and output.is_contiguous()
        and output.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    )


def _is_disjoint_slices(slices):
    prev_end = -1
    for start, length in sorted(slices):
        if start < prev_end:
            return False
        prev_end = start + length
    return True


class PackedResidual(Residual):
    """Pack LoRA ranks by slice and apply full LoKr factors in BF16."""

    use_addmm = False

    def __init__(self, terms):
        super().__init__(terms)
        self.packed = None
        self.clear()

    def clear(self):
        super().clear()
        self.down = None
        self.lokr = []
        self.joint = False
        self.covered = {}
        self._disjoint = False

    def _pack(self):
        by_slice = defaultdict(list)
        lokr = []
        for term in sorted(self.terms, key=lambda t: (t.start, t.length)):
            if term.lokr:
                w1 = (term.a.float() * term.scale).bfloat16().contiguous()
                lokr.append((term, w1, term.b.bfloat16().contiguous()))
            else:
                by_slice[(term.start, term.length)].append(term)
        # Down ranks must follow the same order as the grouped up projections.
        ranks = [t.a.bfloat16() for terms in by_slice.values() for t in terms]
        down = torch.cat(ranks) if ranks else None
        factors = [
            (start, torch.cat([(t.b.float() * t.scale).bfloat16() for t in terms], dim=1))
            for (start, _), terms in by_slice.items()
        ]
        return tuple(by_slice), down, factors, lokr

    def _ensure_packed(self, device):
        if device == self.device:
            return
        packed = self.packed or self._pack()
        if device.type == "cuda":
            # Scaling and joining the ranks costs more than the upload: keep the result in RAM between samplings.
            self.packed = packed
        by_slice, down, factors, lokr = packed
        down = None if down is None else down.to(device, non_blocking=True)
        factors = [(start, b.to(device, non_blocking=True)) for start, b in factors]
        lokr = [(t, w1.to(device, non_blocking=True), w2.to(device, non_blocking=True)) for t, w1, w2 in lokr]
        # Check each family separately: one QKV LoRA may cover three split LoKr slices.
        self._disjoint = (_is_disjoint_slices(by_slice)
                          and _is_disjoint_slices((t.start, t.length) for t, _, _ in lokr))
        self.joint = (triton is not None and bool(lokr) and device.type == "cuda"
                      and torch.version.cuda is not None and torch.cuda.get_device_capability(device)[0] >= 8
                      and all(a.shape == (8, 8) and b.shape[0] % 128 == 0 for _, a, b in lokr))
        # When LoKr tiles a whole up projection, add both residuals in registers
        # and round the sum once. Leave partially covered projections alone.
        self.covered = {}
        if self.joint and self._disjoint and not self.use_addmm:
            for start, length in by_slice:
                tiles = [(t.start, t.length) for t, _, _ in lokr
                         if start <= t.start and t.start + t.length <= start + length]
                if sum(size for _, size in tiles) == length:
                    self.covered[start] = tiles
        self.down, self.factors, self.lokr, self.device = down, factors, lokr, device

    def _accumulate(self, x, dst):
        with torch.autocast(device_type=x.device.type, enabled=False):
            if x.dtype != torch.bfloat16:
                x = x.bfloat16()
            joint = (self.joint and dst.dtype == torch.bfloat16 and dst.ndim >= 2
                     and dst.numel() > 0 and not torch.is_grad_enabled())
            updates = {}
            if self.down is not None:
                low = F.linear(x, self.down)
                fused = self.use_addmm and dst.dtype == torch.bfloat16 and dst.ndim >= 2 and dst.numel() > 0
                if fused:
                    low = low.flatten(0, -2)
                rank_start = 0
                for start, b in self.factors:
                    part = low.narrow(-1, rank_start, b.shape[1])
                    target = dst.narrow(-1, start, b.shape[0])
                    if fused:
                        target.view(-1, b.shape[0]).addmm_(part, b.T)
                    elif joint and start in self.covered:
                        up = F.linear(part, b) if b.shape[1] > 64 else None
                        for offset, size in self.covered[start]:
                            if up is None:
                                updates[offset] = (part, b.narrow(0, offset - start, size))
                            else:
                                updates[offset] = (up.narrow(-1, offset - start, size),)
                    else:
                        target.add_(F.linear(part, b))
                    rank_start += b.shape[1]
            for term, w1, w2 in self.lokr:
                target = dst.narrow(-1, term.start, term.length)
                if joint:
                    _lokr_add(x, w1, w2, target, *updates.get(term.start, ()))
                else:
                    target.add_(_lokr(x, w1, w2))
        return dst

    def wide(self, x, base):
        self._ensure_packed(x.device)
        return self._accumulate(x, base.to(torch.float32, copy=True))

    def __call__(self, _module, args, output):
        x = args[0]
        if (type(output) is torch.Tensor and output.dtype == torch.bfloat16
                and not (torch.is_grad_enabled() and output.requires_grad)):
            self._ensure_packed(x.device)
            if self._disjoint:
                dst = (output if _can_reuse_output(output, x)
                       else output.clone(memory_format=torch.contiguous_format))
                return self._accumulate(x, dst)
        return super().__call__(_module, args, output)


class AddmmPackedResidual(PackedResidual):
    """Fuse LoRA up projection and accumulation on disjoint BF16 outputs."""

    use_addmm = True


def _situ_tables(device):
    # Evaluate each half for every BF16 bit pattern on the execution device.
    # This keeps even the intermediate divisions and nonlinearities rounded
    # like eager SiTU, without streaming their results through device memory.
    x = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    return 25.0 * torch.tanh(x / 25.0), 4.0 * torch.tanh(x / 4.0) * torch.sigmoid(x)


def _situ(y, tables):
    if (triton is None or not y.is_cuda or torch.version.cuda is None or y.dtype != torch.bfloat16
            or not y.is_contiguous() or not y.numel() or torch.is_grad_enabled()
            or torch.cuda.get_device_capability(y.device)[0] < 8):
        from comfy.ops import INPUT_ACT_EAGER
        return INPUT_ACT_EAGER["situ"](y)

    width = y.shape[-1] // 2
    out = y.new_empty((*y.shape[:-1], width))
    with torch.cuda.device(y.device):
        if y.device not in tables:
            tables[y.device] = _situ_tables(y.device)
        _situ_kernel[(triton.cdiv(out.numel(), 512),)](y, *tables[y.device], out, out.numel(), width, 512)
    return out


def _global_forward_hooks():
    module = torch.nn.modules.module
    return module._global_forward_hooks or module._global_forward_pre_hooks


def _guarded_forward(block, compiled):
    # Guard each binding, not just the old module: native projections capture its weights.
    eager = block.forward
    children = [(parent, name, child, type(child).forward, vars(child).get("forward"))
                for parent in block.modules() for name, child in parent._modules.items() if child is not None]

    def forward(*args, **kwargs):
        if _global_forward_hooks() or any(
            parent._modules.get(name) is not child or type(child).forward is not cls_forward
            or vars(child).get("forward") is not instance_forward or child._forward_hooks or child._forward_pre_hooks
            for parent, name, child, cls_forward, instance_forward in children
        ):
            return eager(*args, **kwargs)
        return compiled(*args, **kwargs)

    return forward


def _convrot_linear(layer, ops):
    return (not _global_forward_hooks()
            and type(layer).__module__ == ops.__name__ and isinstance(layer, getattr(ops, "MixedPrecisionOp", ()))
            and type(layer).forward.__module__ == ops.__name__
            and layer.quant_format == "int8_tensorwise" and isinstance(layer.weight, ops.QuantizedTensor)
            and getattr(layer.weight.params, "convrot", False) and not layer._full_precision_mm
            and not getattr(layer, "comfy_force_cast_weights", False)
            and not layer.weight_function and not layer.bias_function
            and getattr(layer, "pre_quant_scale", None) is None and "forward" not in vars(layer))


def _native_block(model, name, layer):
    prefix, sep, key = name.rpartition(".proj.")
    if not sep or key not in ("qkv", "o", "ffn_up_gate", "ffn_down") or type(layer).__module__ != "comfy.ops":
        return None
    block = model.get_submodule(prefix)
    if type(block).__module__ != "comfy.ldm.moss_image.model" or "forward" in vars(block):
        return None
    from comfy import ops
    from comfy.ldm.moss_image.model import Block

    if type(block) is not Block or Block.forward.__module__ != Block.__module__ or not _convrot_linear(layer, ops):
        return None
    if key == "ffn_down":
        up = block.proj["ffn_up_gate"]
        if (not hasattr(ops, "CombinedLinear") or not _convrot_linear(up, ops)
                or up.out_features != 2 * layer.in_features or layer.comfy_force_forward
                or layer._forward_hooks or layer._forward_pre_hooks):
            return None
    return block


class _BlockView:
    """Run the stock block with a local dispatch target, not a replacement module tree."""

    def __init__(self, block, down):
        self.block = block
        self.proj = ChainMap({"ffn_down": down}, block.proj)

    def __getattr__(self, key):
        return getattr(self.block, key)


def _paired_forward(block, hook, tables):
    from comfy import model_management, ops

    class PairedDown(ops.CombinedLinear):
        # linear_input_act dispatches CombinedLinear before reading the weight.
        # Do not run its packing constructor: the real linear owns its storage.
        def __init__(self, linear, deliver, cache):
            self.linear = linear
            self.deliver = deliver
            self.cache = cache

        def linear_input_act(self, x, input_act, act_weight, act_eps, residual, residual_scale):
            down = self.linear
            if input_act != "situ" or residual is not None:
                out = down(ops._eager_input_act(x, input_act, act_weight, act_eps))
                return ops._linear_residual(out, residual, residual_scale)

            # The up hook has already rounded the adapted [hidden | gate].
            # Both branches need the *same* rounded activation. Kitchen rotates
            # and quantizes its own input; the adapter never sees that rotation.
            act = _situ(x, self.cache)
            if (model_management.in_training or down.comfy_force_forward or down._forward_pre_hooks
                    or len(down._forward_hooks) != 1 or not _convrot_linear(down, ops)):
                return down(act)

            ops.run_every_op()
            base = NotImplemented
            with ops.CastBiasWeightContext(down, act, offloadable=True, compute_dtype=act.dtype,
                                           want_requant=True) as (weight, bias):
                if isinstance(weight, ops.QuantizedTensor):
                    base = weight.linear_input_act(act, bias)
            if base is not NotImplemented:
                return self.deliver(down, (act,), {}, base)
            # A cast or a layout refusal can take us back to Module.__call__.
            # Its registered hook then delivers the update exactly once.
            return down(act)

    view = _BlockView(block, PairedDown(block.proj["ffn_down"], hook, tables))
    return MethodType(type(block).forward, view)


def _reserve_vram(patcher, groups):
    """Free room for the packed adapters, idle models first. Returns their device, or None off CUDA."""
    device = getattr(patcher, "load_device", None)
    if device is None or device.type != "cuda":
        return None
    from comfy import model_management

    need = sum(2 * (t.a.numel() + t.b.numel()) for terms in groups.values() for t in terms) + 512 * 1024 ** 2
    if model_management.get_free_memory(device) < need:
        current = [m for m in model_management.current_loaded_models if m.model is patcher]
        model_management.free_memory(need, device, keep_loaded=current)
    return device


class Hooks:
    """One forward hook per physical linear, active only while the patcher is injected."""

    def __init__(self, groups, branch_cls=Residual):
        self.groups = groups
        self.branch_cls = branch_cls
        self.residuals = {}
        self.active = []
        self.called = set()
        self.paired = []
        self.tables = {}

    def inject(self, patcher):
        if self.active:
            raise RuntimeError("duplicate MOSS LoRA hook injection")
        self.called.clear()
        try:
            device = _reserve_vram(patcher, self.groups)
            pairs = []
            for name, terms in self.groups.items():
                module = patcher.model.get_submodule(name)
                residual = self.residuals.get(name)
                if residual is None or residual.terms is not terms:
                    residual = self.residuals[name] = self.branch_cls(terms)
                if device is not None and isinstance(residual, PackedResidual):
                    # Packing during the first forward breaks the graphs ComfyUI compiles for the blocks.
                    residual._ensure_packed(device)

                def hook(layer, args, kwargs, output, r=residual, key=name):
                    self.called.add(key)
                    return r(layer, args or (kwargs["input"],), output)

                block = _native_block(patcher.model, name, module)
                force = block is None
                prior = vars(module).get("comfy_force_forward", _MISSING)
                handle = module.register_forward_hook(hook, with_kwargs=True)
                self.active.append((handle, residual, module, force, prior))
                if force:
                    module.comfy_force_forward = True
                elif name.endswith(".proj.ffn_down"):
                    pairs.append((block, hook))
            for block, hook in pairs:
                block.forward = _paired_forward(block, hook, self.tables)
                self.paired.append(block)
        except Exception:
            self.eject(patcher)
            raise

    def eject(self, _patcher):
        for block in reversed(self.paired):
            del block.forward
        self.paired.clear()
        for handle, residual, module, force, prior in reversed(self.active):
            handle.remove()
            residual.clear()
            if force:
                if prior is _MISSING:
                    vars(module).pop("comfy_force_forward", None)
                else:
                    module.comfy_force_forward = prior
        self.active.clear()
        self.tables.clear()


def _can_bake(layer, load_device):
    from comfy.quant_ops import QuantizedTensor

    weight = getattr(layer, "weight", None)
    if not isinstance(weight, QuantizedTensor) or weight._layout_cls != "TensorWiseINT8Layout":
        return False
    # Offloaded and DynamicVRAM layers may read a different, cached allocation
    # in forward. Never bake their backing store or a tiled/transposed view.
    p = weight.params
    return (p.convrot and p.is_weight and not p.transposed and not getattr(p, "tiled", False)
            and weight._qdata.dtype == torch.int8 and weight._qdata.shape == (layer.out_features, layer.in_features)
            and p.scale.dtype == torch.float32 and p.scale.numel() == layer.out_features
            and weight._qdata.device == p.scale.device == weight.device
            and (load_device is None or weight.device == load_device)
            and not hasattr(layer, "_v") and not getattr(layer, "weight_function", None)
            and getattr(layer, "pre_quant_scale", None) is None)


def _add_weight_delta(dense, term):
    target = dense.narrow(0, term.start, term.length)
    a = term.a.to(dense.device, torch.float32, non_blocking=True)
    b = term.b.to(dense.device, torch.float32, non_blocking=True)
    if (term.lokr and triton is not None and dense.is_cuda and torch.version.cuda is not None
            and target.is_contiguous() and torch.cuda.get_device_capability(dense.device)[0] >= 8):
        with torch.cuda.device(dense.device):
            _bake_kron[(triton.cdiv(target.numel(), 1024),)](
                target, a.contiguous(), b.contiguous(), float(term.scale), target.numel(),
                target.shape[1], b.shape[0], b.shape[1], 1024, enable_fp_fusion=False)
        return
    delta = torch.kron(a, b) if term.lokr else b @ a
    if term.scale != 1:
        delta.mul_(term.scale)
    target.add_(delta.to(dense.dtype))


def _bake_weight(weight, terms, key):
    from comfy import model_management, utils

    with torch.autocast(device_type=weight.device.type, enabled=False):
        # Match ModelPatcher.patch_weight_to_device and MixedPrecisionOp.set_weight.
        # Change the dequantization dtype, not the resident tensor's metadata.
        params = replace(weight.params, orig_dtype=model_management.lora_compute_dtype(weight.device))
        dense = weight.layout_cls.dequantize(weight._qdata, params)
        for term in terms:
            _add_weight_delta(dense, term)
        return weight.requantize_from_float(dense, scale="recalculate", inplace_ops=True,
                                             stochastic_rounding=utils.string_to_seed(key))


def _native_weights(block, load_device):
    """Expose only live tensor storage, never a QuantizedTensor or Kitchen dispatch."""
    from comfy import ops
    from comfy.ldm.moss_image.model import Block

    if type(block) is not Block or Block.forward.__module__ != Block.__module__ or not block.fused_qkv:
        return None
    if load_device is None:
        load_device = block.q_norm.weight.device
    if any(hasattr(norm, "_v") or getattr(norm, "weight_function", None) or "forward" in vars(norm)
           or norm.weight.device != load_device
           for norm in (block.q_norm, block.k_norm)):
        return None
    weights = []
    for key in ("qkv", "o", "ffn_up_gate", "ffn_down"):
        layer = block.proj[key]
        if (not _convrot_linear(layer, ops) or layer.comfy_force_forward
                or not _can_bake(layer, load_device) or layer.bias is not None):
            return None
        w = layer.weight
        size = w.params.convrot_groupsize
        # Small CPU models use a shorter rotation for narrow projections.
        if size != 256 and not (w.device.type == "cpu" and size == layer.in_features < 256):
            return None
        weights.append((w._qdata, w.params.scale, size))
    return weights


class FastConvRotBake:
    """One reversible in-place update per resident INT8 projection, between patcher forwards."""

    _owner = "_moss_active_convrot_bake"

    def __init__(self, groups, backup_device="gpu", compile_mode="off"):
        if backup_device not in ("gpu", "cpu_pinned"):
            raise ValueError(f"unknown ConvRot backup device: {backup_device!r}")
        self.groups = groups
        self.backup_device = backup_device
        self.compile_mode = compile_mode
        self.compiled_blocks = []
        self.backups = {}
        self.fallback = Hooks({}, PackedResidual)

    def _compile_blocks(self, patcher):
        # Share the body, not a particular block's parameters. The outer
        # layer loop still decides which blocks to run for SLG.
        if _global_forward_hooks():
            return
        bodies = {}
        compiled_native = None
        for block in patcher.model.diffusion_model.layers:
            if "forward" in vars(block) or any(m._forward_hooks or m._forward_pre_hooks for m in block.modules()):
                continue
            if type(block).__module__ == "comfy.ldm.moss_image.model":
                weights = _native_weights(block, getattr(patcher, "load_device", None))
                if weights is None or not __package__:
                    continue
                from .compile_int8 import bind_block, block_body
                if compiled_native is None:
                    # torch.compile accepts either mode or options, never both.
                    from torch._inductor import list_mode_options
                    options = {**list_mode_options(self.compile_mode), "emulate_precision_casts": True}
                    compiled_native = torch.compile(block_body, options=options, fullgraph=True)
                    # The fullgraph wrapper can return None from get_compiler_config().
                    compiled_native._moss_compile_options = options
                block.forward = bind_block(block, compiled_native, weights)
            else:
                body = type(block).forward
                if body not in bodies:
                    bodies[body] = torch.compile(body, mode=self.compile_mode, fullgraph=False)
                block.forward = _guarded_forward(block, MethodType(bodies[body], block))
            self.compiled_blocks.append(block)

    def _snapshot(self, tensor):
        if self.backup_device == "cpu_pinned" and tensor.is_cuda:
            return torch.empty_like(tensor, device="cpu", pin_memory=True).copy_(tensor, non_blocking=True)
        return tensor.clone()

    @torch.inference_mode()
    def inject(self, patcher):
        # Distinct patcher clones share the same underlying parameters. A
        # second bake would snapshot the first adapter instead of the base.
        if self.backups or self.fallback.active or hasattr(patcher.model, self._owner):
            raise RuntimeError("duplicate MOSS ConvRot bake injection")
        load_device = getattr(patcher, "load_device", None)
        if self.compile_mode != "off" and triton is None and load_device is not None and load_device.type == "cuda":
            raise RuntimeError("MOSS block compilation on CUDA requires Triton; set compile_mode to 'off'")
        setattr(patcher.model, self._owner, self)
        try:
            for name, terms in self.groups.items():
                layer = patcher.model.get_submodule(name)
                if not _can_bake(layer, load_device):
                    self.fallback.groups[name] = terms
                    continue
                weight = layer.weight
                codes, scale = weight._qdata, weight.params.scale
                self.backups[name] = self._snapshot(codes), self._snapshot(scale)
                baked = _bake_weight(weight, terms, name + ".weight")
                codes.copy_(baked._qdata)
                scale.copy_(baked.params.scale.view_as(scale))
            self.fallback.inject(patcher)
            if self.compile_mode != "off":
                self._compile_blocks(patcher)
        except BaseException:
            self.eject(patcher)
            raise

    @torch.inference_mode()
    def eject(self, patcher):
        if getattr(patcher.model, self._owner, None) is not self:
            return
        for block in self.compiled_blocks:
            del block.forward
        self.compiled_blocks.clear()
        self.fallback.eject(patcher)
        self.fallback.groups.clear()
        for name, (codes, scale) in self.backups.items():
            weight = patcher.model.get_submodule(name).weight
            weight._qdata.copy_(codes, non_blocking=True)
            weight.params.scale.copy_(scale, non_blocking=True)
        self.backups.clear()
        delattr(patcher.model, self._owner)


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


def build_stack(model, adapters, mode="reference_fp32", *, delivery_mode=None, backup_device="gpu",
                compile_mode="off"):
    """Clone a ComfyUI model patcher and attach nonzero (slot, path, strength) adapters."""
    if delivery_mode is not None:
        if mode != "reference_fp32" and mode != delivery_mode:
            raise ValueError("conflicting LoRA delivery modes")
        mode = delivery_mode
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
    if branch_cls is None and mode != "fast_convrot_bake":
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
        if mode == "fast_convrot_bake":
            delivery = FastConvRotBake(groups, backup_device, compile_mode)
        else:
            delivery = Hooks(groups, branch_cls)
        clone.set_injections(_INJECTION_KEY, [PatcherInjection(inject=delivery.inject, eject=delivery.eject)])
    return clone
