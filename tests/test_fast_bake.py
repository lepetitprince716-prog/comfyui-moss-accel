"""Reversible ConvRot merges, with a small layout double and the stock ComfyUI patcher."""

from dataclasses import dataclass, replace
from functools import partial
import hashlib
import importlib
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import weakref
import zlib

from test_comfy import SKIP
from test_lora_delivery import CUDA_TRITON, HAS_DEPS

if HAS_DEPS:
    import torch
    from torch._dynamo.testing import CompileCounter
    from test_lora_delivery import delivery


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def hashes(weights):
    return [digest(t) for w in weights for t in (w._qdata, w.params.scale)]


def seed(key):
    return zlib.crc32(key.encode())


@dataclass(frozen=True)
class Params:
    scale: object
    orig_dtype: object
    orig_shape: tuple
    convrot_groupsize: int = 16
    convrot: bool = True
    is_weight: bool = True
    transposed: bool = False


class TensorWiseINT8Layout:
    @staticmethod
    def rotate(x, size):
        h = torch.ones(1, 1)
        while h.shape[0] < size:
            h = torch.kron(h, torch.tensor([[1., 1.], [1., -1.]]))
        return (x.float().reshape(-1, size) @ (h / size**.5)).reshape_as(x)

    @classmethod
    def dequantize(cls, codes, params):
        return cls.rotate(codes * params.scale, params.convrot_groupsize).to(params.orig_dtype)


class QuantizedTensor:
    _layout_cls = "TensorWiseINT8Layout"
    layout_cls = TensorWiseINT8Layout

    def __init__(self, codes, params):
        self._qdata, self.params, self.device = codes, params, codes.device

    def dequantize(self):
        return self.layout_cls.dequantize(self._qdata, self.params)

    def requantize_from_float(self, dense, *, scale, inplace_ops, stochastic_rounding):
        if scale != "recalculate" or not inplace_ops:
            raise AssertionError("expected the linear set_weight quantization options")
        rot = self.layout_cls.rotate(dense, self.params.convrot_groupsize)
        scales = (rot.abs().amax(1, keepdim=True) / 127).clamp_min(1e-30)
        noise = torch.rand(rot.shape, generator=torch.Generator().manual_seed(stochastic_rounding))
        codes = (rot / scales + noise).floor().clamp(-128, 127).to(torch.int8)
        return QuantizedTensor(codes, replace(self.params, scale=scales, orig_dtype=dense.dtype))


@unittest.skipUnless(HAS_DEPS, "torch and safetensors are required")
class FastBakeTest(unittest.TestCase):
    def stub_module(self, name, module):
        # Restoring all of sys.modules also unloads lazily registered Dynamo backends.
        if name in sys.modules:
            self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
        else:
            self.addCleanup(sys.modules.pop, name)
        sys.modules[name] = module

    def setUp(self):
        self.rng = torch.Generator().manual_seed(184)
        comfy = SimpleNamespace(model_management=SimpleNamespace(lora_compute_dtype=lambda _: torch.float16),
                                utils=SimpleNamespace(string_to_seed=seed))
        self.stub_module("comfy", comfy)
        self.stub_module("comfy.quant_ops", SimpleNamespace(QuantizedTensor=QuantizedTensor))
        self.model = torch.nn.Module()
        self.patcher = SimpleNamespace(model=self.model)
        self.qkv = self.linear("qkv", 48)
        self.x = self.rand(3, 32)

    def rand(self, *shape):
        return torch.randn(shape, generator=self.rng)

    def linear(self, name, rows, parent=None):
        layer = torch.nn.Module()
        layer.in_features, layer.out_features = 32, rows
        codes = torch.randint(-127, 128, (rows, 32), generator=self.rng, dtype=torch.int8)
        layer.weight = QuantizedTensor(codes, Params(torch.full((rows, 1), .005), torch.float32, codes.shape))
        layer.forward = lambda x: torch.nn.functional.linear(x, layer.weight.dequantize())
        setattr(self.model if parent is None else parent, name, layer)
        return layer

    def lokr(self, start=0, rows=48):
        return delivery.Term("style", "qkv", self.rand(4, 2), self.rand(rows // 4, 16), -.17, start, True)

    def lora(self, start=0, rows=48):
        return delivery.Term("speed", "qkv", self.rand(3, 32), self.rand(rows, 3), .13, start)

    def reference(self, terms):
        weight = self.qkv.weight
        dense = weight.dequantize().half()
        for t in terms:
            delta = torch.kron(t.a, t.b) if t.lokr else t.b @ t.a
            dense[t.start:t.start + t.length] += (t.scale * delta).half()
        return weight.requantize_from_float(dense, scale="recalculate", inplace_ops=True,
                                            stochastic_rounding=seed("qkv.weight"))

    def test_dense_oracle_swaps_are_hook_free_and_release_snapshots(self):
        split = [self.lokr(i * 16, 16) for i in range(3)]
        weight = self.qkv.weight
        storage = weight._qdata, weight.params.scale
        before, bare = hashes([weight]), self.qkv(self.x)
        for terms in ([self.lokr()], split, [*split, self.lora(), self.lora(16, 16)], [self.lora()]):
            expected = self.reference(terms)
            bake = delivery.FastConvRotBake({"qkv": terms})
            for _ in range(2):
                with patch.object(self.qkv, "register_forward_hook", side_effect=AssertionError("unexpected hook")):
                    bake.inject(self.patcher)
                with self.assertRaisesRegex(RuntimeError, "duplicate"):
                    bake.inject(self.patcher)
                with self.assertRaisesRegex(RuntimeError, "duplicate"):
                    delivery.FastConvRotBake({"qkv": terms}).inject(SimpleNamespace(model=self.model))
                self.assertIs(self.qkv.weight, weight)
                self.assertIs(weight._qdata, storage[0])
                self.assertIs(weight.params.scale, storage[1])
                self.assertFalse(self.qkv._forward_hooks)
                self.assertFalse(bake.fallback.active)
                torch.testing.assert_close(weight._qdata, expected._qdata, rtol=0, atol=0)
                torch.testing.assert_close(weight.params.scale, expected.params.scale, rtol=0, atol=0)
                self.assertFalse(torch.equal(bare, self.qkv(self.x)))
                refs = [weakref.ref(t) for t in bake.backups["qkv"]]
                self.assertEqual([digest(ref()) for ref in refs], before)
                bake.eject(self.patcher)
                self.assertFalse(bake.backups)
                self.assertTrue(all(ref() is None for ref in refs))
                self.assertEqual(hashes([weight]), before)
                self.assertTrue(torch.equal(bare, self.qkv(self.x)))

    @unittest.skipUnless(CUDA_TRITON, "requires CUDA and Triton")
    def test_fused_sliced_kron_rounding_and_pinned_restore(self):
        bake = delivery.FastConvRotBake({}, backup_device="cpu_pinned")
        term = self.lokr(16, 16)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            dense = self.rand(48, 32).to(device="cuda", dtype=dtype)
            saved = bake._snapshot(dense)
            self.assertTrue(saved.is_pinned())
            expected = dense.clone()
            expected[16:32] += (term.scale * torch.kron(term.a.cuda(), term.b.cuda())).to(dtype)
            delivery._add_weight_delta(dense, term)
            torch.testing.assert_close(dense, expected, rtol=0, atol=0)
            dense.copy_(saved, non_blocking=True)
            self.assertTrue(torch.equal(dense.cpu(), saved))

    def test_only_unsupported_projection_uses_packed_hooks(self):
        other = self.model.other = torch.nn.Linear(32, 48, bias=False, dtype=torch.bfloat16)
        x = self.x.bfloat16()
        terms = [self.lokr(), self.lora()]
        bare = other(x)
        with torch.inference_mode():
            expected = delivery.PackedResidual(terms)(other, (x,), bare.clone())
            bake = delivery.FastConvRotBake({"other": terms, "qkv": terms}, backup_device="cpu_pinned")
            bake.inject(self.patcher)
            self.assertEqual(set(bake.backups), {"qkv"})
            self.assertFalse(self.qkv._forward_hooks)
            self.assertEqual(len(other._forward_hooks), 1)
            self.assertTrue(torch.equal(other(x), expected))
            self.assertEqual(bake.fallback.called, {"other"})
            bake.eject(self.patcher)
            self.assertFalse(other._forward_hooks)
            self.assertNotIn("comfy_force_forward", vars(other))
            self.assertTrue(torch.equal(other(x), bare))

    def test_bake_requires_the_exact_load_device_and_resident_scales(self):
        self.assertTrue(delivery._can_bake(self.qkv, torch.device("cpu")))
        self.assertFalse(delivery._can_bake(self.qkv, torch.device("cpu:1")))
        w = self.qkv.weight
        w.params = replace(w.params, scale=w.params.scale.to("meta"))
        self.assertFalse(delivery._can_bake(self.qkv, torch.device("cpu")))

    def test_failed_second_bake_and_failed_hook_both_roll_back(self):
        other = self.linear("other", 48)
        weights = [self.qkv.weight, other.weight]
        before = hashes(weights)
        self.model.extra = torch.nn.Linear(32, 48)
        bake = delivery.FastConvRotBake({k: [self.lokr()] for k in ("qkv", "other", "extra")})
        for obj, method in ((other.weight, "requantize_from_float"), (self.model.extra, "register_forward_hook")):
            with patch.object(obj, method, side_effect=RuntimeError("aborted")), self.assertRaisesRegex(RuntimeError, "aborted"):
                bake.inject(self.patcher)
            self.assertFalse(bake.backups)
            self.assertFalse(bake.fallback.active)
            self.assertEqual(hashes(weights), before)
        bake.inject(self.patcher)
        bake.eject(self.patcher)
        self.assertEqual(hashes(weights), before)

    def test_regional_compile_shares_one_graph_across_slg_and_rebakes(self):
        class Block(torch.nn.Module):
            def forward(self, x):
                return x + self.proj(x) * .1

        class DiT(torch.nn.Module):
            def forward(self, x, skip=None):
                for i, block in enumerate(self.layers):
                    if i != skip:
                        x = block(x)
                return x

        net = self.model.diffusion_model = DiT()
        net.layers = torch.nn.ModuleList(Block() for _ in range(42))
        for block in net.layers:
            self.linear("proj", 32, parent=block)
        weights = [block.proj.weight for block in net.layers]
        before, bare = hashes(weights), net(self.x)
        term = self.lora(rows=32)
        counter = CompileCounter()
        outputs = []
        with patch.object(torch, "compile", partial(torch.compile, backend=counter)):
            for strength in (.15, -.32):
                previous = counter.frame_count
                groups = {f"diffusion_model.layers.{i}.proj": [replace(term, scale=strength)]
                          for i in range(len(net.layers))}
                eager = delivery.FastConvRotBake(groups, compile_mode="off")
                eager.inject(self.patcher)
                expected, skipped = net(self.x), net(self.x, skip=22)
                eager.eject(self.patcher)
                self.assertFalse(torch.equal(expected, skipped))
                self.assertEqual(counter.frame_count, previous)

                bake = delivery.FastConvRotBake(groups, compile_mode="default")
                bake.inject(self.patcher)
                try:
                    self.assertTrue(all("forward" in vars(block) for block in net.layers))
                    outputs.append(net(self.x))
                    self.assertTrue(torch.equal(outputs[-1], expected))
                    self.assertTrue(torch.equal(net(self.x, skip=22), skipped))
                    first = net.layers[0]
                    with torch.nn.modules.module.register_module_forward_hook(
                            lambda m, args, y: y + 1 if m is first.proj else None):
                        self.assertTrue(torch.equal(first(self.x), Block.forward(first, self.x)))
                    self.assertEqual(counter.frame_count, 1)
                finally:
                    bake.eject(self.patcher)
                self.assertTrue(all("forward" not in vars(block) for block in net.layers))
                self.assertEqual(hashes(weights), before)
                self.assertTrue(torch.equal(net(self.x), bare))
        self.assertFalse(torch.equal(*outputs))

    def test_native_block_keeps_dlpack_opaque_across_blocks_and_rebakes(self):
        self.enterContext(torch.inference_mode())
        if SKIP:
            project = Path(delivery.__file__).parent
            self.enterContext(patch.object(sys, "path", [str(project.parent), *sys.path]))
            package = importlib.import_module(project.name)
        else:
            from test_comfy import package
        native = importlib.import_module(package.__name__ + ".lora_delivery")
        self.patcher.load_device = torch.device("cpu")
        comfy = sys.modules["comfy"]
        comfy.model_management.in_training = False

        def linear(x, weight, scale, *, out_dtype, convrot, convrot_groupsize, input_act):
            x.__dlpack__()
            if input_act == "situ":
                h, g = x.chunk(2, -1)
                x = (4 * (g / 4).tanh() * g.sigmoid()) * (25 * (h / 25).tanh())
            return torch.nn.functional.linear(x, TensorWiseINT8Layout.rotate(weight * scale, convrot_groupsize))

        def rope(q, k, pe, qw, kw, eps):
            q.__dlpack__()
            return q * qw + pe, k * kw - pe

        def optimized(q, k, v, heads, *, transformer_options, preferred_attention, mask=None):
            q.__dlpack__()
            return (q + k + v) * preferred_attention + transformer_options["block_index"]

        def modulate(x, norm, mod, i, ref):
            return norm(x) * (1 + mod[i + 1]) + mod[i]

        def residual(x, y, mod, i, ref):
            return x.addcmul_(y, mod[i])

        class Block(torch.nn.Module):
            __module__ = "comfy.ldm.moss_image.model"
            fused_qkv, num_heads = True, 4

            def forward(self, x, mod, pe, transformer_options, ref=None, ref_kv=None, kv_out=None, mask=None):
                if any(t is not None for t in (ref, ref_kv, kv_out, mask)):
                    return x + 1
                y = modulate(x, self.norm1, mod, 0, ref)
                q, k, v = self.proj["qkv"](y).chunk(3, -1)
                q, k = rope(q.unflatten(-1, (4, 64)), k.unflatten(-1, (4, 64)), pe,
                            self.q_norm.weight, self.k_norm.weight, self.q_norm.eps)
                out = optimized(q.flatten(2), k.flatten(2), v, 4, transformer_options=transformer_options,
                                preferred_attention=self.comfy_attention)
                x = residual(x, self.proj["o"](out), mod, 2, ref)
                y = self.proj["ffn_up_gate"](modulate(x, self.norm2, mod, 3, ref))
                return residual(x, self.proj["ffn_down"](y), mod, 5, ref)

        class Linear(torch.nn.Module):
            __module__ = "comfy.ops"
            quant_format = "int8_tensorwise"
            _full_precision_mm = comfy_force_forward = False
            weight_function = bias_function = ()

            def forward(self, x):
                return linear(x, self.weight._qdata, self.weight.params.scale, out_dtype=x.dtype,
                              convrot=True, convrot_groupsize=256, input_act=self.input_act)

        Block.forward.__module__ = Block.__module__
        Linear.forward.__module__ = Linear.__module__
        comfy.ops = SimpleNamespace(__name__=Linear.__module__, MixedPrecisionOp=Linear, QuantizedTensor=QuantizedTensor)
        ck = SimpleNamespace(int8_linear=linear, rms_rope_split_half=rope)
        comfy.quant_ops = sys.modules["comfy.quant_ops"]
        comfy.quant_ops.ck = ck
        # Dynamo retains the imported module in its guards. Keep its identity
        # when the real ComfyUI tests run in the same interpreter.
        if Block.__module__ not in sys.modules:
            self.stub_module(Block.__module__, ModuleType(Block.__module__))
        self.enterContext(patch.multiple(sys.modules[Block.__module__], create=True,
                                         Block=Block, modulate=modulate, residual=residual,
                                         AttentionTensorContainer=lambda t: t, optimized_attention=optimized))
        self.stub_module("comfy_kitchen", ck)
        net = self.model.diffusion_model = torch.nn.Module()
        net.layers = torch.nn.ModuleList(Block() for _ in range(3))
        weights, groups = [], {}
        for i, block in enumerate(net.layers):
            block.comfy_attention = .1 * (i + 1)
            block.norm1, block.norm2, block.q_norm, block.k_norm = (
                torch.nn.RMSNorm(d, eps=1e-6) for d in (256, 256, 64, 64))
            for norm in (block.norm1, block.norm2, block.q_norm, block.k_norm):
                norm.weight.copy_(1 + .1 * self.rand(*norm.weight.shape))
            block.proj = torch.nn.ModuleDict()
            for key, rows in (("qkv", 768), ("o", 256), ("ffn_up_gate", 512), ("ffn_down", 256)):
                layer = block.proj[key] = Linear()
                layer.in_features, layer.out_features, layer.bias = 256, rows, None
                codes = torch.randint(-127, 128, (rows, 256), generator=self.rng, dtype=torch.int8)
                params = Params(torch.full((rows, 1), .001), torch.float32, codes.shape, 256)
                w = layer.weight = QuantizedTensor(codes, params)
                weights.append(w)
                layer.input_act = "situ" if key == "ffn_down" else None
                groups[f"diffusion_model.layers.{i}.proj.{key}"] = [
                    native.Term("style", key, self.rand(2, 256), self.rand(rows, 2), .01, 0)]
        x, pe = self.rand(1, 3, 256), self.rand(1, 3, 1, 64)
        mod = (self.rand(6, 1, 1, 256) * .2).unbind()

        def run():
            y = x.clone()
            for i, block in enumerate(net.layers):
                y = block(y, mod, pe, {"block_index": i})
            return y

        before, bare = hashes(weights), run()
        block = net.layers[0]
        self.assertIsNotNone(native._native_weights(block, self.patcher.load_device))
        with patch.object(block.proj["o"], "forward", lambda x: x + 1):
            self.assertIsNone(native._native_weights(block, self.patcher.load_device))
            self.assertFalse(torch.equal(run(), bare))

        def modified_runs():
            layer = block.proj["o"]
            hooks = torch.nn.modules.module
            with hooks.register_module_forward_hook(lambda m, args, y: y + 1 if m is layer else None):
                post = run()
            with hooks.register_module_forward_pre_hook(lambda m, args: (args[0] + 1,) if m is layer else None):
                pre = run()
            with patch.object(layer, "forward", lambda x: x + 1):
                override = run()
            original = Linear.forward
            with patch.object(Linear, "forward", lambda m, x: original(m, x) + 1):
                class_override = run()
            swapped = []
            for key, other in net.layers[1].proj.items():
                with patch.dict(block.proj, {key: other}):
                    swapped.append(run())
            return post, pre, override, class_override, *swapped

        graphs, outputs = [], []

        def backend(gm, inputs, *, options):
            self.assertIs(options["emulate_precision_casts"], True)
            graphs.append([n.target for n in gm.graph.nodes if n.op == "call_function"])
            return gm.forward

        self.enterContext(patch.object(torch, "compile", partial(torch.compile, backend=backend)))
        for strength in (.01, -.02):
            stack = {name: [replace(term, scale=strength)] for name, (term,) in groups.items()}
            eager = native.FastConvRotBake(stack)
            eager.inject(self.patcher)
            expected = run()
            modified = modified_runs()
            eager.eject(self.patcher)
            bake = native.FastConvRotBake(stack, compile_mode="default")
            bake.inject(self.patcher)
            try:
                outputs.append(run())
                self.assertTrue(torch.equal(outputs[-1], expected))
                changes = ("post", "pre", "instance forward", "class forward", *block.proj)
                for change, actual, target in zip(changes, modified_runs(), modified, strict=True):
                    with self.subTest(change=change):
                        self.assertFalse(torch.equal(target, expected))
                        self.assertTrue(torch.equal(actual, target))
                for arg in ("ref", "ref_kv", "kv_out", "mask"):
                    self.assertTrue(torch.equal(net.layers[0](x, mod, pe, {}, **{arg: x}), x + 1))
                self.assertEqual(len(graphs), 1)
                self.assertEqual(graphs[0].count(torch.ops.moss_accel.int8_linear.default), 4)
                self.assertEqual(graphs[0].count(torch.ops.moss_accel.attention.default), 1)
            finally:
                bake.eject(self.patcher)
            self.assertTrue(all("forward" not in vars(block) for block in net.layers))
            self.assertEqual(hashes(weights), before)
            self.assertTrue(torch.equal(run(), bare))
        self.assertFalse(torch.equal(*outputs))

    def test_global_forward_hooks_prevent_block_compilation(self):
        self.model.diffusion_model = torch.nn.Module()
        block = torch.nn.Linear(32, 32)
        self.model.diffusion_model.layers = torch.nn.ModuleList([block])
        hooks = torch.nn.modules.module
        for register in (hooks.register_module_forward_hook, hooks.register_module_forward_pre_hook):
            with self.subTest(register=register), register(lambda *args: None):
                bake = delivery.FastConvRotBake({}, compile_mode="default")
                bake.inject(self.patcher)
                try:
                    self.assertNotIn("forward", vars(block))
                finally:
                    bake.eject(self.patcher)

    def test_compile_excludes_hooked_blocks_and_rolls_back_on_error(self):
        class Block(torch.nn.Module):
            def forward(self, x):
                return self.proj(x)

        class OtherBlock(Block):
            def forward(self, x):
                return self.proj(x) + x

        net = self.model.diffusion_model = torch.nn.Module()
        first, fallback, last = net.layers = torch.nn.ModuleList([Block(), Block(), OtherBlock()])
        self.linear("proj", 32, parent=first)
        fallback.proj = torch.nn.Linear(32, 32)
        self.linear("proj", 32, parent=last)
        before = hashes([first.proj.weight, last.proj.weight])
        groups = {f"diffusion_model.layers.{i}.proj": [self.lora(rows=32)] for i in range(3)}
        bake = delivery.FastConvRotBake(groups, compile_mode="default")
        with patch.object(torch, "compile", side_effect=[Block.forward, RuntimeError("unavailable")]):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                bake.inject(self.patcher)
        self.assertFalse(fallback.proj._forward_hooks)
        self.assertTrue(all("forward" not in vars(block) for block in net.layers))
        self.assertEqual(hashes([first.proj.weight, last.proj.weight]), before)
        bake.inject(self.patcher)
        try:
            self.assertTrue(fallback.proj._forward_hooks)
            self.assertNotIn("forward", vars(fallback))
            self.assertIn("forward", vars(first))
            self.assertIn("forward", vars(last))
        finally:
            bake.eject(self.patcher)


@unittest.skipIf(SKIP, SKIP or "")
class ComfyBakeTest(unittest.TestCase):
    def test_compiled_node_reads_live_convrot_parameters(self):
        import nodes
        from comfy.ldm.modules.attention import attention_pytorch
        from safetensors.torch import save_file
        from test_paired_ffn import convrot_model

        self.enterContext(torch.inference_mode())
        model, net = convrot_model(3)
        for block in net.layers:
            # CPU sub-quadratic attention reads system memory inside the block.
            block.comfy_attention.function = attention_pytorch
        node = nodes.NODE_CLASS_MAPPINGS["MOSSQuantLoRADelivery"]
        self.assertEqual(node.INPUT_TYPES()["optional"]["compile_mode"][1]["default"], "off")
        rng = torch.Generator().manual_seed(72)

        def rand(*dims):
            return torch.randn(dims, generator=rng).bfloat16()

        x = rand(1, 128, 2, 2), torch.tensor([.75]), rand(1, 3, 32)
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "style.safetensors"
        save_file({"layers.1.proj.ffn_down.lora_A.weight": rand(4, 256) / 8,
                   "layers.1.proj.ffn_down.lora_B.weight": rand(64, 4) / 8}, path)
        self.enterContext(patch("folder_paths.get_full_path_or_raise", return_value=str(path)))
        counter = CompileCounter()
        def backend(gm, inputs, *, options):
            self.assertIs(options["emulate_precision_casts"], True)
            return counter(gm, inputs)

        self.enterContext(patch.object(torch, "compile", partial(torch.compile, backend=backend)))
        bare = net(*x)
        weights = [block.proj["ffn_down"].weight for block in net.layers]
        before = hashes(weights)
        outputs = []
        for strength in (.75, -.5):
            for mode in ("off", "default"):
                clone, = node.execute(model, style=path.name, style_strength=strength,
                                      mode="fast_convrot_bake", compile_mode=mode).result
                clone.inject_model()
                try:
                    outputs.append(net(*x))
                finally:
                    clone.eject_model()
                self.assertEqual(hashes(weights), before)
                self.assertTrue(torch.equal(net(*x), bare))
            self.assertTrue(torch.equal(outputs[-1], outputs[-2]))
            self.assertEqual(counter.frame_count, 1)
        self.assertFalse(torch.equal(outputs[0], outputs[-1]))

    def test_real_split_stack_matches_stock_patcher_and_restores_42_blocks(self):
        import comfy.sd
        import nodes
        from safetensors.torch import save_file
        from test_paired_ffn import convrot_model

        self.enterContext(torch.inference_mode())
        model, net = convrot_model(42)
        rng = torch.Generator().manual_seed(72)

        def rand(*dims):
            return torch.randn(dims, generator=rng).bfloat16()

        x = rand(1, 128, 2, 2), torch.tensor([.75]), rand(1, 3, 32)
        style, speed, weights = {}, {}, {}
        for i, block in enumerate(net.layers):
            for key, proj in block.proj.items():
                prefix = f"layers.{i}.proj."
                rows, cols = proj.weight.shape
                weights["diffusion_model." + prefix + key + ".weight"] = proj.weight
                parts = "qkv" if key == "qkv" else (key,)
                for part in parts:
                    stem = prefix + part
                    style[stem + ".lokr_w1"] = rand(8, 8) / 8
                    style[stem + ".lokr_w2"] = rand(rows // len(parts) // 8, cols // 8) / 8
                if key == "qkv":
                    speed[prefix + key + ".lora_A.weight"] = rand(4, cols) / 12
                    speed[prefix + key + ".lora_B.weight"] = rand(rows, 4) / 12
                    speed[prefix + key + ".alpha"] = torch.tensor(2.)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        save_file(style, root / "style.safetensors")
        save_file(speed, root / "speed.safetensors")
        before, bare = hashes(weights.values()), net(*x)
        self.assertEqual(len(before), 336)
        stock, _ = comfy.sd.load_lora_for_models(model, None, style, -.73, 0.)
        stock, _ = comfy.sd.load_lora_for_models(stock, None, speed, .42, 0.)
        self.assertEqual(set(stock.patches), set(weights))
        self.assertEqual(sum(map(len, stock.patches.values())), 252 + 42)
        expected = {k: stock.patch_weight_to_device(k, device_to=model.load_device, return_weight=True) for k in weights}
        node = nodes.NODE_CLASS_MAPPINGS["MOSSQuantLoRADelivery"]
        with patch("folder_paths.get_full_path_or_raise", side_effect=lambda _, name: str(root / name)):
            clone, = node.execute(model, style="style.safetensors", style_strength=-.73,
                                  speed="speed.safetensors", speed_strength=.42, mode="fast_convrot_bake").result
        clone.inject_model()
        try:
            for key, w in weights.items():
                torch.testing.assert_close(w._qdata, expected[key]._qdata, rtol=0, atol=0)
                torch.testing.assert_close(w.params.scale, expected[key].params.scale, rtol=0, atol=0)
            self.assertFalse(any(m._forward_hooks or m._forward_pre_hooks for m in net.modules()))
            actual = net(*x)
            self.assertTrue(actual.isfinite().all())
            self.assertFalse(torch.equal(actual, bare))
            clone.clean_hooks()
            self.assertTrue(torch.equal(net(*x), actual))
        finally:
            clone.eject_model()
        self.assertEqual(hashes(weights.values()), before)
        self.assertTrue(torch.equal(net(*x), bare))
