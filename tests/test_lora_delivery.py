"""CPU fixtures for LoRA math, quantized delivery, and the real ComfyUI V3 node."""

from dataclasses import replace
import importlib.util
from itertools import count
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

from test_comfy import SKIP, make_model


HAS_DEPS = all(importlib.util.find_spec(name) is not None for name in ("torch", "safetensors"))
if HAS_DEPS:
    from safetensors.torch import save_file
    import torch
    import torch.nn.functional as F

    path = Path(__file__).resolve().parent.parent / "lora_delivery.py"
    spec = importlib.util.spec_from_file_location("moss_accel_lora_delivery", path)
    delivery = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = delivery
    spec.loader.exec_module(delivery)


CUDA_TRITON = (HAS_DEPS and delivery.triton and torch.version.cuda
               and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8)


def sliced_factors(prefix=""):
    tensors = {}
    for index, part in enumerate("qkv"):
        stem = prefix + part
        tensors[f"{stem}.lora_A.default.weight"] = torch.tensor([[1., 2., 3., 4.]]) + index
        tensors[f"{stem}.lora_B.default.weight"] = torch.tensor([[2.], [-.5]]) - index
        tensors[f"{stem}.alpha"] = torch.tensor(2.)
    return tensors


def sliced_update(tensors, x, strength, prefix=""):
    updates = []
    for part in "qkv":
        stem = prefix + part
        a = tensors[f"{stem}.lora_A.default.weight"].double()
        b = tensors[f"{stem}.lora_B.default.weight"].double()
        updates.append((strength * 2) * (x.double() @ (b @ a).T))
    return torch.cat(updates, dim=-1)


@unittest.skipUnless(HAS_DEPS, "torch and safetensors are required")
class LoRADeliveryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "adapter.safetensors"
        self.file_ids = count()
        self.module = torch.nn.Module()
        self.module.qkv = torch.nn.Linear(4, 6, bias=False)
        self.patcher = SimpleNamespace(model=self.module)
        self.keymap = {part: ("qkv.weight", (0, 2 * index, 2)) for index, part in enumerate("qkv")}
        self.shapes = {"qkv.weight": (6, 4)}
        self.tensors = sliced_factors()
        self.x = torch.tensor([[[2., -1., 3., 1.], [-2., 1., 0., 1.]]])

    def terms(self, strength):
        # Previously returned factors may still map their file on Windows.
        path = self.path.with_stem(f"adapter-{next(self.file_ids)}")
        save_file(self.tensors, path)
        return delivery.read_terms(path, "style", strength, self.keymap, self.shapes)

    def add_down(self, linear):
        self.module.block = torch.nn.Module()
        self.module.block.proj = torch.nn.Module()
        self.module.block.proj.ffn_down = linear
        return linear

    def test_slices_signed_alpha_and_isolation(self):
        with patch.dict(sys.modules, {"comfy": None, "comfy.lora_convert": None}):
            groups = self.terms(-.75)
        original = self.module.qkv(self.x).detach().clone()
        expected = original.double() + sliced_update(self.tensors, self.x, -.75)
        hooks = delivery.Hooks(groups)
        self.addCleanup(hooks.eject, self.patcher)
        hooks.inject(self.patcher)
        torch.testing.assert_close(self.module.qkv(input=self.x).double(), expected, rtol=1e-6, atol=1e-5)
        self.assertEqual(hooks.called, {"qkv"})
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            hooks.inject(self.patcher)
        hooks.eject(self.patcher)
        self.assertTrue(torch.equal(self.module.qkv(self.x), original))

        # Same underlying model, swapped zero-B adapter at nonzero strength.
        swapped = delivery.Hooks({name: [replace(t, b=torch.zeros_like(t.b)) for t in terms]
                                  for name, terms in groups.items()})
        self.addCleanup(swapped.eject, self.patcher)
        swapped.inject(self.patcher)
        self.assertTrue(torch.equal(self.module.qkv(self.x), original))
        swapped.eject(self.patcher)

    def test_unknown_projection_without_a_force_attribute_uses_forward(self):
        layer = self.module.qkv
        original = layer(self.x)
        hooks = delivery.Hooks({"qkv": self.terms(.25)["qkv"]})
        hooks.inject(self.patcher)
        try:
            self.assertIs(layer.comfy_force_forward, True)
            self.assertFalse(torch.equal(original, layer(self.x)))
            self.assertEqual(hooks.called, {"qkv"})
        finally:
            hooks.eject(self.patcher)
        self.assertNotIn("comfy_force_forward", vars(layer))

    def test_situ_tables_preserve_each_bf16_rounding(self):
        bits = torch.arange(65536)
        x = bits.to(torch.int16).view(torch.bfloat16)
        finite = bits[x.isfinite()]
        other = finite.roll(127)
        h, g = x[finite], x[other]
        hidden, gate = delivery._situ_tables(x.device)
        expected = (4 * torch.tanh(g / 4) * torch.sigmoid(g)) * (25 * torch.tanh(h / 25))
        actual = (gate[other].float() * hidden[finite].float()).bfloat16()
        self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))

    @unittest.skipUnless(CUDA_TRITON, "requires CUDA BF16 and Triton")
    def test_situ_kernel_matches_eager_bf16(self):
        tables = {}
        with torch.inference_mode():
            for width in (65, 8192):
                y = torch.randn(2, 7, width * 2, device="cuda", dtype=torch.bfloat16) * 8
                h, g = y.chunk(2, dim=-1)
                expected = (4 * torch.tanh(g / 4) * torch.sigmoid(g)) * (25 * torch.tanh(h / 25))
                actual = delivery._situ(y, tables)
                self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
                self.assertEqual(list(tables), [y.device])

    def test_lokr_dense_oracle_full_and_split(self):
        rng = torch.Generator().manual_seed(71)

        def matrix(*shape):
            return torch.randint(-2, 3, shape, generator=rng).float()

        for factor, split in ((4, False), (8, True), (16, False)):
            rows, cols = 3 * factor * 2, factor * 3
            length = rows // 3 if split else rows
            start = length if split else 0
            w1 = matrix(factor, factor if split else factor // 2)
            w2 = matrix(length // factor, cols // w1.shape[1])
            self.keymap = {"k": ("qkv.weight", (0, start, length)) if split else "qkv.weight"}
            self.shapes = {"qkv.weight": (rows, cols)}
            self.tensors = {"k.lokr_w1": w1, "k.lokr_w2": w2, "lora_te1_x.lokr_w2_a": matrix(1)}
            if split:
                self.tensors["k.alpha"] = torch.tensor(37.)
            with self.assertLogs(delivery.__name__, "WARNING"):
                terms = self.terms(-.5)["qkv"]
            x = matrix(2, 3, cols)
            base = matrix(2, 3, rows)
            expected = base.clone()
            expected[..., start:start + length] -= .5 * F.linear(x, torch.kron(w1, w2))
            for branch in (delivery.Residual, delivery.PackedResidual, delivery.AddmmPackedResidual):
                with self.subTest(factor=factor, branch=branch), patch.object(
                        torch, "kron", side_effect=AssertionError("dense adapter")):
                    dtype = torch.float32 if branch is delivery.Residual else torch.bfloat16
                    result = branch(terms)(None, (x.to(dtype),), base.clone().to(dtype))
                    torch.testing.assert_close(result.float(), expected, rtol=0, atol=0)

    def test_lokr_invalid_factors_and_slices(self):
        valid = {"q.lokr_w1": torch.ones(2, 2), "q.lokr_w2": torch.ones(1, 2)}
        for key, value, error in (
            ("q.lokr_w1", None, "incomplete LoKr"),
            ("q.lokr_w2", None, "incomplete LoKr"),
            ("q.lokr_w1_a", torch.ones(2, 1), "unsupported LoKr"),
            ("q.lokr_w2_a", torch.ones(1, 2), "unsupported LoKr"),
            ("q.lokr_w1", torch.ones(1, 2, 2), "bad linear"),
            ("q.lokr_w2", torch.ones(2), "bad linear"),
            ("q.lokr_w1", torch.ones(3, 2), "bad linear"),
            ("q.lokr_w2", torch.ones(1, 3), "bad linear"),
            ("q.lokr_w1", torch.ones(2, 2).long(), "bad linear"),
            ("q.lokr_w2", torch.full((1, 2), float("nan")), "nonfinite LoKr"),
            ("q.alpha", torch.tensor(float("inf")), "nonfinite LoKr"),
            ("q.alpha", torch.ones(2), "real scalar"),
        ):
            with self.subTest(key=key, error=error):
                self.tensors = valid.copy()
                if value is None:
                    del self.tensors[key]
                else:
                    self.tensors[key] = value
                with self.assertRaisesRegex(ValueError, error):
                    self.terms(1.)
        self.tensors = valid
        for offset in ((1, 0, 2), (0, -1, 2), (0, 5, 2)):
            self.keymap["q"] = ("qkv.weight", offset)
            with self.assertRaisesRegex(ValueError, "bad linear"):
                self.terms(1.)

    def test_mixed_stack_disjoint_and_overlapping(self):
        w1 = torch.tensor([[1., -1.], [2., 1.]])
        w2 = torch.tensor([[.5, 1.]])
        delta = F.linear(self.x, torch.kron(w1, w2))
        speed = replace(self.terms(.25)["qkv"][0], slot="speed", start=2)
        for overlap in (False, True):
            self.tensors = {"q.lokr_w1": w1, "q.lokr_w2": w2}
            style, = self.terms(-.5)["qkv"]
            other = replace(style, start=2 if overlap else 4, scale=.25, slot="character")
            expected = torch.zeros(1, 2, 6)
            expected[..., :2] -= .5 * delta
            expected[..., 2:4] += speed.scale * F.linear(self.x, speed.b @ speed.a)
            expected[..., other.start:other.start + 2] += .25 * delta
            for branch in (delivery.Residual, delivery.PackedResidual, delivery.AddmmPackedResidual):
                for dtype in (torch.bfloat16, torch.float32):
                    with self.subTest(branch=branch, overlap=overlap, dtype=dtype):
                        layer = self.module.qkv.to(dtype).requires_grad_(False)
                        layer.weight.zero_()
                        weight = layer.weight.clone()
                        hooks = delivery.Hooks({"qkv": [style, speed, other]}, branch)
                        hooks.inject(self.patcher)
                        try:
                            x = self.x.to(dtype)
                            torch.testing.assert_close(layer(x).float(), expected, rtol=0, atol=0)
                            residual = hooks.active[0][1]
                            if branch is not delivery.Residual:
                                # LoRA and LoKr write in separate passes, even on the same slice.
                                self.assertTrue(residual._disjoint)
                                base = torch.zeros_like(expected, dtype=dtype)
                                got = residual(None, (x,), base)
                                self.assertEqual(got is base, dtype == torch.bfloat16)
                                torch.testing.assert_close(got.float(), expected, rtol=0, atol=0)
                        finally:
                            hooks.eject(self.patcher)
                        self.assertFalse(layer._forward_hooks)
                        self.assertTrue(torch.equal(layer.weight, weight))
                        if branch is not delivery.Residual:
                            self.assertFalse(residual.lokr)

    def test_fused_lora_over_split_lokr_and_repeated_lokr(self):
        x = self.x.bfloat16()
        base = torch.ones(1, 2, 6, dtype=x.dtype)
        full = delivery.Term("speed", "full", torch.ones(1, 4), torch.ones(6, 1), .5, 0)
        split = [delivery.Term("style", str(i), torch.eye(2), torch.ones(1, 2), -.25, i, True)
                 for i in (0, 2, 4)]
        for terms, reuse in (([full, *split], True), ([*split, split[0]], False)):
            ref = delivery.Residual(terms)(None, (x,), base)
            live = base.clone()
            got = delivery.PackedResidual(terms)(None, (x,), live)
            self.assertEqual(got is live, reuse)
            self.assertTrue(torch.equal(got, ref))

    @unittest.skipUnless(CUDA_TRITON, "requires CUDA BF16 and Triton")
    def test_lokr_axis_add_odd_tokens_strided_slice(self):
        with torch.inference_mode():
            def rand(*shape):
                return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

            for batch, tokens in ((1, 5), (2, 3)):
                with self.subTest(batch=batch):
                    x, w1, w2 = rand(batch, tokens, 512), rand(8, 8), rand(128, 64)
                    dst = rand(batch, tokens, 3072)
                    ref = dst.clone()
                    ref[..., 1024:2048].add_(delivery._lokr(x, w1, w2))
                    delivery._lokr_add(x, w1, w2, dst[..., 1024:2048])
                    torch.testing.assert_close(dst, ref, rtol=0, atol=0)

                    terms = [delivery.Term("speed", "full", rand(16, 512), rand(3072, 16), 1., 0)]
                    terms.extend(delivery.Term("style", str(i), w1, w2, -.5, i, True)
                                 for i in (0, 1024, 2048))
                    packed = delivery.PackedResidual(terms)
                    expected = packed.wide(x, dst).bfloat16()
                    got = packed(None, (x,), dst)
                    self.assertIs(got, dst)
                    torch.testing.assert_close(got, expected, rtol=0, atol=0)

    @unittest.skipUnless(CUDA_TRITON, "requires CUDA BF16 and Triton")
    def test_joint_lokr_rank_slices_and_tile_tails(self):
        rng = torch.Generator(device="cuda").manual_seed(71)

        def rand(*shape):
            return torch.randn(*shape, generator=rng, device="cuda", dtype=torch.bfloat16)

        def dyadic(*shape, limit=3, divisor=2):
            # Keep dots reduced by different kernels exact in FP32, not in BF16.
            # In integer units W2 then W1 is bounded by 2048*3*16*8*15,
            # and down then fused up by 3072*3*3*64*9 (both < 2**24).
            return torch.randint(-limit, limit + 1, shape, generator=rng,
                                 device="cuda", dtype=torch.bfloat16) / divisor

        # (W2 input, W2 output, LoKr slices, LoRA projections, packed rank per projection)
        for k, n, slices, projections, rank in (
            (65, 128, 3, 3, 13), (384, 384, 3, 3, 64), (384, 384, 3, 3, 256),
            (384, 384, 3, 1, 768), (384, 2048, 1, 1, 256), (1024, 384, 1, 1, 256),
            (2048, 1024, 1, 1, 256),
        ):
            with self.subTest(k=k, n=n, rank=rank), torch.inference_mode():
                x = dyadic(2, 9, 8 * k)
                dst = rand(2, 9, slices * 8 * n)
                width = dst.shape[-1] // projections
                # Larger ranks use the same F.linear in both paths.
                lora = dyadic if rank <= 64 else rand
                terms = [delivery.Term("speed", str(i), lora(rank, 8 * k), lora(width, rank), -.75, i * width)
                         for i in range(projections)]
                terms.extend(delivery.Term("style", str(i), dyadic(8, 8), dyadic(k, n, limit=16, divisor=8).T,
                                           .625, i * 8 * n, True)
                             for i in range(slices))
                packed = delivery.PackedResidual(terms)
                expected = packed.wide(x, dst).bfloat16()
                with patch.object(F, "linear", wraps=F.linear) as linear:
                    got = packed(None, (x,), dst)
                # Only the packed down projection and, for large ranks, the up projections.
                self.assertEqual(linear.call_count, 1 if rank <= 64 else 1 + projections)
                self.assertIs(got, dst)
                torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_nested_lokr_and_lora_hooks_restore_gate_in_lifo_order(self):
        down = self.add_down(torch.nn.Linear(4, 6, bias=False))
        down.comfy_force_forward = None
        name = "block.proj.ffn_down"
        original = down(self.x)
        inner = delivery.Hooks({name: self.terms(.25)["qkv"]})
        self.tensors = {"q.lokr_w1": torch.eye(2), "q.lokr_w2": torch.ones(1, 2)}
        outer = delivery.Hooks({name: self.terms(-.5)["qkv"]}, delivery.PackedResidual)
        self.addCleanup(outer.eject, self.patcher)
        self.addCleanup(inner.eject, self.patcher)
        outer.inject(self.patcher)
        first = down(self.x)
        self.assertFalse(torch.equal(first, original))
        inner.inject(self.patcher)
        self.assertFalse(torch.equal(down(self.x), first))
        inner.eject(self.patcher)
        self.assertIs(down.comfy_force_forward, True)
        self.assertTrue(torch.equal(down(self.x), first))
        outer.eject(self.patcher)
        self.assertIsNone(down.comfy_force_forward)
        self.assertTrue(torch.equal(down(self.x), original))

    def test_unmatched_and_incomplete_are_not_silent(self):
        self.keymap.pop("v")
        with self.assertRaisesRegex(KeyError, "unmapped"):
            self.terms(1.)
        del self.tensors["k.lora_B.default.weight"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.terms(1.)

    def test_wrong_slice_is_rejected(self):
        for offset in ((1, 0, 2), (0, -1, 2), (0, 5, 2)):
            with self.subTest(offset=offset):
                self.keymap["q"] = ("qkv.weight", offset)
                with self.assertRaisesRegex(ValueError, "bad linear"):
                    self.terms(1.)

    def test_zero_strength_keeps_native_execution_path(self):
        clone = object()
        # No model or injections attributes: any traversal/attachment would fail.
        model = SimpleNamespace(clone=Mock(return_value=clone))
        with patch.object(delivery, "load_file") as load:
            self.assertIs(delivery.build_stack(model, [("speed", self.path, 0.)]), clone)
            self.assertIs(delivery.build_stack(model, []), clone)
            load.assert_not_called()
        self.assertEqual(model.clone.call_count, 2)

    def test_fused_down_gate_is_scoped_to_injection(self):
        down = self.add_down(torch.nn.Linear(4, 6, bias=False))
        hooks = delivery.Hooks({"block.proj.ffn_down": self.terms(1.)["qkv"]})
        self.addCleanup(hooks.eject, self.patcher)
        hooks.inject(self.patcher)
        self.assertIs(down.comfy_force_forward, True)

        def dispatch(x):
            return down(x) if getattr(down, "comfy_force_forward", False) else x @ down.weight.T

        self.assertFalse(torch.equal(dispatch(self.x), self.x @ down.weight.T))
        self.assertEqual(hooks.called, {"block.proj.ffn_down"})
        hooks.eject(self.patcher)
        self.assertNotIn("comfy_force_forward", vars(down))
        self.assertTrue(torch.equal(dispatch(self.x), self.x @ down.weight.T))

    def test_packed_three_roles_keep_qkv_slices(self):
        terms = self.terms(.75)["qkv"]
        stack = [replace(t, slot=str(i), scale=t.scale * s)
                 for i, s in enumerate((1., -.25, .5)) for t in reversed(terms)]
        zeros = torch.zeros(*self.x.shape[:-1], 6)
        ref = delivery.Residual(stack).wide(self.x, zeros)
        packed = delivery.PackedResidual(stack)
        torch.testing.assert_close(packed.wide(self.x, zeros), ref, atol=.25, rtol=.005)
        packed.clear()
        self.assertIsNone(packed.down)

    def test_mixed_file_skips_text_encoder_but_rejects_bad_diffusion_keys(self):
        extras = {
            "lora_te1_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight": torch.ones(1, 4),
            "text_encoder_2.text_model.encoder.layers.0.self_attn.q_proj.dora_scale": torch.ones(4),
            "text_encoders.qwen.transformer.model.layers.0.self_attn.q_proj.alpha": torch.tensor(1.),
            "vae.decoder.proj.diff": torch.ones(2, 2),
        }
        self.tensors.update(extras)
        with self.assertLogs(delivery.__name__, "WARNING") as logs:
            groups = self.terms(1.)
        self.assertCountEqual([term.stem for term in groups["qkv"]], "qkv")
        self.assertIn("Ignoring 4 non-diffusion LoRA tensors", logs.output[0])

        unknown = "diffusion_model.layers.999.proj.q"
        with self.assertLogs(delivery.__name__, "WARNING"):
            self.tensors[unknown + ".lora_A.weight"] = torch.ones(1, 4)
            self.tensors[unknown + ".lora_B.weight"] = torch.ones(2, 1)
            with self.assertRaisesRegex(KeyError, "unmapped LoRA stem: diffusion_model"):
                self.terms(1.)
        with self.assertLogs(delivery.__name__, "WARNING"):
            self.tensors["diffusion_model.layers.0.proj.q.bad_suffix"] = torch.ones(1)
            with self.assertRaisesRegex(ValueError, "unsupported LoRA tensor: diffusion_model"):
                self.terms(1.)

        self.tensors = extras
        with self.assertLogs(delivery.__name__, "WARNING"):
            self.assertEqual(self.terms(1.), {})

    def test_bad_alpha_factors_and_strength_are_rejected(self):
        for key, value, error in (
            ("q.alpha", torch.tensor([1., 2.]), "alpha must be a real scalar"),
            ("q.alpha", torch.tensor(float("inf")), "nonfinite LoRA alpha/scale"),
            ("q.lora_A.default.weight", torch.full((1, 4), float("nan")), "nonfinite LoRA factors"),
            ("q.lora_B.default.weight", torch.ones(3, 1), "bad linear factors"),
        ):
            with self.subTest(error=error):
                self.tensors = sliced_factors() | {key: value}
                with self.assertRaisesRegex(ValueError, error):
                    self.terms(1.)
        with self.assertRaisesRegex(ValueError, "nonfinite LoRA strength"):
            self.terms(float("nan"))

    def test_eject_releases_packed_buffers_and_restores_local_or_inherited_gate(self):
        class Down(torch.nn.Linear):
            comfy_force_forward = False

        terms = self.terms(1.)["qkv"]
        for local in (False, True):
            with self.subTest(local=local):
                down = self.add_down(Down(4, 6, bias=False))
                if local:
                    down.comfy_force_forward = None
                hooks = delivery.Hooks({"block.proj.ffn_down": terms}, delivery.PackedResidual)
                self.addCleanup(hooks.eject, self.patcher)
                hooks.inject(self.patcher)
                self.assertIs(down.comfy_force_forward, True)
                with torch.no_grad():
                    down(self.x)
                packed = hooks.active[0][1]
                buffers = [weakref.ref(packed.down), *(weakref.ref(b) for _, b in packed.factors)]
                self.assertEqual(len(buffers), 4)

                hooks.eject(self.patcher)
                self.assertEqual(hooks.active, [])
                self.assertFalse(down._forward_hooks)
                self.assertIsNone(packed.device)
                self.assertIsNone(packed.down)
                self.assertEqual(packed.factors, [])
                self.assertTrue(all(ref() is None for ref in buffers))
                self.assertEqual("comfy_force_forward" in vars(down), local)
                self.assertIs(down.comfy_force_forward, None if local else False)

    def test_failed_injection_rolls_back_the_first_layer(self):
        down = self.add_down(torch.nn.Linear(4, 6, bias=False))
        down.comfy_force_forward = None
        terms = self.terms(1.)["qkv"]
        hooks = delivery.Hooks({"block.proj.ffn_down": terms, "missing": terms})
        with self.assertRaisesRegex(AttributeError, "missing"):
            hooks.inject(self.patcher)
        self.assertEqual(hooks.active, [])
        self.assertIsNone(down.comfy_force_forward)
        self.assertFalse(down._forward_hooks)

    def test_reference_branch_keeps_fp32_under_outer_autocast(self):
        terms = self.terms(.125)["qkv"]
        x = self.x / 7 + .0043
        base = torch.full((*x.shape[:-1], 6), .046)
        expected = base.double() + sliced_update(self.tensors, x, .125)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            result = delivery.Residual(terms).wide(x, base)
        torch.testing.assert_close(result.double(), expected, rtol=1e-6, atol=1e-6)

    def test_packed_bf16_disjoint_inplace_is_bit_identical_to_wide(self):
        terms = self.terms(.75)["qkv"]
        stack = [replace(t, slot=str(i), scale=t.scale * s)
                 for i, s in enumerate((1., -.25, .5)) for t in reversed(terms)]
        packed = delivery.PackedResidual(stack)
        x = self.x.to(torch.bfloat16)
        base = torch.randn(*x.shape[:-1], 6, dtype=torch.bfloat16)
        ref = packed.wide(x, base.clone()).to(torch.bfloat16)

        live = base.clone()
        got = packed(None, (x,), live)
        self.assertTrue(packed._disjoint)
        self.assertIs(got, live)
        self.assertTrue(torch.equal(got, ref))

        # Non-contiguous BF16 output must not mutate caller storage and stays bit-identical.
        non_contig_parent = torch.randn(1, 6, 2, dtype=torch.bfloat16)
        non_contig_view = non_contig_parent.transpose(1, 2)
        before = non_contig_parent.clone()
        ref_nc = packed.wide(x, non_contig_view.clone()).to(torch.bfloat16)
        got_nc = packed(None, (x,), non_contig_view)
        self.assertIsNot(got_nc, non_contig_view)
        self.assertTrue(torch.equal(non_contig_parent, before))
        self.assertTrue(torch.equal(got_nc, ref_nc))

        # Identity/aliased output (same data_ptr as input) must not corrupt input x.
        square_terms = [delivery.Term("style", "id", torch.ones(1, 4), torch.ones(4, 1), 0.5, 0)]
        packed_id = delivery.PackedResidual(square_terms)
        x_orig = x.clone()
        ref_id = packed_id.wide(x_orig, x_orig.clone()).to(torch.bfloat16)
        got_id = packed_id(None, (x,), x)
        self.assertIsNot(got_id, x)
        self.assertTrue(torch.equal(x, x_orig))
        self.assertTrue(torch.equal(got_id, ref_id))

    def test_packed_bf16_overlapping_slices_and_grad_fall_back_to_wide(self):
        overlap = [
            delivery.Term("style", "a", torch.tensor([[1., -1., 0.5, 0.25]]), torch.tensor([[0.5], [1.], [-0.5], [0.25]]), 1.0, 0),
            delivery.Term("speed", "b", torch.tensor([[0.25, 0.5, -1., 1.]]), torch.tensor([[1.], [-0.25], [0.5], [0.75]]), 0.5, 2),
        ]
        packed = delivery.PackedResidual(overlap)
        x = self.x.to(torch.bfloat16)
        base = torch.randn(*x.shape[:-1], 6, dtype=torch.bfloat16)
        ref = packed.wide(x, base.clone()).to(torch.bfloat16)
        got = packed(None, (x,), base.clone())
        self.assertFalse(packed._disjoint)
        self.assertTrue(torch.equal(got, ref))

        # Autograd-enabled BF16 output must not fail with in-place view modification.
        terms = self.terms(.5)["qkv"]
        packed_grad = delivery.PackedResidual(terms)
        out_grad = torch.randn(*x.shape[:-1], 6, dtype=torch.bfloat16, requires_grad=True)
        res_grad = packed_grad(None, (x,), out_grad)
        res_grad.sum().backward()
        self.assertIsNotNone(out_grad.grad)

    def test_injection_frees_room_and_packs_before_the_first_forward(self):
        groups = {"qkv": self.terms(.75)["qkv"]}
        self.module.qkv.to(torch.bfloat16)
        x = self.x.to(torch.bfloat16)
        lazy = delivery.PackedResidual(groups["qkv"])(None, (x,), self.module.qkv(x).detach())
        current, idle = SimpleNamespace(model=self.patcher), SimpleNamespace(model=object())
        need = 2 * sum(t.a.numel() + t.b.numel() for t in groups["qkv"]) + 512 * 1024 ** 2
        for free, asked in ((need, []), (need - 1, [(need, [current])])):
            calls = []
            management = SimpleNamespace(
                current_loaded_models=[idle, current], get_free_memory=lambda device: free,
                free_memory=lambda size, device, keep_loaded: calls.append((size, keep_loaded)))
            self.patcher.load_device = SimpleNamespace(type="cuda")
            hooks = delivery.Hooks(groups, delivery.PackedResidual)
            with (self.subTest(free=free),
                  patch.dict(sys.modules, {"comfy": SimpleNamespace(model_management=management)}),
                  patch.object(delivery.PackedResidual, "_ensure_packed", autospec=True) as pack):
                hooks.inject(self.patcher)
                pack.assert_called_once_with(hooks.active[0][1], self.patcher.load_device)
                hooks.eject(self.patcher)
                self.assertEqual(calls, asked)

        # Packed ahead of time, the adapters give the output they gave when the first forward packed them.
        with patch.object(delivery, "_reserve_vram", return_value=torch.device("cpu")):
            hooks.inject(self.patcher)
        self.addCleanup(hooks.eject, self.patcher)
        self.assertIsNotNone(hooks.active[0][1].down)
        with torch.no_grad():
            self.assertTrue(torch.equal(self.module.qkv(x), lazy))

    def test_a_second_injection_reuses_the_scaled_factors(self):
        terms = self.terms(.75)["qkv"]
        hooks = delivery.Hooks({"qkv": terms}, delivery.PackedResidual)
        self.addCleanup(hooks.eject, self.patcher)
        cuda = SimpleNamespace(type="cuda")
        with (patch.object(delivery, "_reserve_vram", return_value=cuda),
              patch.object(torch.Tensor, "to", lambda t, *_, **__: t.clone()),
              patch.object(torch.version, "cuda", None),
              patch.object(delivery.PackedResidual, "_pack", autospec=True, side_effect=delivery.PackedResidual._pack) as pack):
            hooks.inject(self.patcher)
            first = hooks.active[0][1]
            uploaded = weakref.ref(first.down)
            down = first.down.clone()
            hooks.eject(self.patcher)
            self.assertIsNone(uploaded())
            hooks.inject(self.patcher)
            self.assertIs(hooks.active[0][1], first)
            self.assertTrue(torch.equal(first.down, down))
            pack.assert_called_once()
            hooks.eject(self.patcher)
            # Other terms under the same layer name must not get the old factors.
            hooks.groups["qkv"] = [replace(t, b=t.b * 2) for t in terms]
            hooks.inject(self.patcher)
            self.assertIsNot(hooks.active[0][1], first)

    def test_packed_bf16_addmm_matches_packed_and_releases_on_eject(self):
        terms = self.terms(.75)["qkv"]
        stack = [replace(t, slot=str(i), scale=t.scale * s)
                 for i, s in enumerate((1., -.25, .5)) for t in reversed(terms)]
        x = self.x.to(torch.bfloat16)
        base = torch.randn(*x.shape[:-1], 6, dtype=torch.bfloat16)
        ref = delivery.PackedResidual(stack)(None, (x,), base.clone())

        addmm = delivery.AddmmPackedResidual(stack)
        live = base.clone()
        got = addmm(None, (x,), live)
        self.assertIs(got, live)
        torch.testing.assert_close(got.float(), ref.float(), atol=0.08, rtol=0.01)

        # Empty-batch 3D BF16 tensor must not crash BLAS addmm_.
        empty_x = torch.empty(0, 2, 4, dtype=torch.bfloat16)
        empty_out = torch.empty(0, 2, 6, dtype=torch.bfloat16)
        self.assertEqual(tuple(addmm(None, (empty_x,), empty_out).shape), (0, 2, 6))

        # Hook eject releases all packed device buffers.
        self.module.qkv.to(torch.bfloat16)
        hooks = delivery.Hooks({"qkv": terms}, delivery.AddmmPackedResidual)
        self.addCleanup(hooks.eject, self.patcher)
        hooks.inject(self.patcher)
        with torch.no_grad():
            self.module.qkv(x)
        branch = hooks.active[0][1]
        buffers = [weakref.ref(branch.down), *(weakref.ref(b) for _, b in branch.factors)]
        hooks.eject(self.patcher)
        self.assertTrue(all(ref_buf() is None for ref_buf in buffers))
        self.assertFalse(branch._disjoint)


@unittest.skipIf(SKIP, SKIP or "")
class LoRADeliveryComfyTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "adapter.safetensors"

    def test_comfy_converter_normalizes_names_before_resolution(self):
        # The stock Wan Fun converter rewrites lora_unet__ to lora_unet_.
        stem = "lora_unet__blocks_0_cross_attn_k"
        save_file({stem + ".lora_down.weight": torch.ones(1, 4),
                   stem + ".lora_up.weight": torch.ones(6, 1)}, self.path)
        normalized = "lora_unet_blocks_0_cross_attn_k"
        groups = delivery.read_terms(self.path, "speed", 1., {normalized: "qkv.weight"}, {"qkv.weight": (6, 4)})
        self.assertEqual([t.stem for t in groups["qkv"]], [normalized])
        self.assertEqual(groups["qkv"][0].scale, 1.)

    def test_padded_quantized_linear_uses_logical_shape_with_real_patcher(self):
        import comfy.lora
        from comfy.patcher_extension import PatcherInjection

        class PackedLinear(torch.nn.Module):
            in_features, out_features = 4, 6
            comfy_force_forward = False

            def __init__(self):
                super().__init__()
                # Synthetic storage has both padded rows and two input codes per byte.
                self.register_buffer("weight", torch.arange(24, dtype=torch.uint8).reshape(12, 2))

            def forward(self, x):
                nibbles = torch.stack((self.weight >> 4, self.weight & 15), dim=-1)
                return F.linear(x, nibbles[:self.out_features].reshape(6, 4).float() / 8)

        model = make_model()
        linear = PackedLinear()
        model.model.diffusion_model.layers[0].proj["qkv"] = linear
        x = torch.tensor([[[2., -1., 3., 1.], [-2., 1., 0., 1.]]])
        original = linear(x)
        codes = linear.weight.clone()
        stem = "layers.0.proj."
        tensors = sliced_factors(stem)
        save_file(tensors, self.path)

        stock_map = comfy.lora.model_lora_keys_unet(model.model, {})
        self.assertEqual(stock_map[stem + "k"][1], (0, 4, 4))  # derived from packed rows
        clone = delivery.build_stack(model, [("style", self.path, -.75)])
        self.assertIsNot(clone, model)
        self.assertIs(clone.model, model.model)
        self.assertEqual(model.injections, {})
        self.assertEqual(clone.patches, {})
        self.assertFalse(linear._forward_hooks)
        injection, = next(iter(clone.injections.values()))
        self.assertIsInstance(injection, PatcherInjection)
        self.addCleanup(clone.eject_model)

        clone.inject_model()
        self.assertEqual(len(linear._forward_hooks), 1)
        expected = original.double() + sliced_update(tensors, x, -.75, stem)
        torch.testing.assert_close(linear(x).double(), expected, rtol=1e-6, atol=1e-5)
        clone.eject_model()
        self.assertFalse(linear._forward_hooks)
        self.assertNotIn("comfy_force_forward", vars(linear))
        self.assertTrue(torch.equal(linear.weight, codes))
        self.assertTrue(torch.equal(linear(x), original))

    def test_v3_registration_schema_and_zero_slot_execution(self):
        from comfy_api.latest import io
        import nodes

        cls = nodes.NODE_CLASS_MAPPINGS["MOSSQuantLoRADelivery"]
        self.assertTrue(issubclass(cls, io.ComfyNode))
        self.assertEqual(nodes.NODE_DISPLAY_NAME_MAPPINGS[cls.GET_SCHEMA().node_id], "MOSS Quant LoRA Delivery")
        self.assertEqual(cls.RETURN_TYPES, ["MODEL"])
        with patch("folder_paths.get_filename_list", return_value=["adapter.safetensors", "legacy.pt"]) as names:
            schema = cls.INPUT_TYPES()
        names.assert_called_once_with("loras")
        self.assertEqual(schema["required"]["model"][0], "MODEL")
        for slot in ("style", "speed", "character"):
            combo, options = schema["required"][slot]
            self.assertEqual((combo, options["default"], options["options"]),
                             ("COMBO", "(none)", ["(none)", "adapter.safetensors"]))
            kind, options = schema["required"][f"{slot}_strength"]
            self.assertEqual((kind, options["default"], options["min"], options["max"], options["step"]),
                             ("FLOAT", 1., -10., 10., .001))
        _, mode = schema["optional"]["mode"]
        self.assertEqual(mode["options"], ["reference_fp32", "packed_bf16", "packed_bf16_addmm", "fast_convrot_bake"])
        self.assertEqual(mode["default"], "packed_bf16")
        _, backup = schema["optional"]["backup_device"]
        self.assertEqual(backup["options"], ["gpu", "cpu_pinned"])
        self.assertEqual(backup["default"], "gpu")

        clone = object()
        with patch("folder_paths.get_full_path_or_raise") as resolve:
            result = cls.execute(SimpleNamespace(clone=lambda: clone), style="missing.safetensors", style_strength=0.)
        resolve.assert_not_called()
        self.assertIsInstance(result, io.NodeOutput)
        self.assertEqual(result.result, (clone,))

    def test_v3_node_mixes_lokr_style_and_lora_speed(self):
        from comfy import ops
        from comfy.quant_ops import QUANT_ALGOS, QuantizedTensor
        import nodes

        model = make_model()
        proj = model.model.diffusion_model.layers[0].proj
        dense = proj["ffn_down"].weight.detach()
        rows, cols = dense.shape
        layout = QUANT_ALGOS["int8_tensorwise"]["comfy_tensor_layout"]
        quant = QuantizedTensor.from_float(dense, layout, per_channel=True, convrot=True, convrot_groupsize=64)
        linear = ops.mixed_precision_ops(compute_dtype=torch.float32).Linear(cols, rows, bias=False)
        linear.quant_format, linear.layout_type = "int8_tensorwise", layout
        linear.weight = torch.nn.Parameter(quant, requires_grad=False)
        proj["ffn_down"] = linear
        stem = "layers.0.proj.ffn_down"
        rng = torch.Generator().manual_seed(83)
        w1, w2, a, b, x = [torch.randn(shape, generator=rng) for shape in
                            ((8, 8), (rows // 8, cols // 8), (2, cols), (rows, 2), (1, 3, cols))]
        speed = self.path.with_name("speed.safetensors")
        save_file({stem + ".lokr_w1": w1, stem + ".lokr_w2": w2}, self.path)
        save_file({stem + ".lora_A.weight": a, stem + ".lora_B.weight": b}, speed)
        cls = nodes.NODE_CLASS_MAPPINGS["MOSSQuantLoRADelivery"]
        with patch("folder_paths.get_full_path_or_raise", side_effect=lambda _, name: str(self.path.parent / name)):
            clone, = cls.execute(model, style=self.path.name, style_strength=-.5,
                                 speed=speed.name, speed_strength=.25, mode="reference_fp32").result
        codes, scale = linear.weight._qdata.clone(), linear.weight._params.scale.clone()
        original = linear(x)
        expected = original + F.linear(x, -.5 * torch.kron(w1, w2) + .25 * (b @ a))
        self.addCleanup(clone.eject_model)
        clone.inject_model()
        self.assertEqual(len(linear._forward_hooks), 1)
        torch.testing.assert_close(linear(x), expected, atol=1e-5, rtol=1e-5)
        clone.eject_model()
        self.assertFalse(linear._forward_hooks)
        self.assertTrue(torch.equal(linear.weight._qdata, codes))
        self.assertTrue(torch.equal(linear.weight._params.scale, scale))
        self.assertTrue(torch.equal(linear(x), original))

    def test_v3_node_delivers_through_real_convrot_down_without_requantizing(self):
        from comfy import ops
        from comfy.quant_ops import QUANT_ALGOS, QuantizedTensor
        import nodes

        model = make_model()
        projections = model.model.diffusion_model.layers[0].proj
        dense = projections["ffn_down"].weight.detach()
        out_features, in_features = dense.shape
        layout = QUANT_ALGOS["int8_tensorwise"]["comfy_tensor_layout"]
        quantized = QuantizedTensor.from_float(dense, layout, per_channel=True, convrot=True, convrot_groupsize=64)
        linear = ops.mixed_precision_ops(compute_dtype=torch.float32).Linear(in_features, out_features, bias=False)
        linear.quant_format, linear.layout_type = "int8_tensorwise", layout
        linear.weight = torch.nn.Parameter(quantized, requires_grad=False)
        projections["ffn_down"] = linear
        codes, scale = linear.weight._qdata.clone(), linear.weight._params.scale.clone()

        rng = torch.Generator().manual_seed(5)
        x = torch.randn(1, 2, 2 * in_features, generator=rng)
        hidden, gate = x.chunk(2, dim=-1)
        activated = (4 * torch.tanh(gate / 4) * torch.sigmoid(gate)) * (25 * torch.tanh(hidden / 25))
        a = torch.randn(2, in_features, generator=rng)
        b = torch.randn(out_features, 2, generator=rng)
        stem = "layers.0.proj.ffn_down"
        save_file({stem + ".lora_A.weight": a, stem + ".lora_B.weight": b, stem + ".alpha": torch.tensor(4.)}, self.path)
        cls = nodes.NODE_CLASS_MAPPINGS["MOSSQuantLoRADelivery"]
        with patch("folder_paths.get_full_path_or_raise", return_value=str(self.path)) as resolve:
            clone, = cls.execute(model, speed=self.path.name, speed_strength=.125, mode="reference_fp32").result
        resolve.assert_called_once_with("loras", self.path.name)
        self.assertEqual(clone.patches, {})
        self.assertEqual(model.injections, {})
        self.addCleanup(clone.eject_model)

        with patch.object(QuantizedTensor, "requantize_from_float", side_effect=AssertionError("base requantized")) as requant:
            # Without the gate, the real SiTU dispatcher bypasses forward hooks.
            probe = Mock(return_value=None)
            with linear.register_forward_hook(probe):
                bare = ops.linear_input_act(linear, x, "situ")
                probe.assert_not_called()
            expected = linear(activated).double() + .25 * (activated.double() @ (b.double() @ a.double()).T)
            clone.inject_model()
            self.assertIs(linear.comfy_force_forward, True)
            actual = ops.linear_input_act(linear, x, "situ")
            torch.testing.assert_close(actual.double(), expected, rtol=1e-5, atol=1e-5)
            clone.eject_model()
            self.assertNotIn("comfy_force_forward", vars(linear))
            self.assertIs(linear.comfy_force_forward, False)
            self.assertTrue(torch.equal(ops.linear_input_act(linear, x, "situ"), bare))
            requant.assert_not_called()
        self.assertTrue(torch.equal(linear.weight._qdata, codes))
        self.assertTrue(torch.equal(linear.weight._params.scale, scale))
