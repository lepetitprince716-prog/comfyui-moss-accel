"""CPU fixtures for LoRA math, quantized delivery, and the real ComfyUI V3 node."""

from dataclasses import replace
import importlib.util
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
        self.module = torch.nn.Module()
        self.module.qkv = torch.nn.Linear(4, 6, bias=False)
        self.patcher = SimpleNamespace(model=self.module)
        self.keymap = {part: ("qkv.weight", (0, 2 * index, 2)) for index, part in enumerate("qkv")}
        self.shapes = {"qkv.weight": (6, 4)}
        self.tensors = sliced_factors()
        self.x = torch.tensor([[[2., -1., 3., 1.], [-2., 1., 0., 1.]]])

    def terms(self, strength):
        save_file(self.tensors, self.path)
        return delivery.read_terms(self.path, "style", strength, self.keymap, self.shapes)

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
        self.assertEqual(mode["options"], ["reference_fp32", "packed_bf16", "packed_bf16_addmm"])
        self.assertEqual(mode["default"], "reference_fp32")

        clone = object()
        with patch("folder_paths.get_full_path_or_raise") as resolve:
            result = cls.execute(SimpleNamespace(clone=lambda: clone), style="missing.safetensors", style_strength=0.)
        resolve.assert_not_called()
        self.assertIsInstance(result, io.NodeOutput)
        self.assertEqual(result.result, (clone,))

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
            clone, = cls.execute(model, speed=self.path.name, speed_strength=.125).result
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
