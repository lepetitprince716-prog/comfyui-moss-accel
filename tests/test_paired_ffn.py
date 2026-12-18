"""Exercise the real MOSS block, INT8 dispatch and patcher on small CPU models."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from test_comfy import SKIP, make_model

if not SKIP:
    from comfy import ops
    from comfy.ldm.moss_image.model import situ
    from comfy.quant_ops import QuantizedTensor
    from safetensors.torch import save_file
    import torch
    from test_lora_delivery import delivery


def convrot_model(layers=1):
    model = make_model(num_layers=layers, fused_qkv=True, ffn_dim=256)
    net = model.model.diffusion_model.bfloat16()
    linear = ops.mixed_precision_ops(compute_dtype=torch.bfloat16).Linear
    for block in net.layers:
        for key, proj in block.proj.items():
            weight = proj.weight.detach()
            rows, cols = weight.shape
            layer = linear(cols, rows, bias=False)
            layer.quant_format, layer.layout_type = "int8_tensorwise", "TensorWiseINT8Layout"
            quant = QuantizedTensor.from_float(weight, layer.layout_type, per_channel=True,
                                               convrot=True, convrot_groupsize=min(256, cols))
            layer.weight = torch.nn.Parameter(quant, requires_grad=False)
            block.proj[key] = layer
    return model, net


@unittest.skipIf(SKIP, SKIP or "")
class PairedFFNTest(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(925)
        self.inputs = (self.rand(2, 128, 2, 2), torch.tensor([.75, .5]), self.rand(2, 3, 32))
        self.enterContext(torch.inference_mode())

    def rand(self, *shape):
        return torch.randn(shape, generator=self.rng).bfloat16()

    def pair(self, block):
        groups = {}
        for key in ("ffn_down", "ffn_up_gate"):
            rows, cols = block.proj[key].weight.shape
            groups["diffusion_model.layers.0.proj." + key] = [
                delivery.Term("style", key, self.rand(8, 8), self.rand(rows // 8, cols // 8), -.03125, 0, True),
                delivery.Term("speed", key, self.rand(4, cols), self.rand(rows, 4), .015625, 0),
            ]
        return groups

    def test_pair_matches_each_forced_mode_and_uses_the_rounded_unrotated_activation(self):
        model, net = convrot_model()
        block = net.layers[0]
        down = block.proj["ffn_down"]
        groups = self.pair(block)
        for branch in (delivery.Residual, delivery.PackedResidual, delivery.AddmmPackedResidual):
            trace = {}

            class Record(branch):
                def __call__(self, layer, args, output):
                    base = output.clone()
                    out = super().__call__(layer, args, output)
                    trace[self.terms[0].stem] = args[0], base, out.clone()
                    return out

            hooks = delivery.Hooks(groups, Record)
            with patch.object(down, "comfy_force_forward", True):
                hooks.inject(model)
                try:
                    forced = net(*self.inputs)
                    oracle = trace.copy()
                finally:
                    hooks.eject(model)
            trace.clear()
            hooks.inject(model)
            with self.subTest(branch=branch), ExitStack() as stack:
                stack.callback(hooks.eject, model)
                self.assertFalse(down.comfy_force_forward)
                actual = net(*self.inputs)
                self.assertTrue(torch.equal(actual, forced))
                self.assertEqual(hooks.called, set(groups))
                for key, tensors in oracle.items():
                    for got, expected in zip(trace[key], tensors):
                        self.assertTrue(torch.equal(got.view(torch.int16), expected.view(torch.int16)))
                _, bare_up, adapted = trace["ffn_up_gate"]
                act, bare_down, out = trace["ffn_down"]
                self.assertTrue(torch.equal(act, situ(*adapted.chunk(2, dim=-1))))
                self.assertFalse(torch.equal(act, situ(*bare_up.chunk(2, dim=-1))))
                self.assertFalse(torch.equal(act, situ(*adapted.float().chunk(2, dim=-1)).bfloat16()))
                self.assertFalse(torch.equal(out, bare_down))
                # A layout that declines the native operation must not add twice.
                with patch.object(QuantizedTensor, "linear_input_act", return_value=NotImplemented):
                    self.assertTrue(torch.equal(net(*self.inputs), forced))

    def test_nested_and_failed_injections_restore_the_block_and_its_gates(self):
        model, net = convrot_model()
        block = net.layers[0]
        groups = self.pair(block)
        down = block.proj["ffn_down"]
        down.comfy_force_forward = None
        bare = net(*self.inputs)
        first = delivery.Hooks(groups, delivery.PackedResidual)
        second = delivery.Hooks(groups)
        first.inject(model)
        paired = block.forward
        one = net(*self.inputs)
        second.inject(model)
        try:
            self.assertIs(down.comfy_force_forward, True)
            self.assertFalse(torch.equal(one, net(*self.inputs)))
            self.assertEqual(second.called, set(groups))
        finally:
            second.eject(model)
        self.assertIs(block.forward, paired)
        self.assertIsNone(down.comfy_force_forward)
        self.assertTrue(torch.equal(net(*self.inputs), one))
        first.eject(model)
        self.assertNotIn("forward", vars(block))
        self.assertTrue(torch.equal(net(*self.inputs), bare))
        with patch.object(delivery, "_paired_forward", side_effect=RuntimeError("pair failed")):
            with self.assertRaisesRegex(RuntimeError, "pair failed"):
                first.inject(model)
        self.assertFalse(first.active)
        self.assertNotIn("forward", vars(block))
        self.assertIsNone(down.comfy_force_forward)
        self.assertTrue(all(not p._forward_hooks for p in block.proj.values()))
        with patch.object(block, "forward", block.forward) as custom:
            first.inject(model)
            self.assertIs(down.comfy_force_forward, True)
            self.assertTrue(torch.equal(net(*self.inputs), one))
            first.eject(model)
            self.assertIs(block.forward, custom)

    def test_42_blocks_split_and_full_qkv_deliver_once_and_restore_all_int8_storage(self):
        model, net = convrot_model(42)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        original = {k: v.clone() for k, v in net.state_dict().items()}
        bare = net(*self.inputs)
        style, split, full = {}, {}, {}
        targets = set()

        def lora(weights, name, rows, cols):
            weights[name + ".lora_A.weight"] = self.rand(4, cols) / 16
            weights[name + ".lora_B.weight"] = self.rand(rows, 4) / 16

        for i, block in enumerate(net.layers):
            prefix = f"layers.{i}.proj."
            for key, layer in block.proj.items():
                targets.add("diffusion_model." + prefix + key)
                rows, cols = layer.weight.shape
                lora(full, prefix + key, rows, cols)
                if key == "qkv":
                    rows //= 3
                for part in (("q", "k", "v") if key == "qkv" else (key,)):
                    name = prefix + part
                    style[name + ".lokr_w1"] = self.rand(8, 8) / 8
                    style[name + ".lokr_w2"] = self.rand(rows // 8, cols // 8) / 8
                    lora(split, name, rows, cols)
        for name in ("shared_block_modulation", "time_embedding.0", "time_embedding.2", "video_head_modulation"):
            targets.add("diffusion_model." + name)
            for weights in (split, full):
                lora(weights, name, *net.get_submodule(name).weight.shape)
        self.assertEqual(len(targets), 172)
        save_file(style, root / "style.safetensors")
        for tag, weights in (("split", split), ("full", full)):
            speed = root / f"{tag}.safetensors"
            save_file(weights, speed)
            clone = delivery.build_stack(model, [("style", root / "style.safetensors", 1.),
                                                  ("speed", speed, 1.)], "packed_bf16")
            injection, = clone.injections["moss_quant_lora_delivery"]
            hooks = injection.inject.__self__
            with ExitStack() as stack:
                for block in net.layers:
                    stack.enter_context(patch.object(block.proj["ffn_down"], "comfy_force_forward", True))
                clone.inject_model()
                stack.callback(clone.eject_model)
                forced = net(*self.inputs)

            calls, native, forwards = Counter(), Counter(), Counter()
            deliver = delivery.PackedResidual.__call__
            dispatch = QuantizedTensor.linear_input_act
            linear = type(net.layers[0].proj["ffn_down"])
            forward = linear.forward

            def count_branch(self, layer, args, output):
                calls[id(layer)] += 1
                return deliver(self, layer, args, output)

            def count_native(self, x, *args, **kwargs):
                native[id(self)] += 1
                return dispatch(self, x, *args, **kwargs)

            # Replacing Linear.forward would itself disqualify the stock ConvRot path.
            def count_forward(frame, event, arg):
                if event == "call" and frame.f_code is forward.__code__:
                    forwards[id(frame.f_locals["self"])] += 1

            with (self.subTest(tag=tag),
                  patch.object(delivery.PackedResidual, "__call__", count_branch),
                  patch.object(QuantizedTensor, "linear_input_act", count_native)):
                clone.inject_model()
                try:
                    with ExitStack() as probe:
                        probe.callback(sys.setprofile, sys.getprofile())
                        sys.setprofile(count_forward)
                        actual = net(*self.inputs)
                    self.assertTrue(actual.isfinite().all())
                    self.assertFalse(torch.equal(actual, bare))
                    self.assertTrue(torch.equal(actual.view(torch.int16), forced.view(torch.int16)))
                    self.assertEqual(hooks.called, targets)
                    self.assertEqual(calls, Counter(id(model.model.get_submodule(key)) for key in targets))
                    self.assertEqual(native, Counter(id(b.proj["ffn_down"].weight) for b in net.layers))
                    self.assertEqual(forwards, Counter(id(b.proj[k]) for b in net.layers
                                                       for k in ("qkv", "o", "ffn_up_gate")))
                    self.assertTrue(all(not p.comfy_force_forward for b in net.layers for p in b.proj.values()))
                finally:
                    clone.eject_model()
            self.assertTrue(torch.equal(net(*self.inputs), bare))
            for block in net.layers:
                self.assertNotIn("forward", vars(block))
                for proj in block.proj.values():
                    self.assertFalse(proj._forward_hooks)
                    self.assertNotIn("comfy_force_forward", vars(proj))
            for key, value in net.state_dict().items():
                self.assertTrue(torch.equal(value, original[key]), key)
