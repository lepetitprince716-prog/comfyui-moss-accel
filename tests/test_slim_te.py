"""Unit tests for the zero-mmap Slim Text Encoder reader and Row-W8A16 modules."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

PROJECT = pathlib.Path(__file__).resolve().parent.parent
HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_TORCH:
    import torch
    import torch.nn.functional as F

    _spec = importlib.util.spec_from_file_location("moss_accel_slim_te", PROJECT / "slim_te.py")
    slim_te = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = slim_te
    _spec.loader.exec_module(slim_te)


def _write_minimal_safetensors(path: pathlib.Path, tensors: dict[str, "torch.Tensor"]) -> None:
    dtype_to_name = {
        torch.bfloat16: "BF16",
        torch.float16: "F16",
        torch.float32: "F32",
        torch.int8: "I8",
        torch.uint8: "U8",
        torch.int32: "I32",
        torch.int64: "I64",
    }
    header = {"__metadata__": {"format": "pt"}}
    blobs: list[bytes] = []
    offset = 0
    for name, ten in tensors.items():
        raw = ten.contiguous().cpu().view(torch.uint8).numpy().tobytes()
        header[name] = {
            "dtype": dtype_to_name[ten.dtype],
            "shape": list(ten.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for b in blobs:
            fh.write(b)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class SlimTETest(unittest.TestCase):
    def test_stream_reader_round_trip_across_dtypes(self):
        gen = torch.Generator().manual_seed(42)
        expected = {
            "a.weight": torch.randint(-127, 128, (8, 16), dtype=torch.int8, generator=gen),
            "a.weight_scale": torch.randn((8, 1), generator=gen).to(torch.bfloat16),
            "b.norm": torch.randn((16,), dtype=torch.float32, generator=gen),
            "c.idx": torch.arange(6, dtype=torch.int64),
        }
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "mini.safetensors"
            _write_minimal_safetensors(p, expected)
            hdr, base = slim_te.read_safetensors_header(p)
            self.assertGreater(base, 8)
            self.assertEqual(set(k for k in hdr if k != "__metadata__"), set(expected.keys()))
            with slim_te.SafetensorsStreamReader(p) as sf:
                self.assertEqual(set(sf.keys()), set(expected.keys()))
                for k, want in expected.items():
                    got = sf.get_tensor(k)
                    self.assertEqual(got.dtype, want.dtype)
                    self.assertEqual(tuple(got.shape), tuple(want.shape))
                    self.assertTrue(torch.equal(got, want))

    def test_stream_reader_rejects_truncated_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "bad.safetensors"
            p.write_bytes(b"\x10\x00\x00\x00")
            with self.assertRaises(EOFError):
                slim_te.read_safetensors_header(p)

    def test_invalid_storage_is_rejected_before_allocation(self):
        with tempfile.TemporaryDirectory() as td, patch.object(torch, "empty", side_effect=AssertionError("allocated")):
            path = pathlib.Path(td) / "bad.safetensors"
            for offsets, size in (([0, 2], 2), ([0, 16], 15), ([0, 16], 17), ([1, 17], 17), ([-1, 15], 15)):
                with self.subTest(offsets=offsets, size=size):
                    header = json.dumps({"x": dict(dtype="F32", shape=[2, 2], data_offsets=offsets)}).encode()
                    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(size))
                    with self.assertRaises(ValueError):
                        with slim_te.SafetensorsStreamReader(path) as reader:
                            reader.get_tensor("x")
            path.write_bytes(struct.pack("<Q", 2**63))
            with self.assertRaises(ValueError):
                slim_te.read_safetensors_header(path)

    def test_row_weights_require_int8_and_column_scales_even_for_square_matrices(self):
        weight = torch.ones((2, 2), dtype=torch.int8)
        scale = torch.tensor([[1.], [2.]], dtype=torch.bfloat16)
        for module in (slim_te.RowW8A16Linear, slim_te.RowW8A16Embedding):
            with self.subTest(module=module):
                with self.assertRaisesRegex(ValueError, "scale"):
                    module(weight, scale.flatten())
                with self.assertRaisesRegex(ValueError, "INT8"):
                    module(weight.float(), scale)

    def test_unscaled_int8_projection_cannot_be_assigned_as_a_plain_linear(self):
        layer = torch.nn.Module()
        layer.proj = torch.nn.Linear(4, 2, bias=False, device="meta")
        with self.assertRaisesRegex(ValueError, r"proj\.weight_scale"):
            slim_te._assign_leaf_tensor(layer, "proj.weight", torch.ones(2, 4, dtype=torch.int8))
        self.assertTrue(layer.proj.weight.is_meta)

    def test_column_scales_must_be_positive_and_finite(self):
        weight = torch.ones(2, 4, dtype=torch.int8)
        for module in (slim_te.RowW8A16Linear, slim_te.RowW8A16Embedding):
            for value in (float("nan"), float("inf"), 0., -1.):
                with self.subTest(module=module, value=value), self.assertRaisesRegex(ValueError, "scale"):
                    module(weight, torch.tensor([[1.], [value]], dtype=torch.bfloat16))

    def test_row_w8a16_linear_matches_dense_bf16_and_tracks_int8_params(self):
        gen = torch.Generator().manual_seed(7)
        qw = torch.randint(-127, 128, (12, 20), dtype=torch.int8, generator=gen)
        sc = (torch.rand((12, 1), generator=gen) * 0.05).to(torch.bfloat16)
        bias = torch.randn((12,), generator=gen).to(torch.bfloat16)
        x = torch.randn((2, 5, 20), generator=gen).to(torch.bfloat16)

        mod = slim_te.RowW8A16Linear(qw, sc, bias=bias)
        self.assertIsInstance(mod.qweight, torch.nn.Parameter)
        self.assertFalse(mod.qweight.requires_grad)
        self.assertEqual(mod.qweight.dtype, torch.int8)
        self.assertFalse(hasattr(mod, "comfy_cast_weights"))

        got = mod(x)
        want = F.linear(x, qw.to(torch.bfloat16) * sc, bias)
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)

    def test_row_w8a16_embedding_matches_dense_bf16(self):
        gen = torch.Generator().manual_seed(11)
        qw = torch.randint(-127, 128, (32, 16), dtype=torch.int8, generator=gen)
        sc = (torch.rand((32, 1), generator=gen) * 0.05).to(torch.bfloat16)
        idx = torch.tensor([[0, 5, 17, 31]], dtype=torch.long)

        emb = slim_te.RowW8A16Embedding(qw, sc)
        got = emb(idx, out_dtype=torch.bfloat16)
        want = F.embedding(idx, qw.to(torch.bfloat16) * sc)
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)

    def test_assign_leaf_tensor_leaves_sibling_meta_modules_untouched(self):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = torch.nn.LayerNorm(8, device="meta")
                self.proj = torch.nn.Linear(8, 8, bias=False, device="meta")
                self.register_buffer("scale_buf", torch.empty(4, device="meta"))

        blk = Block()
        w = torch.ones(8, dtype=torch.bfloat16)
        buf = torch.arange(4, dtype=torch.float32)
        slim_te._assign_leaf_tensor(blk, "norm.weight", w)
        slim_te._assign_leaf_tensor(blk, "scale_buf", buf)

        self.assertFalse(blk.norm.weight.is_meta)
        self.assertTrue(torch.equal(blk.norm.weight, w))
        self.assertFalse(blk.scale_buf.is_meta)
        self.assertTrue(torch.equal(blk.scale_buf, buf))
        # Sibling meta Linear must stay strictly on meta (never materialized onto CPU RAM).
        self.assertTrue(blk.proj.weight.is_meta)

    def test_row_w8a16_linear_and_embedding_handle_cpu_offloaded_weights_with_accel_inputs(self):
        accel_dev = (
            torch.device("cuda")
            if torch.cuda.is_available()
            else (torch.device("mps") if torch.backends.mps.is_available() else None)
        )
        gen = torch.Generator().manual_seed(19)
        qw = torch.randint(-127, 128, (12, 20), dtype=torch.int8, generator=gen)
        sc = (torch.rand((12, 1), generator=gen) * 0.05).to(torch.bfloat16)
        bias = torch.randn((12,), generator=gen).to(torch.bfloat16)
        x_cpu = torch.randn((2, 4, 20), generator=gen).to(torch.bfloat16)

        mod = slim_te.RowW8A16Linear(qw, sc, bias=bias)
        want_lin = F.linear(x_cpu, qw.to(torch.bfloat16) * sc, bias)

        emb_qw = torch.randint(-127, 128, (32, 16), dtype=torch.int8, generator=gen)
        emb_sc = (torch.rand((32, 1), generator=gen) * 0.05).to(torch.bfloat16)
        idx_cpu = torch.tensor([[1, 7, 15, 29]], dtype=torch.long)
        emb = slim_te.RowW8A16Embedding(emb_qw, emb_sc)
        want_emb = F.embedding(idx_cpu, emb_qw.to(torch.bfloat16) * emb_sc)

        if accel_dev is not None:
            got_lin = mod(x_cpu.to(accel_dev))
            self.assertEqual(got_lin.device.type, accel_dev.type)
            self.assertEqual(mod.qweight.device.type, "cpu")
            torch.testing.assert_close(got_lin.cpu(), want_lin, rtol=1e-3, atol=1e-3)

            got_emb = emb(idx_cpu.to(accel_dev), out_dtype=torch.bfloat16)
            self.assertEqual(got_emb.device.type, accel_dev.type)
            self.assertEqual(emb.qweight.device.type, "cpu")
            torch.testing.assert_close(got_emb.cpu(), want_emb, rtol=1e-4, atol=1e-4)
        else:
            # CPU-only runner fallback: verify forward remains clean and device-preserving.
            got_lin = mod(x_cpu)
            self.assertEqual(got_lin.device.type, "cpu")
            torch.testing.assert_close(got_lin, want_lin, rtol=1e-4, atol=1e-4)
            got_emb = emb(idx_cpu, out_dtype=torch.bfloat16)
            self.assertEqual(got_emb.device.type, "cpu")
            torch.testing.assert_close(got_emb, want_emb, rtol=1e-4, atol=1e-4)

    def test_validate_row_w8a16_keys_rejects_comfy_quant_and_missing_scale(self):
        slim_te._validate_row_w8a16_keys(
            [
                "model.language_model.embed_tokens.weight",
                "model.language_model.embed_tokens.weight_scale",
                "model.language_model.layers.0.mlp.down_proj.weight",
                "model.language_model.layers.0.mlp.down_proj.weight_scale",
            ],
            "qwen3.5_9b_row_w8a16_slim.safetensors",
        )
        for bad_keys, pattern in (
            (
                [
                    "model.language_model.embed_tokens.weight",
                    "model.language_model.embed_tokens.weight_scale",
                    "model.language_model.embed_tokens.comfy_quant",
                    "model.language_model.layers.0.mlp.down_proj.weight",
                    "model.language_model.layers.0.mlp.down_proj.weight_scale",
                    "model.language_model.layers.0.mlp.down_proj.comfy_quant",
                ],
                r"comfy_quant.*CLIPLoader.*MOSSSlimCLIPLoader",
            ),
            (
                ["model.language_model.embed_tokens.weight", "comfy_quant"],
                r"comfy_quant",
            ),
            (
                ["model.language_model.embed_tokens.weight"],
                r"missing row_w8a16 \.weight_scale",
            ),
        ):
            with self.subTest(keys=bad_keys), self.assertRaisesRegex(ValueError, pattern):
                slim_te._validate_row_w8a16_keys(bad_keys, "official.safetensors")

    @staticmethod
    def _comfy_modules(ckpt, load_torch_file, build_te, aimdo_enabled):
        comfy_mod = types.ModuleType("comfy")
        comfy_mod.hooks = types.ModuleType("comfy.hooks")
        comfy_mod.memory_management = types.SimpleNamespace(aimdo_enabled=aimdo_enabled)
        comfy_mod.model_management = types.SimpleNamespace(
            text_encoder_device=lambda: torch.device("cpu"),
            text_encoder_offload_device=lambda: torch.device("cpu"),
        )
        comfy_mod.model_patcher = types.ModuleType("comfy.model_patcher")
        comfy_mod.sd = types.ModuleType("comfy.sd")
        te_pkg = types.ModuleType("comfy.text_encoders")
        moss_te = types.ModuleType("comfy.text_encoders.moss_image")
        moss_te.te = build_te
        te_pkg.moss_image = moss_te
        comfy_mod.text_encoders = te_pkg
        comfy_mod.utils = types.SimpleNamespace(load_torch_file=load_torch_file)
        return {
            "comfy": comfy_mod,
            "comfy.hooks": comfy_mod.hooks,
            "comfy.model_management": comfy_mod.model_management,
            "comfy.model_patcher": comfy_mod.model_patcher,
            "comfy.sd": comfy_mod.sd,
            "comfy.text_encoders": te_pkg,
            "comfy.text_encoders.moss_image": moss_te,
            "comfy.utils": comfy_mod.utils,
            "folder_paths": types.SimpleNamespace(get_full_path_or_raise=lambda _k, _n: str(ckpt)),
        }

    def test_load_row_w8a16_clip_fails_fast_before_loading_comfy_quant(self):
        tensors = {
            "model.language_model.embed_tokens.weight": torch.zeros((2, 4), dtype=torch.int8),
            "model.language_model.embed_tokens.weight_scale": torch.ones((2, 1), dtype=torch.float32),
            "model.language_model.layers.0.mlp.down_proj.comfy_quant": torch.zeros((4,), dtype=torch.uint8),
        }
        should_not_load = Mock(side_effect=AssertionError("should not mmap/load"))
        with tempfile.TemporaryDirectory() as td:
            ckpt = pathlib.Path(td) / "qwen3.5_9b_int8_convrot.safetensors"
            _write_minimal_safetensors(ckpt, tensors)
            for aimdo_enabled in (True, False):
                with (
                    self.subTest(aimdo_enabled=aimdo_enabled),
                    patch.dict(sys.modules, self._comfy_modules(ckpt, should_not_load, should_not_load, aimdo_enabled)),
                    patch.object(
                        slim_te,
                        "SafetensorsStreamReader",
                        side_effect=AssertionError("should not stream"),
                    ),
                    self.assertRaisesRegex(ValueError, r"comfy_quant"),
                ):
                    slim_te.load_row_w8a16_clip(ckpt.name)

    def test_load_row_w8a16_clip_accepts_a_row_w8a16_file(self):
        class ReachedModelBuild(Exception):
            pass

        tensors = {
            "model.language_model.embed_tokens.weight": torch.zeros((2, 4), dtype=torch.int8),
            "model.language_model.embed_tokens.weight_scale": torch.ones((2, 1), dtype=torch.bfloat16),
            "model.language_model.layers.0.mlp.down_proj.weight": torch.zeros((4, 4), dtype=torch.int8),
            "model.language_model.layers.0.mlp.down_proj.weight_scale": torch.ones((4, 1), dtype=torch.bfloat16),
        }
        build_te = Mock(side_effect=ReachedModelBuild)
        with tempfile.TemporaryDirectory() as td:
            ckpt = pathlib.Path(td) / "qwen3.5_9b_row_w8a16_slim.safetensors"
            _write_minimal_safetensors(ckpt, tensors)
            for aimdo_enabled in (True, False):
                with (
                    self.subTest(aimdo_enabled=aimdo_enabled),
                    patch.dict(sys.modules, self._comfy_modules(ckpt, lambda _p: tensors, build_te, aimdo_enabled)),
                    self.assertRaises(ReachedModelBuild),
                ):
                    slim_te.load_row_w8a16_clip(ckpt.name)


if __name__ == "__main__":
    unittest.main()
