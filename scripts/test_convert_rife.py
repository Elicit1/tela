#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONVERTER_PATH = ROOT / "tools" / "convert_rife.py"


def _load_converter():
    spec = importlib.util.spec_from_file_location("convert_rife", CONVERTER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _f32_tensor(shape: list[int], val: float = 0.25) -> tuple[str, list[int], bytes]:
    count = 1
    for d in shape:
        count *= d
    return ("F32", shape, struct.pack(f"<{count}f", *([val] * count)))


def _make_fake_rife_state(channels: list[int], with_module_prefix: bool = True, has_beta: bool = True,
                          has_prelu: bool = False) -> dict[str, tuple[str, list[int], bytes]]:
    pfx = "module." if with_module_prefix else ""
    state: dict[str, tuple[str, list[int], bytes]] = {
        f"{pfx}encode.cnn0.weight": _f32_tensor([16, 3, 3, 3]),
        f"{pfx}encode.cnn0.bias": _f32_tensor([16]),
        f"{pfx}encode.cnn1.weight": _f32_tensor([16, 16, 3, 3]),
        f"{pfx}encode.cnn1.bias": _f32_tensor([16]),
        f"{pfx}encode.cnn2.weight": _f32_tensor([16, 16, 3, 3]),
        f"{pfx}encode.cnn2.bias": _f32_tensor([16]),
        f"{pfx}encode.cnn3.weight": _f32_tensor([16, 4, 4, 4]),
        f"{pfx}encode.cnn3.bias": _f32_tensor([4]),
    }
    for b, c in enumerate(channels):
        in_ch = 15 if b == 0 else 28
        mid = c // 2
        state[f"{pfx}block{b}.conv0.0.0.weight"] = _f32_tensor([mid, in_ch, 3, 3])
        state[f"{pfx}block{b}.conv0.0.0.bias"] = _f32_tensor([mid])
        state[f"{pfx}block{b}.conv0.1.0.weight"] = _f32_tensor([c, mid, 3, 3])
        state[f"{pfx}block{b}.conv0.1.0.bias"] = _f32_tensor([c])
        if has_prelu:
            state[f"{pfx}block{b}.conv0.0.1.weight"] = _f32_tensor([mid], 0.2)
            state[f"{pfx}block{b}.conv0.1.1.weight"] = _f32_tensor([c], 0.2)
        for r in range(8):
            state[f"{pfx}block{b}.convblock.{r}.conv.weight"] = _f32_tensor([c, c, 3, 3])
            state[f"{pfx}block{b}.convblock.{r}.conv.bias"] = _f32_tensor([c])
            if has_beta:
                state[f"{pfx}block{b}.convblock.{r}.beta"] = _f32_tensor([1, c, 1, 1], 1.0)
        state[f"{pfx}block{b}.lastconv.0.weight"] = _f32_tensor([c, 52, 4, 4])
        state[f"{pfx}block{b}.lastconv.0.bias"] = _f32_tensor([52])
    return state


class TestConvertRife(unittest.TestCase):
    def test_v426_five_block_roundtrip_and_dtypes(self) -> None:
        mod = _load_converter()
        raw = _make_fake_rife_state([16, 12, 8, 8, 4], with_module_prefix=True, has_beta=True, has_prelu=False)
        tensors, meta = mod.convert_state_dict(raw, weight_dtype="F16", arch_version="4.26")
        self.assertEqual(meta["format"], "tela_rife_v1")
        self.assertEqual(meta["num_blocks"], "5")
        self.assertEqual(meta["scale_list"], "16,8,4,2,1")
        self.assertEqual(meta["channels"], "16,12,8,8,4")
        self.assertEqual(meta["has_beta"], "1")
        self.assertEqual(meta["has_prelu"], "0")
        self.assertEqual(meta["mask_mode"], "replace")
        self.assertEqual(meta["pad_multiple"], "64")
        self.assertEqual(tensors["encode.cnn0.weight"][0], "F16")
        self.assertEqual(tensors["encode.cnn0.bias"][0], "F32")
        self.assertEqual(tensors["block0.convblock.0.beta"][0], "F32")
        self.assertTrue(all(not k.startswith("module.") for k in tensors))

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "rife_test.safetensors"
            mod.write_safetensors_atomic(out, tensors, meta)
            self.assertTrue(out.is_file())
            actual, actual_meta = mod._read_safetensors_hashes(out)
            self.assertEqual(actual_meta, meta)
            self.assertEqual(set(actual.keys()), set(tensors.keys()))

    def test_rejects_bad_channel_counts_and_unknown_keys(self) -> None:
        mod = _load_converter()
        raw = _make_fake_rife_state([16, 12, 8, 8, 4])
        raw["module.bogus.weight"] = _f32_tensor([4])
        with self.assertRaises(ValueError):
            mod.convert_state_dict(raw)

        raw2 = _make_fake_rife_state([16, 12, 8, 8, 4])
        raw2["module.block0.conv0.0.0.weight"] = _f32_tensor([8, 13, 3, 3])
        with self.assertRaises(ValueError):
            mod.convert_state_dict(raw2)

    def test_four_block_with_prelu(self) -> None:
        mod = _load_converter()
        raw = _make_fake_rife_state([16, 12, 8, 4], with_module_prefix=False, has_beta=False, has_prelu=True)
        tensors, meta = mod.convert_state_dict(raw, weight_dtype="F32", mask_mode="accum")
        self.assertEqual(meta["num_blocks"], "4")
        self.assertEqual(meta["scale_list"], "8,4,2,1")
        self.assertEqual(meta["has_beta"], "0")
        self.assertEqual(meta["has_prelu"], "1")
        self.assertEqual(meta["mask_mode"], "accum")
        self.assertEqual(tensors["block0.conv0.0.1.weight"][0], "F32")
        self.assertEqual(tensors["block0.conv0.0.0.weight"][0], "F32")


if __name__ == "__main__":
    unittest.main()
