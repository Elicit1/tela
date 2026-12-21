#!/usr/bin/env python3
"""Convert upstream Practical-RIFE (v4.25 / v4.26 / v4.x) flownet.pkl to Tela .safetensors.

Outputs weights in standard PyTorch layout with format="tela_rife_v1" metadata so the
runtime loader can auto-detect block counts, channel widths, PReLU vs LeakyReLU,
beta scaling, and scale pyramid without hardcoding checkpoint versions.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any


DTYPE_SIZES: dict[str, int] = {
    "F64": 8,
    "I64": 8,
    "F32": 4,
    "I32": 4,
    "F16": 2,
    "BF16": 2,
}

# Expected key patterns after stripping optional "module." DDP prefix.
_BLOCK_CONV0_RE = re.compile(r"^block(\d+)\.conv0\.([01])\.0\.(weight|bias)$")
_BLOCK_PRELU_RE = re.compile(r"^block(\d+)\.conv0\.([01])\.1\.weight$")
_BLOCK_RES_CONV_RE = re.compile(r"^block(\d+)\.convblock\.(\d+)\.conv\.(weight|bias)$")
_BLOCK_RES_BETA_RE = re.compile(r"^block(\d+)\.convblock\.(\d+)\.beta$")
_BLOCK_LAST_RE = re.compile(r"^block(\d+)\.lastconv\.0\.(weight|bias)$")


def _torch_dtype_map(torch: Any) -> dict[Any, str]:
    return {
        torch.float64: "F64",
        torch.float32: "F32",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
    }


def _tensor_bytes(tensor: Any) -> bytes:
    if sys.byteorder != "little":
        raise RuntimeError("convert_rife.py requires a little-endian host")
    t = tensor.detach().cpu().contiguous()
    nbytes = t.numel() * t.element_size()
    if nbytes == 0:
        return b""
    return ctypes.string_at(t.data_ptr(), nbytes)


def _float_to_f16_bytes(raw: bytes, src_dtype: str) -> bytes:
    if src_dtype == "F16":
        return raw
    if src_dtype == "F32":
        count = len(raw) // 4
        vals = struct.unpack(f"<{count}f", raw)
        return struct.pack(f"<{count}e", *vals)
    if src_dtype == "F64":
        count = len(raw) // 8
        vals = struct.unpack(f"<{count}d", raw)
        return struct.pack(f"<{count}e", *vals)
    if src_dtype == "BF16":
        count = len(raw) // 2
        u16s = struct.unpack(f"<{count}H", raw)
        f32s = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16s]
        return struct.pack(f"<{count}e", *f32s)
    raise ValueError(f"unsupported dtype conversion {src_dtype} -> F16")


def _float_to_f32_bytes(raw: bytes, src_dtype: str) -> bytes:
    if src_dtype == "F32":
        return raw
    if src_dtype == "F16":
        count = len(raw) // 2
        vals = struct.unpack(f"<{count}e", raw)
        return struct.pack(f"<{count}f", *vals)
    if src_dtype == "F64":
        count = len(raw) // 8
        vals = struct.unpack(f"<{count}d", raw)
        return struct.pack(f"<{count}f", *vals)
    if src_dtype == "BF16":
        count = len(raw) // 2
        u16s = struct.unpack(f"<{count}H", raw)
        return b"".join(struct.pack("<I", u << 16) for u in u16s)
    raise ValueError(f"unsupported dtype conversion {src_dtype} -> F32")


def _cast_tensor(dtype: str, raw: bytes, target_dtype: str) -> tuple[str, bytes]:
    if target_dtype == "F16":
        return "F16", _float_to_f16_bytes(raw, dtype)
    if target_dtype == "F32":
        return "F32", _float_to_f32_bytes(raw, dtype)
    raise ValueError(f"unsupported target dtype: {target_dtype!r}")


def strip_module_prefix(name: str) -> str:
    return name[7:] if name.startswith("module.") else name


def validate_and_inspect_state(
    raw_tensors: dict[str, tuple[str, list[int], bytes]],
    arch_version: str = "",
    mask_mode: str = "replace",
) -> tuple[dict[str, tuple[str, list[int], bytes]], dict[str, str]]:
    """Strip DDP prefix, validate Practical-RIFE IFNet_HDv3 structure, and build metadata."""
    if mask_mode not in ("replace", "accum"):
        raise ValueError(f"mask_mode must be 'replace' or 'accum', got {mask_mode!r}")

    normalized: dict[str, tuple[str, list[int], bytes]] = {}
    for raw_name, val in raw_tensors.items():
        name = strip_module_prefix(raw_name)
        if name in normalized:
            raise ValueError(f"duplicate tensor key after stripping 'module.': {name!r}")
        normalized[name] = val

    # Validate Head encoder keys and shapes.
    for idx, expected_shape in (
        (0, (16, 3, 3, 3)),
        (1, (16, 16, 3, 3)),
        (2, (16, 16, 3, 3)),
        (3, (16, 4, 4, 4)),
    ):
        w_key = f"encode.cnn{idx}.weight"
        b_key = f"encode.cnn{idx}.bias"
        if w_key not in normalized or b_key not in normalized:
            raise ValueError(f"missing required Head encoder tensor: {w_key} / {b_key}")
        w_shape = tuple(normalized[w_key][1])
        b_shape = tuple(normalized[b_key][1])
        exp_b = (expected_shape[1],) if idx == 3 else (expected_shape[0],)
        if w_shape != expected_shape:
            raise ValueError(f"{w_key}: expected shape {list(expected_shape)}, got {list(w_shape)}")
        if b_shape != exp_b:
            raise ValueError(f"{b_key}: expected shape {list(exp_b)}, got {list(b_shape)}")

    # Discover IFBlocks contiguously (block0 .. block{B-1}).
    block_ids: set[int] = set()
    resconv_indices: dict[int, set[int]] = {}
    has_beta = False
    has_prelu = False
    recognized: set[str] = {
        f"encode.cnn{i}.{sfx}" for i in range(4) for sfx in ("weight", "bias")
    }

    for name in normalized:
        if m := _BLOCK_CONV0_RE.match(name):
            block_ids.add(int(m.group(1)))
            recognized.add(name)
        elif m := _BLOCK_PRELU_RE.match(name):
            block_ids.add(int(m.group(1)))
            has_prelu = True
            recognized.add(name)
        elif m := _BLOCK_RES_CONV_RE.match(name):
            b = int(m.group(1))
            r = int(m.group(2))
            block_ids.add(b)
            resconv_indices.setdefault(b, set()).add(r)
            recognized.add(name)
        elif m := _BLOCK_RES_BETA_RE.match(name):
            b = int(m.group(1))
            r = int(m.group(2))
            block_ids.add(b)
            resconv_indices.setdefault(b, set()).add(r)
            has_beta = True
            recognized.add(name)
        elif m := _BLOCK_LAST_RE.match(name):
            block_ids.add(int(m.group(1)))
            recognized.add(name)

    unknown = sorted(set(normalized.keys()) - recognized)
    if unknown:
        raise ValueError(f"unrecognized RIFE checkpoint keys (first 5): {unknown[:5]}")
    if not block_ids:
        raise ValueError("checkpoint contains no block<i>.* tensors")

    num_blocks = len(block_ids)
    expected_ids = set(range(num_blocks))
    if block_ids != expected_ids:
        raise ValueError(f"IFBlock indices must be contiguous 0..{num_blocks - 1}, got {sorted(block_ids)}")
    if num_blocks not in (4, 5):
        raise ValueError(f"unsupported IFBlock count {num_blocks} (expected 4 or 5)")

    channels: list[int] = []
    in_planes: list[int] = []
    resconv_counts: list[int] = []
    for b in range(num_blocks):
        c0_w = normalized.get(f"block{b}.conv0.0.0.weight")
        c0_b = normalized.get(f"block{b}.conv0.0.0.bias")
        c1_w = normalized.get(f"block{b}.conv0.1.0.weight")
        c1_b = normalized.get(f"block{b}.conv0.1.0.bias")
        last_w = normalized.get(f"block{b}.lastconv.0.weight")
        last_b = normalized.get(f"block{b}.lastconv.0.bias")
        if None in (c0_w, c0_b, c1_w, c1_b, last_w, last_b):
            raise ValueError(f"block{b}: missing required conv0 or lastconv tensors")

        assert c0_w is not None and c0_b is not None and c1_w is not None and c1_b is not None
        assert last_w is not None and last_b is not None
        if len(c0_w[1]) != 4 or c0_w[1][2:] != [3, 3]:
            raise ValueError(f"block{b}.conv0.0.0.weight: expected 3x3 4D conv, got {c0_w[1]}")
        if len(c1_w[1]) != 4 or c1_w[1][2:] != [3, 3]:
            raise ValueError(f"block{b}.conv0.1.0.weight: expected 3x3 4D conv, got {c1_w[1]}")

        in_ch = c0_w[1][1]
        mid_ch = c0_w[1][0]
        c_ch = c1_w[1][0]
        if c1_w[1][1] != mid_ch or c0_b[1] != [mid_ch] or c1_b[1] != [c_ch]:
            raise ValueError(f"block{b}.conv0: inconsistent intermediate channels")
        if last_w[1] != [c_ch, 52, 4, 4] or last_b[1] != [52]:
            raise ValueError(
                f"block{b}.lastconv.0: expected weight [{c_ch}, 52, 4, 4] and bias [52], "
                f"got {last_w[1]} / {last_b[1]}"
            )
        if b == 0 and in_ch != 15:
            raise ValueError(f"block0: expected 15 input channels (3+3+4+4+1), got {in_ch}")
        if b > 0 and in_ch != 28:
            raise ValueError(f"block{b}: expected 28 input channels (3+3+4+4+1+1+8+4), got {in_ch}")

        if has_prelu:
            for s in (0, 1):
                pk = f"block{b}.conv0.{s}.1.weight"
                exp_p = mid_ch if s == 0 else c_ch
                if pk not in normalized or normalized[pk][1] != [exp_p]:
                    raise ValueError(f"{pk}: expected PReLU weight [{exp_p}]")

        r_ids = resconv_indices.get(b, set())
        if not r_ids or r_ids != set(range(len(r_ids))):
            raise ValueError(f"block{b}: ResConv indices must be contiguous starting at 0, got {sorted(r_ids)}")
        for r in range(len(r_ids)):
            rw = normalized.get(f"block{b}.convblock.{r}.conv.weight")
            rb = normalized.get(f"block{b}.convblock.{r}.conv.bias")
            if rw is None or rb is None:
                raise ValueError(f"block{b}.convblock.{r}: missing conv weight/bias")
            if rw[1] != [c_ch, c_ch, 3, 3] or rb[1] != [c_ch]:
                raise ValueError(f"block{b}.convblock.{r}: expected [{c_ch}, {c_ch}, 3, 3] / [{c_ch}]")
            if has_beta:
                beta_key = f"block{b}.convblock.{r}.beta"
                if beta_key not in normalized or normalized[beta_key][1] != [1, c_ch, 1, 1]:
                    raise ValueError(f"{beta_key}: expected shape [1, {c_ch}, 1, 1]")

        channels.append(c_ch)
        in_planes.append(in_ch)
        resconv_counts.append(len(r_ids))

    scale_list = [16, 8, 4, 2, 1] if num_blocks == 5 else [8, 4, 2, 1]
    pad_multiple = 64
    meta = {
        "format": "tela_rife_v1",
        "arch_version": arch_version or ("4.25+" if num_blocks == 5 else "4.x"),
        "num_blocks": str(num_blocks),
        "pad_multiple": str(pad_multiple),
        "channels": ",".join(str(c) for c in channels),
        "in_planes": ",".join(str(p) for p in in_planes),
        "resconv_counts": ",".join(str(r) for r in resconv_counts),
        "scale_list": ",".join(str(s) for s in scale_list),
        "has_beta": "1" if has_beta else "0",
        "has_prelu": "1" if has_prelu else "0",
        "mask_mode": mask_mode,
    }
    return normalized, meta


def convert_state_dict(
    raw_tensors: dict[str, tuple[str, list[int], bytes]],
    weight_dtype: str = "F16",
    arch_version: str = "",
    mask_mode: str = "replace",
) -> tuple[dict[str, tuple[str, list[int], bytes]], dict[str, str]]:
    """Validate and convert state dict tensors (weights to F16/F32; bias/beta/prelu kept F32)."""
    if weight_dtype not in ("F16", "F32"):
        raise ValueError(f"unsupported weight_dtype {weight_dtype!r} (expected F16 or F32)")
    validated, meta = validate_and_inspect_state(raw_tensors, arch_version=arch_version, mask_mode=mask_mode)
    out: dict[str, tuple[str, list[int], bytes]] = {}
    for name, (dtype, shape, raw) in validated.items():
        keep_f32 = name.endswith(".bias") or name.endswith(".beta") or ".1.weight" in name
        target = "F32" if keep_f32 else weight_dtype
        new_dtype, new_raw = _cast_tensor(dtype, raw, target)
        expected = DTYPE_SIZES[new_dtype]
        for d in shape:
            expected *= d
        if len(new_raw) != expected:
            raise ValueError(f"{name}: converted byte length {len(new_raw)} != expected {expected}")
        out[name] = (new_dtype, list(shape), new_raw)
    meta["weight_dtype"] = weight_dtype
    return out, meta


def _load_pkl_state_dict(pkl_path: Path) -> dict[str, tuple[str, list[int], bytes]]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to load .pkl/.pth checkpoints (install torch)") from exc

    try:
        obj = torch.load(pkl_path, map_location="cpu", weights_only=True)
    except Exception:
        # Upstream Practical-RIFE flownet.pkl archives sometimes require standard pickle unpickling.
        obj = torch.load(pkl_path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise ValueError(f"{pkl_path}: expected dict checkpoint, got {type(obj).__name__}")
    for wrapper_key in ("state_dict", "model", "net"):
        if wrapper_key in obj and isinstance(obj[wrapper_key], dict):
            obj = obj[wrapper_key]
            break

    dtype_map = _torch_dtype_map(torch)
    out: dict[str, tuple[str, list[int], bytes]] = {}
    for name, val in obj.items():
        if not isinstance(name, str) or not isinstance(val, torch.Tensor):
            raise ValueError(f"{pkl_path}: non-tensor entry {name!r} ({type(val).__name__})")
        st_dtype = dtype_map.get(val.dtype)
        if st_dtype is None:
            raise ValueError(f"{pkl_path}: unsupported dtype {val.dtype} for tensor {name!r}")
        shape = [int(d) for d in val.shape]
        raw = _tensor_bytes(val)
        out[name] = (st_dtype, shape, raw)
    if not out:
        raise ValueError(f"{pkl_path}: checkpoint contains zero tensors")
    return out


def _read_safetensors_hashes(st_path: Path) -> tuple[dict[str, tuple[str, list[int], str]], dict[str, str]]:
    file_size = st_path.stat().st_size
    if file_size < 8:
        raise ValueError(f"{st_path}: truncated safetensors file")
    with open(st_path, "rb") as fp:
        (hdr_len,) = struct.unpack("<Q", fp.read(8))
        if hdr_len > file_size - 8:
            raise ValueError(f"{st_path}: header length exceeds file size")
        header = json.loads(fp.read(hdr_len).decode("utf-8"))
        meta = header.pop("__metadata__", {})
        data_base = 8 + hdr_len
        data_size = file_size - data_base
        result: dict[str, tuple[str, list[int], str]] = {}
        for name, entry in header.items():
            begin, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
            if begin < 0 or begin > end or end > data_size:
                raise ValueError(f"{st_path}: invalid data_offsets for {name!r}")
            fp.seek(data_base + begin)
            h = hashlib.sha256()
            rem = end - begin
            while rem > 0:
                chunk = fp.read(min(rem, 4 * 1024 * 1024))
                if not chunk:
                    raise ValueError(f"{st_path}: unexpected EOF reading {name!r}")
                h.update(chunk)
                rem -= len(chunk)
            result[name] = (entry["dtype"], [int(d) for d in entry["shape"]], h.hexdigest())
    return result, meta


def write_safetensors_atomic(
    dst_path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str],
) -> None:
    ordered = sorted(tensors.items(), key=lambda kv: (-DTYPE_SIZES[kv[1][0]], kv[0]))
    header: dict[str, Any] = {"__metadata__": dict(metadata)}
    offset = 0
    digests: dict[str, str] = {}
    for name, (dtype, shape, raw) in ordered:
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        digests[name] = hashlib.sha256(raw).hexdigest()
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f"{dst_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as fp:
            fp.write(struct.pack("<Q", len(hdr_bytes)))
            fp.write(hdr_bytes)
            for _, (_, _, raw) in ordered:
                if raw:
                    fp.write(raw)
            fp.flush()
            os.fsync(fp.fileno())
        actual, actual_meta = _read_safetensors_hashes(tmp_path)
        if set(actual.keys()) != set(tensors.keys()):
            raise ValueError("safetensors readback key mismatch")
        if actual_meta != metadata:
            raise ValueError("safetensors readback metadata mismatch")
        for name, (dtype, shape, _) in tensors.items():
            a_dtype, a_shape, a_hash = actual[name]
            if a_dtype != dtype or a_shape != shape or a_hash != digests[name]:
                raise ValueError(f"safetensors readback mismatch for tensor {name!r}")
        os.replace(tmp_path, dst_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert Practical-RIFE flownet.pkl to Tela .safetensors")
    parser.add_argument("--in", dest="src", required=True, type=Path, help="Input flownet.pkl / .pth checkpoint")
    parser.add_argument("-o", "--out", dest="dst", required=True, type=Path, help="Output .safetensors path")
    parser.add_argument("--dtype", choices=("f16", "f32"), default="f16", help="Weight storage dtype (default: f16)")
    parser.add_argument("--arch-version", default="", help="Optional metadata label (e.g. 4.26, 4.25)")
    parser.add_argument(
        "--mask-mode",
        choices=("replace", "accum"),
        default="replace",
        help="Block mask update rule: 'replace' (v4.25/v4.26 default) or 'accum' (legacy v4.x)",
    )
    args = parser.parse_args(argv)

    raw_state = _load_pkl_state_dict(args.src)
    weight_dtype = "F16" if args.dtype == "f16" else "F32"
    tensors, meta = convert_state_dict(
        raw_state,
        weight_dtype=weight_dtype,
        arch_version=args.arch_version,
        mask_mode=args.mask_mode,
    )
    write_safetensors_atomic(args.dst, tensors, meta)
    print(
        f"converted {args.src} -> {args.dst} "
        f"(blocks={meta['num_blocks']}, channels={meta['channels']}, "
        f"weight_dtype={weight_dtype}, tensors={len(tensors)}, bytes={args.dst.stat().st_size})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
