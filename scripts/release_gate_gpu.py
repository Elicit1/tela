#!/usr/bin/env python3
"""Tier-3 Pairwise Canonical-Scene Real-Weights Pre-Tag GPU Gate for Tela."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import compare_latents as cl  # noqa: E402

SCHEMA_VERSION = 1

DEFAULT_RATCHET_POLICY: dict[str, float] = {
    "max_dit_ratio": 1.08, "max_total_ratio": 1.10, "max_vram_leak_mb": 0.0, "max_orphans": 0, "max_heap_parks": 0,
}

CASE_ALLOWED_WARN_PREFIXES: dict[str, tuple[str, ...]] = {
    "C1_h3_tight_12g_streaming": ("cuda_graph=OFF(streamed_blocks)", "heap_parks=", "text_evictions="),
}

_H3_REF2VA_BASE: tuple[str, ...] = (
    "--quant", "dit=int8", "--quant", "text=int8", "--size", "0.92mp", "--frames", "73", "--audio", "forced",
    "--spark", "on", "--knots", "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0",
)
_H3_IMAGE_BASE: tuple[str, ...] = (
    "--quant", "dit=w4a8", "--quant", "text=int8", "--lora", "none", "--image-vae", "auto",
    "--spark", "on", "--size", "3552x4736", "--frames", "1", "--audio", "none", "--strict-fastpath", "on",
)

CASE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "A1_h3_ref2va_crush_int8", "tiers": ("quick", "release"), "scene": "Scene 1 · 2 · crush (Ref2VA, seed 1489)",
        "required_slots": ("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"), "optional_slots": ("pika_lora",),
        "compare_mode": "tight", "save_request": True,
        "args": ("--checkpoint", "{h3_ckpt}", *_H3_REF2VA_BASE, "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489", "--strict-fastpath", "on"),
        "opt_args": (("pika_lora", ("--lora", "{pika_lora}:1.0")),),
    },
    {
        "id": "A2_h3_ref2va_nightcar_int8", "tiers": ("release",), "scene": "Scene 2 · 3 · Night Car (Ref2VA, seed 1490)",
        "required_slots": ("h3_ckpt", "dama_sheet", "guide_nightcar", "prompt_02_nightcar"), "optional_slots": ("pika_lora",),
        "compare_mode": "tight", "save_request": True,
        "args": ("--checkpoint", "{h3_ckpt}", *_H3_REF2VA_BASE, "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_nightcar}", "--prompt", "@{prompt_02_nightcar}", "--seed", "1490", "--strict-fastpath", "on"),
        "opt_args": (("pika_lora", ("--lora", "{pika_lora}:1.0")),),
    },
    {
        "id": "A3_h3_ugc_cara_quant_parity", "tiers": ("quick", "release"), "scene": "Scene 4 · Cara Bed Whisper (INT8 vs quantized DiT parity, seed 42)",
        "required_slots": ("h3_ckpt", "h3_ckpt_quant", "cara_face", "prompt_04_cara"), "optional_slots": ("pika_lora", "realism_lora"),
        "compare_mode": "quant", "save_request": True, "quant_pair": True,
        "args": ("--checkpoint", "{h3_ckpt}", "--quant", "dit=int8", "--quant", "text=int8", "--ref", "{cara_face}", "--ref-tokens", "full", "--prompt", "@{prompt_04_cara}", "--size", "736x1312", "--frames", "73", "--audio", "generate", "--seed", "42", "--strict-fastpath", "on"),
        "opt_args": (("pika_lora", ("--lora", "{pika_lora}:1.0:branch")), ("realism_lora", ("--lora", "{realism_lora}:1.0:branch"))),
    },
    {
        "id": "B1_h3_image_diner_16mp", "tiers": ("quick", "release"), "scene": "H3-Image 1 · ig_01_diner_cara (16.82 MP W4A8, seed 101)",
        "required_slots": ("h3_image_ckpt", "cara_face", "prompt_05_diner"), "optional_slots": (),
        "compare_mode": "tight", "save_request": True,
        "args": ("--checkpoint", "{h3_image_ckpt}", *_H3_IMAGE_BASE, "--ref", "{cara_face}:640x768", "--prompt", "@{prompt_05_diner}", "--seed", "101"),
        "opt_args": (),
    },
    {
        "id": "B2_h3_image_t2i_16mp", "tiers": ("release",), "scene": "H3-Image 5 · ig_03_golden_hallway_t2i (16.82 MP W4A8 T2I, seed 303)",
        "required_slots": ("h3_image_ckpt", "prompt_09_hallway_t2i"), "optional_slots": (),
        "compare_mode": "tight", "save_request": True,
        "args": ("--checkpoint", "{h3_image_ckpt}", *_H3_IMAGE_BASE, "--prompt", "@{prompt_09_hallway_t2i}", "--seed", "303"),
        "opt_args": (),
    },
    {
        "id": "C1_h3_tight_12g_streaming", "tiers": ("release",), "scene": "Scene 1 · 2 · crush under --vram-budget 12gb streaming",
        "required_slots": ("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"), "optional_slots": ("pika_lora",),
        "compare_mode": "tight", "save_request": False,
        "args": ("--checkpoint", "{h3_ckpt}", *_H3_REF2VA_BASE, "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489", "--vram-budget", "12gb", "--strict-fastpath", "off"),
        "opt_args": (("pika_lora", ("--lora", "{pika_lora}:1.0")),),
    },
    {
        "id": "D1_ideogram4_decode_off", "tiers": ("release",), "scene": "Ideogram 4.6 --decode=off latent parity (1024x1024, seed 101)",
        "required_slots": ("ideogram4_ckpt", "prompt_09_hallway_t2i"), "optional_slots": ("ideogram4_vae", "ideogram4_text_encoder"),
        "compare_mode": "tight", "save_request": False,
        "args": ("--checkpoint", "{ideogram4_ckpt}", "--prompt", "@{prompt_09_hallway_t2i}", "--size", "1024x1024", "--seed", "101"),
        "opt_args": (("ideogram4_vae", ("--vae", "{ideogram4_vae}")), ("ideogram4_text_encoder", ("--text-encoder", "{ideogram4_text_encoder}"))),
    },
    {
        "id": "E1_mem_leak_and_request_replay", "tiers": ("quick", "release"), "scene": "profile_mem 0 MiB VRAM leak + --request replay latent parity",
        "required_slots": ("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"), "optional_slots": ("pika_lora",),
        "compare_mode": "tight", "save_request": True, "replay_mem_check": True,
        "args": ("--checkpoint", "{h3_ckpt}", *_H3_REF2VA_BASE, "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489", "--strict-fastpath", "on"),
        "opt_args": (("pika_lora", ("--lora", "{pika_lora}:1.0")),),
    },
)

PERF_KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")


def _strip_suffix_float(raw: str, suffix: str) -> float | None:
    try:
        return float(raw[: -len(suffix)] if suffix and raw.endswith(suffix) else raw)
    except ValueError:
        return None


def discover_tela_bin() -> Path | None:
    for rel in ("native/build/sm89/tela", "native/build/sm120/tela", "native/build/sm86/tela", "native/build/dev/tela", "native/build/release/tela", "build/tela"):
        if (cand := ROOT / rel).is_file():
            return cand
    found = shutil.which("tela")
    return Path(found) if found else None


def parse_perf_lines(stderr_text: str) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    warns: list[str] = []
    for raw_line in stderr_text.splitlines():
        line = raw_line.strip()
        if "[tela:perf:warn]" in line:
            if body := line.partition("[tela:perf:warn]")[2].strip():
                warns.append(body)
            continue
        if "[tela:perf]" not in line:
            continue
        fields = dict(PERF_KV_RE.findall(line.partition("[tela:perf]")[2]))
        streamed, total_blocks = 0, 0
        if "/" in fields.get("streamed_blocks", ""):
            s_part, t_part = fields["streamed_blocks"].split("/", 1)
            if s_part.isdigit() and t_part.isdigit():
                streamed, total_blocks = int(s_part), int(t_part)
        records.append({
            "qkv_chunk": fields.get("qkv_chunk", "N/A"), "quant_norm": fields.get("quant_norm", "N/A"),
            "attn_gate": fields.get("attn_gate", "N/A"), "swiglu_quant": fields.get("swiglu_quant", "N/A"),
            "mlp_gate": fields.get("mlp_gate", "N/A"), "cuda_graph": fields.get("cuda_graph", "N/A"),
            "text_evictions": int(fields["text_evictions"]) if fields.get("text_evictions", "").isdigit() else 0,
            "heap_parks": int(fields["heap_parks"]) if fields.get("heap_parks", "").isdigit() else 0,
            "streamed_blocks": streamed, "total_blocks": total_blocks,
            "enc_s": _strip_suffix_float(fields.get("enc", ""), "s") or 0.0,
            "dit_s": _strip_suffix_float(fields.get("dit", ""), "s") or 0.0,
            "vae_s": _strip_suffix_float(fields.get("vae", ""), "s") or 0.0,
            "total_s": _strip_suffix_float(fields.get("total", ""), "s") or 0.0,
            "vram_plan": fields.get("vram_plan", ""),
        })
    return {"records": records, "perf_warns": warns}


def filter_unexpected_perf_warns(warns: list[str], allowed_prefixes: tuple[str, ...] = ()) -> list[str]:
    return [
        item
        for raw in warns
        for part in str(raw).split(";")
        if (item := part.strip()) and not any(item.startswith(pfx) for pfx in allowed_prefixes)
    ]


def evaluate_case_floors(case_id: str, metrics: dict[str, Any], policy: dict[str, float] | None = None) -> list[str]:
    pol = {**DEFAULT_RATCHET_POLICY, **(policy or {})}
    if metrics.get("status") == "ERROR":
        return [f"{case_id}: execution error: {metrics.get('error', 'unknown')}"]
    failures: list[str] = []
    allowed_prefixes = CASE_ALLOWED_WARN_PREFIXES.get(case_id, ())
    if unexpected := filter_unexpected_perf_warns(metrics.get("perf_warns") or [], allowed_prefixes):
        failures.append(f"{case_id}: unexpected [tela:perf:warn]: {unexpected}")
    if "heap_parks" in metrics and not any(p.startswith("heap_parks=") for p in allowed_prefixes):
        if int(metrics["heap_parks"]) > int(pol["max_heap_parks"]):
            failures.append(f"{case_id}: heap_parks={int(metrics['heap_parks'])} > {int(pol['max_heap_parks'])}")
    for key in ("latent_compare", "request_compare", "quant_compare"):
        if metrics.get(key) is not None and not bool(metrics[key].get("passed")):
            failures.append(f"{case_id}: {key} failed: {metrics[key].get('failures', [])}")
    if metrics.get("vram_leak_mb") is not None and float(metrics["vram_leak_mb"]) > float(pol["max_vram_leak_mb"]):
        failures.append(f"{case_id}: vram_leak_mb={float(metrics['vram_leak_mb']):.2f} > {float(pol['max_vram_leak_mb']):.2f}")
    if metrics.get("orphan_count") is not None and int(metrics["orphan_count"]) > int(pol["max_orphans"]):
        failures.append(f"{case_id}: orphan_count={int(metrics['orphan_count'])} > {int(pol['max_orphans'])}")
    if metrics.get("oom_killed"):
        failures.append(f"{case_id}: cgroup OOM kill detected")
    return failures


def _compare_golden_pair(cid: str, label: str, base_p: str | None, cur_p: str | None, mode: str) -> tuple[dict[str, Any] | None, str | None]:
    if not base_p:
        return None, None
    if not Path(base_p).is_file():
        return None, f"{cid}: baseline {label} missing on disk: {base_p}"
    if not cur_p or not Path(cur_p).is_file():
        return None, f"{cid}: current {label} missing on disk: {cur_p}"
    rep = cl.compare_files(Path(base_p), Path(cur_p), mode=mode)
    return rep, (None if rep["passed"] else f"{cid}: golden {label} drift vs baseline ({mode}): {rep['failures']}")


def compare_against_baseline(
    current_cases: dict[str, dict[str, Any]], baseline_doc: dict[str, Any], policy_override: dict[str, float] | None = None
) -> list[str]:
    if int(baseline_doc.get("schema_version") or 0) != SCHEMA_VERSION:
        return [f"baseline schema_version={baseline_doc.get('schema_version')!r} != {SCHEMA_VERSION}"]
    if baseline_doc.get("dry_run"):
        return ["baseline JSON was produced by --dry-run (refusing non-measured baseline)"]
    base_cases = baseline_doc.get("cases")
    if not isinstance(base_cases, dict) or not base_cases:
        return ["baseline JSON missing non-empty 'cases' object"]

    pol = {**DEFAULT_RATCHET_POLICY, **(baseline_doc.get("ratchet_policy") or {}), **(policy_override or {})}
    failures: list[str] = []
    for cid, b in base_cases.items():
        if cid not in current_cases:
            failures.append(f"{cid}: present in baseline but missing from current run")
            continue
        cur = current_cases[cid]
        if cur.get("status") == "SKIPPED":
            failures.append(f"{cid}: present in baseline but skipped in current run")
            continue
        for metric, ratio_key in (("dit_s", "max_dit_ratio"), ("total_s", "max_total_ratio")):
            if metric in b and float(b[metric]) > 0.0:
                base_v, cur_v = float(b[metric]), float(cur.get(metric) or 0.0)
                if cur_v > (limit := base_v * float(pol[ratio_key])):
                    failures.append(f"{cid}: {metric}={cur_v:.3f}s > {pol[ratio_key]:.2f}x baseline ({base_v:.3f}s, max={limit:.3f}s)")
        if "streamed_blocks" in b and cur.get("streamed_blocks") is not None and int(cur["streamed_blocks"]) > int(b["streamed_blocks"]):
            failures.append(f"{cid}: streamed_blocks={int(cur['streamed_blocks'])} > baseline {int(b['streamed_blocks'])}")
        mode = str(cur.get("compare_mode") or b.get("compare_mode") or "tight")
        for label, field, cmp_mode in (("latent", "latent_path", mode), ("request", "request_path", "tight")):
            rep, err = _compare_golden_pair(cid, label, b.get(field), cur.get(field), cmp_mode)
            if rep is not None:
                cur[f"baseline_{label}_compare"] = rep
            if err:
                failures.append(err)
    return failures


def load_and_resolve_manifest(manifest_path: Path) -> dict[str, Path]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    slots = raw.get("assets", raw.get("models", raw)) if isinstance(raw, dict) else {}
    if not isinstance(slots, dict):
        raise ValueError("manifest JSON must be an object mapping slot -> path")
    return {str(k): Path(os.path.expanduser(os.path.expandvars(v.strip()))) for k, v in slots.items() if isinstance(v, str) and v.strip()}


def select_cases(tier: str, filter_ids: list[str] | None = None) -> list[dict[str, Any]]:
    wanted = {c.strip() for c in (filter_ids or []) if c.strip()}
    return [s for s in CASE_SPECS if (wanted and s["id"] in wanted) or (not wanted and tier in s["tiers"])]


def validate_manifest_for_cases(
    manifest: dict[str, Path], cases: list[dict[str, Any]], *, tier: str, allow_missing: bool, check_exists: bool = True
) -> tuple[list[dict[str, Any]], dict[str, str], list[str]]:
    if tier == "release" and allow_missing:
        return [], {}, ["--allow-missing is forbidden with --tier release (must fail closed)"]
    runnable, skipped, errors = [], {}, []
    for spec in cases:
        missing = [
            f"{slot} ({'not in manifest' if slot not in manifest else f'missing path: {manifest[slot]}'})"
            for slot in spec["required_slots"]
            if slot not in manifest or (check_exists and not manifest[slot].exists())
        ]
        if missing:
            reason = "missing required assets: " + ", ".join(missing)
            if allow_missing and tier == "quick":
                skipped[spec["id"]] = reason
            else:
                errors.append(f"{spec['id']}: {reason}")
        else:
            runnable.append(spec)
    return runnable, skipped, errors


def build_case_commands(spec: dict[str, Any], manifest: dict[str, Path], tela_bin: Path, work_dir: Path) -> dict[str, Any]:
    cid = spec["id"]
    fmt = {k: str(v) for k, v in manifest.items()}
    models_args = ["--models", str(manifest["models_dir"])] if "models_dir" in manifest else []
    out_lat = work_dir / f"{cid}_latent.safetensors"
    out_req = work_dir / f"{cid}_request.safetensors" if spec.get("save_request") else None
    opt_resolved = [tok.format(**fmt) for slot, tpl in spec.get("opt_args", ()) if slot in manifest for tok in tpl]

    cmd = [str(tela_bin), "render", *models_args, *(tok.format(**fmt) for tok in spec["args"]), *opt_resolved, "--decode=off", "-o", str(out_lat)]
    if out_req is not None:
        cmd.extend(["--save-request", str(out_req)])
    plan: dict[str, Any] = {"commands": [cmd], "latent_path": out_lat, "request_path": out_req}

    if spec.get("quant_pair"):
        q_lat = work_dir / f"{cid}_quant_latent.safetensors"
        q_ckpt = manifest["h3_ckpt_quant"]
        dit_q = "nvfp4" if "nvfp4" in q_ckpt.name.lower() else "w4a8"
        plan["commands"].append([
            str(tela_bin), "render", *models_args, "--checkpoint", str(q_ckpt),
            "--quant", f"dit={dit_q}", "--quant", "text=int8", "--request", str(out_req),
            *opt_resolved, "--strict-fastpath", "on", "-o", str(q_lat),
        ])
        plan["quant_latent_path"] = q_lat

    if spec.get("replay_mem_check"):
        r_lat = work_dir / f"{cid}_replay_latent.safetensors"
        mem_json = work_dir / f"{cid}_profile_mem.json"
        plan["commands"].append([
            sys.executable, str(ROOT / "scripts/profile_mem.py"), "--max-vram-leak-mb", "0",
            "--forbid-nonzero", "--forbid-oom", "--forbid-orphans", "--json", str(mem_json), "--",
            str(tela_bin), "render", *models_args, "--checkpoint", str(manifest["h3_ckpt"]),
            "--quant", "dit=int8", "--spark", "on", *opt_resolved, "--strict-fastpath", "on",
            "--request", str(out_req), "-o", str(r_lat),
        ])
        plan["replay_latent_path"] = r_lat
        plan["profile_mem_json"] = mem_json
    return plan


def run_case(
    spec: dict[str, Any], manifest: dict[str, Path], tela_bin: Path, work_dir: Path, *, dry_run: bool, timeout_s: float = 900.0
) -> dict[str, Any]:
    plan = build_case_commands(spec, manifest, tela_bin, work_dir)
    base: dict[str, Any] = {
        "id": spec["id"], "scene": spec["scene"], "compare_mode": spec["compare_mode"],
        "commands": plan["commands"], "latent_path": str(plan["latent_path"]),
        "request_path": str(plan["request_path"]) if plan.get("request_path") else None,
    }
    if dry_run:
        return {**base, "status": "DRY_RUN"}

    all_warns: list[str] = []
    last_perf: dict[str, Any] = {}
    for cmd in plan["commands"]:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            return {**base, "status": "ERROR", "error": f"command failed to launch: {exc}"}
        parsed = parse_perf_lines(proc.stderr)
        all_warns.extend(parsed["perf_warns"])
        if parsed["records"]:
            last_perf = parsed["records"][-1]
        if proc.returncode != 0:
            return {**base, "status": "ERROR", "perf_warns": all_warns, "error": f"rc={proc.returncode}: {(proc.stderr or proc.stdout).strip()[-400:]}"}

    base.update(last_perf)
    base["perf_warns"] = all_warns
    for key, label in (("latent_path", "latent output"), ("request_path", "saved request"), ("profile_mem_json", "profile_mem JSON"), ("replay_latent_path", "replay latent"), ("quant_latent_path", "quantized candidate latent")):
        if plan.get(key) and not Path(plan[key]).is_file():
            return {**base, "status": "ERROR", "error": f"expected {label} missing: {plan[key]}"}

    if pm_path := plan.get("profile_mem_json"):
        runs = json.loads(Path(pm_path).read_text(encoding="utf-8")).get("runs") or []
        if not runs:
            return {**base, "status": "ERROR", "error": f"profile_mem JSON has no recorded runs: {pm_path}"}
        r0 = runs[-1]
        base.update({"vram_leak_mb": r0.get("vram_leak_mb"), "peak_vram_mb": r0.get("peak_vram_mb"), "orphan_count": r0.get("orphan_count", 0), "oom_killed": bool(r0.get("oom_killed", False))})
    if r_lat := plan.get("replay_latent_path"):
        base["latent_compare"] = cl.compare_files(Path(plan["latent_path"]), Path(r_lat), mode=spec["compare_mode"], explicit_tensors=["video"])
    if q_lat := plan.get("quant_latent_path"):
        base["quant_compare"] = cl.compare_files(Path(plan["latent_path"]), Path(q_lat), mode="quant", explicit_tensors=["video"])
    return {**base, "status": "PASS"}


def _git_rev() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except OSError:
        return "unknown"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tier-3 Pairwise Canonical-Scene GPU Release Gate for Tela.")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--bin", "--tela-bin", dest="tela_bin", type=Path, default=None)
    p.add_argument("--tier", choices=("quick", "release"), default="quick")
    p.add_argument("--case", action="append", default=None)
    p.add_argument("--work-dir", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--record-baseline", type=Path, default=None)
    p.add_argument("--compare-baseline", type=Path, default=None)
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--timeout-s", type=float, default=900.0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.record_baseline and args.dry_run:
        print("release_gate_gpu: error: --record-baseline cannot be used with --dry-run", file=sys.stderr)
        return 2
    if args.record_baseline and args.work_dir is None:
        print("release_gate_gpu: error: --record-baseline requires a persistent --work-dir", file=sys.stderr)
        return 2
    try:
        manifest = load_and_resolve_manifest(args.manifest)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"release_gate_gpu: error loading manifest: {exc}", file=sys.stderr)
        return 2

    selected = select_cases(args.tier, args.case)
    if not selected:
        print("release_gate_gpu: error: no matching cases selected", file=sys.stderr)
        return 2
    runnable, skipped, manifest_errors = validate_manifest_for_cases(manifest, selected, tier=args.tier, allow_missing=args.allow_missing, check_exists=not args.dry_run)
    if manifest_errors:
        for err in manifest_errors:
            print(f"release_gate_gpu: manifest error: {err}", file=sys.stderr)
        return 2

    tela_bin = args.tela_bin or discover_tela_bin()
    if tela_bin is None:
        if args.dry_run:
            tela_bin = Path("tela")
        else:
            print("release_gate_gpu: error: tela binary not found (pass --bin <path>)", file=sys.stderr)
            return 2
    elif not args.dry_run and not tela_bin.is_file():
        print(f"release_gate_gpu: error: tela binary not found: {tela_bin}", file=sys.stderr)
        return 2

    tmp_ctx = tempfile.TemporaryDirectory(prefix="tela_release_gate_") if args.work_dir is None else None
    work_dir = args.work_dir if args.work_dir is not None else Path(tmp_ctx.name)  # type: ignore[union-attr]
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        cases_out: dict[str, dict[str, Any]] = {cid: {"id": cid, "status": "SKIPPED", "reason": reason} for cid, reason in skipped.items()}
        failures: list[str] = []
        for spec in runnable:
            res = run_case(spec, manifest, tela_bin, work_dir, dry_run=args.dry_run, timeout_s=args.timeout_s)
            if not args.dry_run and (case_fails := evaluate_case_floors(spec["id"], res)):
                res = {**res, "status": "FAIL", "failures": case_fails}
                failures.extend(case_fails)
            cases_out[spec["id"]] = res

        if args.compare_baseline is not None and not args.dry_run:
            try:
                base_doc = json.loads(args.compare_baseline.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                print(f"release_gate_gpu: error reading baseline: {exc}", file=sys.stderr)
                return 2
            failures.extend(compare_against_baseline(cases_out, base_doc))

        receipt = {
            "schema_version": SCHEMA_VERSION, "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "git_rev": _git_rev(), "tier": args.tier, "dry_run": bool(args.dry_run),
            "ratchet_policy": DEFAULT_RATCHET_POLICY, "passed": not failures, "cases": cases_out, "failures": failures,
        }
        for cid, res in cases_out.items():
            print(f"[release_gate_gpu] {cid:<32} status={res['status']}")
            if args.dry_run:
                for cmd in res.get("commands") or ():
                    print(f"    $ {' '.join(cmd)}")
        if failures:
            print("[release_gate_gpu] FAILURES:\n" + "\n".join(f"  - {m}" for m in failures))
        for out_path in (args.json_out, args.record_baseline):
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
                tmp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp, out_path)
        return 0 if not failures else 1
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
