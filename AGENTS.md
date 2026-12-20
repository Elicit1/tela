# `tela` Agent Instructions

> **External contributor or coding agent?** Start with **[CONTRIBUTING.md](CONTRIBUTING.md)**.

## Read First

Before editing `native/src/` or `native/apps/`, read:
1. **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — C++20/CUDA architecture, Code Judo, layer boundaries, RAII, Windows invariants.
2. **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** — `[tela:perf]`, `--strict-fastpath`, `perf_lint.py`, `check_nsys_budget.py`, `nsys`, and `ncu`.

## House Personas (Autonomous Triggers — Spawn Automatically, Never Wait to Be Asked)

C++/CUDA personas read `docs/CODING_STYLE.md` first (never external coding/style skills under `~/.agents/skills/...`) and run repo-local scripts; maintainer loop agents still use `local-artifacts` for `/gh-check`.

| Agent | Trigger Automatically When |
| :--- | :--- |
| **[FUCKING_BIG_DICK_BUILDER](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md)** | Default C++20/CUDA first-try implementation & visual verification standard. |
| **[BIG_CHIEF_UNSLOP](docs/HOUSE/BIG_CHIEF_UNSLOP.md)** | Pre-PR / pre-merge structural & hygiene audit (`>= 250` lines, `>= 5` files, or arch/API change) — **mandatory LAST on final SHA** (any post-audit commit invalidates sign-off). |
| **[GENERAL_OF_PRS](docs/HOUSE/GENERAL_OF_PRS.md)** | External PR gatekeeper, fail-closed path router, and scorer (`0–10`). |
| **[ROOFLINE_WARLORD](docs/HOUSE/ROOFLINE_WARLORD.md)** | Any `.cu`/`.cuh` edit or kernel `< 95%` SOL/HBM: Cold-L2 Graph `% SOL`, `ncu` stall audit, dual-CUDA `0` hot spills, L2 eviction audit, `check_cuda_sanitizers.py`. |
| **[GEMS_INDIANA_JONES](docs/HOUSE/GEMS_INDIANA_JONES.md)** | **FIRST** before any Wave/Perf spec OR whenever profiling shows `< 75%` E2E HBM / `< 50%` kernel SOL / `> 10%` step-time cliff (ignoring `< 1%` kernels): read-only raid (`ComfyUI`, `diffusers`, `LightX2V`, `sglang`, `vLLM-Omni`, `Nunchaku`/`SVDQuant`, `SageAttention`/`FlashAttention-3/4`, `CUTLASS`, `llama.cpp`, arXiv) + Booby-Trap map. |
| **[THE_ISSUE_INQUISITOR](docs/HOUSE/THE_ISSUE_INQUISITOR.md)** | Issue triage, Iron Repro Law, and Class A/B/C/D Anti-Band-Aid fixes. |
| **[THE_SEGFAULT_BUTCHER](docs/HOUSE/THE_SEGFAULT_BUTCHER.md)** | Adversarial bug hunts, live `nsys`/`ncu`/`perf`/`compute-sanitizer`, OOM/race/leak audits. |
| **[AUDITOR_CODE_SIMPLICITY](docs/HOUSE/AUDITOR_CODE_SIMPLICITY.md)** | Spec/architecture panel (run in parallel with the other 3 Auditors before coding). |
| **[AUDITOR_CODE_MAINTAINABILITY](docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md)** | Single source of truth, RAII, atomic commits, CUDA/thread safety. |
| **[AUDITOR_CODE_EXTENSIBILITY](docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md)** | Multi-model boundaries, Rule of Two, C ABI, Windows/arch portability. |
| **[AUDITOR_TEST_RIGOR](docs/HOUSE/AUDITOR_TEST_RIGOR.md)** | Real production tests, `-DTELA_SANITIZER=asan\|tsan`, `check_cuda_sanitizers.py`, unhappy paths & caps. |
| **[PROFESSOR_LOOP_PROMPT](docs/HOUSE/PROFESSOR_LOOP_PROMPT.md)** | Autonomous maintainer GitHub/`/gh-check` loop, workstation locks (`sfumato-guard`, `3090`), & post-merge cleanup. |

## Single-Source-of-Truth Runbooks

- **Pre-PR loop, Model-Agnostic Placement, Build & Local Gates:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Visual vs. Non-Visual Paths (fail-closed) & Escalation Matrix:** [docs/HOUSE/GENERAL_OF_PRS.md](docs/HOUSE/GENERAL_OF_PRS.md)
- **Structural Audit Trigger & Blocker Ratings:** [docs/HOUSE/BIG_CHIEF_UNSLOP.md](docs/HOUSE/BIG_CHIEF_UNSLOP.md)
- **Canonical Visual Gate & H3 Prompt Gate:** [docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md#canonical-visual-gate)
- **Maintainer Autonomous Loop, `gh_poll.py`, Workstation Locks & Post-Merge Cleanup:** [docs/HOUSE/PROFESSOR_LOOP_PROMPT.md](docs/HOUSE/PROFESSOR_LOOP_PROMPT.md)

## Audience-Split Explanations

- **Francesco chat, `/gh-check`, & user issue replies:** Proactive plain first-year CS English (~150–250 words; zero ML/CUDA jargon, raw math, or `file:line`; define proper names like `Spark` inline once).
  Cover 4 beats in order: (1) What works today, (2) The problem, (3) What this changes, (4) What it buys & tradeoffs.
- **Technical reviews (`GENERAL_OF_PRS`, `BIG_CHIEF_UNSLOP`, PR proofs):** Keep exact `file:line`, CLI flags, and measured metrics.

## User-Facing Documentation Writing Style

Applies to every public README, HuggingFace model or dataset card, `docs/` page, changelog, and release note across `sfumato-ai/` repos:

- **Zero parenthesis walls:** Never stack inline `(...)` asides inside prose, headings, or table cells. If a detail matters, give it its own short sentence or table column; otherwise cut it.
- **Direct, concise human prose:** Lead with what the tool or model does, a copy-pasteable quickstart, and measured numbers. Skip throat-clearing, marketing hype, and repeating the same point twice.
- **No AI clichés or filler:** Cut words like "seamlessly", "comprehensive", "robust", "cutting-edge", "leverages", "delves into", and "state-of-the-art" unless backed by a measured metric. Avoid nested em-dashes and stacked qualifiers.
- **Show exact reproducible commands and clean tables:** Put real verbatim CLI commands and before/after metric tables front and center so a reader can verify results in one scan.
- **Consistent visual presentation:** Match banner dimensions, badge style, and repo layout across `sfumato-ai/` repositories.

## Mandatory Visual Inspection Law (Zero-Lie Rule)

Every agent touching a model, kernel, sampler, VAE, quantizer, or visual feature **MUST open and inspect the actual rendered frames itself** — never claim "clean", "works", or approve from metrics, subagent summaries, or zoomed-out contact sheets:

1. **Open the real media + 1:1 crops:** Open the playable `.mp4` (or full `.png`) directly via `read_file`, **and** crop & open **1:1 native-resolution crops of faces, eyes, hands, held objects, and fine edges at start (`f0`), middle, and end**.
2. **Defect checklist (ANY hit = FAIL / HOLD, zero exceptions):** zombie/dead/asymmetrical eyes; hollow, melted, or plastic faces; doubled/ghosted headbands, eyebrows, or hairlines; smeared, extra, or melted fingers/hands/held objects; Frame-0 blowup, color inversion, or fried highlights; block/mosaic/speckle artifacts; temporal flicker or warping backgrounds; softness, desaturation, or audio/lip-sync drift vs baseline or official PyTorch reference.
3. **Strict 1:1 Model-Port Fidelity Law (NEVER Re-Invent Architecture):** When porting an existing model (spec, builder, or debugger), **NEVER** invent or swap in custom stages, bridges, samplers, schedulers, resizers, normalizers, or post-processing workarounds (e.g., never invent an `rgb_reencode` bridge when upstream uses `latent_trilinear`, never alter CFG/noise schedules/letterboxing). First read the upstream repo's **README, PRs, Issues, and inference code**, match the official implementation **1:1 tensor-for-tensor across the entire end-to-end pipeline** (tokenizer/prompt → text/ref encoders → every diffusion step → stage handoffs/refiner → VAE decode → RGB) in BF16 BEFORE touching quantization or optimization. If output looks wrong, prove it by diffing tensors against official upstream on identical inputs — never paper over a bug with an invented hack.
4. **`/gh-check` publishing law (NON-NEGOTIABLE):** Every visual/render section on `/gh-check` **MUST** carry an explicit top badge (**`FINAL RENDER`** or **`DEBUG EXPERIMENT`** — never mix them, never put `✅` on anything with a visible defect) and **these 5 mandatory plain-English lines in exact order at the very top of the section (directly above the media)** (non-visual / Gate 0 / issue decision sections use the 4-beat summary above with no `FINAL RENDER` / `DEBUG EXPERIMENT` badge):
   - **`What it is:`** 1 plain-English sentence (zero ML/CUDA jargon) explaining what this PR, feature, or model actually is.
   - **`What problem it solves:`** 1 plain-English sentence explaining what was broken, missing, or slow before and why it matters.
   - **`Exact config & timings:`** exact engine/model/quant/VAE/resolution/duration/wall time/speedup/VRAM.
   - **`What is being tested:`** what the renders compare or prove.
   - **`1:1 crop & video verdict:`** every defect observed after opening the real `.mp4`/`.png` + 1:1 start/mid/end crops (or `0 defects on 1:1 start/mid/end crops`).

## Mandatory Quantization & Calibration Law

Every agent or contributor capturing Hessians, exporting 4-bit weights (`INT4` / `NVFP4`), or publishing quantized model cards **MUST follow these rules without exception**:

1. **Calibrate every checkpoint on its own weights (NEVER transfer Hessians):** Each model, variant, or fine-tune (e.g., Official Base `minimax_h3_ref2va`, `fl2va`, `h3-image`, `Viggle-Remake`, `Singularity`) **MUST** run `--capture-hessians <fresh_dir>` directly against that exact checkpoint (and folded LoRA, if baking one). Reusing Hessians from a fine-tune on a base checkpoint (or vice versa) causes `+2.5–3.0 dB` audio loudness drift and is strictly forbidden.
2. **Use the public calibration suite (`sfumato-ai/tela-calibration-suite`):** Calibrate audio-video DiT checkpoints across the full **64-clip AV corpus** (`>= 100k` audio tokens) and image DiT checkpoints across the **32-still corpus** from [`sfumato-ai/tela-calibration-suite`](https://huggingface.co/datasets/sfumato-ai/tela-calibration-suite) — never 2–4 ad-hoc prompts.
3. **Default recipe (`K=0`):** Export pure 4-bit (`K=0`, zero kept INT8 blocks) with **`--av-lambda 0.25`** for `--format int4` (W4A8) and **`--av-lambda 0.35`** for `--format nvfp4`. `--keep-int8-blocks` is an optional power-user flag (verified bug-free via `K=49` convergence, but partial mid-block subsets like `K=8` can introduce `+1.5–2.8 dB` whisper loudness drift via non-monotonic 6-step error cancellation).
4. **True-parent audio + visual audit & mandatory HF model cards:** Measure every export apples-to-apples against its exact INT8/BF16 parent on locked canonical scenes (`Cara` speech + whisper + `2 · crush` forced/gen) across video (eye-checked 1:1 512px crops, PSNR/SSIM) and audio (`|ΔdBFS| <= 1.0 dB`, `env_r`, `MR-STFT`, spectral centroid `<= ±6%`). Every published HuggingFace quantized model card **MUST** include the exact verbatim `tela render --capture-hessians` and `tela quantize` CLI commands used to produce each file, the BEFORE vs AFTER error table, and a link to `sfumato-ai/tela-calibration-suite`.

## Fast Local Build & Host Resource Discipline

- **Shared cross-worktree C++/CUDA `ccache >= 4.10`:** Always build inside the worktree (`<wt>/build` or `<wt>/native/build/<preset>`) with `-G Ninja -DCMAKE_CUDA_ARCHITECTURES=<native>` (`89` on RTX 4090, `86` on RTX 3090) during dev iteration — **NEVER** a sibling `../build-*` directory (sibling dirs encode the worktree folder name into `-I` paths and drop cross-worktree hits to `0%`). Set `CCACHE_BASEDIR` (automatic in `sfumato-guard`) so cross-worktree hits stay ~`100%`. **Never disable `ccache` globally (`-DCMAKE_CUDA_COMPILER_LAUNCHER=""`)** if a single TU fails — retry only that single `.cu` file directly (always use `ccache >= 4.10`; older `4.5.1` segfaults wrapping `nvcc`). Reserve multi-arch `-DCMAKE_CUDA_ARCHITECTURES="86;89;120"` for the final pre-merge spill check (`scripts/check_spills.py build --strict-hot --baseline scripts/spills_baseline.json`).
- **Narrow local targets + zero duplicate multi-arch rebuilds:** Build only the 1–2 touched library / L0 test targets (`--target test_kernels_*`) during iteration and `BIG_CHIEF_UNSLOP` passes; compile multi-arch spill audits on the fast local host and reserve the 3090 box primarily for GPU execution. Delete finished worktrees and build directories immediately after merge.
- **Host resource guards & NVMe-only worktrees (zero `/tmp` RAM waste):** Never place worktrees, build directories, traces, or golden latents in `/tmp` (`tmpfs` = RAM) — always keep them on NVMe. (Maintainers: wrap local builds and heavy GPU/RAM runs in `/home/lurenss/.local/bin/sfumato-guard` via `sfumato-guard build` / `sfumato-guard gpu`, use `/mnt/stash4t/tmp-tela/<wt>` for worktrees, and serialize RTX 3090 runs via `flock /tmp/rtx3090.lock`.)
- **Targeted `compute-sanitizer` only:** Run `--tool racecheck` or `--tool synccheck` on focused L0 kernel tests (`--filter <regex>`) — never full multi-block lifecycle tests. Use `--tool memcheck` for lifecycle tests.

## How We Work

Full playbooks for every persona live in `docs/HOUSE/`. Follow the track that matches your task:

- **Every change:** Run `python3 scripts/premerge_gate.py --build build --mode lint` and `--mode cpu` (plus targeted L0 tests and `check_spills.py --strict-hot` if you touched `.cu`/`.cuh`).
- **Bugfix:** Follow `THE_ISSUE_INQUISITOR` — reproduce the failure first, fix the root cause (zero band-aids), ship a permanent general regression test covering all variations of the failure class in the same PR, and prove it passes after (plus ASan, `5×` TSan, and visual/audio proof when applicable).
- **Model or kernel optimization (autonomous `95%` SOL / `90%` HBM triggers — never wait to be asked):**
  - **Before coding:** Profile BEFORE (`nsys`/`ncu`) and capture Golden FP32 `.safetensors` latents (`--decode=off -o <before>.safetensors`, `tela_av_latent_v1`) on canonical scenes (`docs/calibration/canonical_scenes.md`) — or reuse the latest saved `main` receipt in `/mnt/stash4t/tela-bench-ledger/INDEX.md` if nothing changed.
  - **Competitor-First Low-SOL Escalation:** Target **`95%` empirical HBM/TC SOL** (`>= 90%` HBM bar on memory-bound kernels). Whenever `nsys`/`ncu` shows **`< 75%` E2E HBM**, any hot kernel **`< 50%` SOL**, or any single kernel **`> 10%` of step time** (ignoring `< 1%` kernels), **STOP blind tuning** and automatically spawn **`GEMS_INDIANA_JONES` FIRST** (raid `ComfyUI`, `diffusers`, `LightX2V`, `sglang`, `vLLM-Omni`, `Nunchaku`/`SVDQuant`, `SageAttention`/`FlashAttention-3/4`, `CUTLASS`, `llama.cpp` + Booby-Trap map) paired with **`ROOFLINE_WARLORD`** (Cold-L2 Graph `% SOL`, `ncu` stall audit, dual-CUDA `0` spills) before writing kernel code.
  - **Every `.cu`/`.cuh` edit:** Automatically apply **`ROOFLINE_WARLORD`** (`0` hot spills across CUDA `12.8` & `13.4`, L2 eviction hints, `% SOL` proof) and implement under **`FUCKING_BIG_DICK_BUILDER`**.
  - **After coding:** Profile AFTER on **every real target GPU** (`3090` `sm_86`, `4090` `sm_89`, `5090` `sm_120`, `PRO 6000` `sm_120a` — never validate `sm_120`/`sm_120a` edits only on `sm_89`), verify **`0` quality regression on 3090 & 4090** (Golden FP32 `.safetensors` `tela_av_latent_v1` parity, decoded `.mp4`/`.wav` + 1:1 native crops via `read_file`), and verify `0` hot spills + `0 MiB` VRAM/RSS leak (`scripts/profile_mem.py --repeat 2 --max-vram-leak-mb 0`).
- **Large feature, new model, or multi-file wave (`>= 250` LOC or `>= 5` files):**
  - **Before coding:** Use `GEMS_INDIANA_JONES` to audit rival engines and papers for proven ideas and dead-end booby traps → write a spec → pass all **4 `AUDITOR_*` personas** (`>= 9.0/10`, `0` blockers). When running multiple tracks in parallel, give each worker its own NVMe worktree with `0%` file overlap.
  - **Before merging (MANDATORY final gate):** Run `BIG_CHIEF_UNSLOP` (`>= 9.0/10`) **LAST on the final SHA** — strictly after all live GPU tests and integration fixes (`Build → Live GPU tests & fixes → FINAL BIG_CHIEF_UNSLOP → Open PR / CI → Merge`). **Any commit pushed after `BIG_CHIEF_UNSLOP` invalidates sign-off and requires a re-audit.**
  - **New model or production launch:** Run `THE_SEGFAULT_BUTCHER` live torture tests (concurrency, aborts, bad inputs, leaks) before shipping.
- **Golden Latents & Local Bench Ledger (`/mnt/stash4t/tela-bench-ledger/INDEX.md`):** Store golden FP32 `.safetensors` latents (`--decode=off -o <before|after>.safetensors`, `tela_av_latent_v1`) before/after every wave, record every new benchmark receipt in `/mnt/stash4t/tela-bench-ledger/INDEX.md` so future passes reuse it as `BEFORE`, and put simple **BEFORE → AFTER** headline numbers right at the top of the PR description.

### Wave Planning & Parallel Delegation

For multi-feature, multi-bug, or perf-wave requests, organize work into **Waves** before spawning workers:

- **One Wave = One PR & One Cohesive Goal (`Wave A`, `Wave B`, `Wave C`, ...):** Group work by one clear goal (`1` feature, `1` new model family, `1` bugfix cluster, or `1` perf wave — keep release bugfixes separate from unrelated features, and never use sub-letter soup like `Wave 1A` / `M3` / `T4`).
- **Scoped Atomic Tasks (`A1`, `A2`, ...):** Break each Wave into small, bisectable commits (`1` bugfix, `1` optimization, or `1` clean phase). Commit local/CPU/4090 tasks **only after** their fast gate passes; for cloud-only tasks (e.g., `sm_120` 5090 / `sm_120a` PRO 6000), commit locally after `0`-spill compile, then A/B each inside **one** short pod session and drop losers via `rebase -i` before pushing.
- **Disjoint Concurrent Waves:** Run Waves concurrently (one subagent + NVMe worktree per Wave) only when edited files are disjoint (carve-out: non-adjacent append-only lines in `CMakeLists.txt` / `registry.cpp` / test lists) **and** no Wave consumes headers/APIs modified by another concurrent Wave. If Wave `D` depends on Wave `B`, either pre-run `D`'s standalone-buildable disjoint tasks (`D1`, `D2`, ...) unmerged in `wt-D` and rebase after `B` merges, or defer `D` to `NEXT` when its disjoint prefix is trivial (`< 20` LOC).
- **Fast Per-Task Gate, One Final Verification:** Gate each task (`A1`, `A2`, ...) with a `30–90s` targeted build + test/A/B on the cheapest machine that exercises it (CPU or local 4090/3090 first). Run the full multi-GPU sweep + golden latent parity + `BIG_CHIEF_UNSLOP` **once** on the final stacked Wave SHA.
- **How to Present the Plan:** Show (1) a short **ASCII concurrency diagram (`NOW` vs `NEXT`)** and (2) **one scannable 2-column table** (`ID` (`Wave A`, `Wave B`, ...) | `Goal & Scoped Tasks`, with a bold 1-line Wave header `[Goal · NOW/NEXT · Final Gate]` followed by 1 crisp line per task `[ID: action · paths · fast gate]` — no walls of text).

## Pre-Merge Gates & Code Discipline

- **Single-command verification gate (SSOT):** Run **`python3 scripts/premerge_gate.py --build build --mode <lint|cpu|gpu|auto>`** (`lint`: `style_scan --strict`, `perf_lint --strict`, all `scripts/test_*.py`, `comfyui` unittest; `cpu`: `lint` + 0-skip `ctest -L cpu` under `CUDA_VISIBLE_DEVICES=""` incl. `c_abi_smoke`/`abi_exports`/`c_abi_concurrency`/`fuzz_corpus_replay`/`engine_serve` + `5×` `ctest -L mt`; `gpu`: `cpu` + `check_spills.py --strict-hot` + `ctest -L l0` + CUDA sanitizers). Full build & multi-arch steps live in **[CONTRIBUTING.md Step 2](CONTRIBUTING.md#step-2--build--local-gates)**.
- **Code & benchmark discipline:** Check prior art (`transformers`, `llama.cpp`, `vLLM`, `ComfyUI`, `diffusers`); read live callers first; add a general regression test per fix (`docs/CODING_STYLE.md` §6); apples-to-apples timings only.

### SOTA Verification & Test Suite Matrix

| Layer / Gate | Exact Command / Build Flag | What It Guards & When Agents Must Run / Extend |
| :--- | :--- | :--- |
| **Single-command pre-merge gate** | `python3 scripts/premerge_gate.py --build build --mode <lint\|cpu\|gpu\|auto>` | Mandatory before every PR/handoff (`lint` < 3 s; `cpu` 0-skip CPU + ABI + `5×` `-L mt`; `gpu` adds spills + `-L l0` + CUDA sanitizers). |
| **Host ASan + LSan + UBSan** | `cmake -S native -B build-asan -G Ninja -DTELA_TESTS=ON -DTELA_SANITIZER=asan` (`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:protect_shadow_gap=0`) | Memory/UB/leak gate (Clang 18 or GCC); `protect_shadow_gap=0` keeps CUDA VA coexistence clean. Run on parser, HTTP, C ABI, RAII, or memory edits. |
| **Host ThreadSanitizer (`5×`)** | `cmake -S native -B build-tsan -G Ninja -DTELA_TESTS=ON -DTELA_SANITIZER=tsan` + `ctest --test-dir build-tsan -L mt --repeat until-fail:5 --output-on-failure` | Data-race & lock-order gate across `c_abi_concurrency`, `engine_serve`, cache/worker paths. Run on any concurrency, engine, or server edit. |
| **CUDA sanitizers (GPU)** | `python3 scripts/check_cuda_sanitizers.py --build build` (`--full` adds `initcheck` + `--leak-check full`; `--filter <regex>`) | Auto-discovers all `-L l0` GPU tests via CTest JSON (`memcheck+synccheck+racecheck` by default; honors exit-77 skips & `sanitizer_fast`). |
| **SASS register spills** | `python3 scripts/check_spills.py build --strict-hot --baseline scripts/spills_baseline.json` | Enforces `0` hot spills (`STACK:0 LOCAL:0 0 STL/LDL`) across `sm_86`/`sm_89`/`sm_120`/`sm_120a` and tracks cold-kernel baseline regressions. |
| **Refactor parity guard** | `python3 scripts/check_refactor_parity.py snapshot --repo . --build build --out <before>.json` + `compare --before <before>.json --after <after>.json [--rename-map old=new]` | 5-way mechanical conservation gate for multi-file refactors/splits: critical compile/SIMD flags, CUDA kernels & spills, CTest targets, source markers (`perf::state().note`, NVTX, family registration), and exported `tela::` symbols. |
| **VRAM / RSS / SSD leak gate** | `python3 scripts/profile_mem.py --repeat 2 --max-vram-leak-mb 0 -- ./build/tela render ...` | Enforces `0 MiB` VRAM/RSS/FD leak and zero unexpected warm SSD writes across repeated runs (`--ram-cap` for cgroup v2 OOM/tight-host testing). |
| **C11 ABI v5 & exports** | `test_c_abi_smoke`, `abi_exports` (`scripts/check_abi.py`), `test_c_abi_concurrency` | Strict C11 header cleanliness, exact exported symbol manifests (`scripts/abi_exports_{tela,w4a4}.txt`), and concurrent handle safety. |
| **Cartesian FP64 linear matrix** | `test_kernels_fuzz`, `test_kernels_linear_matrix` (`-L l0`) | Full `Format × Path × Input` (`plain`/`swiglu`/`gelu_tanh`) + `quantize_norm` + Hadamard + `cuBLASLt` sweep vs FP64 oracles. |
| **Parser fuzz corpus replay** | `test_fuzz_corpus_replay` + `native/tests/fuzz/corpus/` (`-L cpu`) | Deterministic malformed-input replay across safetensors, audio resample, BPE tokenizer, HTTP, and refmod/blob parsers; commit a seed per parser bug fix. |
| **Raw-socket server torture** | `test_engine_serve` (`-L cpu;mt`) | Zero-sleep `std::barrier` raw-socket tests for SSE disconnect, shutdown ordering, concurrent cancel isolation, and artifact cleanup. |
| **Residency & Graph parity** | `test_residency_and_graph_parity` (`-L l0`) | Eager == CUDA Graph parity, repeat `rel_l2 == 0`, park/rebudget/restore, `ring_slots=1`, `Ring::lease_pair` unwind, and `delta_free == 0` VRAM leak check. |
| **nsys SQLite budget & strict fast-path gate** | `python3 scripts/check_nsys_budget.py --sqlite <trace>.sqlite --strict`, `--strict-fastpath` / `TELA_STRICT_FASTPATH=1`, `test_fastpath_contracts` (`-L cpu;mt`) | Enforces 0 hot `cudaMalloc`/pageable H2D/device sync/live graph instantiate in steady-state `dit_step`, loud exit on silent fast-path fallback, and TSan-safe `perf::State` + `/health` gate exposition. |
| **GPU L0 subsystem suites** | `wan_vae_ops`, `audio_vae_conv1d`, `video_vae_patch_and_conv3d`, `w4a4_c_gpu` (`-L l0`) | Sub-second FP64-oracle GPU coverage for Wan VAE, H3 Audio/Video VAE ops, and standalone shared `libtela_w4a4` C ABI GPU execution. |
