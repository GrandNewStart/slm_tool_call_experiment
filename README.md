# SLM tool-calling: a 3-way ablation

This is the experiment repository for an empirical software-engineering study. The question is how to keep tool schemas from bloating the context of small open-weight language models (3–14B parameters, Q4_K_M quantization, 8–16 GB GPUs), and how to make their tool calls more reliable.

The study compares three architectures:

- **A, Monolithic.** One prompt holds the full JSON schemas of all tools.
- **B, Router + stateless full-schema validator.** A router sees only compact schema lines and drafts a call. A validator then checks it against the full schemas of all tools. The validator's prefix is cached in its own KV slot.
- **C, Router + lazy-loaded validator.** The validator sees only the full schema of the drafted tool plus its top-k neighbors (k ∈ {0, 2}). If the router abstains, the validator instead sees the top-m tools retrieved by BM25.

`CONTEXT.md` has the study specification: research questions, exact prompts and the output contract. `DATASET.md` explains how the cases are built.

## Setup

```bash
uv sync                          # Python 3.11+, all deps pinned in uv.lock
scripts/fetch_sources.sh         # upstream schema sources at pinned commits -> data/raw/ (gitignored)
uv run python scripts/import_schemas.py   # -> data/catalog/pool.jsonl
uv run python scripts/build_catalog.py    # -> data/catalog/catalog.jsonl, PROVENANCE.md
uv run python scripts/generate_cases.py   # -> data/cases/cases_v1.jsonl (+ manifest, audit sheet)
uv run pytest                    # 95 tests, including a mock-backend end-to-end run
```

You need [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` on `PATH`, built with CUDA for the real runs. The exact build is recorded in each run's `run_meta.json`.

## Running

```bash
# One model, all arms. Starts its own llama-server (2 slots, --cache-ram 0) and records
# the GGUF sha256, the server build and the VRAM buffers.
uv run python scripts/run_matrix.py --gguf models/<file>.gguf --model <id>
uv run python scripts/run_matrix.py --gguf ... --model <id> --limit 5     # pilot: 5 cases per task type

# Score, aggregate and plot
uv run python -m slmtools.eval_harness results/raw --cases data/cases/cases_v1.jsonl --out results
uv run python -m slmtools.analysis.figures results/scored_episodes.csv --out paper_assets

# RQ3 extras, against a running server
uv run python scripts/token_report.py --url http://127.0.0.1:8080 --model <id>
uv run python scripts/bench_ttft.py   --url http://127.0.0.1:8080 --model <id>
```

Runs can be resumed. Each episode is keyed by a hash of the case, arm, model, quantization, seed, and a fingerprint of the prompts and dataset.

## Layout

```
configs/        matrix.yaml (N, density, T, arms, decoding), models.yaml, hardware.yaml, singletons.yaml
prompts/        the exact system prompts (a test checks they match CONTEXT.md verbatim)
data/specs/     hand-written anchor requests and filler turns
data/catalog/   normalized catalog + provenance;  data/cases/  generated cases (versioned, hashed)
src/slmtools/   catalog/ dataset/ backend/ arms/ telemetry/ analysis/, runner.py, eval_harness.py
scripts/        fetch / build / generate / run / bench
```

## Design decisions

- **Last-turn scoring.** Earlier turns use gold assistant calls plus tool results, so T is a controlled variable and errors don't cascade.
- **The validator always runs.** In Arms B and C it runs even when the router abstains. In that case the router emits a `task` description, and the validator searches all schemas (B) or the top-m retrieved schemas (C). The skip-validator variant is computed afterwards from the logged router output.
- **No grammar-constrained decoding**, so `invalid_json` stays measurable. Output parsing is strict or lenient, and the mode is logged per episode.
- **Prefix reuse only within a slot.** Slot 0 runs the agent or router, slot 1 the validator. llama.cpp's host-RAM prompt cache is turned off, so cold and warm TTFT are controlled.
- **VRAM accounting.** VRAM comes from llama.cpp's own allocation log (model, KV and compute buffers), with NVML or `nvidia-smi` sampling as a cross-check. This also works under WSL2.

## Status

- [x] Catalog, dataset v1 (1,800 cases), arms, runner, evaluation, analysis, and tests
- [x] Live smoke test on llama.cpp b12977 (Metal) checked slot pinning, cache accounting, slot erase and buffer parsing
- [x] Models pinned in `configs/models.yaml`: Ministral 3 (3B/8B/14B), Qwen3.5 (4B/9B), Gemma 4 12B, all Q4_K_M with sha256
- [x] GPU workstation set up (RTX 5060 Ti 16 GB, Windows, llama.cpp b13409 CUDA 13.5); 95 tests pass there
- [ ] Pilot run and difficulty calibration
- [ ] Hand audit of `audit_v1.csv`
- [ ] BFCL external-validity slice (`src/slmtools/external/bfcl.py`)
- [ ] Full runs on the 16 GB and 8 GB budgets

## Browsing results

```bash
uv run python scripts/browse_results.py      # then open http://127.0.0.1:8765
```

A local web interface (standard library only) over everything in `results/`:
- **Summary:** exact match per model × arm, broken down by task type, N, density or T. Click a cell to list its episodes.
- **Episodes:** filter by any factor, label or text, and open an episode to see the conversation, gold call, router and validator outputs, candidates, timings and toolbox.
- **Contrast:** find cases where one arm is right and another wrong.
- **Case:** compare all arms on one case side by side.
- **Runs:** model hashes, llama.cpp build and server settings.

Runs that used the same case file are grouped into one dataset. `results/` is gitignored; copy run folders from the workstation, then restart the browser to load them.
