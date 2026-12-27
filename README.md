# Should a small model see every tool schema?

This is the experiment package for an empirical software-engineering study of **schema-splitting designs for tool calling with small open-weight models** (3–14B parameters, Q4_K_M, consumer GPUs with 8–16 GB). It contains the benchmark, the three designs, the diagnostic arms, the runner, the scorer and the analysis that produce every number in the paper.

## Research questions

- **RQ1 (conditions):** How do the designs compare on exact match, tool selection and schema compliance, and how does that change with tool count *N*, distractor density, conversation length *T*, task type and model size?
- **RQ2 (crossover):** Is there a tool count N\* above which a split design overtakes the monolithic one?
- **RQ3 (failure anatomy):** Where does a split pipeline lose accuracy: routing on compact schemas, the validator's search after a router abstention, or the validator's lack of history?
- **RQ4 (cost):** What do the designs cost in latency, prompt tokens and VRAM?

## Designs

| Arm | What the model sees |
|---|---|
| **A**, monolithic | One prompt with the full JSON schemas of all *N* tools and the conversation. |
| **B**, router + stateless full-schema validator | A router sees one compact line per tool (`name(required*, optional) \| intent`) and drafts a call. A validator sees the full schemas of all tools (a static, prefix-cached block), the last user turn and the draft. |
| **C**, router + lazy-loaded validator | Same router. The validator sees the full schemas of only the drafted tool and its *k*=2 nearest neighbours (BM25). If the router abstains, it sees the top-3 tools retrieved for the router's `task` summary. |

Diagnostic arms change exactly one thing relative to B or C (RQ3):

| Arm | Change |
|---|---|
| `B_v0` | Original (pre-dev-tuning) validator prompt. |
| `B_hist`, `C_hist` | The validator also receives the conversation history. `C_hist` is a post-hoc arm and is Holm-corrected as a separate family. |
| `B_oracle`, `C_oracle` | The router's decision is forced to the gold one by a prefilled reply; it still drafts the arguments. |
| skip (computed afterwards) | The router's abstention is final; no validator search. Derived from logged router outputs. |

Thinking mode is off for all models (see the paper for the rationale). `C_k0` and `C_k2_v0` were run on the development set only.

`CONTEXT.md` is the study specification (research questions, exact prompts, output contract, analysis plan). `DATASET.md` describes how the catalog, toolboxes and cases are built. `AUDIT.md` describes the dataset audit.

## Benchmark

- **Tool catalog:** 287 tools from BFCL v4 multi-turn API classes, τ-bench airline/retail and the GitHub MCP server (pinned commits, schemas unmodified apart from dialect normalization): 18 families of related tools (232 tools) and 55 hand-picked distinct-topic singletons. Provenance is in `data/catalog/PROVENANCE.md`.
- **Factors:** *N* ∈ {10, 25, 50} (nested toolboxes), distractor density ∈ {low, high}, *T* ∈ {1, 5, 15} user turns, and four task types (single, near-miss, argument repair, abstention). Only the last turn is scored; earlier turns are gold.
- **Development set:** 25 anchors, 600 cases. Used for difficulty calibration and prompt selection, so its numbers are not reported as results.
- **Test set:** 72 new anchors written under frozen rules, gold tools disjoint from the development set, 1,728 cases (`data/cases/cases_vtest_r1.jsonl`, sha256 in its manifest). Run once.
- **Audit:** a 32-item stratified sample of the test set, audited blind by one annotator (`audit/test/RESULT.md`). Two defects were found; the 30 affected cases were corrected and re-run. The original set (`cases_vtest.jsonl`) is kept as a robustness check.

## Setup

```bash
uv sync                                   # Python 3.11+, dependencies pinned in uv.lock
uv run pytest                             # 110 tests, including a mock-backend end-to-end run
```

You need [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` (the paper used build b13409 with CUDA). Models are pinned to a Hugging Face revision and a file sha256 in `configs/models.yaml`:

```bash
uv run python scripts/download_models.py             # all six models, sha256-verified
uv run python scripts/download_models.py --id qwen3.5-4b
```

Models: Ministral3-3B, Qwen3.5-4B (small); Ministral3-8B, Qwen3.5-9B (medium); Gemma4-12B, Ministral3-14B (upper).

## Rebuilding the dataset (optional)

The generated case files are committed. To rebuild them from the upstream sources:

```bash
scripts/fetch_sources.sh                  # upstream schema sources at pinned commits -> data/raw/ (gitignored)
uv run python scripts/import_schemas.py   # -> data/catalog/pool.jsonl (681 tools)
uv run python scripts/build_catalog.py    # -> data/catalog/catalog.jsonl (287 tools), PROVENANCE.md
uv run python scripts/generate_cases.py --version test_r1 --anchors anchors_test.yaml --rotate-t
uv run python scripts/generate_cases.py --version dev3    --anchors anchors_dev.yaml  --rotate-t
```

Generation runs automatic integrity checks on every case (schema validity of gold and filler calls, trap and lure placement, turn counts, unfilled placeholders) and stops on any failure. The manifest's sha256 should match the committed one.

## Reproducing the test-set results

```bash
# 1. Run: one model at a time. Starts its own llama-server (one slot per role, --cache-ram 0)
#    and records the GGUF sha256, server build and VRAM buffers. Runs resume where they stopped.
uv run python scripts/run_matrix.py --model qwen3.5-4b \
    --cases data/cases/cases_vtest_r1.jsonl \
    --arms A B C_k2 B_v0 B_hist C_hist B_oracle C_oracle --out results/test

# 2. Score
uv run python -m slmtools.eval_harness results/test --cases data/cases/cases_vtest_r1.jsonl --out results/test_scored

# 3. Tables, statistics and figures
uv run python -m slmtools.analysis.figures results/test_scored/scored_episodes.csv --out results/test_analysis
uv run python scripts/make_paper_figure.py results/test_scored/scored_episodes.csv

# Cost extras (RQ4), against a running server
uv run python scripts/token_report.py --url http://127.0.0.1:8080 --model <id>
uv run python scripts/bench_ttft.py   --url http://127.0.0.1:8080 --model <id>
```

Each episode is keyed by a hash of the case, arm, model, quantization, seed and a fingerprint of the prompts and dataset, so a changed prompt or case file never mixes with old results. In the original study the 30 audit-corrected cases were run separately (`cases_vtest_fix.jsonl`) and merged into the main results by case id; running on `cases_vtest_r1.jsonl` directly gives the same case set.

The statistical analysis was fixed before any test result was seen (`CONTEXT.md`, "Analysis plan"): per-model paired differences against A with anchor-cluster bootstrap CIs and anchor-level sign-flip tests, Holm-corrected; a GEE logistic model clustered by anchor; and per-model, per-task crossover estimates.

## Layout

```
configs/        matrix.yaml (factors, arms, decoding), models.yaml (pinned GGUFs), hardware.yaml, singletons.yaml
prompts/        exact system prompts; v0/ and hist/ hold the diagnostic variants (a test checks them against CONTEXT.md)
data/specs/     hand-written anchors (dev / test) and filler-turn templates
data/catalog/   normalized tool catalog and provenance
data/cases/     generated case files with sha256 manifests
audit/          audit booklets and answer sheets (practice round and test set)
src/slmtools/   catalog/ dataset/ backend/ arms/ telemetry/ analysis/, runner.py, eval_harness.py
scripts/        fetch / build / generate / download / run / bench / audit / figures
tests/          unit tests and a mock llama.cpp end-to-end test
```

## Design decisions

- **Last-turn scoring.** Earlier turns use gold assistant calls and fixed tool results, so *T* is controlled and errors don't cascade (as in BFCL multi-turn).
- **The validator always runs**, including after a router abstention, when it searches for a tool (B: all schemas; C: top-3 retrieved). The skip variant is computed from the logged router output.
- **No grammar-constrained decoding**, so invalid JSON stays measurable.
- **Slot pinning.** The router (or Arm A) uses slot 0 and the validator slot 1, so B's static schema prefix stays cached. llama.cpp's host-RAM prompt cache is off, so cache hits are only the ones the design itself produces.
- **VRAM accounting** comes from llama.cpp's own buffer log (model, KV, compute), which also works under WSL2; NVML is a cross-check.

## Browsing results

```bash
uv run python scripts/browse_results.py      # then open http://127.0.0.1:8765
```

A local web interface (standard library only) over everything in `results/`: per-model × arm summaries by factor, an episode browser with the conversation, gold, router and validator outputs, candidates and timings, arm contrasts, side-by-side case views, and run metadata. `results/` is not in the repository because of its size; raw run logs will be archived with the paper.
