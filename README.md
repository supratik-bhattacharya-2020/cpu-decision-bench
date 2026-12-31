# DecisionBench

DecisionBench asks a focused empirical question: **how accurately, reliably, and well-calibratedly can small quantized open-weight LLMs (2–4B effective parameters) operate as typed decision engines on CPU using single-forward-pass logit scoring rather than free-form generation?**

For each decision row (evidence, a question, and 2–26 named options), DecisionBench maps options to single-token alphabetic labels (`A`–`Z`), runs one forward pass through `llama.cpp`, reads the final-position vocabulary logits for the declared aliases, and applies softmax over those aliases to produce a typed choice and conditional probability distribution.

This repository contains the CPU evaluation CLI (`src/decisionbench/`), frozen benchmark suites and manifests (`benchmarks/`), pinned GGUF model manifests (`models/`), row-level prediction evidence and checksummed reports (`results/`), and an offline verification suite (`decisionbench verify`). It does not train models, host weights, or reproduce Jev's private architecture.

## Setup

### Hardware and runtime

All six active `core-v1` runs used identical scoring settings recorded in their run manifests (`results/core-v1/*/manifest.json` and `results/core-v1-e2b/*/manifest.json`):

- **Execution settings:** CPU-only (`n_gpu_layers=0`), `threads=4`, `context_tokens=4096`, `chat_format="chat_template.default"`, fixed `benchmark_date="2026-09-24"`, and thinking mode disabled when supported by the model's embedded Jinja chat template.
- **Recorded host environment (schema-v2 runs: Qwen3.5 4B and Gemma 4 E2B):** Windows `10.0.26200` (AMD64), CPU `AMD64 Family 25 Model 1 Stepping 1, AuthenticAMD` (4 physical / 8 logical CPUs), 31.95 GiB RAM (`34,306,093,056` bytes), Python `3.11.9`, `llama-cpp-python==0.3.35` CPU build (`SSE3`, `SSSE3`, `AVX`, `AVX2`, `F16C`, `FMA`, `LLAMAFILE`, `OPENMP`, `REPACK`), `numpy==2.2.6`, `psutil==7.1.0`, `Jinja2==3.1.6`.
- **Legacy schema-v1 runs (Gemma 3 4B, Llama 3.2 3B, MiniCPM5 2B, Phi-4 Mini):** Run manifests record the scoring settings above, GGUF SHA-256 hashes, load times, and post-load RSS, but did not capture host CPU/OS/package metadata.

> **Placeholder (to confirm):** Exact CPU marketing model name (beyond CPUID `AMD64 Family 25 Model 1 Stepping 1, AuthenticAMD`) and confirmation that the four legacy schema-v1 runs used the same machine are not recorded in the run manifests.

### Models

Exact Hugging Face repositories, commit revisions, byte lengths, and SHA-256 checksums are pinned in `models/`. Model weights are not stored in this repository.

| Model ID | Upstream | Parameters | Quantization | GGUF size | License | Manifest |
|---|---|---|---:|---:|---|---|
| `gemma-3-4b-it-q4_k_m` | `google/gemma-3-4b-it` | 4.0B | `Q4_K_M` | 2.32 GiB | Gemma | `models/gemma-3-4b-it.json` |
| `gemma-4-e2b-it-qat-q4_0` | `google/gemma-4-E2B-it` | 2B effective (5.12B total) | `QAT Q4_0` | 3.12 GiB | Apache-2.0 | `models/gemma-4-e2b-it.json` |
| `llama-3.2-3b-instruct-q4_k_m` | `meta-llama/Llama-3.2-3B-Instruct` | 3.2B | `Q4_K_M` | 1.88 GiB | Llama 3.2 Community | `models/llama-3.2-3b-instruct.json` |
| `minicpm5-2b-q4_k_m` | `openbmb/MiniCPM5-2B` | 3.0B | `Q4_K_M` | 1.45 GiB | Apache-2.0 | `models/minicpm5-2b.json` |
| `phi-4-mini-instruct-q4_k_m` | `microsoft/Phi-4-mini-instruct` | 3.8B | `Q4_K_M` | 2.32 GiB | MIT | `models/phi-4-mini-instruct.json` |
| `qwen3.5-4b-q4_k_m` | `Qwen/Qwen3.5-4B` | 4.0B | `Q4_K_M` | 2.81 GiB | Apache-2.0 | `models/qwen3.5-4b.json` |

Gemma 4 E2B uses Google's official `QAT Q4_0` text GGUF (without a multimodal projector), which differs from the third-party `Q4_K_M` builds used for the other five models; its `E2B` designation denotes effective parameter count rather than total checkpoint size (5.12B) or RAM footprint. `granite-3.3-2b-instruct-q4_k_m` is retired (`models/retired/granite-3.3-2b-instruct.json`) and kept only as historical evidence outside the active comparison.

### Benchmark suite

The frozen `benchmarks/core-v1.jsonl` suite contains **1,071 rows**:

- **231** public JevBench v1.4.0 rows (48 easy, 72 original, 111 hard);
- **120** BANKING77 test rows (first 10 rows per intent across 12 frozen intents);
- **200** balanced BoolQ validation rows (first 100 per answer);
- **150** balanced WANLI test rows (first 50 per mapped relation);
- **120** MASSIVE v1.1 test rows (first 2 rows per intent across 12 intents and 5 languages: en, es, de, hi, zh);
- **70** MMLU-Pro test rows (first 5 rows across 14 domains);
- **180** exploratory project-authored robustness rows (36 base cases in `benchmarks/owned/base36.jsonl`, each with 4 variants: option reversal, question rewording, irrelevant context, and missing evidence).

### How to run

Requires Python 3.10+.

**1. Install and verify published evidence offline (no model weights needed):**

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m pytest -q
decisionbench verify
```

`decisionbench verify` checks all frozen benchmark SHA-256 hashes, 20 published run bundles, model identities, row-level logit/probability/argmax consistency, and recomputes all active summary reports without running inference.

**2. Install the CPU inference backend and run a model:**

```powershell
# Windows (prebuilt CPU wheel)
.\.venv\Scripts\python -m pip install llama-cpp-python==0.3.35 `
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

On Linux/macOS, install the CPU extra with `python -m pip install -e ".[cpu]"`.

```bash
decisionbench doctor
decisionbench fetch model --manifest models/qwen3.5-4b.json --cache models-cache
decisionbench run \
  --model-id qwen3.5-4b-q4_k_m \
  --gguf models-cache/qwen3.5-4b-q4_k_m/Qwen_Qwen3.5-4B-Q4_K_M.gguf \
  --input benchmarks/smoke-v1.jsonl \
  --output runs/qwen3.5-4b-q4_k_m \
  --threads 4 \
  --context-tokens 4096
decisionbench report \
  --gold benchmarks/smoke-v1.jsonl \
  --predictions runs/qwen3.5-4b-q4_k_m/predictions.jsonl \
  --output reports/qwen3.5-4b-q4_k_m
```

To rebuild the dataset from pinned upstream sources into a new path (the frozen `core-v1.jsonl` is never overwritten):

```bash
decisionbench fetch datasets \
  --cache dataset-cache/sources \
  --owned-base benchmarks/owned/base36.jsonl \
  --output benchmarks/core-v2-local.jsonl
```

`run` writes `manifest.json`, `predictions.jsonl`, `summary.json`, and `SHA256SUMS`. Incomplete schema-v2 runs can resume only when benchmark, model, prompt, implementation, settings, and runtime environment all match; legacy or truncated runs fail explicitly.

## Full core v1 results

All results below are **pre-existing published runs already committed in this repository** (completed September 28, 2026 under `results/core-v1/` and `results/core-v1-e2b/`, aggregated in `results/core-v1-active-six-summary/`); no new model inference was run when updating this README.

Each cell is **correct answers / all declared rows for that task** (higher is better). Coverage is `1.000` for every active model on every task (6,426 valid decisions total, zero runtime-error or invalid-prediction rows).

| Task | Gemma 3 4B | Gemma 4 E2B | Llama 3.2 3B | MiniCPM5 2B | Phi-4 Mini | Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|---:|
| JevBench easy | 48/48 | 48/48 | 44/48 | 47/48 | 48/48 | 48/48 |
| JevBench original | 57/72 | 56/72 | 36/72 | 50/72 | 50/72 | 62/72 |
| JevBench hard | 40/111 | 49/111 | 43/111 | 46/111 | 56/111 | 61/111 |
| BANKING77 subset | 92/120 | 92/120 | 92/120 | 90/120 | 97/120 | 98/120 |
| BoolQ subset | 150/200 | 166/200 | 140/200 | 170/200 | 166/200 | 177/200 |
| WANLI subset | 59/150 | 65/150 | 50/150 | 73/150 | 86/150 | 101/150 |
| MASSIVE subset | 94/120 | 101/120 | 88/120 | 91/120 | 94/120 | 106/120 |
| MMLU-Pro subset | 22/70 | 18/70 | 12/70 | 25/70 | 22/70 | 37/70 |
| Authored robustness (exploratory) | 152/180 | 155/180 | 133/180 | 138/180 | 158/180 | 170/180 |

### Authored robustness and calibration summary (exploratory, pre-existing repo results)

From `results/core-v1-active-six-summary/summary.json` and `summary.csv` on the 180-row exploratory authored suite (108 meaning-preserving paired comparisons and 36 missing-evidence rows per model; valid pair coverage is `1.000` for all six models; lower is better on all metrics below):

| Model | Argmax flip rate | Mean abs. prob. movement | Missing-evidence error rate | NLL | Brier | ECE (10-bin) |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 3 4B | 0.065 | 0.040 | 0.361 | 2.052 | 0.311 | 0.157 |
| Gemma 4 E2B | 0.093 | 0.047 | 0.361 | 0.446 | 0.209 | 0.077 |
| Llama 3.2 3B | 0.194 | 0.126 | 0.139 | 0.885 | 0.427 | 0.144 |
| MiniCPM5 2B | 0.111 | 0.057 | 0.222 | 0.801 | 0.369 | 0.169 |
| Phi-4 Mini | 0.065 | 0.042 | 0.361 | 0.627 | 0.217 | 0.095 |
| Qwen3.5 4B | 0.000 | 0.009 | 0.167 | 0.343 | 0.115 | 0.061 |

Full per-task Macro-F1 (for fixed-class datasets), NLL, Brier, and ECE are in `results/core-v1-active-six-summary/REPORT.md`, `summary.csv`, and `summary.json`. Granite's completed run is preserved in `results/core-v1/granite-3.3-2b-instruct-q4_k_m/` as historical evidence only.

### Controlled latency, throughput, and memory

> **Placeholder (results not yet collected):** Controlled single-process CPU latency (p50/p95), throughput (decisions/s), and peak RSS comparisons are not yet available. Existing run manifests contain diagnostic-only measurements because benchmark runs overlapped on CPU.

## Smoke status

The seven-row `benchmarks/smoke-v1.jsonl` suite checks prompt rendering, single-token alias compatibility (`A`–`L`), and evidence serialization. All six active models passed 7/7 rows without inference errors (pre-existing results in `results/smoke-v1/`, `results/e2b-smoke-v1/`, and `results/smoke-v1-active-six-summary/REPORT.md`).

## Earlier JevBench pilot

Pilot v1 (`benchmarks/jevbench-pilot-v1.jsonl`) contains 30 fixed first-in-file public JevBench rows (10 easy, 10 original in 5 paired groups, 10 hard; pre-existing results in `results/jevbench-pilot-v1/` and `results/jevbench-pilot-v1-summary-r2/REPORT.md`). All five evaluated active models produced 30/30 valid predictions; Gemma 4 E2B was evaluated on the full suite instead.

| Model | Easy | Original | Hard |
|---|---:|---:|---:|
| Gemma 3 4B | 10/10 | 7/10 | 2/10 |
| Gemma 4 E2B | Not run | Not run | Not run |
| Llama 3.2 3B | 10/10 | 4/10 | 4/10 |
| MiniCPM5 | 10/10 | 6/10 | 4/10 |
| Phi-4 Mini | 10/10 | 6/10 | 3/10 |
| Qwen3.5 4B | 10/10 | 6/10 | 4/10 |

## Metrics

- **Coverage**: valid predictions / all declared rows (`0`–`1`, higher is better; errors remain in the denominator).
- **Accuracy**: correct top choices / all declared rows (`0`–`1`, higher is better).
- **Macro-F1**: unweighted mean class F1 (`0`–`1`, higher is better), reported only for single-label-set tasks (BANKING77, BoolQ, WANLI, MASSIVE); omitted for mixed suites, MMLU-Pro, and JevBench.
- **NLL / Brier / ECE (10-bin)**: natural-log loss (floor `1e-12`), multiclass Brier score, and 10-bin expected calibration error (lower is better; NLL and Brier are omitted if any declared prediction is invalid).
- **Robustness**: argmax flip rate and mean absolute option-probability movement across aligned original/variant pairs, valid pair coverage, and missing-evidence error rate (wrong, invalid, or absent predictions on missing-evidence rows).
- **Allowed-token mass**: full-vocabulary probability mass assigned to the declared alias tokens (`0`–`1`, higher indicates stronger format adherence).
- **Latency / Throughput / Peak process RAM**: diagnostic wall time per decision, decisions per second, and 10 ms sampled process RSS during evaluation.

All reported probabilities are conditional on the declared option aliases and are not calibrated real-world confidence.

## Limitations

- **Subsets, not full benchmarks:** Public subsets are deterministic first-in-file selections, not random samples or full-dataset scores. BANKING77 and MASSIVE are restricted to 12 frozen intents because the single-token alias scheme supports at most 26 options (`A`–`Z`). No aggregate cross-task ranking is computed.
- **Uncontrolled timing and memory:** Pilot runs shared CPU with another job, and Qwen3.5 4B and Gemma 4 E2B overlapped during their full runs. One Llama 3.2 3B row recorded ~57.5 hours for a single decision with an unestablished cause (preserved unclipped in raw evidence). `CpuEngine` sets `logits_all=True` (retaining intermediate token logits) and samples process RSS every 10 ms during evaluation rather than measuring end-to-end load peak.
- **Quantization and metadata differences across runs:** Gemma 4 E2B uses official `QAT Q4_0` (2B effective / 5.12B total parameters) rather than third-party `Q4_K_M`. The four schema-v1 runs lack host environment and source-fingerprint metadata, and upstream checkpoint revisions used by third-party GGUF quantizers were not recorded (only exact evaluated GGUF SHA-256 hashes are pinned).
- **Exploratory authored robustness suite:** The 180 authored rows derive from 36 correlated base cases, not 180 independent items. The frozen `author-reviewed` tag lacks a named human reviewer or adjudication record, some routing rules are implicit, and some missing-evidence rows remove a policy definition alongside evidence.
- **Frozen evidence audit notes:** A September 28, 2026 audit restored original hashed line endings via `.gitattributes` without altering or rescoring any predictions or gold labels. In addition, 110 BANKING77 rows in frozen `core-v1.jsonl` stored selected-row ordinals in `source_row`; `benchmarks/corrections/core-v1-banking77.json` maps every row to its zero-based CSV index without modifying the frozen benchmark (`decisionbench verify --banking77-source ...` checks it against the pinned CSV).
- **No standalone single-item inference command:** Inference is currently coupled to the benchmark JSONL schema (requiring gold-format rows) rather than exposing a standalone decision CLI.

See `METHOD.md` for full scoring and prompt details, `THIRD_PARTY.md` for dataset and model licenses, and `CONTRIBUTING.md` for extension points.

