# sipit-psr-steering

**Does activation steering actually look like prompting under the hood?**

This project tests whether **Prompt Steering Replacement (PSR)**, an activation-steering method that learns input-dependent edits instead of adding one fixed vector, stays closer to real prompted model states than **constant steering**, measured at both the **token level** and the **system-prompt level**.

> **Built on:** Llama-3.2-3B-Instruct · PyTorch · Transformers · Anthropic Batch API · Cluster-bootstrap statistics  
> **Quick links:** [Full Results Report](results/REPORT.md) · [Pre-registered Plan & Amendments](psr-token-recovery-plan.md) · [Core Package](src/token_id/) · [Pipeline Scripts](scripts/)

---

## TL;DR

- **Result:** Across eligible layers (10–27), **PSR beats constant steering by +2.7 percentage points** on certified token recovery (**91.5% vs. 88.7%**, 95% CI **[+1.8, +3.6]**), and beats simply rewording the system prompt (**75.9%**).
- **Robustness:** The gap holds across both training seeds (+2.8, +2.7), at full steering strength `α = 1` (+2.8), and against a 15-epoch epoch-matched constant baseline (+2.5 [+1.6, +3.4]).
- **Honest nuance:** Both all-layer steering methods beat paraphrasing comfortably, so *steering every layer* closes most of the gap. PSR's sharpest advantage is in early layers (0–9, outside the pre-registered test range), where constant steering overshoots badly (layer-0 relative error: **80.9×** prompt effect vs. **1.53×** for PSR).
- **Instruction identity:** Among 41 system prompts, both all-layer arms always match a `sycophantic` prompt (100% vs. 12% chance), and **PSR identifies the exact source instruction 66% of the time vs. 52% for constant steering** (paraphrase control: 26%).

![Token recovery by layer at matched steering strength](results/token_by_layer_matched.png)
*Fraction of response positions where each arm's activation is guaranteed to recover the true token (shaded = pre-registered eligible layers 10–27). Steered arms run with no system prompt at all; `prompted` is the upper-bound control.*

---

## Results at a Glance

Evaluated on `meta-llama/Llama-3.2-3B-Instruct` (`sycophantic` trait, 20 eval questions, 97 judge-filtered responses, 16 positions/response, 0-indexed layers 0–27):

| Arm | What it is | Token recovery (`certified`, layers 10–27) | Exact prompt match (layers 10–27) |
|---|---|---:|---:|
| `prompted` | Real system prompt *(upper-bound control)* | 100.0% | 100%* |
| **`A-PSR`** | **PSR steering, all 28 layers (2 seeds)** | **91.5%** | **66%** |
| `A-Const15` | Constant steering, all 28 layers (15 epochs) | 89.0% | 51% |
| `A-Const` | Constant steering, all 28 layers (7 epochs, 2 seeds) | 88.7% | 52% |
| `paraphrase` | Different positive prompt for the same trait | 75.9% | 26%* |
| `S-PSR` | PSR steering, layer 15 only | 44.2% | 5% |
| `neg-instruction` | Negative trait prompt *(specificity control)* | 40.8% | — |
| `S-Const` | Constant steering, layer 15 only | 37.9% | 4% |
| `unsteered` | Empty prompt, no steering *(lower-bound control)* | 32.8% | 0%* |

*\*In prompt matching, `prompted` and `unsteered` stay in the 41-prompt pool as sanity checks; `paraphrase` excludes its own prompt (chance among 5 sycophantic prompts = 20%).*

More figures in [`results/`](results/): [headroom gate](results/gate.png) · [steering-strength sweep](results/alpha_sweep.png) · [instruction identification](results/instruction.png) · [token recovery at α = 1](results/token_by_layer_alpha1.png)

---

## How the Experiment Works

1. **Gate for headroom before spending compute:** Before any training or API calls, check which layers can actually distinguish a paraphrased prompt from no prompt (`≥ 10%` gap). That locked in **layers 10–27** ahead of time.
2. **One-step token recovery (SipIt-style):** Steered runs have no system-prompt tokens, so they can't be inverted end to end. Instead, we hold the real prompted prefix fixed and ask at each response token whether the steered state is closer to the true token than half the distance to its nearest competitor (`certified`, following [SipIt](https://arxiv.org/abs/2510.15511)).
3. **Instruction identification:** We compare each arm's response activations (first ≤ 128 tokens) against a pool of 41 system prompts across 7 traits (plus negative instructions and an empty prompt) using mean per-token L2 distance.
4. **Replication check:** Reproduces the original [PSR paper](https://arxiv.org/abs/2605.03907) ordering — `A-PSR` has lower relative activation error than `A-Const` at all 28 layers, and single-layer `S-PSR` beats `S-Const` at every layer from 15 onward.

*Connects [PSR (arXiv:2605.03907)](https://arxiv.org/abs/2605.03907), [Steered LLM Activations are Non-Surjective (arXiv:2604.09839)](https://arxiv.org/abs/2604.09839), and [SipIt (arXiv:2510.15511)](https://arxiv.org/abs/2510.15511).*

---

## Research Rigor & Engineering Highlights

- **Pre-registered design:** Hypotheses, controls, eligibility rule, and interpretation table were committed in [`psr-token-recovery-plan.md`](psr-token-recovery-plan.md) before training; post-hoc observations are explicitly separated under *Exploratory* in [`REPORT.md`](results/REPORT.md).
- **Confound checks:** Matched steering strength (`α = trait_alignment / 100`), trained 2 seeds for the primary arms, added a 15-epoch constant arm (`A-Const15`) when the 7-epoch loss was still falling ~8%/epoch, and swept `α ∈ [0.25, 2.0]` against actual push norm.
- **Validation & controls:** Rescored 50 positions against the full 128k vocabulary (candidate subset changed `certified` by ≤ 0.23% per arm), used question-level cluster bootstrap CIs (10,000 resamples), verified steering hooks fire at every layer (`assert_steering_active`), and asserted identical response tokenization across all system prompts.
- **Performance:** Packed candidate tokens into one sequence with a 4D attention mask sharing a single prefix KV cache ([`src/token_id/candidates.py`](src/token_id/candidates.py)), avoiding repeated KV-cache expansion.
- **Reproducible, resumable pipeline:** Pinned upstream repos (`steer-like-the-llm`, `persona_vectors`, `google-research` IFEval), `float32` analysis with TF32 off, resumable long-running GPU scripts, CPU unit tests (`pytest`), and automated archiving of raw outputs/checkpoints to Hugging Face.

---

## Key Limitations

- Single model (`Llama-3.2-3B-Instruct`), single trait (`sycophantic`), 20 eval questions (97 filtered records).
- Tests one recovery step with the prompted prefix supplied (not full end-to-end inversion).
- Uses `claude-sonnet-5-5` (single integer score) instead of `gpt-4.1-mini` (logprob-weighted mean) for judging; both steering methods train on the same judged data.
- `PSR` uses a regularizer and 15 epochs vs. constant steering's default 7 epochs without a regularizer (`A-Const15` matches epochs only).
- Does **not** evaluate PSR's downstream steering-performance claims.

---

## Project Structure

```text
src/token_id/   Core library: 4D-masked candidate scoring, state hooks, metrics, prompt alignment, stats
scripts/        End-to-end pipeline: pod setup, gate, generation/judging, training, evals, report & plots
tests/          Unit tests (CPU synthetic Llama + optional Llama tokenizer alignment checks)
results/        Committed REPORT.md, gate.json, report_tables.json, and figures
```

Raw per-position CSVs, judged generations, and trained checkpoints are archived in the private Hugging Face dataset `jinfanfrankhu/sipit-psr-steering-results` (via [`scripts/upload_results.py`](scripts/upload_results.py)).

---

<details>
<summary><b>Detailed Tables, Controls & Replication</b> (click to expand)</summary>

<br>

### Primary contrast (`certified`, layers 10–27)

Difference `A-PSR − A-Const` (and references) with 95% cluster-bootstrap CIs (10,000 resamples of the 20 eval questions):

| Comparison | Matched `α` | `α = 1.0` |
|---|---|---|
| Both seeds pooled | +0.027 [+0.018, +0.036] | +0.028 [+0.019, +0.036] |
| Seed 1 | +0.028 [+0.018, +0.037] | +0.027 [+0.018, +0.036] |
| Seed 2 | +0.027 [+0.018, +0.036] | +0.028 [+0.019, +0.037] |
| vs. `A-Const15` (15 epochs) | +0.025 [+0.016, +0.034] | +0.025 [+0.017, +0.033] |
| `recovered` (`rank == 0`, ceiling) | −0.0005 [−0.0018, +0.0002] | −0.0005 [−0.0019, +0.0005] |
| `A-PSR − paraphrase` | +0.156 [+0.140, +0.171] | +0.153 [+0.137, +0.170] |
| `A-PSR − unsteered` | +0.586 [+0.565, +0.608] | +0.584 [+0.563, +0.605] |

### Relative-error replication (paper Fig. 3 check)

`mean(err²) / mean(prompt_push²)` at matched `α` (lower is better; square root is in [`results/report_tables.json`](results/report_tables.json)):

| Layer | `A-PSR` | `A-Const` | `A-Const15` | `S-PSR` | `S-Const` | `paraphrase` |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1.53 | 80.9 | 88.8 | 1.00 | 1.00 | 0.47 |
| 10 | 0.178 | 0.305 | 0.306 | 1.00 | 1.00 | 0.250 |
| 20 | 0.065 | 0.089 | 0.088 | 0.502 | 0.601 | 0.218 |
| 27 | 0.044 | 0.058 | 0.057 | 0.285 | 0.380 | 0.159 |

### Controls, sweep & judge summary

- **Headroom gate:** 320 positions from 20 greedy answers, 2,048 candidates/position (`1,024` nearest in embedding norm + true token + `1,023` random). `prompted` recovered 100% at every layer (max median margin ratio `< 1e-5`); rescoring 50 positions against all 128,256 tokens changed `certified` by at most 0.23% per arm. Secondary eligibility on Task 5 records is layers 8–27 (contains 10–27).
- **Steering-strength sweep:** 4 positions/record across layers 10–27, `α ∈ {0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0}`. At equal push size, `A-PSR` stays above `A-Const`. At `α = 0.25`, `A-PSR` still moves half as far as the real prompt (relative push `0.51`) vs. `0.13` for `A-Const`.
- **Instruction distance ratio at layer 27 (`d(sycophantic) / d(empty)`, matched `α`):** `A-PSR` `0.175`, `A-Const` `0.216`, `A-Const15` `0.215`, `paraphrase` `0.277`, `S-PSR` `0.626`, `S-Const` `0.750`.
- **Judge filtering:** 852/1,000 training pairs and 149/200 eval records passed `trait_alignment ≥ 50` and `coherence ≥ 50`; 31/4,400 judge calls returned no score and were dropped. Integer scores cluster at `α ∈ [0.92, 0.98]`.

Full prose and exploratory notes: [`results/REPORT.md`](results/REPORT.md).

</details>

<details>
<summary><b>Setup & Reproduction Commands</b> (click to expand)</summary>

<br>

Requirements: Python ≥ 3.12, one CUDA GPU (24 GB min, 40 GB+ comfortable; runtimes below are on one A40), and `HF_TOKEN` with access to `meta-llama/Llama-3.2-3B-Instruct`. On a RunPod PyTorch 2.8 / CUDA 12.8 pod, [`scripts/pod_setup.sh`](scripts/pod_setup.sh) automates the setup below.

### Environment setup

```bash
git clone https://github.com/Nokia-Bell-Labs/steer-like-the-llm third_party/steer-like-the-llm
git -C third_party/steer-like-the-llm checkout 3d916c618d46c5d657f055e432a432b0fa493c6

export ASE_DATA_DIR="$PWD/data"
mkdir -p "$ASE_DATA_DIR"

git clone https://github.com/safety-research/persona_vectors "$ASE_DATA_DIR/persona_vectors"
git -C "$ASE_DATA_DIR/persona_vectors" checkout 5faebb1c94b60509acb2f118d8ae85ab3b522fb4

# Sparse clone imported (not called) by the paper's training entry points
git clone --filter=blob:none --no-checkout https://github.com/google-research/google-research.git "$ASE_DATA_DIR/google-research"
git -C "$ASE_DATA_DIR/google-research" sparse-checkout init --cone
git -C "$ASE_DATA_DIR/google-research" sparse-checkout set instruction_following_eval
git -C "$ASE_DATA_DIR/google-research" checkout b58316bfe718ba898b4a6f332624186b17140061

python3.12 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple torch==2.8.0
pip install 'transformers>=4.52.3,<5' einops 'pandas==2.3.1' matplotlib seaborn pytest tqdm accelerate anthropic 'openai==1.99.1' backoff 'absl-py==2.3.1' 'langdetect==1.0.9' 'nltk==3.9.2' 'immutabledict==4.2.2'
pip install --no-deps -e third_party/steer-like-the-llm
pip install --no-deps -e .
```

Environment variables:
- `ASE_DATA_DIR` — required in every shell (`"$PWD/data"`).
- `HF_TOKEN` — required for `meta-llama/Llama-3.2-3B-Instruct`.
- `ANTHROPIC_API_KEY` (or `ANTHROPIC_KEY`, env or `.env`) — only for `prepare_responses.py judge`.
- `TOKEN_ID_MODEL` — optional model override for smoke tests.

### Run the pipeline

```bash
export ASE_DATA_DIR="$PWD/data"

# 1. Headroom gate (~1.5 h on A40 with full-vocab check; pass --smoke for a quick test)
python scripts/run_gate.py --device cuda:0 --batch_size 512

# 2. Generate responses (~45 min) and judge via Claude Batch API (~$3)
python scripts/prepare_responses.py generate --device cuda:0
python scripts/prepare_responses.py judge --dry_run
python scripts/prepare_responses.py judge

# 3. Train steering arms (~12 h total on A40)
python scripts/train_arms.py --device cuda:0 --which both
python scripts/train_arms.py --device cuda:0 --which const15

# 4. Run evaluations (48 min + 14 min on A40; both resume on restart)
python scripts/run_token_test.py --device cuda:0
python scripts/run_instruction_test.py --device cuda:0

# 5. Aggregate tables and rebuild figures
python scripts/make_report.py --results results
python scripts/plot_report.py results
python scripts/plot_gate.py results

# 6. Unit tests (CPU; Llama tokenizer tests skip if model access isn't configured)
pytest
```

*Note: `run_instruction_test.py` imports helpers directly from `run_token_test.py`, so invoke it as `python scripts/run_instruction_test.py`.*

</details>

---

## References & Credits

- **PSR (Steer Like the LLM):** Geert Heyman and Frederik Vandeputte, *"Steer Like the LLM: Activation Steering that Mimics Prompting"* ([arXiv:2605.03907](https://arxiv.org/abs/2605.03907)). Code: [`Nokia-Bell-Labs/steer-like-the-llm`](https://github.com/Nokia-Bell-Labs/steer-like-the-llm) (pinned at `3d916c6`, used unmodified).
- **Non-surjectivity:** Aayush Mishra, Daniel Khashabi, and Anqi Liu, *"Steered LLM Activations are Non-Surjective"* ([arXiv:2604.09839](https://arxiv.org/abs/2604.09839)).
- **SipIt:** Giorgos Nikolaou, Tommaso Mencattini, Donato Crisostomi, Andrea Santilli, Yannis Panagakis, and Emanuele Rodolà, *"Language Models are Injective and Hence Invertible"* ([arXiv:2510.15511](https://arxiv.org/abs/2510.15511)).
- **Persona Vectors:** Runjin Chen, Andy Arditi, Henry Sleight, Owain Evans, and Jack Lindsey, *"Persona Vectors: Monitoring and Controlling Character Traits in Language Models"* ([arXiv:2507.21509](https://arxiv.org/abs/2507.21509)). Data: [`safety-research/persona_vectors`](https://github.com/safety-research/persona_vectors) (pinned at `5faebb1`).
- **Model & other dependencies:** `meta-llama/Llama-3.2-3B-Instruct`; [`google-research/google-research`](https://github.com/google-research/google-research) (`instruction_following_eval`, pinned at `b58316b`, imported by `steer-like-the-llm`'s training entry points).
