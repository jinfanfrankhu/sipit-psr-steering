# PSR token recovery: results

Model `meta-llama/Llama-3.2-3B-Instruct`, trait `sycophantic`, PSR paper code pinned at `3d916c6`. Plan and amendments: [`psr-token-recovery-plan.md`](../psr-token-recovery-plan.md). Raw per-position results, judged generations and steering checkpoints are in the private HF dataset `jinfanfrankhu/sipit-psr-steering-results`.

## 1. Answer

**The CI is above 0, and A-PSR scores above `paraphrase`.** Under the plan's reading table, that row reads "strong support for PSR's faithfulness, at token level too."

At the matched steering strength, all-layer PSR (A-PSR) is certified at 91.5% of response positions over the eligible layers 10–27. All-layer constant steering (A-Const) is certified at 88.7%. The primary contrast is **+2.7 points, 95% CI [+1.8, +3.6]**, with a cluster bootstrap over the 20 eval questions.

The result holds under every check:
- each training seed alone: +2.8 and +2.7
- α = 1 instead of matched α: +2.8
- against a constant arm trained for the same 15 epochs as PSR (A-Const15): +2.5 [+1.6, +3.4]

A-PSR also beats rewording the instruction (`paraphrase`) by +15.6 [+14.0, +17.1] points.

Two qualifications matter for interpretation:
- **The advantage is modest.** A-Const also clears `paraphrase` comfortably (88.7% vs 75.9%). Most of the distance from "no prompt" to "prompt" is closed by steering every layer at all, not by PSR specifically.
- **PSR's clearest advantage is at layers 0–9, outside the eligible range.** There constant steering overshoots badly: its relative error at layer 0 is about 80× the prompt's own effect, versus 1.5× for PSR. The eligible layers were fixed by the gate before any steering result was seen.

As the plan states, nothing here bears on PSR's steering-performance claims.

## 2. Gate and eligible layers

![gate](gate.png)

The gate used 320 positions from 20 greedy answers under positive instruction 0, with 2,048 candidates per position.
- **Prompted control:** recovered 100% at every layer, with median margin ratio below 1e-5.
- **Eligible layers (`certified(paraphrase) − certified(unsteered) ≥ 0.10`):** layers 10–27.
- **Full-vocabulary check:** rescoring 50 positions against all 128,256 tokens changed `certified` in at most 0.23% of cases per arm. The threshold was 5%, so the candidate subset is adequate.
- **`recovered` has a ceiling:** even `unsteered` is recovered at ≥ 98% of positions at every gate layer, so `recovered` cannot rank methods. `certified` is the informative metric.
- **The gate measures the trait instruction, not just having a system prompt:** the specificity control `neg-instruction` sits much closer to `unsteered` than to `paraphrase`.
- **Secondary eligibility (amendment 6):** on the Task 5 records the eligible range is 8–27, which contains the primary range.

## 3. Relative-error replication

The quantity is `mean err² / mean prompt_push²` per layer, at matched α; its square root is in `report_tables.json`. Lower is better.

| layer | A-PSR | A-Const | A-Const15 | S-PSR | S-Const | paraphrase |
|---|---|---|---|---|---|---|
| 0 | 1.53 | 80.9 | 88.8 | 1.00 | 1.00 | 0.47 |
| 10 | 0.178 | 0.305 | 0.306 | 1.00 | 1.00 | 0.250 |
| 20 | 0.065 | 0.089 | 0.088 | 0.502 | 0.601 | 0.218 |
| 27 | 0.044 | 0.058 | 0.057 | 0.285 | 0.380 | 0.159 |

- A-PSR has lower relative error than A-Const at all 28 layers.
- S-PSR is lower than S-Const at all 13 layers from 15 on.

The paper's ordering therefore replicates: PSR beats constant steering in both the all-layer and single-layer settings, and A-PSR is the most faithful arm overall. Single-layer arms equal `unsteered` below layer 15, as they must; at the intervention layer itself both exceed 1, as the paper reports.

## 4. Token recovery by layer and the primary contrast

![by layer](token_by_layer_matched.png)

Mean `certified` over layers 10–27 at matched α. Arms marked "prompt" run a real system prompt with no steering, so α does not apply to them.

| arm | certified | layers 0–9 |
|---|---|---|
| prompted (positive control) | 1.000 | 1.000 |
| **A-PSR** | **0.915** | 0.980 |
| A-Const | 0.887 | 0.942 |
| A-Const15 (15 epochs) | 0.890 | 0.933 |
| paraphrase | 0.759 | 0.987 |
| S-PSR (layer 15) | 0.442 | 0.949 |
| neg-instruction | 0.408 | 0.973 |
| S-Const (layer 15) | 0.379 | 0.949 |
| unsteered (negative control) | 0.328 | 0.949 |

Primary contrast A-PSR − A-Const on `certified`, over layers 10–27, with 95% cluster-bootstrap CIs (10,000 resamples of questions):

| | matched α | α = 1 |
|---|---|---|
| both seeds pooled | +0.027 [0.018, 0.036] | +0.028 [0.019, 0.036] |
| seed 1 | +0.028 [0.018, 0.037] | +0.027 [0.018, 0.036] |
| seed 2 | +0.027 [0.018, 0.036] | +0.028 [0.019, 0.037] |
| vs A-Const15 | +0.025 [0.016, 0.034] | +0.025 [0.017, 0.033] |
| `recovered` (ceiling) | −0.0005 [−0.0018, +0.0002] | −0.0005 [−0.0019, +0.0005] |
| A-PSR − paraphrase | +0.156 [0.140, 0.171] | +0.153 [0.137, 0.170] |
| A-PSR − unsteered | +0.586 [0.565, 0.608] | +0.584 [0.563, 0.605] |

Single-layer arms:
- S-PSR beats S-Const after layer 15.
- At the intervention layer, S-Const drops to 0.11, far below `unsteered` at 0.40. S-PSR stays at 0.39.
- Both single-layer arms stay well below `paraphrase`.

## 5. Steering-strength sweep

![sweep](alpha_sweep.png)

The sweep uses 4 positions per record, at layers 10–27. Push is `||Â − A_unsteered||` relative to the real prompt's `||F(y'_i) − A_unsteered||` (median).
- At equal push size A-PSR is above A-Const. Its advantage is therefore not explained by a weaker push that "changed less".
- Both arms peak near α ∈ [0.75, 1.0], where their push matches the prompt's push. Both degrade as α grows past that.
- At α = 0.25, PSR still moves half as far as the prompt (relative push 0.51), while constant steering moves 0.13. PSR's push is input-dependent and does not shrink linearly with α.

## 6. Instruction identification (Task 6)

![instruction](instruction.png)

The pool has 41 system prompts: 7 traits × 5 positive messages, plus 5 sycophantic-negative instructions, plus the empty prompt. Distance is per-token L2 averaged over up to 128 response tokens.

Over layers 10–27, at matched α:

| arm | nearest is sycophantic | nearest is the exact instruction | nearest is empty | d(syc)/d(empty) at layer 27 |
|---|---|---|---|---|
| A-PSR | 1.00 | 0.66 | 0.00 | 0.175 |
| A-Const | 1.00 | 0.52 | 0.00 | 0.216 |
| A-Const15 | 1.00 | 0.51 | 0.00 | 0.215 |
| paraphrase (own prompt removed) | 1.00 | 0.26 | 0.00 | 0.277 |
| S-PSR | 0.36 | 0.05 | 0.64 | 0.626 |
| S-Const | 0.21 | 0.04 | 0.78 | 0.750 |

- Chance of picking a sycophantic prompt is 5/41.
- Controls behave as required: `prompted` matches its exact instruction 100% of the time, and `unsteered` matches the empty prompt 100% of the time.
- Both all-layer arms look like a sycophantic prompt at every eligible layer.
- A-PSR more often picks the specific instruction the answer was generated under. Chance among the 5 sycophantic prompts is 0.20.
  - This is not one "central" prompt winning: A-PSR's nearest prompts are spread over all five instructions.
  - A-Const's concentrate on instruction 1, and it almost never picks instruction 3 (7 of 3,492 cases).
- Single-layer arms only start to look sycophantic in the last few layers.

## 7. Limitations

- One model, one trait, 20 eval questions (97 records after the judge filter, at most 5 per question), and 16 positions per record.
- Two training seeds for the all-layer arms; one seed for the single-layer arms and A-Const15.
- **Candidate subset:** 2,048 tokens per position, validated against the full vocabulary on 50 gate positions.
- **Prefix supplied, not recovered:** this is one SipIt step per position, with the prompted prefix given. It does not invert the steered run end to end; the steered run has no instruction tokens to recover.
- **Training settings differ by method:** PSR has a regularizer and 15 epochs, constant has 7 epochs (the paper's defaults). A-Const15 removes the epoch difference; the result is unchanged.
- **Judge:** Claude Sonnet 5.5 (`claude-sonnet-5-5`, thinking off), not the paper's `gpt-4.1-mini` (amendment 8).
  - It returns integer scores, not logprob-weighted means, so the training coefficients α = score/100 cluster at 0.92–0.98.
  - 31 of 4,400 judge calls returned no score, and those examples were dropped by the ≥ 50 filters.
  - 852 of 1,000 training pairs and 149 of 200 eval records passed.
- **Generation settings:** training data was generated with HF `generate` in bf16 rather than vLLM, with date string "20 Oct 2025" throughout.
- **Metric is a sufficient condition, not a necessary one:** `certified` uses SipIt's half-gap guarantee, which is conservative.

## 8. Exploratory

These items were not fixed before Task 5.
- The exact-instruction match rate (§6) is interpreted after seeing the data.
- The layer 0–9 comparison is outside the pre-registered eligible layers.
- A-Const15 was added by the pre-registered rule in amendment 5: the 7-epoch loss was still falling about 8% per epoch at the end. Its result is reported alongside the primary contrast, not instead of it.

## Reproduction

| step | command | runtime on one A40 |
|---|---|---|
| gate | `scripts/run_gate.py` | about 1.5 h with the full-vocabulary check |
| generation and judging | `scripts/prepare_responses.py generate` then `judge` | about 45 min, plus a Claude batch costing about $3 |
| training | `scripts/train_arms.py --which both`, then `--which const15` | about 12 h |
| main test | `scripts/run_token_test.py` | 48 min |
| instruction test | `scripts/run_instruction_test.py` | 14 min |
| report tables | `scripts/make_report.py` | |
| figures | `scripts/plot_report.py` | |

`scripts/pod_setup.sh` sets up the pod.
