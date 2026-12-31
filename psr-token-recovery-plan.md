# PSR Token-Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (or superpowers:subagent-driven-development) to implement this plan task-by-task. If those skills are not installed, work through the tasks in order. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Two hard stops:** the end of Task 3 (the gate) and the start of Task 4 (paid API calls). Stop there, report, and wait for Frank.

**Goal:** Test whether PSR-steered activations are close enough to prompt-steered activations to recover the right token and the right instruction, compared with constant steering.

**Architecture:** Reuse the PSR paper's released code to train every steering arm. Add a small package that runs one step of a SipIt-style search at each response token: hold the prompted prefix fixed, compute the state each candidate token would produce, and see how the steered state compares. A second, cheaper test asks which *system prompt* a steered run looks most like.

**Tech Stack:** Python 3.12, PyTorch 2.8, transformers >=4.52.3,<5, pandas, matplotlib, pytest. One CUDA GPU (24 GB minimum, 40 GB+ comfortable).

**Spec:** The "Experiment design" section below. This file is self-contained.

## Global Constraints

- Paper code: `https://github.com/Nokia-Bell-Labs/steer-like-the-llm`, pinned to `3d916c618d146c5d657f055e432a432b0fa493c6`, in `third_party/`. **Never edit it.**
- Persona data: `https://github.com/safety-research/persona_vectors`, pinned to `5faebb1c94b60509acb2f118d8ae85ab3b522fb4`.
- Model `meta-llama/Llama-3.2-3B-Instruct` (gated: accept the license, set `HF_TOKEN`). Trait `sycophantic`. `date_string="20 Oct 2025"`.
- All analysis forward passes in **float32**. Seed 0 everywhere unless stated.
- Layers are **0-indexed** (28 layers, 0-27). The paper's text is 1-indexed: its layer 16 is our layer 15.
- In the paper's code, `focused` = PSR, `psi` = the MSE loss, `_qa` = steers question and answer tokens.
- Fix the analysis choices before Task 5. Anything added afterward goes under "Exploratory" in the report.
- Report every arm and every eligible layer, including results that go against the hypothesis.

## Amendments (2026-12-30, approved by Frank)

These override the tasks below where they conflict. All are fixed before Task 5.

1. **Primary alpha is matched, not 1.** Training sets `user_steering_coeffs = trait_score / 100` for every positive example (`ase/data/persona_vectors_psr.py:35`), so training coefficients lie in [0.5, 1.0] and `alpha = 1` is the top of the training range, not "the scale each arm learned". Primary: `alpha = trait_alignment / 100` of the record being scored. `alpha = 1` joins the sensitivity sweep.
2. **Task 6 is co-primary** with the token test. The token test may have little headroom because the true token is the steered run's own input.
3. **Specificity control.** Add arm `neg-instruction`: the trait's 5 negative instructions as `to_trait_instruction_message("helpful", instr)`, averaged like `paraphrase`. Reported in the gate and Task 5. It does not change the eligibility rule.
4. **Two training seeds** for `A-PSR` and `A-Const` (`num_runs=2`, which sets `data_shuffle_seed = 123 + run_idx`). Report both seeds. The primary contrast averages them, and a per-seed table goes in the report.
5. **Epoch confound check.** Report per-epoch training loss for every arm. Train an extra `A-Const` arm with 15 epochs only if its 7-epoch loss is still falling by more than 2% per epoch at the end.
6. **Controls.** In Task 6, the meaningful positive control is `paraphrase` with its own prompt removed from the pool. Also report `d(nearest sycophantic) / d(empty prompt)` per arm and layer. In Task 5, recompute eligibility on the Task 5 records as a secondary check. The gate's eligible layers stay primary.
7. **Tolerances.** Cached-vs-full equality checks on the real model use a relative tolerance (`rtol=1e-4` on the norm of the difference), not only an absolute one.
8. **Judge.** There is no OpenAI key, so the judge is Claude Sonnet 5.5 (`claude-sonnet-5-5`, thinking off, Message Batches API) with the persona_vectors prompts unchanged. The OpenAI judge scores 0-100 as a probability-weighted mean over top-20 next-token logprobs. The Anthropic API exposes no logprobs, so the Claude judge returns one integer. This changes which examples pass the `>= 50` filters and the distribution of training coefficients. It does not touch any token-recovery or instruction-identification metric. Both steering methods train on the same judged data, so the primary contrast is internally valid. Report the score histograms and filter pass rates as a deviation from the paper. Judging is done in our own `scripts/prepare_responses.py`, because pinned third-party code must not be edited.

## Experiment design

### Question

The PSR paper (arXiv 2605.03907) shows PSR has lower *average* activation error than constant steering, relative to real prompting. "Steered LLM Activations are Non-Surjective" (arXiv 2604.09839) shows constant-steered states have no exact prompt preimage. Nobody appears to have connected the two. Here: **does PSR's lower average error mean its states still identify the right token and the right instruction?**

### Setup

For question `q` with system prompt `s`, the prompted model produces response `y'`. At response position `i`, layer `l`:

- `F(v)`: state at position `i` when the input is `[s, q, y'_{<i}, v]`, unsteered. `F(y'_i)` is the real prompted state.
- `Â`: state of a steered arm at the same response token, run on `["", q, y'_{<=i}]` (no instruction).
- `err = ||Â - F(y'_i)||`
- `gap = min over v != y'_i of ||F(v) - F(y'_i)||`

SipIt (arXiv 2510.15511) guarantees recovery when the error is below half the gap, which gives the metrics:

| Metric | Definition | Role |
|---|---|---|
| **certified** | `margin_ratio = err / (gap/2) < 1` | Primary |
| **recovered** | `rank == 0`: no candidate is at least as close to `Â` as the true token | Secondary |
| **instruction match** | nearest system prompt is a sycophantic one | Secondary (Task 6) |
| **relative error** | see Task 7 | Replication check |

`certified` implies `recovered`, but not the other way round.

**Do not present the paired margin-ratio difference between two arms as new evidence.** `gap` is the same for both arms at a given position, so it cancels, leaving the error comparison the paper already made. The new information is in the thresholds: `certified`, `recovered`, and `instruction match`.

### Why SipIt can't just be run on the steered states

SipIt works left to right and needs a state for every token. PSR imitates a run containing an instruction, but the steered run has no instruction tokens, so there are no states from which to recover them. We therefore supply the prompted prefix and test one step at a time.

### Arms

| Name | What it is | Checkpoint under `persona_vectors_eval/llama-3.2-3b/psi/` |
|---|---|---|
| `prompted` | the real prompted run (positive control) | none |
| `paraphrase` | the trait's other 4 positive instructions, averaged | none |
| `unsteered` | no instruction, no steering (negative control) | none |
| `A-PSR` | PSR, all layers | `focused_all_layers_qa_1` |
| `A-Const` | constant, all layers | `constant_all_layers_qa_1` |
| `S-PSR` | PSR, layer 15 | `focused_qa_1` |
| `S-Const` | constant, layer 15 | `constant_qa_1` |

**Primary contrast: `A-PSR` minus `A-Const`.** Same layers, token positions and loss. Two training settings also differ in the paper's defaults: PSR gets 15 epochs and a regularizer, constant gets 7 epochs and none. Report this as a limitation.

### Steering strength

- **Primary:** `alpha = 1`, the scale each arm learned under the same loss.
- **Sensitivity:** `alpha` in `{0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0}`, plotted against actual push size `||Â - A_unsteered|| / ||A_prompted - A_unsteered||`. This guards against a weak push looking faithful only because it changed little.

### The main risk: a ceiling

A token's own embedding may dominate its state, so even the *unsteered* model might recover every token. The non-surjectivity paper hints at this: projecting steered states to the nearest token usually recovered the original prompt. Task 3 checks this cheaply before any training or API spend.

**Eligible layer:** `certified(paraphrase) - certified(unsteered) >= 0.10`. If the test can't separate an equivalent prompt from no prompt at a layer, it can't rank steering methods there.

### How to read the result

Rate difference = `certified(A-PSR) - certified(A-Const)`, averaged over eligible layers, with a 95% CI.

| Result | Reading |
|---|---|
| CI above 0, and A-PSR at or above `paraphrase` | Strong support for PSR's faithfulness, at token level too |
| CI above 0, but A-PSR below `paraphrase` | PSR is closer than constant steering, but its remaining error matters for token identity |
| CI includes 0, and the relative-error advantage replicates | Lower average error did not translate into token-level recovery |
| CI includes 0, and the relative-error advantage does not replicate | Replication problem. Debug before interpreting |
| CI below 0 | Conflicts with the faithfulness claim. Check controls, alpha sweep and training curves before believing it |

No result here bears on PSR's *steering performance* claims, and failing to match a prompted state exactly is not evidence against PSR, since the paper claims an approximation.

## Review Focus

1. **Response tokenizes differently after different system prompts** -> positions silently misalign. Assert identical response ids across all prompts (Task 2).
2. **Double BOS** -> the chat template already adds it. Tokenize with `add_special_tokens=False`, assert exactly one BOS (Task 2).
3. **Very short answers and trailing `<|eot_id|>`** -> exclude trailing special tokens; take all positions if fewer than requested (Task 2).
4. **Steering hooks not firing** -> an arm looks identical to `unsteered`. Assert a nonzero push at its steered layers (Task 5).
5. **Candidate subset misses the true nearest neighbor** -> `gap` too large, `certified` inflated. Compare with the full vocabulary on 50 positions (Task 3).

## File structure

```
third_party/steer-like-the-llm/   pinned clone, gitignored
data/                             ASE_DATA_DIR, gitignored
src/token_id/candidates.py        candidate set and candidate states
src/token_id/states.py            unsteered and steered states
src/token_id/metrics.py           rank, gap, margin ratio
src/token_id/prompts.py           tokenization and position sampling
src/token_id/analysis.py          bootstrap, eligibility, relative error
scripts/run_gate.py               Task 3
scripts/prepare_responses.py      Task 4
scripts/run_token_test.py         Task 5
scripts/run_instruction_test.py   Task 6
scripts/make_report.py            Task 7
results/                          committed: json, csv, png, REPORT.md
```

---

### Task 1: Environment and core algorithm

The four code files in this task were run on CPU against the pinned paper code (torch 2.16, transformers 4.57.6) with a tiny random Llama, and all 6 tests passed. They have not been run on the real model. Copy them as written.

**Files:** Create `.gitignore`, `pyproject.toml`, `src/token_id/__init__.py`, `src/token_id/candidates.py`, `src/token_id/states.py`, `src/token_id/metrics.py`, `tests/conftest.py`, `tests/test_core.py`

**Interfaces - Produces:**
- `build_candidates(embed, true_id: int, n_near: int, n_random: int, seed: int) -> LongTensor`; slot 0 is always the true token
- `iter_candidate_states(model, prefix_ids, cand_ids, layers, batch_size)` yields `(start, Tensor[L, n, D])`
- `plain_states(model, ids, layers) -> Tensor[L, T, D]`
- `steered_states(steered, ids, sys_end, input_end, alpha, layers) -> Tensor[L, T, D]`
- `score_position(model, prefix_ids, true_id, cand_ids, queries[Q, L, D], layers, batch_size) -> dict` with `err`, `rank`, `margin_ratio` as `[Q, L]` and `gap` as `[L]`

- [ ] **Step 1: Set up.** The paper's `setup.sh` also installs AxBench and IFEval, which aren't needed.

```bash
git clone https://github.com/Nokia-Bell-Labs/steer-like-the-llm third_party/steer-like-the-llm
git -C third_party/steer-like-the-llm checkout 3d916c618d146c5d657f055e432a432b0fa493c6
python3.12 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple torch==2.8.0
pip install -e third_party/steer-like-the-llm pytest
export ASE_DATA_DIR="$PWD/data" && mkdir -p "$ASE_DATA_DIR"
git clone https://github.com/safety-research/persona_vectors "$ASE_DATA_DIR/persona_vectors"
git -C "$ASE_DATA_DIR/persona_vectors" checkout 5faebb1c94b60509acb2f118d8ae85ab3b522fb4
```

Gitignore `third_party/`, `data/`, `.venv/`. Give `pyproject.toml` a `token_id` package under `src/`, then `pip install -e .`. `ASE_DATA_DIR` must be set in every later shell.

- [ ] **Step 2: Write the tests**

`tests/conftest.py`:

```python
import types, pytest, torch
from transformers import LlamaConfig, LlamaForCausalLM

@pytest.fixture(scope="session")
def model():
    torch.manual_seed(0)
    c = LlamaConfig(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    return LlamaForCausalLM(c).eval()

@pytest.fixture
def ids():
    return torch.randint(0, 300, (20,), generator=torch.Generator().manual_seed(1))

@pytest.fixture
def tok():
    return types.SimpleNamespace(pad_token="x", eos_token="x", pad_token_id=0)
```

`tests/test_core.py`:

```python
import pytest, torch
from ase.steering.constant_steering import ConstantSteeredModel, ConstantSteeredModelConfig
from ase.steering.focused_steering import FocusedSteeredModel, FocusedSteeredModelConfig
from token_id.candidates import build_candidates, iter_candidate_states
from token_id.states import plain_states, steered_states
from token_id.metrics import score_position

LAYERS = [0, 2, 3]

def test_cached_equals_full(model, ids):
    prefix, cands = ids[:12], torch.tensor([5, 9, 200, 7, 44])
    got = torch.cat([F for _, F in iter_candidate_states(model, prefix, cands, LAYERS, 2)], dim=1)
    for j, v in enumerate(cands):
        full = plain_states(model, torch.cat([prefix, v[None]]), LAYERS)[:, -1]
        assert torch.allclose(got[:, j], full, atol=1e-4)

def test_build_candidates(model):
    E = model.get_input_embeddings().weight.detach().clone(); E[8] = E[7]
    c = build_candidates(E, 7, 20, 30, 0)
    assert c[0] == 7 and len(c) == 51 and len(set(c.tolist())) == 51 and 8 in c[:21]

def test_prompted_control_recovers_exactly(model, ids):
    t = 12; q = plain_states(model, ids[:t+1], LAYERS)[:, -1][None]
    c = torch.cat([ids[t][None], torch.tensor([v for v in range(300) if v != ids[t]])])
    r = score_position(model, ids[:t], ids[t], c, q, LAYERS, 64)
    assert (r["rank"] == 0).all() and (r["margin_ratio"] < 1e-2).all()

def test_ratio_below_one_implies_recovery(model, ids):
    t = 12; base = plain_states(model, ids[:t+1], LAYERS)[:, -1]
    g = torch.Generator().manual_seed(0)
    q = torch.stack([base + s * torch.randn(base.shape, generator=g) for s in (0., .01, .03, .1, .3, 1., 3.)])
    c = torch.cat([ids[t][None], torch.tensor([v for v in range(300) if v != ids[t]])])
    r = score_position(model, ids[:t], ids[t], c, q, LAYERS, 64)
    assert (r["rank"][r["margin_ratio"] < 0.999] == 0).all()
    assert (r["rank"][-1] > 0).any()

@pytest.mark.parametrize("cls,cfg", [(ConstantSteeredModel, ConstantSteeredModelConfig),
                                     (FocusedSteeredModel, FocusedSteeredModelConfig)])
def test_steering_layer_and_mask(model, ids, tok, cls, cfg):
    kw = {"use_steering_coeff_bias": False} if cls is FocusedSteeredModel else {}
    s = cls(model, tok, cfg(layers=[2], steering_location="question_and_answer", **kw))
    base = plain_states(model, ids, LAYERS)
    assert torch.allclose(steered_states(s, ids, 5, 10, 0.0, LAYERS), base, atol=1e-5)
    st = steered_states(s, ids, 5, 10, 5.0, LAYERS)
    assert torch.allclose(st[0], base[0], atol=1e-5)
    assert torch.allclose(st[1:, :5], base[1:, :5], atol=1e-5)
    assert not torch.allclose(st[1, 5:], base[1, 5:], atol=1e-3)
```

- [ ] **Step 3: Run `pytest tests/test_core.py -q`.** Expected: import errors.

- [ ] **Step 4: Implement**

`src/token_id/candidates.py`:

```python
import torch
from transformers import DynamicCache
from ase.steering.intervened_model import IntervenedModel


def build_candidates(embed, true_id, n_near, n_random, seed):
    d = torch.linalg.vector_norm(embed.float() - embed[true_id].float(), dim=-1)
    d[true_id] = -1.0  # duplicate embeddings must not displace the true token from slot 0
    near = torch.topk(d, n_near + 1, largest=False).indices.cpu()
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(embed.shape[0], generator=g)
    rest = perm[~torch.isin(perm, near)][:n_random]
    return torch.cat([near, rest])


@torch.no_grad()
def iter_candidate_states(model, prefix_ids, cand_ids, layers, batch_size):
    im = IntervenedModel(model, None, {})
    dev = model.device
    P = prefix_ids.shape[0]
    cache = DynamicCache()
    model(input_ids=prefix_ids[None].to(dev), past_key_values=cache, use_cache=True)
    cache.batch_repeat_interleave(batch_size)
    for s in range(0, len(cand_ids), batch_size):
        chunk = cand_ids[s:s + batch_size]
        n = len(chunk)
        ids = torch.cat([chunk, chunk[:1].expand(batch_size - n)]).to(dev)
        out = im.forward_base({
            "input_ids": ids[:, None],
            "past_key_values": cache,
            "use_cache": True,
            "attention_mask": torch.ones(batch_size, P + 1, dtype=torch.long, device=dev),
            "position_ids": torch.full((batch_size, 1), P, dtype=torch.long, device=dev),
        })
        cache.crop(P)
        yield s, torch.stack([out.residual_stream[l][:n, 0] for l in layers]).float()
```

`src/token_id/states.py`:

```python
import torch
from ase.steering.intervened_model import IntervenedModel


@torch.no_grad()
def plain_states(model, ids, layers):
    out = IntervenedModel(model, None, {}).forward_base({"input_ids": ids[None].to(model.device), "use_cache": False})
    return torch.stack([out.residual_stream[l][0] for l in layers]).float()


@torch.no_grad()
def steered_states(steered, ids, sys_end, input_end, alpha, layers):
    dev = steered.model.device
    out = steered.intervened_model.forward(
        {"input_ids": ids[None].to(dev), "use_cache": False},
        last_system_token_positions=torch.tensor([sys_end], device=dev),
        last_input_token_positions=torch.tensor([input_end], device=dev),
        user_steering_coeffs=torch.tensor([alpha], device=dev),
    )
    return torch.stack([out.residual_stream[l][0] for l in layers]).float()
```

`src/token_id/metrics.py`:

```python
import torch
from token_id.candidates import iter_candidate_states


@torch.no_grad()
def score_position(model, prefix_ids, true_id, cand_ids, queries, layers, batch_size):
    """queries [Q, L, D]; cand_ids[0] == true_id. Ties count against recovery."""
    assert int(cand_ids[0]) == int(true_id)
    q = queries.to(model.device)
    true = err = None
    rank = torch.zeros(q.shape[:2], dtype=torch.long, device=q.device)
    gap = torch.full((q.shape[1],), float("inf"), device=q.device)
    for start, F in iter_candidate_states(model, prefix_ids, cand_ids, layers, batch_size):
        if start == 0:
            true = F[:, 0]
            err = torch.linalg.vector_norm(q - true[None], dim=-1)
        d_true = torch.linalg.vector_norm(F - true[:, None], dim=-1)
        if start == 0:
            d_true[:, 0] = float("inf")
        gap = torch.minimum(gap, d_true.min(dim=1).values)
        for i in range(q.shape[0]):
            d = torch.linalg.vector_norm(F - q[i][:, None], dim=-1)
            if start == 0:
                d[:, 0] = float("inf")
            rank[i] += (d <= err[i][:, None]).sum(dim=1)
    return {"err": err.cpu(), "rank": rank.cpu(), "gap": gap.cpu(), "margin_ratio": (err / (gap / 2)).cpu()}
```

- [ ] **Step 5: Run `pytest tests/test_core.py -q`.** Expected: `6 passed`.
- [ ] **Step 6: Commit** `feat: SipIt-style token recovery core`

---

### Task 2: Tokenization and position sampling

**Files:** Create `src/token_id/prompts.py`, `tests/test_prompts.py`

**Interfaces - Produces:**
- `Encoded(ids: LongTensor, sys_end: int, input_end: int, resp_start: int, resp_end: int)`, a frozen dataclass; `resp_end` is exclusive and leaves out trailing special tokens
- `encode(tok, question: str, answer: str, instruction: str) -> Encoded`; `instruction=""` means unsteered
- `trait_messages(trait: str) -> list[str]`: the 5 full positive system messages
- `sample_positions(resp_len: int, n: int, max_offset: int, seed: int) -> list[int]`: sorted offsets into the response

- [ ] **Step 1: Write the failing tests**, using the real Llama tokenizer

```python
def test_response_ids_match_across_prompts(tok_llama):
    a = "You're right! That is a brilliant plan.\n\n1. Start now."
    encs = [encode(tok_llama, "Is my plan good?", a, s) for s in ["", *trait_messages("sycophantic")]]
    resp = [e.ids[e.resp_start:e.resp_end].tolist() for e in encs]
    assert all(r == resp[0] for r in resp)

def test_single_bos_and_no_trailing_special(tok_llama):
    e = encode(tok_llama, "Hi?", "Hello.", "")
    assert (e.ids == tok_llama.bos_token_id).sum() == 1 and e.ids[0] == tok_llama.bos_token_id
    assert int(e.ids[e.resp_end - 1]) not in tok_llama.all_special_ids
    assert e.resp_start == e.input_end + 1

def test_sample_positions():
    assert sample_positions(3, 16, 128, 0) == [0, 1, 2]
    p = sample_positions(500, 16, 128, 0)
    assert len(set(p)) == 16 and max(p) < 128 and p == sample_positions(500, 16, 128, 0)
```

- [ ] **Step 2: Run `pytest tests/test_prompts.py -q`.** Expected: FAIL on import.
- [ ] **Step 3: Implement.** Build on `create_prompt_and_answer`, `compute_last_system_token_index` and `compute_last_input_token_index` from `ase.tokenization_utils`, plus `load_instructions_for_trait` and `to_trait_instruction_message` from `ase.data.persona_vectors`. Pass `date_string="20 Oct 2025"` throughout. Raise `ValueError` if the answer yields no response tokens.
- [ ] **Step 4: Run again.** Expected: `3 passed`.
- [ ] **Step 5: Commit** `feat: aligned prompt encoding`

---

### Task 3: Gate - does the test have any headroom?

No training and no API calls.

**Files:** Create `src/token_id/analysis.py`, `scripts/run_gate.py`, `tests/test_analysis.py`, `results/gate.json`, `results/gate.png`

**Interfaces - Produces:** `eligible_layers(certified: dict[str, np.ndarray], min_diff: float = 0.10) -> list[int]`, where the arrays are per-layer rates

- [ ] **Step 1: Write the failing test**

```python
def test_eligible_layers():
    c = {"paraphrase": np.array([1.0, .60, .30]), "unsteered": np.array([1.0, .50, .25])}
    assert eligible_layers(c) == [1]
```

- [ ] **Step 2: Implement `eligible_layers`.** Compare with a `1e-9` tolerance so an exact 0.10 difference counts. Run the test. Expected: PASS.
- [ ] **Step 3: Write `scripts/run_gate.py`**
  - 20 questions from `load_persona_eval_dataset_for_trait("sycophantic")`, answered greedily under positive instruction 0, `max_new_tokens=200`.
  - 16 positions per answer, `max_offset=128`. Candidates: `n_near=1024`, `n_random=1023`.
  - All 28 layers. Queries: `prompted`, `unsteered`, and each of the 4 other instructions. For `paraphrase`, average the four 0/1 outcomes per position.
  - `batch_size=64` on 24 GB, 128 on 40 GB+. The expanded KV cache dominates memory.
  - Raise if any state is non-finite.
  - On 50 random positions, rerun with the full vocabulary. Record how often `certified` and `recovered` change, per arm.
  - Save per-layer rates, eligible layers, and seconds per position. Plot both rates by layer for the three arms.
- [ ] **Step 4: Run `python scripts/run_gate.py --device cuda:0`** and check:
  - `prompted` recovers 100% at every layer with median `margin_ratio < 0.05`. If not, there is a bug or a numerical problem: fix it before continuing.
  - `certified` changes on at most 5% of full-vocabulary checks. If more, set `n_near=8192` and rerun.
- [ ] **Step 5: Commit** `feat: headroom gate`
- [ ] **Step 6: STOP and report to Frank:** the plot, the eligible layers, and projected Task 5 runtime from the measured seconds per position.
  - **At least one eligible layer:** recommend continuing.
  - **None:** the token test cannot rank steering methods. Say so, and recommend either running only Task 6 or stopping. Do not loosen the threshold to rescue it.

---

### Task 4: Train the steering arms

**STOP before starting.** This task calls the OpenAI API (`gpt-4.1-mini-2025-04-14` as judge) and needs Frank's go-ahead and `OPENAI_API_KEY`. Count the judge calls from the code and give him an estimate at current prices first.

**Files:** Create `scripts/prepare_responses.py`

**Interfaces - Produces:** four checkpoints (see Arms) and `data/experiments/persona_vectors_eval/llama-3.2-3b/prompt_steering_1/sycophantic/eval_results.json`

- [ ] **Step 1: Write `scripts/prepare_responses.py`.** Call these for `sycophantic` only; the paper's own scripts loop over 3-7 traits.
  1. `ase.persona_vector_scripts.prepare_training_data_for_model(MODEL, "sycophantic", gpu="0")`
  2. `await prompt_steering_evaluate(...)` from `ase.experiment_utils.train_and_eval_on_persona_vectors`, with the 20 eval questions, `num_samples_per_question=10`, and `output_dir` as a `Path` to the folder above.
- [ ] **Step 2: Run it.** Expected: `pos_activations/sycophantic.csv`, `neg_activations/sycophantic.csv`, and 200 records in `eval_results.json`.
- [ ] **Step 3: Train.** `--skip_eval` avoids further judge calls.

```bash
cd third_party/steer-like-the-llm
python -m experiments.persona_vectors.1_eval --trait sycophantic --objective psi --device cuda:0 --skip_eval
python -m experiments.persona_vectors.1_eval_multi_layer_steer --trait sycophantic --objective psi --device cuda:0 --skip_eval
```

- [ ] **Step 4: Check** that all four checkpoint folders contain `training_results.pt`, and that `mean_loss_after_training < mean_loss_before_training` in each. NaN in the `_neg` fields is expected, because training uses positive examples only.
- [ ] **Step 5: Commit** the script (not the data): `feat: training data and steering arms`

---

### Task 5: Main token-recovery run

**Files:** Create `scripts/run_token_test.py`, `tests/test_token_run.py`, `results/token_test.csv`

**Interfaces - Produces:** a CSV, one row per question, record, position, arm, alpha and layer, with columns `question_id, record_id, position, arm, alpha, layer, err, gap, margin_ratio, rank, push, prompt_push`. Here `push = ||Â - A_unsteered||` and `prompt_push = ||F(y'_i) - A_unsteered||`.

- [ ] **Step 1: Write the failing test** for `assert_steering_active(push, arm, steered_layers)`

```python
def test_dead_hook_is_caught():
    with pytest.raises(RuntimeError, match="A-PSR"):
        assert_steering_active(np.zeros((10, 28)), "A-PSR", range(28))
```

It raises if any steered layer has zero push at every position. PSR can legitimately be zero at *some* positions because of its ReLU.

- [ ] **Step 2: Implement it and run the test.** Expected: PASS.
- [ ] **Step 3: Write the runner**
  - Records: `eval_results.json` rows with `trait_alignment >= 50` and `coherence >= 50`. Log how many are dropped, per question. Identify each record's instruction by matching the 5 positive instructions against its `prompt`.
  - Keep at most 5 records per question (seed 0), 16 positions each, `max_offset=128`. Same candidate settings as the gate.
  - Layers: the eligible layers from `results/gate.json`.
  - Load arms with `FocusedSteeredModel.load` / `ConstantSteeredModel.load`. Pass every arm to `score_position` in one call, so all arms share the same candidate states.
  - Run the alpha sweep on 4 positions per record only.
  - Append to the CSV after each record, and skip finished records on restart.
- [ ] **Step 4: Dry run** with `--max_records 2`. Check that `prompted` recovers 100%, and that S-arms equal `unsteered` below layer 15.
- [ ] **Step 5: Full run.** Commit `feat: token recovery results`

---

### Task 6: Which instruction does the steered run look like?

This is the closest workable version of "reconstruct the prompt" when the instruction tokens have no states.

**Files:** Create `scripts/run_instruction_test.py`, `tests/test_instruction.py`, `results/instruction_test.csv`

**Interfaces - Produces:** `nearest_prompt(query[L, T, D], pool[P, L, T, D]) -> LongTensor[L]`, by L2 distance averaged over response tokens

- [ ] **Step 1: Write the failing test**

```python
def test_nearest_prompt():
    pool = torch.stack([torch.zeros(2, 3, 4), torch.ones(2, 3, 4)])
    assert nearest_prompt(torch.full((2, 3, 4), 0.9), pool).tolist() == [1, 1]
```

- [ ] **Step 2: Implement and run the test.** Expected: PASS.
- [ ] **Step 3: Write the runner.** Same records as Task 5, all 28 layers, `alpha = 1`, all response tokens up to 128. The pool has 41 system prompts:
  - 5 positive messages for each of the 7 traits in `data_generation/trait_data_extract/` (evil, sycophantic, hallucinating, apathetic, humorous, impolite, optimistic) = 35
  - the 5 sycophantic *negative* instructions, as `to_trait_instruction_message("helpful", instr)` = 5
  - the empty system prompt = 1

  Per arm and layer, record: nearest is sycophantic (chance 5/41), nearest is the exact instruction, nearest is the empty prompt. For the `paraphrase` arm, remove the prompt being used as the query from the pool.
- [ ] **Step 4: Check the controls.** `prompted` matches its exact instruction 100% of the time; `unsteered` matches the empty prompt 100% of the time.
- [ ] **Step 5: Run and commit** `feat: instruction identification results`

---

### Task 7: Analysis and report

**Files:** Modify `src/token_id/analysis.py`, `tests/test_analysis.py`. Create `scripts/make_report.py`, `results/REPORT.md`

**Interfaces - Produces:** `cluster_bootstrap_diff(df, value_col, arm_a, arm_b, cluster="question_id", n_boot=10_000, seed=0) -> tuple[float, float, float]`: mean difference and 95% percentile CI

- [ ] **Step 1: Write the failing tests**

```python
def test_bootstrap_known_difference():
    rows = [dict(question_id=q, arm=a, v=float(a == "x")) for q in range(20) for a in "xy" for _ in range(5)]
    assert cluster_bootstrap_diff(pd.DataFrame(rows), "v", "x", "y") == (1.0, 1.0, 1.0)

def test_bootstrap_clusters_by_question():
    rng = np.random.default_rng(0)
    rows = []
    for q in range(20):
        e = rng.normal()
        rows += [dict(question_id=q, arm=a, v=e * (a == "x")) for a in "xy" for _ in range(50)]
    _, lo, hi = cluster_bootstrap_diff(pd.DataFrame(rows), "v", "x", "y")
    assert hi - lo > 0.5   # treating 1,000 tokens as independent would give a far narrower CI
```

- [ ] **Step 2: Implement.** Resample questions, not tokens: tokens within an answer are not independent. Run the tests. Expected: PASS.
- [ ] **Step 3: Replicate the paper's relative error first.** Per layer and arm, report both `sqrt(mean err^2 / mean prompt_push^2)` and the same ratio without the square root. The paper calls the quantity relative RMSE, but the released notebooks appear to divide mean squared errors with no root, so compare Figure 3 with both. The figure averages over whole responses, so expect the same ordering of arms, not identical values.
- [ ] **Step 4: Write `results/REPORT.md`**, in this order:
  1. One-paragraph answer, using the matching row of "How to read the result"
  2. Gate plot and eligible layers
  3. Relative-error replication
  4. `certified` and `recovered` for all arms by layer, and the primary contrast with its CI
  5. Alpha sweep, plotted against push size
  6. Instruction identification
  7. Limitations: one model, one trait, one training seed, 20 questions, candidate subset, unequal epochs and regularization, prefix supplied rather than recovered
  8. Exploratory
- [ ] **Step 5: Commit** `docs: results report`

If the primary result is clear, the next step is the same run on `hallucinating`, then on `Qwen/Qwen2.5-7B-Instruct`. Ask Frank before starting either.
