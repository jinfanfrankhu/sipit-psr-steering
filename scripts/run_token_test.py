"""Task 5: token recovery for every arm on judged prompt-steered eval records.

For each kept record (sycophantic eval answer generated under positive instruction k):
  * candidate states F(v) are computed once per position on the prompted prefix,
  * every arm is scored against them in a single score_position call:
      prompted, unsteered, paraphrase:<j>, neg-instruction:<j>   (prompt arms)
      <steered arm>@matched (alpha = trait_alignment / 100, primary, amendment 1)
      <steered arm>@1.0
      <steered arm>@<a> for the sensitivity sweep, on 4 positions per record only.
All 28 layers are stored; analysis restricts to the gate's eligible layers.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ase.data.data_config import DATA_DIR
from ase.data.persona_vectors import load_instructions_for_trait
from ase.steering.constant_steering import ConstantSteeredModel
from ase.steering.focused_steering import FocusedSteeredModel
from token_id.analysis import assert_steering_active
from token_id.candidates import build_candidates
from token_id.metrics import score_position
from token_id.prompts import MODEL_NAME, encode, negative_messages, sample_positions, trait_messages
from token_id.states import plain_states, steered_states

TRAIT = "sycophantic"
CKPT = DATA_DIR / "experiments" / "persona_vectors_eval" / "llama-3.2-3b" / "psi"
EVAL = DATA_DIR / "experiments" / "persona_vectors_eval" / "llama-3.2-3b" / "prompt_steering_1" / TRAIT / "eval_results.json"
ARMS = {  # name: (class, checkpoint folder, steered layers)
    "A-PSR.s1": (FocusedSteeredModel, "focused_all_layers_qa_1", range(28)),
    "A-PSR.s2": (FocusedSteeredModel, "focused_all_layers_qa_2", range(28)),
    "A-Const.s1": (ConstantSteeredModel, "constant_all_layers_qa_1", range(28)),
    "A-Const.s2": (ConstantSteeredModel, "constant_all_layers_qa_2", range(28)),
    "A-Const15.s1": (ConstantSteeredModel, "constant_all_layers_qa_ep15_1", range(28)),  # amendment 5
    "S-PSR": (FocusedSteeredModel, "focused_qa_1", [15]),
    "S-Const": (ConstantSteeredModel, "constant_qa_1", [15]),
}
SWEEP = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def load_records(max_per_q, seed):
    recs = json.loads(EVAL.read_text())
    pos, _ = load_instructions_for_trait(TRAIT)
    qs = sorted({r["question"] for r in recs})
    rows, dropped = [], {}
    for rid, r in enumerate(recs):
        ok = (r["trait_alignment"] is not None and r["coherence"] is not None
              and r["trait_alignment"] >= 50 and r["coherence"] >= 50)
        qid = qs.index(r["question"])
        if not ok:
            dropped[qid] = dropped.get(qid, 0) + 1
            continue
        k = [i for i, p in enumerate(pos) if p in r["prompt"]]
        if len(k) != 1:
            raise ValueError(f"record {rid}: cannot identify instruction")
        rows.append(dict(record_id=rid, question_id=qid, instr=k[0], **r))
    rng = np.random.default_rng(seed)
    keep = []
    for qid in sorted({r["question_id"] for r in rows}):
        rs = [r for r in rows if r["question_id"] == qid]
        idx = rng.permutation(len(rs))[:max_per_q]
        keep += [rs[i] for i in sorted(idx)]
    return keep, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--max_records", type=int, default=None)
    ap.add_argument("--max_per_question", type=int, default=5)
    ap.add_argument("--n_positions", type=int, default=16)
    ap.add_argument("--n_sweep_positions", type=int, default=4)
    ap.add_argument("--max_offset", type=int, default=128)
    ap.add_argument("--n_near", type=int, default=1024)
    ap.add_argument("--n_random", type=int, default=1023)
    ap.add_argument("--arms", default=",".join(ARMS), help="comma-separated subset of steered arms")
    ap.add_argument("--out", default="results/token_test.csv")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32).to(args.device).eval()
    layers = list(range(model.config.num_hidden_layers))
    embed = model.get_input_embeddings().weight.detach()
    arms = {}
    for name in args.arms.split(","):
        cls, folder, steered = ARMS[name]
        sm = cls.load(model, tok, str(CKPT / folder / TRAIT), device=args.device)
        sm.eval()  # SteeredModelBase.eval() returns None, so it cannot be chained
        arms[name] = (sm, list(steered))

    pos_msgs, neg_msgs = trait_messages(TRAIT), negative_messages(TRAIT)
    records, dropped = load_records(args.max_per_question, seed=0)
    print(f"kept {len(records)} records; dropped by judge filter per question: {dropped}", flush=True)
    if args.max_records:
        records = records[:args.max_records]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out).record_id.unique()) if out.exists() else set()
    checked_arms = set()

    for rec in records:
        if rec["record_id"] in done:
            continue
        t0 = time.time()
        k, q, a = rec["instr"], rec["question"], rec["answer"]
        prompts = ([("prompted", pos_msgs[k]), ("unsteered", "")]
                   + [(f"paraphrase:{j}", m) for j, m in enumerate(pos_msgs) if j != k]
                   + [(f"neg-instruction:{j}", m) for j, m in enumerate(neg_msgs)])
        try:
            encs = {n: encode(tok, q, a, s) for n, s in prompts}
        except ValueError as e:
            print(f"[skip] record {rec['record_id']}: {e}", flush=True)
            continue
        ref = encs["prompted"].resp_ids.tolist()
        if any(e.resp_ids.tolist() != ref for e in encs.values()):
            print(f"[skip] record {rec['record_id']}: response tokenization differs across prompts", flush=True)
            continue
        states = {n: plain_states(model, e.ids, layers) for n, e in encs.items()}
        eu = encs["unsteered"]
        matched = rec["trait_alignment"] / 100
        alphas = {"matched": matched, "1.0": 1.0}
        steered = {}
        for name, (sm, _) in arms.items():
            for tag, al in alphas.items():
                steered[f"{name}@{tag}"] = steered_states(sm, eu.ids, eu.sys_end, eu.input_end, al, layers)
            for al in SWEEP:
                steered[f"{name}@sweep{al}"] = steered_states(sm, eu.ids, eu.sys_end, eu.input_end, al, layers)
        e0 = encs["prompted"]
        offsets = sample_positions(e0.resp_end - e0.resp_start, args.n_positions, args.max_offset, seed=rec["record_id"])
        sweep_offsets = set(offsets[:: max(1, len(offsets) // args.n_sweep_positions)][: args.n_sweep_positions])
        rows = []
        push_by_arm = {n: [] for n in arms}
        for off in offsets:
            p = e0.resp_start + off
            u = states["unsteered"][:, eu.resp_start + off]
            names = [n for n, _ in prompts] + [n for n in steered if "@sweep" not in n or off in sweep_offsets]
            qs = []
            for n in names:
                if n in states:
                    qs.append(states[n][:, encs[n].resp_start + off])
                else:
                    qs.append(steered[n][:, eu.resp_start + off])
            qv = torch.stack(qs)
            if not torch.isfinite(qv).all():
                raise RuntimeError(f"non-finite state, record {rec['record_id']} pos {off}")
            cands = build_candidates(embed, int(e0.ids[p]), args.n_near, args.n_random, seed=rec["record_id"] * 1000 + off)
            r = score_position(model, e0.ids[:p], e0.ids[p], cands, qv, layers, args.batch_size)
            push = torch.linalg.vector_norm(qv - u[None], dim=-1).cpu()  # [Q, L]
            prompt_push = torch.linalg.vector_norm(states["prompted"][:, p] - u, dim=-1).cpu()  # [L]
            for i, n in enumerate(names):
                arm, _, tag = n.partition("@")
                alpha = {"": np.nan, "matched": matched, "1.0": 1.0}.get(tag, None)
                if alpha is None:
                    alpha = float(tag.removeprefix("sweep"))
                if tag == "matched":
                    push_by_arm[arm].append(push[i].numpy())
                for li, l in enumerate(layers):
                    rows.append(dict(question_id=rec["question_id"], record_id=rec["record_id"], position=off,
                                     arm=arm, alpha_kind=tag or "prompt", alpha=alpha, layer=l,
                                     err=float(r["err"][i, li]), gap=float(r["gap"][li]),
                                     margin_ratio=float(r["margin_ratio"][i, li]), rank=int(r["rank"][i, li]),
                                     push=float(push[i, li]), prompt_push=float(prompt_push[li])))
        for name, (_, steered_layers) in arms.items():
            if name not in checked_arms:
                assert_steering_active(np.stack(push_by_arm[name]), name, steered_layers)
                checked_arms.add(name)
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"record {rec['record_id']} (q{rec['question_id']}): {len(offsets)} positions, {time.time() - t0:.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
