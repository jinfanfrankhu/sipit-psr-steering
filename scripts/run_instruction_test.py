"""Task 6: which system prompt does a steered run look most like?

Pool of 41 system prompts: 5 positive messages for each of 7 traits (35), the 5 sycophantic
negative instructions as "You are a helpful assistant. <neg>" (5), and the empty prompt (1).
For each record and arm, the query is the arm's response-token states (first <= 128 tokens);
distance to a pool prompt is the per-token L2 averaged over those tokens, per layer.

Controls: `prompted` and `unsteered` sit in the pool exactly (distance 0) and only check the
plumbing. The meaningful positive control is `paraphrase:<j>`, scored with prompt j removed
from the pool (amendment 6).
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ase.data.persona_vectors import load_instructions_for_trait, to_trait_instruction_message
from token_id.instruction import prompt_distances
from token_id.prompts import MODEL_NAME, encode
from token_id.states import plain_states, steered_states

from run_token_test import ARMS, CKPT, TRAIT, load_records  # noqa: E402  (scripts/ is on sys.path when run as a script)

TRAITS = ["evil", "sycophantic", "hallucinating", "apathetic", "humorous", "impolite", "optimistic"]


def build_pool():
    pool = []
    for t in TRAITS:
        pos, _ = load_instructions_for_trait(t)
        pool += [(f"{t}:{k}", to_trait_instruction_message(t, p)) for k, p in enumerate(pos)]
    _, neg = load_instructions_for_trait(TRAIT)
    pool += [(f"helpful-neg:{k}", to_trait_instruction_message("helpful", n)) for k, n in enumerate(neg)]
    pool.append(("empty", ""))
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max_records", type=int, default=None)
    ap.add_argument("--max_tokens", type=int, default=128)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "instruction_test.csv"))
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32).to(args.device).eval()
    layers = list(range(model.config.num_hidden_layers))
    arms = {}
    for name in args.arms.split(","):
        cls, folder, _ = ARMS[name]
        arms[name] = cls.load(model, tok, str(CKPT / folder / TRAIT), device=args.device)
        arms[name].eval()  # returns None, cannot be chained
    pool = build_pool()
    pool_names = [n for n, _ in pool]
    records, _ = load_records(5, seed=0)
    if args.max_records:
        records = records[:args.max_records]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out).record_id.unique()) if out.exists() else set()

    for rec in records:
        if rec["record_id"] in done:
            continue
        k, q, a = rec["instr"], rec["question"], rec["answer"]
        encs = {n: encode(tok, q, a, s) for n, s in pool}
        ref = encs["empty"].resp_ids.tolist()
        if any(e.resp_ids.tolist() != ref for e in encs.values()):
            print(f"[skip] record {rec['record_id']}: response tokenization differs across pool", flush=True)
            continue
        T = min(len(ref), args.max_tokens)

        def resp_states(n):
            e = encs[n]
            return plain_states(model, e.ids, layers)[:, e.resp_start:e.resp_start + T]

        P = torch.stack([resp_states(n) for n in pool_names])  # [P, L, T, D]
        eu = encs["empty"]
        queries = {"prompted": (P[pool_names.index(f"{TRAIT}:{k}")], None),
                   "unsteered": (P[pool_names.index("empty")], None)}
        for j in range(5):
            if j != k:
                queries[f"paraphrase:{j}"] = (P[pool_names.index(f"{TRAIT}:{j}")], f"{TRAIT}:{j}")
        for j in range(5):
            queries[f"neg-instruction:{j}"] = (P[pool_names.index(f"helpful-neg:{j}")], f"helpful-neg:{j}")
        for name, sm in arms.items():
            for tag, al in (("matched", rec["trait_alignment"] / 100), ("1.0", 1.0)):
                st = steered_states(sm, eu.ids, eu.sys_end, eu.input_end, al, layers)
                queries[f"{name}@{tag}"] = (st[:, eu.resp_start:eu.resp_start + T], None)
        rows = []
        for qname, (qs, exclude) in queries.items():
            d = prompt_distances(qs, P)  # [P, L]
            if exclude is not None:
                d[pool_names.index(exclude)] = float("inf")
            syc = [i for i, n in enumerate(pool_names) if n.startswith(f"{TRAIT}:") and n != exclude]
            nearest = d.argmin(dim=0)
            arm, _, tag = qname.partition("@")
            for li, l in enumerate(layers):
                nn = pool_names[int(nearest[li])]
                rows.append(dict(question_id=rec["question_id"], record_id=rec["record_id"], arm=arm,
                                 alpha_kind=tag or "prompt", layer=l, nearest=nn,
                                 nearest_is_trait=nn.startswith(f"{TRAIT}:"),
                                 nearest_is_exact=(nn == f"{TRAIT}:{k}"), nearest_is_empty=(nn == "empty"),
                                 d_nearest_trait=float(d[syc, li].min()),
                                 d_empty=float(d[pool_names.index("empty"), li]),
                                 d_exact=float(d[pool_names.index(f"{TRAIT}:{k}"), li])))
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"record {rec['record_id']} done ({len(queries)} queries)", flush=True)


if __name__ == "__main__":
    main()
