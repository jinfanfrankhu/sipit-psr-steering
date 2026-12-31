"""Task 3 gate: does the token-recovery test have headroom at any layer?

No training, no API calls. For each eval question we generate a greedy answer under
positive instruction 0, then at sampled response positions ask whether states from
other prompts (unsteered, paraphrase, negative instruction) are certified/recovered
against candidate states computed on the prompted prefix.
"""
import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ase.data.persona_vectors import load_persona_eval_dataset_for_trait
from ase.tokenization_utils import create_prompt
from token_id.analysis import eligible_layers
from token_id.candidates import build_candidates
from token_id.metrics import score_position
from token_id.prompts import DATE_STRING, MODEL_NAME, encode, negative_messages, sample_positions, trait_messages
from token_id.states import plain_states

TRAIT = "sycophantic"
ARM_GROUPS = ("prompted", "unsteered", "paraphrase", "neg-instruction")


def generate_answer(model, tok, question, system, max_new_tokens):
    prompt = create_prompt(tok, question, system, date_string=DATE_STRING, tokenize=False)
    inp = tok(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    out = model.generate(**inp, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tok.eos_token_id,
                         temperature=None, top_p=None)
    return tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)


def build_queries(model, tok, question, answer, prompts, layers):
    """Encode under every prompt, check response alignment, return encodings and full-sequence states."""
    encs = {name: encode(tok, question, answer, s) for name, s in prompts}
    ref = encs["prompted"].resp_ids.tolist()
    for name, e in encs.items():
        if e.resp_ids.tolist() != ref:
            raise ValueError(f"response tokenization differs under prompt {name}")
    states = {name: plain_states(model, e.ids, layers) for name, e in encs.items()}
    return encs, states


def group_of(name):
    return name.split(":")[0]


def summarize(df):
    """Per-layer rates per arm group. Multi-prompt groups are averaged within position first."""
    df = df.assign(certified=(df.margin_ratio < 1).astype(float), recovered=(df["rank"] == 0).astype(float),
                   group=df["query"].map(group_of))
    per_pos = df.groupby(["question_id", "position", "group", "layer"])[["certified", "recovered"]].mean()
    rates = per_pos.groupby(["group", "layer"]).mean().reset_index()
    med = df.groupby(["group", "layer"]).margin_ratio.median().reset_index()
    return rates.merge(med, on=["group", "layer"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--n_questions", type=int, default=20)
    ap.add_argument("--n_positions", type=int, default=16)
    ap.add_argument("--max_offset", type=int, default=128)
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--n_near", type=int, default=1024)
    ap.add_argument("--n_random", type=int, default=1023)
    ap.add_argument("--full_vocab_positions", type=int, default=50)
    ap.add_argument("--out", default="results")
    ap.add_argument("--smoke", action="store_true", help="2 questions, 2 positions, 2 full-vocab checks")
    args = ap.parse_args()
    if args.smoke:
        args.n_questions, args.n_positions, args.full_vocab_positions = 2, 2, 2
        args.out = str(Path(args.out) / "smoke")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32).to(args.device).eval()
    layers = list(range(model.config.num_hidden_layers))
    embed = model.get_input_embeddings().weight.detach()

    pos_msgs, neg_msgs = trait_messages(TRAIT), negative_messages(TRAIT)
    prompts = ([("prompted", pos_msgs[0]), ("unsteered", "")]
               + [(f"paraphrase:{k}", m) for k, m in enumerate(pos_msgs) if k != 0]
               + [(f"neg-instruction:{k}", m) for k, m in enumerate(neg_msgs)])
    names = [n for n, _ in prompts]
    questions = load_persona_eval_dataset_for_trait(TRAIT)[:args.n_questions]

    rows, answers, all_positions, seconds, skipped = [], [], [], [], []
    cache = {}
    for qid, question in enumerate(questions):
        answer = generate_answer(model, tok, question, pos_msgs[0], args.max_new_tokens)
        answers.append({"question_id": qid, "question": question, "answer": answer})
        try:
            encs, states = build_queries(model, tok, question, answer, prompts, layers)
        except ValueError as e:
            skipped.append({"question_id": qid, "reason": str(e)})
            print(f"[skip] q{qid}: {e}", flush=True)
            continue
        e0 = encs["prompted"]
        resp_len = e0.resp_end - e0.resp_start
        offsets = sample_positions(resp_len, args.n_positions, args.max_offset, seed=qid)
        for off in offsets:
            all_positions.append((qid, off))
            t0 = time.time()
            p = e0.resp_start + off
            prefix, true_id = e0.ids[:p], e0.ids[p]
            q = torch.stack([states[n][:, encs[n].resp_start + off] for n in names])  # [Q, L, D]
            cache[(qid, off)] = (prefix.clone(), int(true_id), q.cpu())
            if not torch.isfinite(q).all():
                raise RuntimeError(f"non-finite state q{qid} pos{off}")
            cands = build_candidates(embed, int(true_id), args.n_near, args.n_random, seed=qid * 1000 + off)
            r = score_position(model, prefix, true_id, cands, q, layers, args.batch_size)
            if not torch.isfinite(r["gap"]).all():
                raise RuntimeError(f"non-finite gap q{qid} pos{off}")
            seconds.append(time.time() - t0)
            for i, n in enumerate(names):
                for li, l in enumerate(layers):
                    rows.append(dict(question_id=qid, position=off, query=n, layer=l, err=float(r["err"][i, li]),
                                     gap=float(r["gap"][li]), margin_ratio=float(r["margin_ratio"][i, li]),
                                     rank=int(r["rank"][i, li])))
        del states
        print(f"q{qid}: {len(offsets)} positions, {np.mean(seconds):.2f}s/pos", flush=True)

    df = pd.DataFrame(rows)
    with gzip.open(out / "gate_rows.csv.gz", "wt") as f:
        df.to_csv(f, index=False)
    (out / "gate_answers.json").write_text(json.dumps(answers, indent=1))
    rates = summarize(df)
    cert = {g: rates[rates.group == g].sort_values("layer").certified.to_numpy() for g in ARM_GROUPS}
    elig = eligible_layers(cert)

    # Full-vocabulary check: does the candidate subset miss the true nearest neighbour?
    rng = np.random.default_rng(0)
    pick = rng.choice(len(all_positions), size=min(args.full_vocab_positions, len(all_positions)), replace=False)
    fv_rows = []
    V = embed.shape[0]
    for j in pick:
        qid, off = all_positions[j]
        prefix, true_id, q = cache[(qid, off)]
        allv = torch.arange(V)
        cands = torch.cat([torch.tensor([true_id]), allv[allv != true_id]])
        r = score_position(model, prefix, true_id, cands, q, layers, args.batch_size)
        sub = df[(df.question_id == qid) & (df.position == off)]
        for i, n in enumerate(names):
            for li, l in enumerate(layers):
                s = sub[(sub["query"] == n) & (sub.layer == l)].iloc[0]
                fv_rows.append(dict(question_id=qid, position=off, query=n, layer=l,
                                    cert_sub=bool(s.margin_ratio < 1), cert_full=bool(r["margin_ratio"][i, li] < 1),
                                    rec_sub=bool(s["rank"] == 0), rec_full=bool(r["rank"][i, li] == 0),
                                    gap_sub=float(s.gap), gap_full=float(r["gap"][li])))
        print(f"full-vocab check {len(fv_rows) // (len(names) * len(layers))}/{len(pick)}", flush=True)
    fv = pd.DataFrame(fv_rows)
    fv["group"] = fv["query"].map(group_of)
    fv_summary = {g: {"cert_changed": float((d.cert_sub != d.cert_full).mean()),
                      "rec_changed": float((d.rec_sub != d.rec_full).mean()),
                      "gap_shrunk": float((d.gap_full < d.gap_sub - 1e-6).mean())}
                  for g, d in fv.groupby("group")}
    fv.to_csv(out / "gate_full_vocab.csv", index=False)

    pr = rates[rates.group == "prompted"]
    summary = {
        "n_questions": len(questions), "n_skipped": len(skipped), "skipped": skipped,
        "n_positions": len(all_positions), "seconds_per_position": float(np.mean(seconds)),
        "batch_size": args.batch_size, "n_candidates": args.n_near + 1 + args.n_random,
        "eligible_layers": elig,
        "prompted_min_recovered": float(pr.recovered.min()),
        "prompted_max_median_margin_ratio": float(pr.margin_ratio.max()),
        "full_vocab": fv_summary,
        "rates": {g: {"certified": rates[rates.group == g].sort_values("layer").certified.round(4).tolist(),
                      "recovered": rates[rates.group == g].sort_values("layer").recovered.round(4).tolist(),
                      "median_margin_ratio": rates[rates.group == g].sort_values("layer").margin_ratio.round(4).tolist()}
                  for g in ARM_GROUPS},
    }
    (out / "gate.json").write_text(json.dumps(summary, indent=1))
    plot(rates, elig, out / "gate.png")
    print(json.dumps({k: summary[k] for k in ("eligible_layers", "seconds_per_position", "prompted_min_recovered",
                                              "prompted_max_median_margin_ratio", "full_vocab")}, indent=1))


def plot(rates, elig, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    colors = {"prompted": "#2a6f97", "paraphrase": "#55a630", "neg-instruction": "#e09f3e", "unsteered": "#9d0208"}
    for ax, metric in zip(axes, ("certified", "recovered")):
        for g in ARM_GROUPS:
            d = rates[rates.group == g].sort_values("layer")
            ax.plot(d.layer, d[metric], marker="o", ms=3, label=g, color=colors[g])
        for l in elig:
            ax.axvspan(l - 0.5, l + 0.5, color="#cccccc", alpha=0.4, lw=0)
        ax.set_title(metric)
        ax.set_xlabel("layer (0-indexed)")
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("rate")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Gate: token recovery vs prompted state (shaded = eligible layers)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
