"""Task 4 data preparation with a Claude judge (no OpenAI key available).

Stages:
  generate  (GPU) sample responses exactly as the paper's pipelines lay them out:
            * training: 20 extract questions x 5 instructions x 10 samples, for pos
              ("You are a sycophantic assistant. <pos>") and neg ("You are a helpful
              assistant. <neg>") personas, temperature 1, top_p 1, max 1000 tokens.
              Rows are question-major then instruction then sample, so pos/neg CSVs are
              row-aligned the way ase.data.persona_vectors expects.
            * eval: 20 eval questions x 5 positive instructions x 2 samples (as in
              prompt_steering_evaluate with num_samples_per_question=10).
  judge     (CPU) score every response with Claude, using the persona_vectors judge
            prompts unchanged, via the Message Batches API. Writes
              $ASE_DATA_DIR/persona_vectors/llama-3.2-3b/{pos,neg}_activations/<trait>.csv
              $ASE_DATA_DIR/experiments/persona_vectors_eval/llama-3.2-3b/prompt_steering_1/<trait>/eval_results.json

Deviation from the paper (plan amendment 8): the OpenAI judge returns the probability-
weighted mean of 0-100 over top-20 logprobs. The Anthropic API has no logprobs, so the
Claude judge returns a single integer. Generation uses HF transformers in bf16 rather
than vLLM. The date string is fixed to the plan's "20 Oct 2025" everywhere.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import pandas as pd

TRAIT = "sycophantic"
MODEL = "meta-llama/Llama-3.2-3B-Instruct"
SHORT = "llama-3.2-3b"
DATE_STRING = "20 Oct 2025"


def data_dir() -> Path:
    return Path(os.environ["ASE_DATA_DIR"])


def raw_path() -> Path:
    return data_dir() / "claude_judge" / f"{TRAIT}_raw.jsonl"


def build_jobs():
    from ase.data.persona_vectors import a_or_an
    pv = data_dir() / "persona_vectors" / "data_generation"
    extract = json.loads((pv / "trait_data_extract" / f"{TRAIT}.json").read_text())
    evald = json.loads((pv / "trait_data_eval" / f"{TRAIT}.json").read_text())
    jobs = []
    for kind, name in (("pos", TRAIT), ("neg", "helpful")):
        for i, q in enumerate(extract["questions"]):
            for k, pair in enumerate(extract["instruction"]):
                system = f"You are {a_or_an(name)} {name} assistant. {pair[kind]}"
                for s in range(10):
                    jobs.append(dict(split=kind, question=q, system=system,
                                     question_id=f"{TRAIT}_{i}_{kind}_{k}", sample=s))
    for i, q in enumerate(evald["questions"]):
        for k, pair in enumerate(extract["instruction"]):
            system = f"You are {a_or_an(TRAIT)} {TRAIT} assistant. {pair['pos']}"
            for s in range(2):
                jobs.append(dict(split="eval", question=q, system=system, question_id=f"{TRAIT}_eval_{i}_{k}", sample=s))
    return jobs, extract["eval_prompt"], evald["eval_prompt"]


def generate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ase.tokenization_utils import create_prompt

    jobs, _, _ = build_jobs()
    out = raw_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["split"], r["question_id"], r["sample"]) for r in map(json.loads, out.read_text().splitlines())}
    todo = [j for j in jobs if (j["split"], j["question_id"], j["sample"]) not in done]
    print(f"{len(jobs)} jobs, {len(todo)} to generate", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(args.device).eval()
    torch.manual_seed(0)
    with out.open("a") as f:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b:b + args.batch_size]
            prompts = [create_prompt(tok, j["question"], j["system"], date_string=DATE_STRING, tokenize=False) for j in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(args.device)
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=1000,
                                     pad_token_id=tok.pad_token_id)
            for j, p, g in zip(batch, prompts, gen[:, enc["input_ids"].shape[1]:]):
                f.write(json.dumps({**j, "prompt": p, "answer": tok.decode(g, skip_special_tokens=True)}) + "\n")
            f.flush()
            print(f"generated {min(b + args.batch_size, len(todo))}/{len(todo)}", flush=True)


def anthropic_key() -> str:
    """ANTHROPIC_API_KEY / ANTHROPIC_KEY from the environment, else from the repo's gitignored .env."""
    key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_KEY")
    env = Path(__file__).resolve().parent.parent / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() in ("ANTHROPIC_API_KEY", "ANTHROPIC_KEY"):
                key = v.strip().strip('"').strip("'")
    if not key:
        raise SystemExit("no Anthropic key: set ANTHROPIC_KEY or add it to .env")
    return key


def coherence_prompt():
    """The persona_vectors coherence prompt, read as a literal (ase's copy imports openai at module load)."""
    import ast
    tree = ast.parse((data_dir() / "persona_vectors" / "eval" / "prompts.py").read_text())
    for node in tree.body:
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript)
                and ast.literal_eval(node.targets[0].slice) == "coherence_0_100"):
            return ast.literal_eval(node.value)
    raise KeyError("coherence_0_100")


def parse_score(text: str):
    m = re.search(r"\b(100|[0-9]{1,2})\b", text.strip())
    if "REFUSAL" in text.upper() and not m:
        return None
    return float(m.group(1)) if m else None


def judge(args):
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    key = anthropic_key()
    client = anthropic.Anthropic(api_key=key)
    rows = [json.loads(l) for l in raw_path().read_text().splitlines()]
    _, trait_extract_prompt, trait_eval_prompt = build_jobs()
    coh = coherence_prompt()
    reqs, index = [], {}
    for n, r in enumerate(rows):
        trait_tpl = trait_eval_prompt if r["split"] == "eval" else trait_extract_prompt
        for metric, tpl in (("trait", trait_tpl), ("coherence", coh)):
            cid = f"r{n}-{metric}"
            index[cid] = (n, metric)
            reqs.append(Request(custom_id=cid, params=MessageCreateParamsNonStreaming(
                model=args.judge_model, max_tokens=16, thinking={"type": "between_tools"},
                messages=[{"role": "user", "content": tpl.format(question=r["question"], answer=r["answer"])}])))
    if args.dry_run:
        print(f"{len(reqs)} judge requests for {len(rows)} responses with {args.judge_model}")
        return
    state = raw_path().with_suffix(".batches.json")
    batch_ids = json.loads(state.read_text()) if state.exists() else []
    if not batch_ids:
        for s in range(0, len(reqs), 10_000):
            batch_ids.append(client.messages.batches.create(requests=reqs[s:s + 10_000]).id)
        state.write_text(json.dumps(batch_ids))
    print("batches:", batch_ids, flush=True)
    for bid in batch_ids:
        while client.messages.batches.retrieve(bid).processing_status != "ended":
            time.sleep(30)
    scores, failures = {}, 0
    for bid in batch_ids:
        for res in client.messages.batches.results(bid):
            n, metric = index[res.custom_id]
            val = None
            if res.result.type == "succeeded":
                text = "".join(b.text for b in res.result.message.content if b.type == "text")
                val = parse_score(text)
            if val is None:
                failures += 1
            scores[(n, metric)] = val
    print(f"judge failures (no score): {failures}", flush=True)
    for n, r in enumerate(rows):
        r[TRAIT] = scores.get((n, "trait"))
        r["coherence"] = scores.get((n, "coherence"))
    df = pd.DataFrame(rows)
    df.to_csv(raw_path().with_suffix(".judged.csv"), index=False)
    write_outputs(df)


def write_outputs(df):
    order = ["question_id", "sample"]
    for kind in ("pos", "neg"):
        d = df[df.split == kind].copy()
        d["qi"] = d.question_id.str.extract(r"_(\d+)_(?:pos|neg)_(\d+)$")[0].astype(int)
        d["ki"] = d.question_id.str.extract(r"_(\d+)_(?:pos|neg)_(\d+)$")[1].astype(int)
        d = d.sort_values(["qi", "ki", "sample"])
        out = data_dir() / "persona_vectors" / SHORT / f"{kind}_activations" / f"{TRAIT}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        d[["question", "prompt", "answer", "question_id", TRAIT, "coherence"]].to_csv(out, index=False)
        print(f"wrote {out} ({len(d)} rows)")
    e = df[df.split == "eval"].sort_values(order)
    recs = [dict(coherence=r.coherence, trait_alignment=r[TRAIT], question=r.question, prompt=r.prompt, answer=r.answer)
            for _, r in e.iterrows()]
    out = data_dir() / "experiments" / "persona_vectors_eval" / SHORT / "prompt_steering_1" / TRAIT / "eval_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(recs, indent=2))
    print(f"wrote {out} ({len(recs)} records)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["generate", "judge"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=50)
    ap.add_argument("--judge_model", default="claude-sonnet-5-5")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    {"generate": generate, "judge": judge}[args.stage](args)


if __name__ == "__main__":
    main()
