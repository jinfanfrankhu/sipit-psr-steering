"""Task 4 step 3: train the steering arms with the paper's own configs, MSE ("psi") objective.

Uses the paper's config builders unchanged and only selects which configs run:
  single layer 15 : focused_qa (S-PSR), constant_qa (S-Const)            -> run 1
  all 28 layers   : focused_all_layers_qa (A-PSR), constant_all_layers_qa -> runs 1 and 2
                    (amendment 4; run_idx sets data_shuffle_seed = 123 + run_idx)
The paper's 1_eval.py would also train the answer-only variants, which this study does not use.
Evaluation (paid judge calls) is skipped.
"""
import argparse
import asyncio
import importlib
import os
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent / "third_party" / "steer-like-the-llm"
sys.path.insert(0, str(PAPER))
# ase.evaluation.persona_judge constructs an OpenAI client at import time; no judge call is made
# here (run_eval=False), so a placeholder key only satisfies the constructor.
os.environ.setdefault("OPENAI_API_KEY", "unused-no-eval-calls")

from ase.experiment_utils.train_and_eval_on_persona_vectors import run_train_and_eval_on_persona_vectors  # noqa: E402

MODEL = "meta-llama/Llama-3.2-3B-Instruct"
TRAIT = "sycophantic"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--which", choices=["single", "all", "both", "const15"], default="both")
    ap.add_argument("--all_layer_runs", type=int, default=2)
    args = ap.parse_args()
    single = importlib.import_module("experiments.persona_vectors.1_eval")
    multi = importlib.import_module("experiments.persona_vectors.1_eval_multi_layer_steer")
    common = dict(model_name=MODEL, traits=[TRAIT], quick_test=False, continuous_steering_coeffs=True,
                  only_positive_examples=True, run_eval=False)
    if args.which in ("single", "both"):
        cfgs = [c for c in single.model_configs_eval(args.device, TRAIT, MODEL, objective="psi")
                if c[0] in ("focused_qa", "constant_qa")]
        await run_train_and_eval_on_persona_vectors(model_configs=cfgs, num_runs=1, **common)
    if args.which == "const15":
        # Amendment 5: A-Const's 7-epoch loss was still falling >2%/epoch, so train a 15-epoch
        # copy (same as PSR's epoch count) under its own folder name.
        from dataclasses import replace
        name, cfg = [c for c in multi.model_configs_steer_multi_layer_default_lr(args.device, MODEL, "psi")
                     if c[0] == "constant_all_layers_qa"][0]
        cfg = dict(cfg, training_args=replace(cfg["training_args"], epochs=15))
        await run_train_and_eval_on_persona_vectors(model_configs=[("constant_all_layers_qa_ep15", cfg)],
                                                    num_runs=1, **common)
    if args.which in ("all", "both"):
        cfgs = multi.model_configs_steer_multi_layer_default_lr(args.device, MODEL, "psi")
        await run_train_and_eval_on_persona_vectors(model_configs=cfgs, num_runs=args.all_layer_runs, **common)


if __name__ == "__main__":
    asyncio.run(main())
