"""Task 7: aggregate results into tables and figures for results/REPORT.md.

Writes results/report_tables.json and figures; REPORT.md prose is written by hand from these,
following the plan's "How to read the result" table, so interpretation stays explicit.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from token_id.analysis import cluster_bootstrap_diff

PRIMARY_A, PRIMARY_B = "A-PSR", "A-Const"


def arm_family(arm: str) -> str:
    return arm.split(".")[0].split(":")[0]


def load_token(path):
    df = pd.read_csv(path)
    df["certified"] = (df.margin_ratio < 1).astype(float)
    df["recovered"] = (df["rank"] == 0).astype(float)
    df["family"] = df.arm.map(arm_family)
    return df


def per_position(df, value):
    """Average multi-prompt groups (paraphrase, neg-instruction) and seeds within a position first."""
    keys = ["question_id", "record_id", "position", "family", "alpha_kind", "layer"]
    return df.groupby(keys, as_index=False)[value].mean()


def rates_by_layer(df):
    out = {}
    for value in ("certified", "recovered"):
        pp = per_position(df, value)
        t = pp.groupby(["family", "alpha_kind", "layer"])[value].mean().unstack("layer")
        out[value] = {f"{f}@{a}": row.round(4).tolist() for (f, a), row in t.iterrows()}
    return out


def primary_contrast(df, eligible, alpha_kind="matched"):
    d = df[df.layer.isin(eligible) & ((df.alpha_kind == alpha_kind) | (df.alpha_kind == "prompt"))]
    pp = per_position(d, "certified")
    pp = pp.groupby(["question_id", "record_id", "position", "family"], as_index=False).certified.mean()
    pp = pp.rename(columns={"family": "arm"})
    res = {"certified": cluster_bootstrap_diff(pp, "certified", PRIMARY_A, PRIMARY_B)}
    res["recovered"] = None  # filled below
    rp = per_position(d.assign(recovered=(d["rank"] == 0).astype(float)), "recovered")
    rp = rp.groupby(["question_id", "record_id", "position", "family"], as_index=False).recovered.mean()
    res["recovered"] = cluster_bootstrap_diff(rp.rename(columns={"family": "arm"}), "recovered", PRIMARY_A, PRIMARY_B)
    for ref in ("paraphrase", "unsteered", "A-Const15"):  # A-Const15: epoch-matched constant (amendment 5)
        if ref in set(pp.arm):
            res[f"{PRIMARY_A}_minus_{ref}"] = cluster_bootstrap_diff(pp, "certified", PRIMARY_A, ref)
    per_seed = {}
    dd = d[d.arm.str.contains(r"\.s\d")]
    for seed in sorted(dd.arm.str.extract(r"\.(s\d)")[0].unique()):
        s = d[(d.arm == f"{PRIMARY_A}.{seed}") | (d.arm == f"{PRIMARY_B}.{seed}")].copy()
        s = per_position(s, "certified").groupby(["question_id", "record_id", "position", "family"],
                                                 as_index=False).certified.mean().rename(columns={"family": "arm"})
        per_seed[seed] = cluster_bootstrap_diff(s, "certified", PRIMARY_A, PRIMARY_B)
    res["per_seed"] = per_seed
    return res


def relative_error(df):
    """Paper Fig. 3 replication: per layer and arm, mean err^2 / mean prompt_push^2 (and its sqrt)."""
    d = df[df.alpha_kind.isin(["matched", "1.0", "prompt"])]
    g = d.groupby(["family", "alpha_kind", "layer"]).apply(
        lambda x: pd.Series({"ratio": (x.err ** 2).mean() / (x.prompt_push ** 2).mean()}), include_groups=False)
    g["rrmse"] = np.sqrt(g.ratio)
    return {f"{f}@{a}": {"ratio": grp.ratio.round(4).tolist(), "rrmse": grp.rrmse.round(4).tolist()}
            for (f, a), grp in g.reset_index().groupby(["family", "alpha_kind"])}


def sweep(df, eligible):
    d = df[df.alpha_kind.str.startswith("sweep") & df.layer.isin(eligible)].copy()
    d["rel_push"] = d.push / d.prompt_push
    return (d.groupby(["family", "alpha"]).agg(certified=("certified", "mean"), recovered=("recovered", "mean"),
                                               rel_push=("rel_push", "median")).reset_index().round(4)
            .to_dict(orient="records"))


def instruction(path):
    df = pd.read_csv(path)
    df["family"] = df.arm.map(arm_family)
    df["ratio_trait_vs_empty"] = df.d_nearest_trait / df.d_empty
    g = df.groupby(["family", "alpha_kind", "layer"]).agg(
        trait=("nearest_is_trait", "mean"), exact=("nearest_is_exact", "mean"),
        empty=("nearest_is_empty", "mean"), ratio=("ratio_trait_vs_empty", "median")).reset_index()
    return {f"{f}@{a}": grp[["trait", "exact", "empty", "ratio"]].round(4).to_dict(orient="list")
            for (f, a), grp in g.groupby(["family", "alpha_kind"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    r = Path(args.results)
    gate = json.loads((r / "gate.json").read_text())
    eligible = gate["eligible_layers"]
    tables = {"eligible_layers": eligible}
    if (r / "token_test.csv").exists():
        df = load_token(r / "token_test.csv")
        tables["rates"] = rates_by_layer(df)
        tables["relative_error"] = relative_error(df)
        if eligible:
            tables["primary_matched"] = primary_contrast(df, eligible, "matched")
            tables["primary_alpha1"] = primary_contrast(df, eligible, "1.0")
            tables["sweep"] = sweep(df, eligible)
    if (r / "instruction_test.csv").exists():
        tables["instruction"] = instruction(r / "instruction_test.csv")
    (r / "report_tables.json").write_text(json.dumps(tables, indent=1))
    print(json.dumps({k: tables[k] for k in tables if k.startswith("primary") or k == "eligible_layers"}, indent=1))


if __name__ == "__main__":
    main()
