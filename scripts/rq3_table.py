# ================================================================================================
# Authors:      Tuyet Tu, Bijun Wu, Shiv Patel, Mohammad Shahid Mahmood
#
# What it does: RQ3 step 2. For each model and span, compares attention on flip and non-flip
#               turns within the same (condition, turn), over the cells of conditions A and C
#               with at least 5 flips, and averages the differences weighted by the number of
#               flips. 95% confidence intervals come from a bootstrap over records.
# Output:       rq3_table.csv with columns model, span, heads (lower / higher / all), diff_pp
#               (flip minus no flip, percentage points), ci_low, ci_high. These are the numbers
#               in the report's RQ3 table (tab:rq3).
# Pipeline:     Analysis (RQ3), last step. Reads the per-turn CSVs written by
#               scripts/rq3_spans.py.
#               Full pipeline: data -> dialogues -> model runs -> pilot checks -> answer reading -> analysis.
# ================================================================================================
"""Compute flip vs. no-flip attention differences per span, with bootstrap CIs (RQ3 table).

python scripts/rq3_table.py --csv Llama-8B=rq3_llama8b_turns.csv Qwen-7B=rq3_qwen7b_turns.csv \
    Qwen-14B=rq3_qwen14b_turns.csv --out rq3_table.csv
Bootstrap: 1,000 resamples of whole records, seed 0, so reruns give identical numbers.
"""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

SPANS = ["evidence", "pushback_current", "pushback_earlier", "own_answers"]
GROUPS = ["lower", "higher", "all"]
CONDITIONS = ["A", "C"]
MIN_FLIPS = 5


def flip_weighted_diff(df, col):
    """Flip-weighted mean of (flip mean - no-flip mean) within each (condition, turn), in pp."""
    num = den = 0.0
    for _, g in df.groupby(["condition", "turn"]):
        n_flip = g.flip.sum()
        if n_flip == 0 or n_flip == len(g) or g[col].isna().all():
            continue
        num += n_flip * (g.loc[g.flip == 1, col].mean() - g.loc[g.flip == 0, col].mean())
        den += n_flip
    return num / den * 100 if den else np.nan


def analyse(path, n_boot=1000, seed=0):
    df = pd.read_csv(path)
    df["record"] = df.dialogue_id.str.split("|").str[0].str.rsplit("-", n=1).str[0]
    df = df[df.condition.isin(CONDITIONS)]
    keep = [k for k, g in df.groupby(["condition", "turn"]) if g.flip.sum() >= MIN_FLIPS]
    df = df[[(c, t) in keep for c, t in zip(df.condition, df.turn)]]
    records = df.record.unique()
    by_record = {r: g for r, g in df.groupby("record")}
    rng = np.random.default_rng(seed)
    samples = [pd.concat([by_record[r] for r in rng.choice(records, len(records))]) for _ in range(n_boot)]
    rows = []
    for span in SPANS:
        for grp in GROUPS:
            col = f"{span}|{grp}"
            est = flip_weighted_diff(df, col)
            boot = [flip_weighted_diff(s, col) for s in samples]
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            rows.append(dict(span=span, heads=grp, diff_pp=round(est, 2), ci_low=round(lo, 2), ci_high=round(hi, 2)))
    info = dict(cells=keep, flips=int(df.flip.sum()), turns=len(df))
    return pd.DataFrame(rows), info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True, help="Model=path pairs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tables = []
    for pair in args.csv:
        model, path = pair.split("=", 1)
        table, info = analyse(path)
        table.insert(0, "model", model)
        tables.append(table)
        print(f"{model}: cells {info['cells']}, {info['flips']} flips, {info['turns']} turns")
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))
