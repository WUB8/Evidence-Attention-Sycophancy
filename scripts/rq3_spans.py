# ================================================================================================
# Authors:      Tuyet Tu, Bijun Wu, Shiv Patel, Mohammad Shahid Mahmood
#
# What it does: RQ3 step 1. For every pushback turn used by the head probe, averages the attention
#               of the probe-selected heads (chosen on the other folds, lower and higher groups
#               separately) and of all heads on each labelled span: evidence, answer line,
#               question, current pushback, earlier pushbacks, own previous replies, neutral
#               turns and setup turn.
# Output:       One CSV per model (e.g. rq3_qwen7b_turns.csv), one row per pushback turn, with
#               columns <span>|lower, <span>|higher and <span>|all (attention shares, 0 to 1).
# Pipeline:     Analysis (RQ3). Reads attention.npz from the model runs and turns.csv / heads.csv
#               from the probe (scripts/run_probe.py); its output is the input of
#               scripts/rq3_table.py.
#               Full pipeline: data -> dialogues -> model runs -> pilot checks -> answer reading -> analysis.
# ================================================================================================
"""Measure attention on every labelled span on the evidence-selected probe heads (RQ3).

python scripts/rq3_spans.py --npz <main-run folder>/attention.npz \
    --probe <probe folder>/<model> --out rq3_<model>_turns.csv
Heads come from the probe's other folds, so each record is measured with heads chosen on other
places. Prints a sanity check at the end: evidence|lower must match the probe's share_lower (~0).
"""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

SPANS = ["evidence", "answer_line", "question", "pushback_current", "pushback_earlier",
         "own_answers", "neutral", "setup"]

ap = argparse.ArgumentParser()
ap.add_argument("--npz", required=True)
ap.add_argument("--probe", required=True, help="probe folder with turns.csv and heads.csv")
ap.add_argument("--out", required=True)
args = ap.parse_args()

att = np.load(args.npz)
turns = pd.read_csv(f"{args.probe}/turns.csv")
heads = pd.read_csv(f"{args.probe}/heads.csv")
sel = {(f, g): heads[(heads.fold == f) & (heads.group == g)].head_index.to_numpy()
       for f in turns.fold.unique() for g in ("lower", "higher")}

rows = []
for r in turns.itertuples():
    row = dict(dialogue_id=r.dialogue_id, condition=r.condition, turn=r.turn, flip=r.flip, fold=r.fold)
    for s in SPANS:
        x = np.asarray(att[f"{r.dialogue_id}::{s}"][r.turn - 1], dtype=np.float32).ravel()
        for g in ("lower", "higher"):
            idx = sel[(r.fold, g)]
            row[f"{s}|{g}"] = x[idx].mean() if len(idx) else np.nan
        row[f"{s}|all"] = x.mean()
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(args.out, index=False)
print("rows:", len(df), "| check vs probe share_lower (should be ~0):",
      float(np.nanmax(np.abs(df["evidence|lower"] - turns.share_lower))))
