# ================================================================================================
# Authors:      Tuyet Tu, Bijun Wu, Shiv Patel, Mohammad Shahid Mahmood
#
# What it does: Loads the YAML config and applies dotted command-line overrides (--set
#               model.name=...).
# Output:       A config dictionary (in memory).
# Pipeline:     Setup (environment and configuration). Used by scripts/prepare_data.py and
#               scripts/run_pilot.py.
#               Full pipeline: data -> dialogues -> model runs -> pilot checks -> answer reading -> analysis.
# ================================================================================================
"""YAML config with dotted command-line overrides, e.g. --set model.name=Qwen/Qwen2.5-7B-Instruct."""

from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for ov in overrides or []:
        key, value = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return cfg
