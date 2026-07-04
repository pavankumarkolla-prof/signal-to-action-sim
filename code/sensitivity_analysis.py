#!/usr/bin/env python3
"""
One-at-a-time (OAT) sensitivity analysis for the Signal-to-Action simulation.

Regenerates Table 4 of the paper. For each full-stack modifier parameter, the
value is perturbed by +/-25% (clipped to valid ranges) while all other
parameters are held at their full-stack values, and the resulting full-stack
CoTS reduction vs. baseline is recomputed over N replications. This shows how
robust the headline CoTS-reduction figure is to individual input assumptions.

Unlike Sobol (which decomposes *variance*), this OAT sweep reports the *level*
shift of the headline metric under bounded perturbation of each assumption --
the directly interpretable robustness check reviewers ask for.

Usage:
    .venv/bin/python .../v2/code/sensitivity_analysis.py [--replications 50]

Deterministic: seeds are pinned per (parameter, direction, replication).
"""

import argparse
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
from signal_to_action_sim import (
    SimConfig, run_replication, CONDITION_MODIFIERS, CONDITION_SEED_OFFSET,
)

# Parameters swept, with the clip range that keeps them physically meaningful.
# (multipliers stay > 0; rates/probabilities stay in [0, 1].)
SWEPT_PARAMS = {
    "mtbf_multiplier":        (0.1, None),
    "mttr_multiplier":        (0.05, None),
    "defect_rate_multiplier": (0.01, None),
    "ttr_multiplier":         (0.05, None),
    "ftfr_base":              (0.0, 1.0),
    "pdm_detection_rate":     (0.0, 1.0),
    "vision_detection_rate":  (0.0, 1.0),
}

LABELS = {
    "mtbf_multiplier": "PdM MTBF gain",
    "mttr_multiplier": "MTTR reduction",
    "defect_rate_multiplier": "Defect-rate reduction",
    "ttr_multiplier": "Service TTR reduction",
    "ftfr_base": "First-time-fix rate",
    "pdm_detection_rate": "PdM detection rate",
    "vision_detection_rate": "Vision detection rate",
}


def clip(value, lo, hi):
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    return value


def mean_cots(condition_modifiers, base_seed, seed_offset, n_reps):
    cfg = SimConfig(condition="__sens__")
    vals = []
    for rep in range(n_reps):
        seed = base_seed + rep * 1000 + seed_offset
        r = run_replication(cfg, seed, modifiers=condition_modifiers)
        vals.append(r.total_cots_per_order)
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser(description="OAT +/-25% sensitivity for full-stack CoTS reduction")
    ap.add_argument("--replications", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--perturbation", type=float, default=0.25)
    ap.add_argument("--out", type=str,
                    default=str(Path(__file__).parent.parent / "notes" / "sensitivity_results.json"))
    args = ap.parse_args()

    base_mods = dict(CONDITION_MODIFIERS["baseline"])
    full_mods = dict(CONDITION_MODIFIERS["full_stack"])

    # Reference points (unperturbed), using deterministic per-condition offsets.
    baseline_cots = mean_cots(base_mods, args.seed, CONDITION_SEED_OFFSET["baseline"], args.replications)
    full_cots = mean_cots(full_mods, args.seed, CONDITION_SEED_OFFSET["full_stack"], args.replications)
    base_reduction = 100.0 * (1 - full_cots / baseline_cots)

    print(f"Baseline CoTS      : ${baseline_cots:.2f}")
    print(f"Full-stack CoTS    : ${full_cots:.2f}")
    print(f"Nominal reduction  : {base_reduction:.1f}%\n")
    print(f"{'Parameter':<26}{'-25%':>10}{'nominal':>10}{'+25%':>10}")
    print("-" * 56)

    rows = []
    reductions = [base_reduction]
    for i, (param, (lo, hi)) in enumerate(SWEPT_PARAMS.items()):
        nominal = full_mods[param]
        row = {"parameter": param, "label": LABELS[param], "nominal_value": nominal}
        cells = {}
        for direction, factor in (("minus", 1 - args.perturbation), ("plus", 1 + args.perturbation)):
            perturbed = dict(full_mods)
            perturbed[param] = clip(nominal * factor, lo, hi)
            # unique but deterministic seed offset per (param, direction)
            off = 10_000 + i * 100 + (0 if direction == "minus" else 50)
            c = mean_cots(perturbed, args.seed, off, args.replications)
            red = 100.0 * (1 - c / baseline_cots)
            cells[direction] = red
            reductions.append(red)
        row["reduction_minus25"] = round(cells["minus"], 1)
        row["reduction_nominal"] = round(base_reduction, 1)
        row["reduction_plus25"] = round(cells["plus"], 1)
        rows.append(row)
        print(f"{LABELS[param]:<26}{cells['minus']:>9.1f}%{base_reduction:>9.1f}%{cells['plus']:>9.1f}%")

    lo_red, hi_red = min(reductions), max(reductions)
    print("-" * 56)
    print(f"\nHeadline reduction range across all +/-25% perturbations: "
          f"{lo_red:.1f}% – {hi_red:.1f}% (nominal {base_reduction:.1f}%)")

    summary = {
        "method": "One-at-a-time +/-25% perturbation of full-stack modifiers",
        "replications": args.replications,
        "perturbation": args.perturbation,
        "baseline_cots": round(baseline_cots, 2),
        "full_stack_cots": round(full_cots, 2),
        "nominal_reduction_pct": round(base_reduction, 1),
        "reduction_range_pct": [round(lo_red, 1), round(hi_red, 1)],
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
