#!/usr/bin/env python3
"""
Sobol variance-based sensitivity analysis for the Signal-to-Action simulation.

Replaces the single-component-removal "ablation" (whose 35.7% residual
critic R3 flagged as not a variance-based decomposition) with proper
Sobol indices: first-order S_i and total-effect ST_i for each AI-capability
input dial.

Inputs (each in [0, 1] — 0 = no AI, 1 = full-stack levels):
  x_pdm:  PdM capability intensity (drives MTBF, MTTR, pdm_detection_rate)
  x_qc:   Vision QC capability intensity (drives defect rate, detection rate)
  x_crm:  CRM/service capability intensity (drives TTR, FTFR, dispatch, truck rolls)

Output: per-parameter S_i (independent contribution to CoTS variance)
and ST_i (total contribution including interactions). The interaction
share is computed two ways:
  - Strict: 1 - sum(S_i) — variance unattributable to first-order effects
  - Loose: max(ST_i) - max(S_i) — biggest single parameter's interaction load

Usage:
    .venv/bin/python papers/.../v2/code/sobol_analysis.py [--N 128]

N must be a power of 2 (Saltelli requirement). With calc_second_order=False,
total runs = N*(D+2) = N*5 for D=3. N=256 → 1280 runs → ~6 min on one laptop core.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample

# Make local imports work whether run from repo root or this folder
sys.path.insert(0, str(Path(__file__).parent))
from signal_to_action_sim import SimConfig, run_replication

# Ranges of each modifier parameter, anchored on the existing CONDITION_MODIFIERS
# (baseline -> full_stack endpoints). Linear interpolation produces the modifier
# dict for any (x_pdm, x_qc, x_crm) sample.

_PDM_BASELINE = {"mtbf_multiplier": 1.0, "pdm_detection_rate": 0.0, "mttr_pdm_share": 0.0}
_PDM_FULL     = {"mtbf_multiplier": 1.71, "pdm_detection_rate": 0.82, "mttr_pdm_share": 0.35}

_QC_BASELINE  = {"defect_rate_multiplier": 1.0, "vision_detection_rate": 0.39}
_QC_FULL      = {"defect_rate_multiplier": 0.37, "vision_detection_rate": 0.70}

_CRM_BASELINE = {"ttr_multiplier": 1.0, "ftfr_base": 0.62, "truck_rolls_base": 1.8,
                 "mttr_crm_share": 0.0, "auto_dispatch_threshold": 0.5}
_CRM_FULL     = {"ttr_multiplier": 0.52, "ftfr_base": 0.81, "truck_rolls_base": 1.1,
                 "mttr_crm_share": 0.15}


def build_modifiers(x_pdm: float, x_qc: float, x_crm: float) -> dict:
    """Linearly interpolate the simulation's modifier dict for (x_pdm, x_qc, x_crm).

    The 9 simulation modifiers are reconstructed so that:
      (0, 0, 0) reproduces ``CONDITION_MODIFIERS["baseline"]`` exactly,
      (1, 1, 1) reproduces ``CONDITION_MODIFIERS["full_stack"]`` exactly.
    Each AI dial controls only its 'own' modifiers; the one parameter shared
    between PdM and CRM (mttr_multiplier) is decomposed into additive shares.
    """
    def lerp(a: float, b: float, t: float) -> float:
        return a + (b - a) * t

    mtbf = lerp(_PDM_BASELINE["mtbf_multiplier"], _PDM_FULL["mtbf_multiplier"], x_pdm)
    pdm_dr = lerp(_PDM_BASELINE["pdm_detection_rate"], _PDM_FULL["pdm_detection_rate"], x_pdm)
    # mttr_multiplier = 1.0 - 0.35*x_pdm - 0.15*x_crm  (sum of two attributable shares)
    mttr = 1.0 - _PDM_FULL["mttr_pdm_share"] * x_pdm - _CRM_FULL["mttr_crm_share"] * x_crm

    defect_mult = lerp(_QC_BASELINE["defect_rate_multiplier"], _QC_FULL["defect_rate_multiplier"], x_qc)
    vision_dr = lerp(_QC_BASELINE["vision_detection_rate"], _QC_FULL["vision_detection_rate"], x_qc)

    ttr_mult = lerp(_CRM_BASELINE["ttr_multiplier"], _CRM_FULL["ttr_multiplier"], x_crm)
    ftfr = lerp(_CRM_BASELINE["ftfr_base"], _CRM_FULL["ftfr_base"], x_crm)
    truck = lerp(_CRM_BASELINE["truck_rolls_base"], _CRM_FULL["truck_rolls_base"], x_crm)
    # auto_dispatch is binary in the original sim; threshold the CRM intensity.
    auto = bool(x_crm > _CRM_BASELINE["auto_dispatch_threshold"])

    return {
        "mtbf_multiplier": mtbf,
        "mttr_multiplier": mttr,
        "defect_rate_multiplier": defect_mult,
        "ttr_multiplier": ttr_mult,
        "ftfr_base": ftfr,
        "truck_rolls_base": truck,
        "pdm_detection_rate": pdm_dr,
        "vision_detection_rate": vision_dr,
        "auto_dispatch": auto,
    }


def evaluate_cots(x_pdm: float, x_qc: float, x_crm: float, seed: int) -> float:
    """Run one simulation replication at the given intensities. Returns CoTS/order ($)."""
    cfg = SimConfig(condition="__sobol__")  # condition string is unused when modifiers are provided
    mods = build_modifiers(x_pdm, x_qc, x_crm)
    result = run_replication(cfg, seed, modifiers=mods)
    return float(result.total_cots_per_order)


def main():
    parser = argparse.ArgumentParser(description="Sobol variance-based sensitivity analysis")
    parser.add_argument("--N", type=int, default=128,
                        help="Saltelli base sample size (must be power of 2). "
                             "With calc_second_order=False, total runs = N*(D+2) = N*5 for D=3. "
                             "N=256 -> 1280 runs (~6 min). N=512 -> 2560 runs (~12 min).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base random seed for simulation replications.")
    parser.add_argument("--out", type=str,
                        default=str(Path(__file__).parent.parent / "notes" / "sobol_results.json"),
                        help="Path to write JSON summary of Sobol indices.")
    args = parser.parse_args()

    problem = {
        "num_vars": 3,
        "names": ["x_pdm", "x_qc", "x_crm"],
        "bounds": [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
    }

    print(f"Generating Saltelli samples (N={args.N}, D={problem['num_vars']})...")
    samples = sobol_sample.sample(problem, N=args.N, calc_second_order=False)
    n_runs = samples.shape[0]
    print(f"Total simulation runs: {n_runs}")

    print(f"Running simulations...")
    t0 = time.time()
    Y = np.empty(n_runs)
    for i in range(n_runs):
        x_pdm, x_qc, x_crm = samples[i]
        Y[i] = evaluate_cots(x_pdm, x_qc, x_crm, seed=args.seed + i)
        if (i + 1) % 100 == 0 or i + 1 == n_runs:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (n_runs - i - 1) / rate
            print(f"  {i+1}/{n_runs} done | {elapsed:.0f}s elapsed | ~{eta:.0f}s remaining")

    dt = time.time() - t0
    print(f"All runs complete in {dt:.0f}s. Computing Sobol indices...")

    Si = sobol_analyze.analyze(problem, Y, calc_second_order=False, print_to_console=False)

    print()
    print("=" * 70)
    print("  Sobol Indices for CoTS per Order")
    print("=" * 70)
    print(f"  {'Parameter':<10} {'First-order S_i':>18} {'Total-effect ST_i':>22}")
    print(f"  {'':<10} {'(95% CI)':>18} {'(95% CI)':>22}")
    print("-" * 70)
    for i, name in enumerate(problem["names"]):
        s_i = Si["S1"][i]
        s_ci = Si["S1_conf"][i]
        st_i = Si["ST"][i]
        st_ci = Si["ST_conf"][i]
        print(f"  {name:<10} {s_i:>10.3f} ± {s_ci:<5.3f}  {st_i:>14.3f} ± {st_ci:<5.3f}")
    print("-" * 70)

    s1_sum = float(np.sum(Si["S1"]))
    interaction_share = max(0.0, 1.0 - s1_sum)
    print(f"  Sum of first-order S_i:        {s1_sum:.3f}")
    print(f"  Interaction share (1 - ΣS_i):  {interaction_share:.3f}  ({100*interaction_share:.1f}%)")
    print(f"  Mean CoTS across runs:         ${float(np.mean(Y)):.2f}")
    print(f"  Std  CoTS across runs:         ${float(np.std(Y)):.2f}")

    # Persist for paper update
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "method": "Sobol variance-based decomposition (Saltelli sampling, first + total order)",
        "N": args.N,
        "total_runs": int(n_runs),
        "wall_time_s": round(dt, 1),
        "parameters": problem["names"],
        "first_order": {
            name: {"S": float(Si["S1"][i]), "S_conf": float(Si["S1_conf"][i])}
            for i, name in enumerate(problem["names"])
        },
        "total_effect": {
            name: {"ST": float(Si["ST"][i]), "ST_conf": float(Si["ST_conf"][i])}
            for i, name in enumerate(problem["names"])
        },
        "first_order_sum": s1_sum,
        "interaction_share": interaction_share,
        "Y_mean": float(np.mean(Y)),
        "Y_std": float(np.std(Y)),
    }
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
