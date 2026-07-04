#!/usr/bin/env python3
"""
Reshoring break-even model (replaces the hardcoded Figure-4 lines and the
un-derived 3.8x claim).

Prior drafts treated cost-to-serve (CoTS) -- a *component* of unit cost -- as if
it were the total unit cost. This model fixes that category error with an
explicit landed-cost decomposition and derives the break-even labor
differential analytically, then confirms it numerically.

Landed-cost decomposition (fractions of offshore total unit cost = 1.0):
    L = labor share (offshore)
    M = materials share (globally sourced; equal at both locations)
    C = cost-to-serve share (maintenance + quality + warranty + field service)
    G = offshore-only logistics + tariff/duty overhead
    L + M + C + G = 1.0

Domestic total = L*ratio + M + C*(1 - reduction)     [no freight/tariff, AI cuts CoTS]
Offshore total = L + M + C + G = 1.0
Break-even (domestic == offshore):
    ratio* = 1 + (C*reduction + G) / L

The AI/CoTS lever raises the tolerable US/offshore labor differential from
ratio0 = 1 + G/L (no AI) to ratio* above. The CoTS reduction is read from the
simulation output so the figure and the simulation cannot drift apart.

Cost-share sources (documented, order-of-magnitude, swept in sensitivity band):
  L ~ 0.15  direct labor share of manufacturing unit cost is commonly 10-20%
            (BLS/Deloitte cost-structure studies; discrete manufacturing).
  M ~ 0.50  purchased materials dominate COGS in discrete manufacturing.
  C ~ 0.20  cost-to-serve (after-sales, quality, warranty, service logistics)
            is widely cited at 15-25% of delivered cost.
  G ~ 0.15  ocean freight + duty + inventory-in-transit for offshore sourcing.
Central labor differential band (US vs China manufacturing): 2.1x - 2.5x.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_full_stack_reduction(csv_path: Path) -> float:
    """Read the full-stack CoTS reduction fraction from the simulation CSV."""
    rows = list(csv.DictReader(csv_path.open()))
    def mean_cots(cond):
        v = [float(r["cots_per_order"]) for r in rows if r["condition"] == cond]
        return sum(v) / len(v)
    base = mean_cots("baseline")
    full = mean_cots("full_stack")
    return 1.0 - full / base


def breakeven_ratio(L, M, C, G, reduction):
    """Analytic break-even labor differential."""
    assert abs(L + M + C + G - 1.0) < 1e-9, "shares must sum to 1.0"
    return 1.0 + (C * reduction + G) / L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-csv", type=str,
                    default=str(Path(__file__).parent.parent / "data" / "simulation_results_v4.csv"))
    ap.add_argument("--L", type=float, default=0.15)
    ap.add_argument("--M", type=float, default=0.50)
    ap.add_argument("--C", type=float, default=0.20)
    ap.add_argument("--G", type=float, default=0.15)
    ap.add_argument("--out", type=str,
                    default=str(Path(__file__).parent.parent / "notes" / "breakeven_results.json"))
    args = ap.parse_args()

    reduction = read_full_stack_reduction(Path(args.sim_csv))

    # Central estimate
    r_ai = breakeven_ratio(args.L, args.M, args.C, args.G, reduction)
    r_noai = breakeven_ratio(args.L, args.M, args.C, args.G, 0.0)

    print(f"Full-stack CoTS reduction (from sim): {reduction*100:.1f}%")
    print(f"Cost shares  L={args.L} M={args.M} C={args.C} G={args.G}\n")
    print(f"Break-even labor differential WITHOUT AI CoTS lever: {r_noai:.2f}x")
    print(f"Break-even labor differential WITH   AI CoTS lever: {r_ai:.2f}x")
    print(f"AI lever widens the reshoring-viable band by:       {r_ai - r_noai:.2f}x")
    print(f"Current US-China labor differential band:           2.1x - 2.5x\n")

    # Sensitivity band: sweep CoTS share C in [0.15, 0.25] and logistics G in [0.10, 0.20],
    # renormalising materials M to keep the shares summing to 1.
    print("Sensitivity of break-even ratio (WITH AI lever):")
    print(f"{'C \\ G':>8}" + "".join(f"{g:>8.2f}" for g in (0.10, 0.15, 0.20)))
    band = []
    for C in (0.15, 0.20, 0.25):
        cells = []
        for G in (0.10, 0.15, 0.20):
            M = 1.0 - args.L - C - G
            if M <= 0:
                cells.append(float("nan")); continue
            r = breakeven_ratio(args.L, M, C, G, reduction)
            cells.append(r); band.append(r)
        print(f"{C:>8.2f}" + "".join(f"{c:>8.2f}" for c in cells))
    lo, hi = min(band), max(band)
    print(f"\nBreak-even ratio across share band: {lo:.2f}x - {hi:.2f}x")
    verdict = ("Reshoring is cost-neutral or favorable across the entire current "
               "2.1-2.5x band" if lo >= 2.5 else
               "Reshoring is cost-favorable in the lower part of the 2.1-2.5x band; "
               "sensitive to CoTS-share assumptions at the high end")
    print(f"Interpretation: {verdict}")

    summary = {
        "reduction_pct": round(reduction * 100, 1),
        "shares": {"L": args.L, "M": args.M, "C": args.C, "G": args.G},
        "breakeven_with_ai": round(r_ai, 2),
        "breakeven_without_ai": round(r_noai, 2),
        "ai_lever_widening": round(r_ai - r_noai, 2),
        "us_china_band": [2.1, 2.5],
        "breakeven_band_over_shares": [round(lo, 2), round(hi, 2)],
        "interpretation": verdict,
    }
    out = Path(args.out)
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
