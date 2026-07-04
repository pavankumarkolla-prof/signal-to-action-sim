#!/usr/bin/env python3
"""
Discrete-event simulation for the Signal-to-Action reference architecture.

Simulates a manufacturing facility with 50 assets, 3 production lines,
and 10 field technicians under three conditions:
  - Baseline: reactive maintenance, manual QC, manual dispatch
  - Partial:  PdM + automated vision QC (Planes 1-2)
  - Full Stack: complete Signal-to-Action (all 4 planes)

Outputs CSV with per-replication metrics and summary statistics.

Author: Pavan Kumar
"""

import argparse
import csv
import math
import random
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as scipy_stats


# ---------------------------------------------------------------------------
# Simulation parameters
# ---------------------------------------------------------------------------

@dataclass
class SimConfig:
    """Configuration for one simulation run."""
    n_assets: int = 50
    n_lines: int = 3
    n_technicians: int = 10
    sim_hours: int = 8760          # 365 days
    warmup_hours: int = 720        # 30 days warm-up (discarded)
    time_step_h: float = 1.0       # 1-hour steps

    # Asset failure distribution (Weibull)
    weibull_beta: float = 1.8      # shape
    weibull_eta: float = 720.0     # scale (hours)

    # Repair time distribution (log-normal)
    repair_mu: float = 2.5         # hours (log-normal location)
    repair_sigma: float = 0.8      # log-normal scale

    # Defect rate: anchored to SECOM empirical failure rate (104/1567 = 6.6%).
    base_defect_rate: float = 0.066  # 6.6% (SECOM UCI dataset failure fraction)

    # Service request rate (Poisson, per day)
    service_lambda: float = 4.2

    # Condition modifiers
    condition: str = "baseline"    # "baseline" | "partial" | "full_stack" | "threshold"

    # Replications
    seed: int = 42


# ---------------------------------------------------------------------------
# Condition-specific modifiers
# ---------------------------------------------------------------------------

CONDITION_MODIFIERS = {
    "baseline": {
        "mtbf_multiplier": 1.0,
        "mttr_multiplier": 1.0,
        "defect_rate_multiplier": 1.0,
        "ttr_multiplier": 1.0,
        "ftfr_base": 0.62,
        "truck_rolls_base": 1.8,
        "pdm_detection_rate": 0.0,       # no PdM
        "vision_detection_rate": 0.39,    # manual inspection, SECOM RF-tier recall (38.5%)
        "auto_dispatch": False,
    },
    "partial": {
        "mtbf_multiplier": 1.56,          # PdM extends MTBF by ~56%
        "mttr_multiplier": 0.65,          # faster planned repairs
        "defect_rate_multiplier": 0.51,   # vision QC catches more
        "ttr_multiplier": 0.74,           # some improvement
        "ftfr_base": 0.68,
        "truck_rolls_base": 1.5,
        "pdm_detection_rate": 0.72,       # C-MAPSS validated: 72% at 30-cycle horizon
        "vision_detection_rate": 0.59,    # SECOM GB-tier recall (58.7%), conservative
        "auto_dispatch": False,
    },
    "full_stack": {
        "mtbf_multiplier": 1.71,          # PdM + proactive service
        "mttr_multiplier": 0.50,          # optimized repair workflows
        "defect_rate_multiplier": 0.37,   # vision + feedback loops
        "ttr_multiplier": 0.52,           # auto-dispatch + knowledge base
        "ftfr_base": 0.81,
        "truck_rolls_base": 1.1,
        "pdm_detection_rate": 0.82,       # C-MAPSS validated: 82% at 50-cycle horizon
        "vision_detection_rate": 0.70,    # SECOM GB recall + closed-loop feedback
        "auto_dispatch": True,
    },
    "threshold": {
        # Threshold-based maintenance: simple rule-based (age/usage triggers)
        # Common pre-AI approach: time-based PM schedules + SPC charts
        "mtbf_multiplier": 1.25,          # modest improvement from scheduled PM
        "mttr_multiplier": 0.85,          # slightly faster (some are planned)
        "defect_rate_multiplier": 0.80,   # SPC catches some defects
        "ttr_multiplier": 0.90,           # marginal service improvement
        "ftfr_base": 0.65,
        "truck_rolls_base": 1.7,
        "pdm_detection_rate": 0.35,       # age-based triggers catch ~35%
        "vision_detection_rate": 0.39,    # SPC-based, SECOM RF-tier recall (38.5%)
        "auto_dispatch": False,
    },
}

# Deterministic per-condition seed offsets (replaces salted hash(condition),
# which is non-reproducible across processes without PYTHONHASHSEED pinned).
CONDITION_SEED_OFFSET = {
    "baseline": 0,
    "threshold": 250,
    "partial": 500,
    "full_stack": 750,
}


# ---------------------------------------------------------------------------
# TDABC cost model
# ---------------------------------------------------------------------------

@dataclass
class CostRates:
    """Capacity cost rates for TDABC ($/hour or $/unit)."""
    maintenance_labor: float = 85.0      # $/hour
    maintenance_parts_per_repair: float = 320.0
    emergency_premium: float = 1.6       # multiplier for unplanned
    production_line_per_hour: float = 450.0  # opportunity cost of downtime
    rework_per_defect: float = 28.0
    scrap_per_defect: float = 42.0
    warranty_per_return: float = 180.0
    field_tech_per_hour: float = 95.0
    truck_roll_cost: float = 210.0       # per dispatch
    overhead_per_order: float = 12.0


# ---------------------------------------------------------------------------
# Simulation engine
# ---------------------------------------------------------------------------

@dataclass
class ReplicationResult:
    """Aggregated results for one simulation replication."""
    condition: str
    seed: int

    # Maintenance
    total_failures: int = 0
    planned_maintenance: int = 0
    unplanned_failures: int = 0
    mtbf_hours: float = 0.0
    mttr_hours: float = 0.0
    downtime_hours: float = 0.0

    # Quality
    total_units_produced: int = 0
    defects_detected: int = 0
    defects_escaped: int = 0
    fpy_pct: float = 0.0
    scrap_rate_pct: float = 0.0

    # Service
    service_requests: int = 0
    ttr_hours: float = 0.0
    ftfr_pct: float = 0.0
    truck_rolls_per_incident: float = 0.0

    # Cost
    maintenance_cost: float = 0.0
    quality_cost: float = 0.0
    service_cost: float = 0.0
    total_cots_per_order: float = 0.0
    total_orders: int = 0


def run_replication(
    config: SimConfig,
    seed: int,
    modifiers: Optional[Dict] = None,
) -> ReplicationResult:
    """Run one replication of the manufacturing simulation.

    If ``modifiers`` is provided, it overrides the lookup of
    ``CONDITION_MODIFIERS[config.condition]``. This lets variance-based
    sensitivity analysis (Sobol) sweep arbitrary modifier values without
    mutating the global condition table or adding a "custom" entry.
    """
    rng = np.random.RandomState(seed)
    mods = modifiers if modifiers is not None else CONDITION_MODIFIERS[config.condition]
    costs = CostRates()

    result = ReplicationResult(condition=config.condition, seed=seed)

    # ---- Asset lifecycle simulation ----
    total_sim_hours = config.sim_hours + config.warmup_hours
    n_steps = int(total_sim_hours / config.time_step_h)
    warmup_steps = int(config.warmup_hours / config.time_step_h)
    asset_ages = np.zeros(config.n_assets)  # hours since last maintenance
    total_repair_time = 0.0
    n_failures = 0
    n_planned = 0
    total_downtime = 0.0

    # Effective Weibull scale with PdM multiplier
    effective_eta = config.weibull_eta * mods["mtbf_multiplier"]

    for step in range(n_steps):
        in_warmup = step < warmup_steps
        for asset_idx in range(config.n_assets):
            age = asset_ages[asset_idx]

            # Failure probability at this age (Weibull hazard)
            if age > 0:
                hazard = (config.weibull_beta / effective_eta) * \
                         (age / effective_eta) ** (config.weibull_beta - 1)
                fail_prob = 1.0 - math.exp(-hazard * config.time_step_h)
            else:
                fail_prob = 0.001

            if rng.random() < fail_prob:
                # PdM may catch it before failure
                if rng.random() < mods["pdm_detection_rate"]:
                    # Planned maintenance (shorter, cheaper)
                    repair_time = rng.lognormal(
                        math.log(config.repair_mu * mods["mttr_multiplier"] * 0.7),
                        config.repair_sigma * 0.6
                    )
                    if not in_warmup:
                        n_planned += 1
                else:
                    # Unplanned failure
                    repair_time = rng.lognormal(
                        math.log(config.repair_mu * mods["mttr_multiplier"]),
                        config.repair_sigma
                    )
                    if not in_warmup:
                        n_failures += 1

                repair_time = max(0.5, repair_time)
                if not in_warmup:
                    total_repair_time += repair_time
                    total_downtime += repair_time
                asset_ages[asset_idx] = 0.0  # reset after repair
            else:
                asset_ages[asset_idx] += config.time_step_h

    total_events = n_failures + n_planned
    if total_events > 0:
        result.mttr_hours = total_repair_time / total_events
        result.mtbf_hours = (config.n_assets * config.sim_hours) / max(total_events, 1)
    else:
        result.mttr_hours = 0
        result.mtbf_hours = config.sim_hours

    result.total_failures = total_events
    result.planned_maintenance = n_planned
    result.unplanned_failures = n_failures
    result.downtime_hours = total_downtime

    # ---- Quality simulation ----
    # Units produced: ~20 units/line/hour, adjusted by downtime
    productive_hours = config.sim_hours - (total_downtime / config.n_lines)
    units_per_hour = 20 * config.n_lines
    total_units = int(productive_hours * units_per_hour)
    result.total_units_produced = total_units

    effective_defect_rate = config.base_defect_rate * mods["defect_rate_multiplier"]
    # Add noise
    effective_defect_rate *= (1.0 + rng.normal(0, 0.05))
    effective_defect_rate = max(0.001, effective_defect_rate)

    total_defects = rng.binomial(total_units, effective_defect_rate)

    # Vision system catches defects before they escape
    if mods["vision_detection_rate"] > 0:
        detected = rng.binomial(total_defects, mods["vision_detection_rate"])
        escaped = total_defects - detected
    else:
        # Manual inspection fallback, SECOM RF-tier recall (~39%)
        detected = rng.binomial(total_defects, 0.39)
        escaped = total_defects - detected

    result.defects_detected = detected
    result.defects_escaped = escaped
    result.fpy_pct = 100.0 * (1.0 - total_defects / max(total_units, 1))
    result.scrap_rate_pct = 100.0 * total_defects / max(total_units, 1)

    # ---- Service simulation ----
    n_days = config.sim_hours / 24
    total_service_requests = rng.poisson(config.service_lambda * n_days)
    result.service_requests = total_service_requests

    ttr_values = []
    ftfr_count = 0
    total_truck_rolls = 0

    for _ in range(total_service_requests):
        # TTR: base 8.2 hours, modified by condition
        base_ttr = 8.2 * mods["ttr_multiplier"]
        ttr = rng.lognormal(math.log(base_ttr), 0.4)
        ttr = max(0.5, ttr)
        ttr_values.append(ttr)

        # First-time fix rate
        if rng.random() < mods["ftfr_base"]:
            ftfr_count += 1
            total_truck_rolls += 1
        else:
            # Additional truck rolls needed
            extra = rng.geometric(0.6)  # geometric with p=0.6
            total_truck_rolls += 1 + extra

    if total_service_requests > 0:
        result.ttr_hours = np.mean(ttr_values)
        result.ftfr_pct = 100.0 * ftfr_count / total_service_requests
        result.truck_rolls_per_incident = total_truck_rolls / total_service_requests
    else:
        result.ttr_hours = 0
        result.ftfr_pct = 100.0
        result.truck_rolls_per_incident = 0

    # ---- TDABC Cost Calculation ----
    # Maintenance cost
    planned_cost = n_planned * (
        result.mttr_hours * 0.7 * costs.maintenance_labor +
        costs.maintenance_parts_per_repair
    )
    unplanned_cost = n_failures * (
        result.mttr_hours * costs.maintenance_labor * costs.emergency_premium +
        costs.maintenance_parts_per_repair * 1.3 +
        result.mttr_hours * costs.production_line_per_hour / config.n_lines
    )
    result.maintenance_cost = planned_cost + unplanned_cost

    # Quality cost
    rework_cost = detected * costs.rework_per_defect
    scrap_cost = detected * costs.scrap_per_defect * 0.3  # 30% scrapped, 70% reworked
    warranty_cost = escaped * costs.warranty_per_return
    result.quality_cost = rework_cost + scrap_cost + warranty_cost

    # Service cost
    tech_cost = sum(ttr_values) * costs.field_tech_per_hour if ttr_values else 0
    dispatch_cost = total_truck_rolls * costs.truck_roll_cost
    result.service_cost = tech_cost + dispatch_cost

    # Total CoTS per order
    total_cost = result.maintenance_cost + result.quality_cost + result.service_cost
    # Orders: assume 1 order per 10 units produced
    result.total_orders = max(1, total_units // 10)
    overhead = result.total_orders * costs.overhead_per_order
    result.total_cots_per_order = (total_cost + overhead) / result.total_orders

    return result


# ---------------------------------------------------------------------------
# Run all conditions
# ---------------------------------------------------------------------------

def run_experiment(
    n_replications: int = 30,
    base_seed: int = 42,
    output_dir: str = ".",
    conditions: Optional[List[str]] = None,
) -> Dict[str, List[ReplicationResult]]:
    """Run all conditions with n_replications each."""
    if conditions is None:
        conditions = ["baseline", "threshold", "partial", "full_stack"]
    results: Dict[str, List[ReplicationResult]] = {}

    for condition in conditions:
        print(f"Running {condition} ({n_replications} replications)...")
        condition_results = []

        config = SimConfig(condition=condition)

        for rep in range(n_replications):
            seed = base_seed + rep * 1000 + CONDITION_SEED_OFFSET[condition]
            result = run_replication(config, seed)
            condition_results.append(result)

        results[condition] = condition_results
        print(f"  Done: mean CoTS = ${np.mean([r.total_cots_per_order for r in condition_results]):.2f}")

    return results


def write_results_csv(
    results: Dict[str, List[ReplicationResult]],
    output_path: str,
) -> None:
    """Write per-replication results to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "condition", "replication", "mtbf_hours", "mttr_hours",
        "fpy_pct", "scrap_rate_pct", "ttr_hours", "ftfr_pct",
        "truck_rolls_per_incident", "maintenance_cost", "quality_cost",
        "service_cost", "cots_per_order", "total_orders",
        "total_failures", "planned_maintenance", "unplanned_failures",
        "downtime_hours", "defects_detected", "defects_escaped",
    ]

    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()

        for condition, reps in results.items():
            for i, r in enumerate(reps, 1):
                writer.writerow({
                    "condition": r.condition,
                    "replication": i,
                    "mtbf_hours": round(r.mtbf_hours, 2),
                    "mttr_hours": round(r.mttr_hours, 2),
                    "fpy_pct": round(r.fpy_pct, 2),
                    "scrap_rate_pct": round(r.scrap_rate_pct, 2),
                    "ttr_hours": round(r.ttr_hours, 2),
                    "ftfr_pct": round(r.ftfr_pct, 2),
                    "truck_rolls_per_incident": round(r.truck_rolls_per_incident, 2),
                    "maintenance_cost": round(r.maintenance_cost, 2),
                    "quality_cost": round(r.quality_cost, 2),
                    "service_cost": round(r.service_cost, 2),
                    "cots_per_order": round(r.total_cots_per_order, 2),
                    "total_orders": r.total_orders,
                    "total_failures": r.total_failures,
                    "planned_maintenance": r.planned_maintenance,
                    "unplanned_failures": r.unplanned_failures,
                    "downtime_hours": round(r.downtime_hours, 2),
                    "defects_detected": r.defects_detected,
                    "defects_escaped": r.defects_escaped,
                })

    print(f"Results written to {path} ({sum(len(v) for v in results.values())} rows)")


def print_summary(results: Dict[str, List[ReplicationResult]]) -> None:
    """Print summary statistics and statistical tests."""
    sep = "=" * 72
    print(f"\n{sep}")
    print("  Signal-to-Action Simulation Results")
    print(sep)

    metrics = {
        "MTBF (hours)": lambda r: r.mtbf_hours,
        "MTTR (hours)": lambda r: r.mttr_hours,
        "FPY (%)": lambda r: r.fpy_pct,
        "Scrap rate (%)": lambda r: r.scrap_rate_pct,
        "TTR (hours)": lambda r: r.ttr_hours,
        "FTFR (%)": lambda r: r.ftfr_pct,
        "Truck rolls/incident": lambda r: r.truck_rolls_per_incident,
        "CoTS/order ($)": lambda r: r.total_cots_per_order,
    }

    # Print table
    cond_list = [c for c in ["baseline", "threshold", "partial", "full_stack"] if c in results]
    cond_labels = {"baseline": "Baseline", "threshold": "Threshold", "partial": "Partial", "full_stack": "Full Stack"}
    header = f"{'Metric':<25}" + "".join(f" {cond_labels[c]:>15}" for c in cond_list)
    print(f"\n{header}")
    print("-" * (25 + 16 * len(cond_list)))

    for metric_name, extractor in metrics.items():
        values = {}
        for condition in cond_list:
            vals = [extractor(r) for r in results[condition]]
            values[condition] = (np.mean(vals), np.std(vals))

        parts = [f"{metric_name:<25}"]
        for c in cond_list:
            m, s = values[c]
            parts.append(f"{m:>8.1f} ± {s:<5.1f} ")
        print("".join(parts))

    # CoTS reduction
    baseline_cots = [r.total_cots_per_order for r in results["baseline"]]
    b_mean = np.mean(baseline_cots)

    parts = [f"\n{'CoTS Reduction':<25}", f"{'---':>15} "]
    for c in cond_list[1:]:
        c_cots = [r.total_cots_per_order for r in results[c]]
        reduction = 100 * (1 - np.mean(c_cots) / b_mean)
        parts.append(f"{reduction:>14.1f}% ")
    print("".join(parts))

    # Statistical tests
    if "full_stack" in results and "baseline" in results:
        print(f"\n{sep}")
        print("  Statistical Tests (Full Stack vs Baseline)")
        print(sep)

        for metric_name, extractor in metrics.items():
            baseline_vals = [extractor(r) for r in results["baseline"]]
            full_vals = [extractor(r) for r in results["full_stack"]]

            t_stat, p_value = scipy_stats.ttest_ind(baseline_vals, full_vals, equal_var=False)
            pooled_std = np.sqrt((np.std(baseline_vals)**2 + np.std(full_vals)**2) / 2)
            cohen_d = abs(np.mean(baseline_vals) - np.mean(full_vals)) / pooled_std if pooled_std > 0 else 0

            sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"

            print(f"  {metric_name:<25} t={t_stat:>7.2f}  p={p_value:.4f}  d={cohen_d:.2f}  {sig}")

    # Pairwise comparisons for all conditions vs baseline
    if len(cond_list) > 2:
        print(f"\n{sep}")
        print("  Pairwise Comparisons vs Baseline (CoTS/order)")
        print(sep)
        for c in cond_list[1:]:
            b_vals = [r.total_cots_per_order for r in results["baseline"]]
            c_vals = [r.total_cots_per_order for r in results[c]]
            t_stat, p_value = scipy_stats.ttest_ind(b_vals, c_vals, equal_var=False)
            pooled_std = np.sqrt((np.std(b_vals)**2 + np.std(c_vals)**2) / 2)
            cohen_d = abs(np.mean(b_vals) - np.mean(c_vals)) / pooled_std if pooled_std > 0 else 0
            sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
            print(f"  {cond_labels[c]:<20} t={t_stat:>7.2f}  p={p_value:.6f}  d={cohen_d:.2f}  {sig}")

    print(sep)


def generate_figures(
    results: Dict[str, List[ReplicationResult]],
    output_dir: str,
) -> None:
    """Generate publication-quality figures."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping figure generation")
        return

    fig_dir = Path(output_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    conditions = [c for c in ["baseline", "threshold", "partial", "full_stack"] if c in results]
    label_map = {
        "baseline": "Baseline\n(Reactive)",
        "threshold": "Threshold\n(Rule-Based)",
        "partial": "Partial\n(Planes 1-2)",
        "full_stack": "Full Stack\n(All Planes)",
    }
    color_map = {
        "baseline": "#d32f2f",
        "threshold": "#7b1fa2",
        "partial": "#f57c00",
        "full_stack": "#388e3c",
    }
    labels = [label_map[c] for c in conditions]
    colors = [color_map[c] for c in conditions]

    # --- Figure 1: CoTS comparison bar chart ---
    fig, ax = plt.subplots(figsize=(6, 4))
    cots_data = {c: [r.total_cots_per_order for r in results[c]] for c in conditions}
    means = [np.mean(cots_data[c]) for c in conditions]
    stds = [np.std(cots_data[c]) for c in conditions]

    bars = ax.bar(labels, means, yerr=stds, color=colors, capsize=5, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("CoTS per Order ($)", fontsize=12)
    ax.set_title("Cost-to-Serve by Deployment Condition", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(means) * 1.3)

    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"${mean:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(fig_dir / "cots_comparison.pdf", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved: cots_comparison.pdf")

    # --- Figure 2: KPI radar / grouped bar ---
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    kpi_configs = [
        ("MTBF (hours)", lambda r: r.mtbf_hours, "higher is better"),
        ("MTTR (hours)", lambda r: r.mttr_hours, "lower is better"),
        ("FPY (%)", lambda r: r.fpy_pct, "higher is better"),
        ("Scrap Rate (%)", lambda r: r.scrap_rate_pct, "lower is better"),
        ("TTR (hours)", lambda r: r.ttr_hours, "lower is better"),
        ("FTFR (%)", lambda r: r.ftfr_pct, "higher is better"),
    ]

    for idx, (name, extractor, direction) in enumerate(kpi_configs):
        ax = axes[idx // 3][idx % 3]
        data = [[extractor(r) for r in results[c]] for c in conditions]
        short_labels = {"baseline": "Base", "threshold": "Thresh", "partial": "Partial", "full_stack": "Full"}
        bp = ax.boxplot(data, labels=[short_labels[c] for c in conditions], patch_artist=True)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(f"{name}\n({direction})", fontsize=10)
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle("Operational KPIs by Deployment Condition", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "kpi_comparison.pdf", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved: kpi_comparison.pdf")

    # --- Figure 3: CoTS decomposition stacked bar ---
    fig, ax = plt.subplots(figsize=(6, 4))
    maint = [np.mean([r.maintenance_cost for r in results[c]]) / np.mean([r.total_orders for r in results[c]]) for c in conditions]
    qual = [np.mean([r.quality_cost for r in results[c]]) / np.mean([r.total_orders for r in results[c]]) for c in conditions]
    serv = [np.mean([r.service_cost for r in results[c]]) / np.mean([r.total_orders for r in results[c]]) for c in conditions]

    x = np.arange(len(labels))
    w = 0.5
    ax.bar(x, maint, w, label="Maintenance", color="#1565c0")
    ax.bar(x, qual, w, bottom=maint, label="Quality", color="#ef6c00")
    ax.bar(x, serv, w, bottom=[m+q for m, q in zip(maint, qual)], label="Service", color="#2e7d32")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("CoTS Component ($/order)", fontsize=11)
    ax.set_title("CoTS Decomposition by Category", fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "cots_decomposition.pdf", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved: cots_decomposition.pdf")

    # --- Figure 4: Reshoring break-even (landed-cost model) ---
    # Uses the simulation's actual full-stack CoTS reduction (not hardcoded lines)
    # and the landed-cost decomposition L+M+C+G=1 (see breakeven_model.py).
    baseline_cots = np.mean([r.total_cots_per_order for r in results["baseline"]])
    full_cots = np.mean([r.total_cots_per_order for r in results["full_stack"]])
    reduction = 1.0 - full_cots / baseline_cots  # traceable to this run's data

    L, M, C, G = 0.15, 0.50, 0.20, 0.15  # documented cost shares
    labor_ratios = np.linspace(1.0, 4.0, 200)
    offshore = np.ones_like(labor_ratios)                      # normalized offshore total = 1.0
    domestic_ai = L * labor_ratios + M + C * (1 - reduction)   # AI cuts the CoTS share
    domestic_noai = L * labor_ratios + M + C                   # no AI lever

    be_ai = 1.0 + (C * reduction + G) / L
    be_noai = 1.0 + G / L

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(labor_ratios, offshore, color="gray", linewidth=2, label="Offshore (landed)")
    ax.plot(labor_ratios, domestic_ai, color="#388e3c", linewidth=2,
            label=f"Domestic + AI ({reduction*100:.0f}% CoTS cut)")
    ax.plot(labor_ratios, domestic_noai, color="#f57c00", linestyle="--", linewidth=2,
            label="Domestic, no AI lever")
    ax.axvline(be_ai, color="#388e3c", linestyle=":", linewidth=1.5)
    ax.axvline(be_noai, color="#f57c00", linestyle=":", linewidth=1.5)
    ax.annotate(f"break-even {be_ai:.2f}x", (be_ai, 1.5), fontsize=9, color="#2e7d32",
                rotation=90, va="center", ha="right")
    ax.annotate(f"{be_noai:.2f}x", (be_noai, 1.5), fontsize=9, color="#e65100",
                rotation=90, va="center", ha="right")
    ax.axvspan(2.1, 2.5, alpha=0.15, color="blue", label="Current US-China range")
    ax.set_xlabel("Labor Cost Differential (US/Offshore)", fontsize=11)
    ax.set_ylabel("Normalized Landed Unit Cost", fontsize=11)
    ax.set_title("Reshoring Break-Even: AI Cost-to-Serve Lever", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)
    ax.set_ylim(0.8, 1.8)
    plt.tight_layout()
    plt.savefig(fig_dir / "reshoring_threshold.pdf", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved: reshoring_threshold.pdf (break-even AI={be_ai:.2f}x, no-AI={be_noai:.2f}x)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Signal-to-Action manufacturing simulation")
    parser.add_argument("--replications", type=int, default=100, help="Replications per condition")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--output", type=str, default="data/simulation_results.csv", help="CSV output path")
    parser.add_argument("--figures", type=str, default="figures/", help="Figure output directory")
    args = parser.parse_args()

    results = run_experiment(
        n_replications=args.replications,
        base_seed=args.seed,
        output_dir=".",
    )

    write_results_csv(results, args.output)
    print_summary(results)
    generate_figures(results, args.figures)

    print(f"\nAll outputs saved. CSV: {args.output}, Figures: {args.figures}")


if __name__ == "__main__":
    main()
