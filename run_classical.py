"""Run classical SHE-PWM / SHM-PWM optimization baselines on the paper's benchmarks.

Usage:
    python run_classical.py                  # fast demo (3 converters + RL load check)
    python run_classical.py --case fixed     # 5 fixed-budget converter benchmarks
    python run_classical.py --case sweep     # 20-point MPW modulation sweeps (7L/11L/15L CHB)
    python run_classical.py --case npc5      # 5-point staggered 5-angle NPC benchmark
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Optional

import numpy as np

from classical_baselines import (
    SolverResult,
    compute_reference_optimum,
    is_reference_hit,
    run_all_classical,
)
from she_problem import (
    MultilevelSHEProblem,
    build_benchmark_problem,
    compute_electrical_metrics,
    load_benchmark_specs,
    make_chb_problem,
    make_npc_problem,
    simulate_nonideal_three_phase_rl,
)


def print_single_case(title: str, prob: MultilevelSHEProblem, seed: int = 0) -> None:
    f_ref, x_ref, _ = compute_reference_optimum(prob, n_restarts=80, seed=2026)
    print(f"\n=== {title} (d={prob.dim}, M={prob.modulation_index:.2f}, F*={f_ref:.5f}) ===")
    results = run_all_classical(prob, seed=seed)
    for res in results:
        status = "OK" if is_reference_hit(res.objective, f_ref) else "SUBOPT"
        print(
            f"  {res.method:30s} | F = {res.objective:8.5f} | "
            f"THD49 = {res.thd49_pct:5.2f}% | WTHD49 = {res.wthd49_pct:5.3f}% | {status}"
        )

    best_res = min(results, key=lambda r: r.objective)
    rl = simulate_nonideal_three_phase_rl(prob, best_res.angles_rad)
    print(
        f"  Best classical ({best_res.method}) non-ideal RL load: "
        f"V_ab THD = {rl['nonideal_vab_thd49_pct']:.2f}%, "
        f"I_a THD = {rl['nonideal_ia_thd49_pct']:.3f}%, "
        f"max elim = {rl['nonideal_max_elim_db']:.1f} dB"
    )


def run_demo() -> None:
    for cid, label in [
        ("chb_7l", "7-Level CHB"),
        ("npc_3a", "3-Level NPC (3-angle)"),
        ("chb_11l", "11-Level CHB"),
    ]:
        prob = build_benchmark_problem(cid)
        print_single_case(label, prob, seed=0)


def _summarize_multiseed(
    title: str,
    prob: MultilevelSHEProblem,
    n_seeds: int,
    n_ref_starts: int = 150,
) -> None:
    f_ref, _, _ = compute_reference_optimum(prob, n_restarts=n_ref_starts, seed=2026)
    all_runs: Dict[str, List[SolverResult]] = {}
    for s in range(n_seeds):
        for res in run_all_classical(prob, seed=s):
            all_runs.setdefault(res.method, []).append(res)
            if res.objective < f_ref:
                f_ref = res.objective

    print(f"\n--- {title} (M={prob.modulation_index:.2f}, n_seeds={n_seeds}, F*={f_ref:.5f}) ---")
    for method, runs in all_runs.items():
        hits = sum(int(is_reference_hit(r.objective, f_ref)) for r in runs)
        med_f = float(np.median([r.objective for r in runs]))
        med_thd = float(np.median([r.thd49_pct for r in runs]))
        pct = 100.0 * hits / max(len(runs), 1)
        print(
            f"  {method:30s} | recovery = {hits:2d}/{len(runs):2d} ({pct:5.1f}%) | "
            f"median F = {med_f:8.5f} | median THD49 = {med_thd:5.2f}%"
        )


def run_fixed(seeds_override: Optional[int] = None) -> None:
    for row in load_benchmark_specs():
        cid = row["case_id"]
        prob = build_benchmark_problem(cid)
        default_seeds = 10 if cid == "chb_15l" else 16
        n_seeds = seeds_override if seeds_override is not None else default_seeds
        _summarize_multiseed(row["converter"], prob, n_seeds=n_seeds)


def run_sweep(n_restarts: int = 80) -> None:
    mi_grid = np.linspace(0.20, 1.15, 20)
    for levels in (7, 11, 15):
        p1_list: List[float] = []
        p4_list: List[float] = []
        thds: List[float] = []
        for idx, mi in enumerate(mi_grid):
            prob = make_chb_problem(
                levels=levels,
                modulation_index=float(mi),
                delta_min_deg=2.0,
                boundary_margin_deg=1.0,
            )
            f_star, x_star, p1 = compute_reference_optimum(
                prob,
                n_restarts=n_restarts,
                seed=1000 + levels * 50 + idx,
                enforce_mpw=True,
                delta_min_deg=2.0,
            )
            p4 = 1.0 - (1.0 - p1) ** 4
            p1_list.append(p1)
            p4_list.append(p4)
            thds.append(float(compute_electrical_metrics(prob, x_star)["thd49_pct"]))
        print(
            f"\n{levels}-Level CHB MPW Sweep (20 points, M in [0.20, 1.15], delta_min=2 deg):"
            f"\n  1-start L-BFGS-B avg recovery = {100.0 * np.mean(p1_list):5.1f}%"
            f"\n  4-start L-BFGS-B avg recovery = {100.0 * np.mean(p4_list):5.1f}%"
            f"\n  Reference THD49 range         = [{min(thds):.2f}%, {max(thds):.2f}%]"
        )


def run_npc5(n_seeds: int = 16) -> None:
    for mi in (0.55, 0.65, 0.70, 0.75, 0.85):
        prob = make_npc_problem(
            dim=5,
            modulation_index=mi,
            delta_min_deg=2.0,
            boundary_margin_deg=1.0,
            staggered=True,
        )
        _summarize_multiseed("3-Level NPC (5-angle, staggered)", prob, n_seeds=n_seeds)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run classical multilevel SHE-PWM / SHM-PWM baselines."
    )
    parser.add_argument(
        "--case",
        choices=("demo", "fixed", "sweep", "npc5"),
        default="demo",
        help="Benchmark suite to run (default: demo).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="Optional override for the number of random seeds in --case fixed or --case npc5.",
    )
    args = parser.parse_args()

    if args.case == "demo":
        run_demo()
    elif args.case == "fixed":
        run_fixed(seeds_override=args.seeds)
    elif args.case == "sweep":
        run_sweep()
    elif args.case == "npc5":
        run_npc5(n_seeds=args.seeds if args.seeds is not None else 16)


if __name__ == "__main__":
    main()
