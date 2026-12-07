"""Classical optimization baselines for multilevel SHE-PWM / SHM-PWM."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import differential_evolution, dual_annealing

from she_problem import MultilevelSHEProblem, compute_electrical_metrics


@dataclass
class SolverResult:
    """Standardized output across classical SHE-PWM / SHM-PWM baselines."""

    method: str
    angles_rad: np.ndarray
    angles_deg: List[float]
    objective: float
    thd49_pct: float
    wthd49_pct: float
    max_elim_pct: float
    runtime_sec: float
    polish_calls: int
    nfev: int


def _search_bounds(problem: MultilevelSHEProblem, margin_rad: float) -> Tuple[np.ndarray, np.ndarray]:
    lo = np.maximum(problem.lb, margin_rad)
    hi = np.minimum(problem.ub, 0.5 * np.pi - margin_rad)
    return lo, hi


def _polish(
    problem: MultilevelSHEProblem,
    x0: np.ndarray,
    enforce_mpw: bool = False,
    delta_min_deg: float = 2.0,
) -> Dict[str, object]:
    if enforce_mpw:
        return problem.polish_mpw(x0, delta_min_deg=delta_min_deg)
    return problem.polish_lbfgsb(x0)


def _package_result(
    problem: MultilevelSHEProblem,
    method: str,
    x: np.ndarray,
    runtime_sec: float,
    polish_calls: int,
    nfev: int,
) -> SolverResult:
    metrics = compute_electrical_metrics(problem, x)
    return SolverResult(
        method=method,
        angles_rad=problem.canonicalize_angles(x),
        angles_deg=list(metrics["angles_deg"]),
        objective=float(metrics["objective_F"]),
        thd49_pct=float(metrics["thd49_pct"]),
        wthd49_pct=float(metrics["wthd49_pct"]),
        max_elim_pct=float(metrics["max_elim_harmonic_pct"]),
        runtime_sec=float(runtime_sec),
        polish_calls=int(polish_calls),
        nfev=int(nfev),
    )


def is_reference_hit(f_val: float, f_ref: float) -> bool:
    """Paper recovery criterion: F <= F* + max(1e-4, 0.02 * |F*|)."""
    tol = max(1e-4, 0.02 * abs(f_ref))
    return bool(f_val <= f_ref + tol)


def compute_reference_optimum(
    problem: MultilevelSHEProblem,
    n_restarts: int = 120,
    seed: int = 2026,
    enforce_mpw: bool = False,
    delta_min_deg: float = 2.0,
) -> Tuple[float, np.ndarray, float]:
    """Estimate reference optimum F* from independent random local restarts.

    Returns (f_star, x_star, empirical_single_start_hit_rate).
    """
    rng = np.random.default_rng(seed)
    lo, hi = _search_bounds(problem, margin_rad=0.02)
    use_ordered = not problem.is_permutation_symmetric
    fs: List[float] = []
    xs: List[np.ndarray] = []
    for _ in range(n_restarts):
        x0 = rng.uniform(lo, hi)
        if use_ordered and np.allclose(lo, lo[0]) and np.allclose(hi, hi[0]):
            x0 = np.sort(x0)
        res = _polish(problem, x0, enforce_mpw=enforce_mpw, delta_min_deg=delta_min_deg)
        fs.append(float(res["f"]))
        xs.append(np.asarray(res["x"], dtype=float))
    fs_arr = np.asarray(fs, dtype=float)
    best_idx = int(np.argmin(fs_arr))
    f_star = float(fs_arr[best_idx])
    p1 = float(np.mean([is_reference_hit(v, f_star) for v in fs_arr]))
    return f_star, xs[best_idx], p1


def solve_multistart_lbfgsb(
    problem: MultilevelSHEProblem,
    n_starts: int = 4,
    seed: int = 0,
    enforce_mpw: bool = False,
    delta_min_deg: float = 2.0,
    label: Optional[str] = None,
) -> SolverResult:
    """Multi-start L-BFGS-B local optimization baseline."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    lo, hi = _search_bounds(problem, margin_rad=0.03)
    same_box = bool(np.allclose(lo, lo[0]) and np.allclose(hi, hi[0]))
    use_ordered = (not problem.is_permutation_symmetric) and same_box

    best: Optional[Dict[str, object]] = None
    total_nfev = 0
    for _ in range(n_starts):
        x0 = rng.uniform(lo, hi)
        if use_ordered:
            x0 = np.sort(x0)
        res = _polish(problem, x0, enforce_mpw=enforce_mpw, delta_min_deg=delta_min_deg)
        total_nfev += int(res["nfev"])
        if best is None or float(res["f"]) < float(best["f"]):
            best = res

    assert best is not None
    name = label or f"{n_starts}-start L-BFGS-B"
    return _package_result(
        problem, name, np.asarray(best["x"], dtype=float), time.perf_counter() - t0, n_starts, total_nfev
    )


def solve_random_screened(
    problem: MultilevelSHEProblem,
    n_samples: int = 1024,
    top_k: int = 4,
    seed: int = 0,
    enforce_mpw: bool = False,
    delta_min_deg: float = 2.0,
) -> SolverResult:
    """Uniform continuous sampling ranked by F(alpha), followed by top-K local polish."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    lo, hi = _search_bounds(problem, margin_rad=0.03)
    X = rng.uniform(lo, hi, size=(n_samples, problem.dim))
    if not problem.is_permutation_symmetric and np.allclose(lo, lo[0]) and np.allclose(hi, hi[0]):
        X = np.sort(X, axis=1)
    vals = problem.objective_batch(X)
    top_idx = np.argsort(vals)[:top_k]

    best: Optional[Dict[str, object]] = None
    total_nfev = n_samples
    for idx in top_idx:
        res = _polish(problem, X[idx], enforce_mpw=enforce_mpw, delta_min_deg=delta_min_deg)
        total_nfev += int(res["nfev"])
        if best is None or float(res["f"]) < float(best["f"]):
            best = res

    assert best is not None
    return _package_result(
        problem,
        "Uniform continuous (screened)",
        np.asarray(best["x"], dtype=float),
        time.perf_counter() - t0,
        top_k,
        total_nfev,
    )


def solve_de(
    problem: MultilevelSHEProblem,
    seed: int = 0,
    maxiter: int = 50,
    popsize: int = 8,
    enforce_mpw: bool = False,
    delta_min_deg: float = 2.0,
) -> SolverResult:
    """Differential Evolution (DE) followed by local L-BFGS-B refinement."""
    t0 = time.perf_counter()
    lo, hi = _search_bounds(problem, margin_rad=0.01)
    bounds = [(float(a), float(b)) for a, b in zip(lo, hi)]
    res_de = differential_evolution(
        problem.objective,
        bounds=bounds,
        seed=seed,
        maxiter=maxiter,
        popsize=popsize,
        tol=1e-6,
        polish=False,
    )
    polished = _polish(problem, res_de.x, enforce_mpw=enforce_mpw, delta_min_deg=delta_min_deg)
    return _package_result(
        problem,
        "Differential Evolution (DE)",
        np.asarray(polished["x"], dtype=float),
        time.perf_counter() - t0,
        1,
        int(res_de.nfev) + int(polished["nfev"]),
    )


def solve_pso(
    problem: MultilevelSHEProblem,
    seed: int = 0,
    n_particles: int = 40,
    n_iters: int = 70,
    enforce_mpw: bool = False,
    delta_min_deg: float = 2.0,
) -> SolverResult:
    """Inertia-weighted Particle Swarm Optimization (PSO) + local refinement."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    lo, hi = _search_bounds(problem, margin_rad=0.01)
    d = problem.dim

    X = rng.uniform(lo, hi, size=(n_particles, d))
    if not problem.is_permutation_symmetric and np.allclose(lo, lo[0]) and np.allclose(hi, hi[0]):
        X = np.sort(X, axis=1)
    v_scale = 0.10 * (hi - lo)
    V = rng.uniform(-v_scale, v_scale, size=(n_particles, d))

    f_cur = problem.objective_batch(X)
    pbest_X = X.copy()
    pbest_f = f_cur.copy()
    g_idx = int(np.argmin(pbest_f))
    gbest_X = pbest_X[g_idx].copy()
    gbest_f = float(pbest_f[g_idx])

    w_max, w_min, c1, c2 = 0.85, 0.35, 1.5, 1.5
    for it in range(n_iters):
        w = w_max - (w_max - w_min) * (it / max(n_iters - 1, 1))
        r1 = rng.random((n_particles, d))
        r2 = rng.random((n_particles, d))
        V = w * V + c1 * r1 * (pbest_X - X) + c2 * r2 * (gbest_X[None, :] - X)
        X = np.clip(X + V, lo, hi)
        f_cur = problem.objective_batch(X)
        improved = f_cur < pbest_f
        pbest_X[improved] = X[improved]
        pbest_f[improved] = f_cur[improved]
        g_idx = int(np.argmin(pbest_f))
        if float(pbest_f[g_idx]) < gbest_f:
            gbest_f = float(pbest_f[g_idx])
            gbest_X = pbest_X[g_idx].copy()

    polished = _polish(problem, gbest_X, enforce_mpw=enforce_mpw, delta_min_deg=delta_min_deg)
    return _package_result(
        problem,
        "Particle Swarm (PSO)",
        np.asarray(polished["x"], dtype=float),
        time.perf_counter() - t0,
        1,
        n_particles * (n_iters + 1) + int(polished["nfev"]),
    )


def solve_sa(
    problem: MultilevelSHEProblem,
    seed: int = 0,
    maxiter: int = 100,
    enforce_mpw: bool = False,
    delta_min_deg: float = 2.0,
) -> SolverResult:
    """Simulated Annealing (SciPy dual_annealing) + local refinement."""
    t0 = time.perf_counter()
    lo, hi = _search_bounds(problem, margin_rad=0.01)
    bounds = [(float(a), float(b)) for a, b in zip(lo, hi)]
    res_sa = dual_annealing(
        problem.objective,
        bounds=bounds,
        seed=seed,
        maxiter=maxiter,
        no_local_search=True,
    )
    polished = _polish(problem, res_sa.x, enforce_mpw=enforce_mpw, delta_min_deg=delta_min_deg)
    return _package_result(
        problem,
        "Simulated Annealing (SA)",
        np.asarray(polished["x"], dtype=float),
        time.perf_counter() - t0,
        1,
        int(res_sa.nfev) + int(polished["nfev"]),
    )


def run_all_classical(
    problem: MultilevelSHEProblem,
    seed: int = 0,
    enforce_mpw: bool = False,
) -> List[SolverResult]:
    """Run all six classical baselines on a single problem instance."""
    return [
        solve_multistart_lbfgsb(problem, n_starts=1, seed=100 + seed, enforce_mpw=enforce_mpw),
        solve_multistart_lbfgsb(problem, n_starts=4, seed=200 + seed, enforce_mpw=enforce_mpw),
        solve_random_screened(problem, n_samples=1024, top_k=4, seed=300 + seed, enforce_mpw=enforce_mpw),
        solve_de(problem, seed=400 + seed, enforce_mpw=enforce_mpw),
        solve_pso(problem, seed=500 + seed, enforce_mpw=enforce_mpw),
        solve_sa(problem, seed=600 + seed, enforce_mpw=enforce_mpw),
    ]
