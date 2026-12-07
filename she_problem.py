"""Multilevel inverter SHE-PWM / SHM-PWM problem model and waveform evaluation.

Implements quarter-wave symmetric Selective Harmonic Elimination / Mitigation
(SHE-PWM / SHM-PWM) benchmarks for:
  - Equal-DC Cascaded H-Bridge (CHB) inverters (7-, 11-, and 15-level)
  - Three-level Neutral-Point-Clamped (NPC) inverters (3- and 5-angle)

Includes IEEE Std 519-2022 harmonic metrics (THD_49, WTHD_49), ideal staircase
waveform FFT synthesis, and a switching-level non-ideal three-phase RL load model.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

DATA_DIR = Path(__file__).resolve().parent / "data"

# Non-triplen odd harmonics up to the 49th order (IEEE Std 519)
IEEE519_NON_TRIPLEN_HARMONICS: Tuple[int, ...] = tuple(
    h for h in range(5, 50, 2) if h % 3 != 0
)


@dataclass
class MultilevelSHEProblem:
    """Box-constrained multilevel SHE-PWM / SHM-PWM optimization problem."""

    name: str
    topology: str  # "chb" or "npc"
    levels: int
    dim: int
    modulation_index: float
    polarities: np.ndarray
    elim_harmonics: Tuple[int, ...]
    residual_harmonics: Tuple[int, ...]
    w1: float = 4.0
    w_elim: float = 40.0
    w_wthd: float = 40.0
    lam_ord: float = 0.0
    delta_min_rad: float = 0.0
    boundary_margin_rad: float = 0.0
    lb: np.ndarray = field(init=False)
    ub: np.ndarray = field(init=False)
    m_ref: float = field(init=False)
    is_permutation_symmetric: bool = field(init=False)

    def __post_init__(self) -> None:
        self.polarities = np.asarray(self.polarities, dtype=float)
        if self.polarities.shape != (self.dim,):
            raise ValueError(f"polarities shape {self.polarities.shape} != ({self.dim},)")
        margin = float(self.boundary_margin_rad)
        self.lb = np.full(self.dim, margin, dtype=float)
        self.ub = np.full(self.dim, 0.5 * np.pi - margin, dtype=float)
        if self.topology == "chb":
            self.m_ref = float(self.dim * (0.25 * np.pi) * self.modulation_index)
        else:
            self.m_ref = float((0.25 * np.pi) * self.modulation_index)
        self.is_permutation_symmetric = bool(
            self.topology == "chb"
            and np.all(self.polarities == 1.0)
            and self.lam_ord == 0.0
        )

    @property
    def all_weighted_harmonics(self) -> List[Tuple[int, float]]:
        """List of (harmonic_order h, effective squared weight W_h) for h >= 5."""
        items: List[Tuple[int, float]] = [
            (h, float(self.w_elim) / float(h**2)) for h in self.elim_harmonics
        ]
        if self.w_wthd > 0.0:
            for h in self.residual_harmonics:
                items.append((h, float(self.w_wthd) / float(h**4)))
        return items

    def objective(self, angles: np.ndarray) -> float:
        """Evaluate scalar SHE/SHM objective F(alpha)."""
        a = np.asarray(angles, dtype=float)
        s = self.polarities
        v1 = float(np.dot(s, np.cos(a)))
        val = self.w1 * (v1 - self.m_ref) ** 2
        for h, coeff in self.all_weighted_harmonics:
            vh = float(np.dot(s, np.cos(h * a)))
            val += coeff * (vh**2)
        if self.lam_ord > 0.0:
            viol = np.maximum(0.0, a[:-1] + self.delta_min_rad - a[1:])
            val += float(self.lam_ord * np.sum(viol**2))
        return float(val)

    def objective_batch(self, angles_batch: np.ndarray) -> np.ndarray:
        """Vectorized evaluation of F(alpha) for arrays of shape (..., dim)."""
        A = np.asarray(angles_batch, dtype=float)
        s = self.polarities
        v1 = np.tensordot(np.cos(A), s, axes=([-1], [0]))
        val = self.w1 * (v1 - self.m_ref) ** 2
        for h, coeff in self.all_weighted_harmonics:
            vh = np.tensordot(np.cos(h * A), s, axes=([-1], [0]))
            val = val + coeff * (vh**2)
        if self.lam_ord > 0.0:
            viol = np.maximum(0.0, A[..., :-1] + self.delta_min_rad - A[..., 1:])
            val = val + self.lam_ord * np.sum(viol**2, axis=-1)
        return val

    def gradient(self, angles: np.ndarray) -> np.ndarray:
        """Analytical gradient dF/dalpha."""
        a = np.asarray(angles, dtype=float)
        s = self.polarities
        v1 = float(np.dot(s, np.cos(a)))
        grad = -2.0 * self.w1 * (v1 - self.m_ref) * s * np.sin(a)
        for h, coeff in self.all_weighted_harmonics:
            vh = float(np.dot(s, np.cos(h * a)))
            grad = grad - 2.0 * coeff * vh * h * s * np.sin(h * a)
        if self.lam_ord > 0.0:
            viol = np.maximum(0.0, a[:-1] + self.delta_min_rad - a[1:])
            grad[:-1] += 2.0 * self.lam_ord * viol
            grad[1:] -= 2.0 * self.lam_ord * viol
        return grad

    def canonicalize_angles(self, angles: np.ndarray) -> np.ndarray:
        """Clip to [lb, ub] and sort angles if permutation-symmetric (CHB)."""
        a = np.clip(np.asarray(angles, dtype=float), self.lb, self.ub)
        if self.is_permutation_symmetric:
            return np.sort(a)
        return a

    def polish_lbfgsb(self, x0: np.ndarray, maxiter: int = 300) -> Dict[str, object]:
        """Box-constrained L-BFGS-B local refinement on F(alpha)."""
        x_start = np.clip(np.asarray(x0, dtype=float), self.lb, self.ub).copy()
        if self.is_permutation_symmetric and self.dim > 1:
            xs = np.sort(x_start)
            if float(np.min(np.diff(xs))) < 1e-3:
                x_start = np.clip(
                    xs + np.linspace(-0.015, 0.015, self.dim),
                    self.lb + 1e-3,
                    self.ub - 1e-3,
                )
        bounds = [(float(self.lb[k]), float(self.ub[k])) for k in range(self.dim)]
        res = minimize(
            self.objective,
            x_start,
            jac=self.gradient,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": maxiter},
        )
        x_opt = self.canonicalize_angles(res.x)
        return {
            "x": x_opt,
            "f": float(self.objective(x_opt)),
            "success": bool(res.success),
            "nfev": int(res.nfev),
            "nit": int(res.nit),
        }

    def polish_mpw(
        self,
        x0: np.ndarray,
        delta_min_deg: float = 2.0,
        maxiter: int = 300,
    ) -> Dict[str, object]:
        """Local refinement with strict minimum pulse-width (MPW) gap constraints."""
        res = self.polish_lbfgsb(x0, maxiter=maxiter)
        x_pol = np.asarray(res["x"], dtype=float)
        dmin = float(np.radians(delta_min_deg))
        lo = 0.5 * dmin
        hi = 0.5 * np.pi - 0.5 * dmin

        ok_bnd = bool(np.all(x_pol >= lo - 1e-4) and np.all(x_pol <= hi + 1e-4))
        ok_gap = bool(self.dim == 1 or np.min(np.diff(np.sort(x_pol))) >= dmin - 1e-4)
        if ok_bnd and ok_gap:
            return res

        # Enforce alpha_1 >= dmin/2, alpha_d <= pi/2 - dmin/2, alpha_{k+1} - alpha_k >= dmin
        x_init = np.sort(np.clip(x_pol, lo, hi))
        bounds = [(lo, hi) for _ in range(self.dim)]
        constraints = [
            {
                "type": "ineq",
                "fun": lambda a, k=k: a[k + 1] - a[k] - dmin,
                "jac": lambda a, k=k: np.eye(1, self.dim, k + 1).ravel()
                - np.eye(1, self.dim, k).ravel(),
            }
            for k in range(self.dim - 1)
        ]
        res_sqp = minimize(
            self.objective,
            x_init,
            jac=self.gradient,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": maxiter},
        )
        x_opt = np.sort(np.clip(res_sqp.x, lo, hi))
        return {
            "x": x_opt,
            "f": float(self.objective(x_opt)),
            "success": bool(res_sqp.success),
            "nfev": int(res["nfev"]) + int(res_sqp.nfev),
            "nit": int(res["nit"]) + int(res_sqp.nit),
        }


def staggered_npc_bounds(dim: int, delta_min_deg: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """Staggered overlapping box intervals for ordered multi-angle NPC patterns."""
    eps = max(0.02, float(np.radians(delta_min_deg)) / np.pi)
    lb = np.array([max(eps, (j + 0.5) / dim - 0.22) for j in range(dim)]) * (0.5 * np.pi)
    ub = np.array([min(1.0 - eps, (j + 0.5) / dim + 0.22) for j in range(dim)]) * (0.5 * np.pi)
    return lb, ub


def make_chb_problem(
    levels: int,
    modulation_index: float,
    w1: float = 4.0,
    w_elim: float = 40.0,
    w_wthd: float = 40.0,
    delta_min_deg: float = 0.0,
    boundary_margin_deg: float = 0.0,
) -> MultilevelSHEProblem:
    """Create an equal-DC CHB multilevel SHE-PWM / SHM-PWM benchmark problem."""
    if levels % 2 != 1 or levels < 5:
        raise ValueError(f"CHB levels must be an odd integer >= 5, got {levels}")
    dim = (levels - 1) // 2
    elim = IEEE519_NON_TRIPLEN_HARMONICS[: dim - 1]
    res = IEEE519_NON_TRIPLEN_HARMONICS[dim - 1 :]
    return MultilevelSHEProblem(
        name=f"chb_{levels}level_M{modulation_index:.2f}",
        topology="chb",
        levels=levels,
        dim=dim,
        modulation_index=float(modulation_index),
        polarities=np.ones(dim, dtype=float),
        elim_harmonics=elim,
        residual_harmonics=res,
        w1=w1,
        w_elim=w_elim,
        w_wthd=w_wthd,
        lam_ord=0.0,
        delta_min_rad=float(np.radians(delta_min_deg)),
        boundary_margin_rad=float(np.radians(boundary_margin_deg)),
    )


def make_npc_problem(
    dim: int,
    modulation_index: float,
    delta_min_deg: float = 2.0,
    w1: float = 4.0,
    w_elim: float = 40.0,
    w_wthd: float = 40.0,
    lam_ord: float = 6.0,
    boundary_margin_deg: float = 0.0,
    staggered: bool = False,
) -> MultilevelSHEProblem:
    """Create a 3-level NPC alternating-polarity SHE-PWM benchmark problem."""
    if dim < 2:
        raise ValueError("dim must be >= 2")
    pol = np.array([1.0 if k % 2 == 0 else -1.0 for k in range(dim)], dtype=float)
    elim = IEEE519_NON_TRIPLEN_HARMONICS[: dim - 1]
    res = IEEE519_NON_TRIPLEN_HARMONICS[dim - 1 :]
    prob = MultilevelSHEProblem(
        name=f"npc_3level_d{dim}_M{modulation_index:.2f}",
        topology="npc",
        levels=3,
        dim=dim,
        modulation_index=float(modulation_index),
        polarities=pol,
        elim_harmonics=elim,
        residual_harmonics=res,
        w1=w1,
        w_elim=w_elim,
        w_wthd=w_wthd,
        lam_ord=lam_ord,
        delta_min_rad=float(np.radians(delta_min_deg)),
        boundary_margin_rad=float(np.radians(boundary_margin_deg)),
    )
    if staggered:
        lb, ub = staggered_npc_bounds(dim, delta_min_deg=delta_min_deg)
        prob.lb = lb
        prob.ub = ub
    return prob


def load_benchmark_specs(csv_path: Optional[Path] = None) -> List[Dict[str, str]]:
    """Load the converter benchmark specification table from data/benchmarks.csv."""
    path = csv_path or (DATA_DIR / "benchmarks.csv")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_benchmark_problem(case_id: str, csv_path: Optional[Path] = None) -> MultilevelSHEProblem:
    """Construct one of the five benchmark problems defined in data/benchmarks.csv."""
    for row in load_benchmark_specs(csv_path):
        if row["case_id"] == case_id:
            topo = row["topology"].strip().lower()
            mi = float(row["modulation_index"])
            w1 = float(row["w1"])
            w_elim = float(row["w_elim"])
            w_wthd = float(row["w_wthd"])
            dmin = float(row["delta_min_deg"])
            margin = float(row["boundary_margin_deg"])
            if topo == "chb":
                return make_chb_problem(
                    levels=int(row["levels"]),
                    modulation_index=mi,
                    w1=w1,
                    w_elim=w_elim,
                    w_wthd=w_wthd,
                    delta_min_deg=dmin,
                    boundary_margin_deg=margin,
                )
            return make_npc_problem(
                dim=int(row["num_angles"]),
                modulation_index=mi,
                delta_min_deg=dmin,
                w1=w1,
                w_elim=w_elim,
                w_wthd=w_wthd,
                lam_ord=float(row["lam_ord"]),
                boundary_margin_deg=margin,
                staggered=(row["use_staggered_bounds"].strip().lower() == "true"),
            )
    raise KeyError(f"Unknown benchmark case_id: {case_id}")


def load_rl_load_params(csv_path: Optional[Path] = None) -> Dict[str, float]:
    """Load the non-ideal three-phase RL load parameters from data/rl_load_params.csv."""
    path = csv_path or (DATA_DIR / "rl_load_params.csv")
    params: Dict[str, float] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            params[row["parameter"].strip()] = float(row["value"])
    return params


def compute_electrical_metrics(
    problem: MultilevelSHEProblem,
    angles: np.ndarray,
) -> Dict[str, object]:
    """Compute IEEE-519 harmonic distortion and switching-angle metrics."""
    a = problem.canonicalize_angles(angles)
    s = problem.polarities
    v1_pu = float(np.dot(s, np.cos(a)))
    v1_target = problem.m_ref
    v1_err_pct = abs(v1_pu - v1_target) / max(abs(v1_target), 1e-12) * 100.0
    v1_denom = max(abs(v1_pu), 1e-12)

    harm_pct: Dict[int, float] = {}
    for h in IEEE519_NON_TRIPLEN_HARMONICS:
        vh_ratio = abs(float(np.dot(s, np.cos(h * a)))) / (h * v1_denom)
        harm_pct[h] = vh_ratio * 100.0

    elim_vals = [harm_pct[h] for h in problem.elim_harmonics]
    max_elim_pct = max(elim_vals) if elim_vals else 0.0
    max_elim_db = float(20.0 * np.log10(max(max_elim_pct / 100.0, 1e-16)))

    thd49_pct = float(
        np.sqrt(sum((harm_pct[h] / 100.0) ** 2 for h in IEEE519_NON_TRIPLEN_HARMONICS)) * 100.0
    )
    wthd49_pct = float(
        np.sqrt(
            sum(((harm_pct[h] / 100.0) / float(h)) ** 2 for h in IEEE519_NON_TRIPLEN_HARMONICS)
        )
        * 100.0
    )

    if problem.dim > 1:
        min_gap_rad = float(np.min(np.diff(a)))
        dt_viol_rad = float(max(0.0, np.max(a[:-1] + problem.delta_min_rad - a[1:])))
    else:
        min_gap_rad = float(0.5 * np.pi)
        dt_viol_rad = 0.0

    return {
        "angles_deg": [round(float(x), 4) for x in np.degrees(a)],
        "objective_F": float(problem.objective(a)),
        "v1_rel_error_pct": float(v1_err_pct),
        "max_elim_harmonic_pct": float(max_elim_pct),
        "max_elim_harmonic_db": float(max_elim_db),
        "thd49_pct": thd49_pct,
        "wthd49_pct": wthd49_pct,
        "min_angle_gap_deg": float(np.degrees(min_gap_rad)),
        "deadtime_violation_deg": float(np.degrees(dt_viol_rad)),
    }


def synthesize_staircase_waveforms(
    problem: MultilevelSHEProblem,
    angles: np.ndarray,
    n_samples: int = 12288,
) -> Dict[str, np.ndarray]:
    """Synthesize ideal quarter-wave symmetric three-phase staircase waveforms and FFT."""
    n_samples = int(np.ceil(n_samples / 12) * 12)
    a = problem.canonicalize_angles(angles)
    s = problem.polarities
    theta = np.linspace(0.0, 2.0 * np.pi, n_samples, endpoint=False)

    th = np.mod(theta, 2.0 * np.pi)
    sign = np.where(th < np.pi, 1.0, -1.0)
    th_half = np.where(th < np.pi, th, th - np.pi)
    th_q = np.where(th_half <= 0.5 * np.pi, th_half, np.pi - th_half)
    level = np.zeros_like(th_q)
    for ak, sk in zip(a, s):
        level += sk * (th_q >= ak).astype(float)
    v_an = sign * level
    v_bn = np.roll(v_an, n_samples // 3)
    v_ab = v_an - v_bn

    fft_ab = np.fft.rfft(v_ab) * (2.0 / n_samples)
    mag_ab = np.abs(fft_ab)
    v1_ab = max(float(mag_ab[1]), 1e-12)
    harm_orders = np.arange(1, 50, dtype=int)
    harm_mag_pct = (mag_ab[harm_orders] / v1_ab) * 100.0

    return {
        "theta_deg": np.degrees(theta),
        "v_an": v_an,
        "v_bn": v_bn,
        "v_ab": v_ab,
        "fft_orders": harm_orders,
        "fft_vab_pct": harm_mag_pct,
    }


def simulate_nonideal_three_phase_rl(
    problem: MultilevelSHEProblem,
    angles: np.ndarray,
    n_samples: int = 12288,
    params: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Switching-level non-ideal three-phase inverter + balanced RL load verification.

    Models 100 MHz FPGA timer quantization, interlock blanking dead time,
    second-harmonic DC-link voltage ripple, IGBT forward voltage drop,
    and periodic steady-state current into a balanced three-phase RL load.
    """
    p = params if params is not None else load_rl_load_params()
    f_fund_hz = p["f_fund_hz"]
    v_dc_v = p["v_dc_chb_cell_v"] if problem.topology == "chb" else p["v_dc_npc_v"]
    f_clk_hz = p["f_clk_hz"]
    blanking_us = p["blanking_us"]
    dc_ripple_frac = p["dc_ripple_frac"]
    v_ce_drop_v = p["v_ce_drop_v"]
    r_load_ohm = p["r_load_ohm"]
    l_load_h = p["l_load_h"]

    n_samples = int(np.ceil(n_samples / 12) * 12)
    a = problem.canonicalize_angles(angles)
    s = problem.polarities

    ticks_per_cycle = f_clk_hz / f_fund_hz
    a_quant = np.round(a / (2.0 * np.pi) * ticks_per_cycle) * (2.0 * np.pi / ticks_per_cycle)
    m_quant = compute_electrical_metrics(problem, a_quant)

    theta = np.linspace(0.0, 2.0 * np.pi, n_samples, endpoint=False)
    omega = 2.0 * np.pi * f_fund_hz
    dt_rad = omega * (blanking_us * 1e-6)
    v_dc_t = v_dc_v * (1.0 + dc_ripple_frac * np.sin(2.0 * theta))

    def _build_phase(ph: np.ndarray, i_sign: np.ndarray) -> np.ndarray:
        th_mod = np.mod(ph, 2.0 * np.pi)
        sign_half = np.where(th_mod < np.pi, 1.0, -1.0)
        th_h = np.where(th_mod < np.pi, th_mod, th_mod - np.pi)
        rising_half = th_h <= 0.5 * np.pi
        th_q = np.where(rising_half, th_h, np.pi - th_h)
        eff_delay = np.where((sign_half * i_sign) > 0, dt_rad, 0.0)
        th_q_eff = np.where(rising_half, th_q - eff_delay, th_q + eff_delay)
        level = np.zeros_like(th_q_eff)
        for ak, sk in zip(a_quant, s):
            level += sk * (th_q_eff >= ak).astype(float)
        v_raw = sign_half * level * v_dc_t
        n_series = 2 * problem.dim if problem.topology == "chb" else 2
        return v_raw - (n_series * v_ce_drop_v) * i_sign

    i_a = np.sin(theta - np.arctan2(omega * l_load_h, r_load_ohm))
    freqs_h = np.fft.rfftfreq(n_samples, d=1.0 / n_samples)
    z_h = r_load_ohm + 1j * (2.0 * np.pi * f_fund_hz * freqs_h) * l_load_h
    for _ in range(4):
        i_sign = np.where(i_a >= 0.0, 1.0, -1.0)
        v_an = _build_phase(theta, i_sign)
        v_bn = np.roll(v_an, n_samples // 3)
        v_cn = np.roll(v_an, 2 * n_samples // 3)
        v_a_load = (2.0 * v_an - v_bn - v_cn) / 3.0
        I_spec = np.fft.rfft(v_a_load) / z_h
        I_spec[0] = 0.0
        i_a = np.fft.irfft(I_spec, n=n_samples)

    v_ab_ni = v_an - v_bn
    fft_vab = np.abs(np.fft.rfft(v_ab_ni)) * (2.0 / n_samples)
    v1_ab = max(float(fft_vab[1]), 1e-12)
    fft_ia = np.abs(np.fft.rfft(i_a)) * (2.0 / n_samples)
    i1_a = max(float(fft_ia[1]), 1e-12)

    v_thd49_ni = float(
        np.sqrt(sum((fft_vab[h] / v1_ab) ** 2 for h in IEEE519_NON_TRIPLEN_HARMONICS)) * 100.0
    )
    i_thd49_ni = float(np.sqrt(sum((fft_ia[h] / i1_a) ** 2 for h in range(2, 50))) * 100.0)
    max_elim_ni_pct = float(max(fft_vab[h] / v1_ab * 100.0 for h in problem.elim_harmonics))
    max_elim_ni_db = float(20.0 * np.log10(max(max_elim_ni_pct / 100.0, 1e-16)))

    return {
        "timer100mhz_max_elim_db": float(m_quant["max_elim_harmonic_db"]),
        "nonideal_vab_thd49_pct": v_thd49_ni,
        "nonideal_ia_thd49_pct": i_thd49_ni,
        "nonideal_max_elim_db": max_elim_ni_db,
        "i1_peak_a": i1_a,
    }
