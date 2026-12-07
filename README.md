# Multilevel Inverter SHE-PWM / SHM-PWM: Benchmark Data & Classical Baselines

Companion benchmark data and classical baseline code for the manuscript:

> **Quantum Hamiltonian Descent for Selective Harmonic Elimination and Mitigation in Multilevel Inverters**

This repository currently provides the converter benchmark specifications, harmonic objective and non-ideal RL load evaluation model, and classical optimization baselines used in the paper. **The quantum algorithm and hardware experiment code will be released upon acceptance.**

## Converter Benchmarks (`data/`)

Operating points, harmonic sets, objective weights ($w_1 = 4$, $w_{\mathrm{elim}} = w_{\mathrm{wthd}} = 40$), and switching-level RL load parameters are provided as CSV tables in `data/`:

| Case ID | Converter | Angles ($d$) | Modulation $M$ | Eliminated Harmonics | MPW / Ordering |
|---|---|---:|---:|---|---|
| `chb_7l` | 7-level CHB | 3 | 0.65 | 5, 7 | Box-constrained |
| `npc_3a` | 3-level NPC (3-angle) | 3 | 0.70 | 5, 7 | $\Delta_{\min}=2^\circ$, $\lambda_{\mathrm{ord}}=6$ |
| `chb_11l` | 11-level CHB | 5 | 0.80 | 5, 7, 11, 13 | Box-constrained |
| `npc_5a` | 3-level NPC (5-angle) | 5 | 0.70 | 5, 7, 11, 13 | $\Delta_{\min}=2^\circ$, $\lambda_{\mathrm{ord}}=6$, staggered |
| `chb_15l` | 15-level CHB | 7 | 0.80 | 5, 7, 11, 13, 17, 19 | Box-constrained |

All benchmarks include residual IEEE Std 519-2022 non-triplen odd harmonics up to the 49th order. Non-ideal waveform evaluation parameters (50 Hz fundamental, 100 MHz timer, 2 us dead time, 2% DC-link ripple, 1.8 V IGBT drop, 10 ohm / 12 mH RL load) are stored in `data/rl_load_params.csv`.

## Repository Files

- `data/` — Converter benchmark specifications (`benchmarks.csv`) and non-ideal RL load testbench parameters (`rl_load_params.csv`).
- `she_problem.py` — Multilevel CHB and 3-level NPC objective/gradient formulation, IEEE-519 metrics ($\mathrm{THD}_{49}$, $\mathrm{WTHD}_{49}$), staircase FFT synthesis, and non-ideal RL load simulator.
- `classical_baselines.py` — Classical baselines: 1-start and 4-start L-BFGS-B, continuous uniform screening, Differential Evolution (DE), Particle Swarm Optimization (PSO), and Simulated Annealing (SA).
- `run_classical.py` — Script to run the classical baselines on the paper's benchmark cases.

## Quick Start

Requires Python 3.10+ with `numpy` and `scipy`:

```bash
pip install -r requirements.txt

# Quick demo on 7-level CHB, 3-level NPC, and 11-level CHB (with RL load check)
python run_classical.py

# Run specific benchmark suites (fixed | sweep | npc5)
python run_classical.py --case fixed --seeds 4
python run_classical.py --case sweep
python run_classical.py --case npc5 --seeds 4
```

## License

MIT License (see `LICENSE`).
