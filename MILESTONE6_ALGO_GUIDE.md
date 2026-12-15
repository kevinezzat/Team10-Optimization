# Milestone 6 — Part 1 Guide: Elitist Hybrid TLBO (`milestone-6-algo`)

This guide covers the **4th meta-heuristic algorithm** implemented on branch `milestone-6-algo`:
**Teaching-Learning-Based Optimization (TLBO)** (Rao, Savsani & Vakharia, 2011) with **Elitism** (Rao & Patel, 2012), coupled with a hybrid continuous-to-routing insertion decoder for Team 10's heterogeneous UAV–UGV cooperative task allocation and routing problem.

---

## 1. Quick Commands

Run from the repository root with Python 3.10+:

```powershell
# 1. Unit tests (routing + continuous literature benchmarks) — pure stdlib
python -m unittest discover -s tests -p "test_tlbo*.py" -v

# 2. Fast ~5s live demo (for Deliverable 3 screen recording)
python tlbo_demo.py --open-dashboard

# 3. Full 8-case study + 8-variant OFAT sweep + 4-algorithm comparison + PNG figures
.venv\Scripts\python.exe run_milestone6_algo.py --workers 4
# (Use `python run_milestone6_algo.py --workers 4 --no-png` if Matplotlib is unavailable.)
```

---

## 2. Algorithm Summary (For 6-Page IEEE Report)

- **Class:** Population-based meta-heuristic introduced in 2011 (not taught in MCTR 1021), implemented in pure Python 3.10+ stdlib (`tlbo.py`) using the exact shared `Problem` and `evaluate()` contract from `aco.py`.
- **Decision Vector:** Continuous learner $\mathbf{x} \in [0, 1]^{2n}$:
  - $x_{1..n}$: task insertion priority within compatibility groups (most restricted tasks inserted first).
  - $x_{n+1..2n}$: preferred compatible vehicle selection.
  - **Hybrid Decoding:** Inserts each task at its minimum-distance position in its preferred compatible vehicle; if that increases normalized resource violation (payload, battery, or deadline), a feasibility-preserving fallback selects the compatible vehicle minimizing violation increase.
- **Initialization:** 50% heuristic-seeded learners (randomized greedy insertion encoded back into $[0,1]^{2n}$) + 50% uniform random learners in $[0,1]^{2n}$.
- **Update Equations (clamped to $[0,1]^{2n}$, greedy replacement by rank `(violation, F)`):**
  - **Teacher Phase:** $\mathbf{x}_i^{\text{new}} = \mathbf{x}_i + \mathbf{r} \odot (\mathbf{x}_{\text{teacher}} - T_F \mathbf{m})$, where $\mathbf{m}$ is the population mean and $T_F \in \{1, 2\}$ is drawn uniformly per learner.
  - **Learner Phase:** For a random peer $j \neq i$, $\mathbf{x}_i^{\text{new}} = \mathbf{x}_i + \mathbf{r} \odot (\mathbf{x}_i - \mathbf{x}_j)$ if $\text{rank}(\mathbf{x}_i) < \text{rank}(\mathbf{x}_j)$, else $\mathbf{x}_i + \mathbf{r} \odot (\mathbf{x}_j - \mathbf{x}_i)$.
  - **Elitism:** Top $E = 2$ learners are preserved across each generation at zero extra evaluations.
- **Matched Budget:** `population=30`, `elites=2`, `seeded_fraction=0.5`, strictly capped at **3,000 evaluations** across **5 seeds (`0..4`)**.

---

## 3. Measured Highlights (`results/milestone6/algo/`)

### Validation
- **Exact UAV–UGV Enumeration:** `exact6` (`0.00%` gap, 5/5 feasible, `0.26 s`) and `exact7` (`0.00%` gap, 5/5 feasible, `0.30 s`).
- **Classic Rao (2011) Continuous Benchmarks (`tlbo_validation.py`, 5 seeds, $D=10$, known $f^*=0$):**
  - Sphere: best `2.95e-37`, mean `1.11e-35`
  - Rastrigin: best `0.0` (exact global optimum), mean `2.39 ± 3.27`
  - Rosenbrock: best `4.80`, mean `5.30 ± 0.38`

### Four-Algorithm Comparison (Mean $F$, Feasibility, Runtime at 3,000 Evals)
| Case | SA Mean $F$ | GA Mean $F$ | ACO Mean $F$ (Time) | TLBO Mean $F$ (Time) | Key Observation |
|---|---:|---:|---:|---:|---|
| `exact6` | 0.22517 (5/5) | 0.22517 (5/5) | 0.22517 (0.85 s) | **0.22517** (0.26 s) | All 4 hit exact optimum (0.00% gap) |
| `exact7` | 0.28213 (5/5) | 0.28213 (5/5) | 0.28213 (0.88 s) | **0.28213** (0.30 s) | All 4 hit exact optimum (0.00% gap) |
| `small10` | 0.31838 (5/5) | 0.31838 (5/5) | 0.31833 (1.35 s) | **0.31833** (0.32 s) | TLBO ties ACO, beats SA/GA |
| `reference30` | 0.21457 (5/5) | 0.23081 (5/5) | 0.16848 (7.84 s) | **0.19286** (1.02 s) | Beats SA/GA; 7.7× faster than ACO |
| `gao50` | 0.57979 (5/5) | 0.59017 (5/5) | 0.54992 (14.84 s) | **0.55512** (1.79 s) | Within 0.9% of ACO, 8.3× faster |
| `battery75` | 0/5 feasible | 0/5 feasible | 0.52236 (33.77 s) | **0.55702** (1.79 s) | **5/5 feasible** (SA/GA fail); 18.9× faster than ACO |
| `restricted90` | 0.55971 (5/5) | 0.60141 (5/5) | 0.38690 (30.54 s) | **0.39989** (1.42 s) | Lower mean energy than ACO (1028.7 vs 1034.3 kJ); 21.5× faster |
| `gao100` | 0.44536 (5/5) | 0.58758 (5/5) | 0.35188 (51.64 s) | **0.36284** (1.90 s) | Within 3.1% of ACO, **27.2× faster** |

### Key Parametric Finding (OFAT on `reference30`)
- Increasing `population` from `30` to `60` improved mean $F$ from `0.19286 ± 0.01203` to **`0.18199 ± 0.00502`** (cutting variance by more than half), whereas `population=15` degraded to `0.20095`. Higher population diversity helps continuous TLBO avoid premature convergence in 60 dimensions.

---

## 4. Handoff Files for Part 2 (`milestone-6-ml-report`)

All outputs live strictly under `results/milestone6/algo/`:
- `summary.csv` & `runs.csv` — exact same schema as `results/milestone5/summary.csv` (contains SA, GA, ACO, and TLBO + OFAT sweep).
- `solutions.json` — representative solutions, convergence histories, exact optima, and continuous validation.
- `continuous_validation.csv` / `.json` — Sphere, Rastrigin, Rosenbrock validation table.
- `study.html` — self-contained interactive SVG/HTML dashboard.
- `figures/` — 300-DPI IEEE-ready PNGs: `comparison_4algo.png`, `tlbo_convergence.png`, `tlbo_routes.png`, `tlbo_parameters.png`, `runtime_scaling.png`.

---

## 5. Narrated Screen-Recording Script (Deliverable 3 — 4th Algorithm Only)

1. **Intro (20 s):** State problem (heterogeneous UAV–UGV routing, minimizing makespan + energy under capability, payload, battery, deadline constraints) and why TLBO (2011, parameter-free core, hybrid continuous-insertion decoding) was chosen.
2. **Code Walkthrough (45 s):** Briefly scroll through `tlbo.py` (`decode_vector`, Teacher Phase, Learner Phase, Elitism).
3. **Validation Tests (25 s):** Run `python -m unittest discover -s tests -p "test_tlbo*.py" -v` showing 7/7 tests passing (exact6, exact7, battery75, Sphere/Rastrigin/Rosenbrock).
4. **Live Run & Visuals (60 s):** Run `python tlbo_demo.py --open-dashboard`, show live table (`exact6` 0.00% gap, `battery75` feasible, `gao100` in ~1.9 s), then walk through `study.html` and `results/milestone6/algo/figures/` (routes, convergence, 4-algo comparison, OFAT `population=60` finding, and 18–27× speedup over ACO).
