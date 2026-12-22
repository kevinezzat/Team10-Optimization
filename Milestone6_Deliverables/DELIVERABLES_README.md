# MCTR 1021 — Team 10: Project Milestone 6 Deliverables

**Topic:** Heterogeneous UAV–UGV Cooperative Task Allocation and Routing  
**Team 10:** Kevin Ezzat, Seif Tamer, Ahmed Wael, Yassin Tamer, Youssef Elmoataz, Alya Ahmed  
**Deadline:** Thursday, 17 December 2026, 23:59

---

## Folder Structure

1. **`1_Final_Report/`** *(Deliverable 1 — Obligatory)*
   - `Milestone6_Final_Report_IEEE.pdf` — Compiled 5-page IEEE conference final report (≤ 6-page limit, zero LaTeX warnings).
   - `latex_source/` — Overleaf-ready `Milestone6_Final_Report.tex` and 300-DPI PNG figures (`figures/`).
2. **`2_Code_and_Results/`** *(Deliverable 2 — All 4 Algorithms + Bonus ML + Case Studies & Results)*
   - All four meta-heuristics (`SA`, `GA`, `ACO`, `TLBO`), bonus Reinforcement Learning (`Q-Learning`), their run scripts, unit tests, and full archived/measured results (`results/milestone4/`, `results/milestone5/`, `results/milestone6/`).
3. **`3_Demo_Video/`** *(Deliverable 3 — 4th Algorithm Narrated Demo)*
   - `Milestone6-TLBO-Demo.mp4` — 1080p narrated screen-recording demonstration of Elitist Hybrid TLBO code, live unit tests, live scaling runs, and visual results.

---

## How to Run All Four Algorithms + Bonus ML

Open a terminal inside `2_Code_and_Results/` (Python 3.10+; `ACO`, `TLBO`, and `Q-Learning` require Python standard library only; `SA`, `GA`, and Matplotlib figures use `numpy` and `matplotlib` from `requirements.txt`):

```powershell
cd 2_Code_and_Results
```

### Run All Unit Tests
```powershell
python -m unittest discover -s tests -v
```

### 1. Simulated Annealing (SA — Milestone 3)
```powershell
# Single reproducible SA run on reference30
python run_sa.py

# Seven scale/constraint case studies (SA)
python run_cases.py

# SA parameter study
python parameter_study.py
```

### 2. Genetic Algorithm (GA — Milestone 4)
```powershell
# Full 8-case GA vs. SA comparison + GA parameter study (5 seeds, 3,000-eval budget)
python run_milestone4.py --seeds 5 --budget 3000

# Refresh GA convergence figure
python plot_ga_convergence.py
```

### 3. Ant Colony Optimization (ACO — Milestone 5, pure stdlib)
```powershell
# Quick 4-city classroom ACO benchmark
python aco_demo.py

# Short smoke study (does not overwrite full results)
python run_milestone5.py --cases exact6 exact7 reference30 --seeds 1 --no-sweep --output results/smoke/m5

# Full 8-case ACO study + 6-variant OFAT sweep
python run_milestone5.py --workers 4
```

### 4. Elitist Hybrid TLBO (4th Algorithm — Milestone 6, pure stdlib)
```powershell
# Fast ~5s live demo across exact6, reference30, battery75, gao100
python tlbo_demo.py --open-dashboard

# Classic Rao (2011) continuous benchmark validation (Sphere, Rastrigin, Rosenbrock)
python tlbo_validation.py

# Full 8-case TLBO study + 8-variant OFAT sweep + 4-algorithm comparison + figures
python run_milestone6_algo.py --workers 4
# (Add --no-png to run pure stdlib without Matplotlib.)
```

### 5. Bonus ML (+2%) — Linear-Feature Q-Learning (pure stdlib)
```powershell
# Offline training (5 seeds) + zero-shot evaluation on all 8 cases + 95% CI + 5-method comparison
python run_milestone6_ml.py
```
