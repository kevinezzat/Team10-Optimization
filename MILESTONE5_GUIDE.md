# Milestone 5

## Full UAV–UGV study

From the repository root, run the following with Python 3.10 or later.

```text
python -m unittest discover -s tests -p "test_aco*.py" -v
python run_milestone5.py --workers 6
python build_milestone5_report.py
```

`aco.py` implements the solver, objective, constraints, and small-instance exact
enumeration. The experiments and their HTML visualizations use the Python standard
library. The runner accepts `--workers 1` for sequential execution.

The full run uses the eight saved Milestone 4 instances and solver seeds 0–4.
Each run has a 3,000-evaluation cap. Archived SA and GA routes are re-scored using
the same evaluator. The reported makespan, energy and objective means use feasible
seeds. ACO runtime is recorded separately because the archived timings came from
a different run context. The six parameter variants change one setting at a time
on `reference30`.

- [Route maps and convergence](results/milestone5/study.html) show representative
  solutions, including feasible and least-violation results as applicable.
- [Raw runs](results/milestone5/runs.csv), [summary](results/milestone5/summary.csv),
  and [representative solutions](results/milestone5/solutions.json) contain
  the data used in the report.
- [Progress report source](Optimization_Report/Milestone5.tex) uses the original
  GUC template. Run Tectonic or `latexmk -pdf` from `Optimization_Report` after
  generating the tables and figures.
- [Compiled progress report](output/pdf/Milestone5.pdf) and
  [narrated demo](output/video/Milestone5-Demo.mp4) accompany the code and results.
  The demo uses synthetic narration and captures a real three-case study run.

To reproduce a short matched run without replacing the full study outputs, use:

```text
python run_milestone5.py --cases exact6 exact7 reference30 --seeds 1 --no-sweep --output results/smoke/milestone5
```

## Classroom ACO benchmark

This first Milestone 5 increment applies ant colony optimization (ACO) to a
four-city Euclidean traveling salesperson problem. It runs with the Python
3.10+ standard library.

### Run

```text
python aco_demo.py
python aco_demo.py --seed 1 --ants 1 --iterations 8
python -m unittest discover -s tests -p test_aco_demo.py -v
```

### Algorithm

The goal is to visit every city once and return to the start while minimizing
total travel distance. Cities `0`, `1`, `2`, and `3` are at `(0,0)`, `(1,0)`,
`(1,1)`, and `(0,1)`, respectively.

```text
3 ----- 2
|       |
0 ----- 1
```

1. Set the pheromone on every edge between distinct cities to 1. Initialize a
   local random number generator with the supplied seed.
2. Start each ant at city `0`. From city `i`, sample an unvisited city `j`
   with probability proportional to `pheromone[i][j]^alpha / distance[i][j]^beta`.
   The demo uses `alpha = 1` for pheromone and `beta = 2` for the distance
   heuristic. Return to city `0` after visiting all the other cities.
3. Once all ants finish, evaporate 30% of the pheromone and deposit
   `1 / tour_length` along both directions of every edge each ant used.
   Shorter tours deposit more pheromone per edge.
4. Record the lowest cost found so far after each iteration. After the ACO
   run, enumerate the `3! = 6` possible visit orders from city `0` and use
   the shortest closed tour to compute the relative optimality gap.

### Results

With seed `0`, eight ants, and 20 iterations, ACO found `0 -> 3 -> 2 -> 1 -> 0`
with length **4.0** in the first iteration. Exact enumeration returned
`0 -> 1 -> 2 -> 3 -> 0`, the same perimeter in reverse. The gap was **0.00%**.
With seed `1`, one ant, and eight iterations, the best length fell from
**4.828427** to **4.0** on iteration two and held there through iteration eight.

The square benchmark checks ant sampling, tour construction, pheromone updates,
and best-candidate tracking on a tiny instance with a known optimum. The full
study checks task allocation, resource constraints and routing on the team's model.
