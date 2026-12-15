"""Fast live demo runner for Milestone 6 screen recording (TLBO 4th algorithm).

Runs Elitist Hybrid TLBO on four representative cases (exact6, reference30,
battery75, gao100) using only the Python 3.10+ standard library and prints a
clean comparison table alongside exact optimality validation.
"""

import argparse
import webbrowser
from pathlib import Path
from time import perf_counter

from aco import exact_optimum
from run_milestone5 import load_problem
from tlbo import TLBOConfig, solve_tlbo


DEMO_CASES = ('exact6', 'reference30', 'battery75', 'gao100')
DASHBOARD = Path(__file__).resolve().parent / 'results' / 'milestone6' / 'algo' / 'study.html'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', default=list(DEMO_CASES))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--population', type=int, default=30)
    parser.add_argument('--budget', type=int, default=3000)
    parser.add_argument('--elites', type=int, default=2)
    parser.add_argument('--open-dashboard', action='store_true',
                        help='open results/milestone6/algo/study.html in the default browser')
    args = parser.parse_args()

    config = TLBOConfig(population=args.population, evaluations=args.budget, elites=args.elites)
    print('=== Team 10 — Milestone 6 Live Demo: Elitist Hybrid TLBO (Rao, 2011/2012) ===')
    print(f'Config: population={config.population}, elites={config.elites}, '
          f'seeded_fraction={config.seeded_fraction}, budget={config.evaluations} evals, seed={args.seed}\n')
    print(f"{'Case':12s} {'Tasks':>5s} {'Feasible':>8s} {'F':>9s} {'Makespan(s)':>12s} "
          f"{'Energy(kJ)':>11s} {'Gap(%)':>8s} {'Time(s)':>8s}")
    print('-' * 82)

    for case in args.cases:
        problem = load_problem(case)
        opt = exact_optimum(problem).objective if case.startswith('exact') else None
        t0 = perf_counter()
        result = solve_tlbo(problem, config, seed=args.seed)
        dt = perf_counter() - t0
        sol = result.best
        gap = f'{100 * (sol.objective / opt - 1):.2f}%' if (sol.feasible and opt is not None) else '--'
        obj = f'{sol.objective:.5f}' if sol.feasible else 'INFEAS'
        print(f"{case:12s} {problem.n:5d} {str(sol.feasible):>8s} {obj:>9s} "
              f"{sol.makespan:12.1f} {sol.energy:11.1f} {gap:>8s} {dt:8.2f}")

    if args.open_dashboard and DASHBOARD.exists():
        print(f'\nOpening visual dashboard: {DASHBOARD}')
        webbrowser.open(DASHBOARD.as_uri())


if __name__ == '__main__':
    main()
