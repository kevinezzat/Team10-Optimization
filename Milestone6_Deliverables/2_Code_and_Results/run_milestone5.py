"""Reproduce the package-free Milestone 5 ACO study and matched comparisons."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from aco import ACOConfig, Problem, TOLERANCE, evaluate, exact_optimum, solve_aco
from milestone5_visuals import write_dashboard


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / 'results' / 'milestone4'
CASES = ('exact6', 'exact7', 'small10', 'reference30', 'gao50', 'battery75', 'restricted90', 'gao100')
BASELINE_BUDGET = 3000
REFERENCE = 'reference30'
DEFAULT = ACOConfig()
SWEEP = {
    'ants': (10, 40),
    'beta': (1.0, 5.0),
    'evaporation': (0.05, 0.5),
}


def load_problem(case):
    return Problem(**json.loads((BASELINE / f'{case}_instance.json').read_text(encoding='utf-8')))


def measure(job):
    case, setting, problem, config, seed, optimum = job
    start = perf_counter()
    result = solve_aco(problem, config, seed)
    seconds = perf_counter() - start
    row = result_row(case, 'ACO', setting, seed, result.best, result.evaluations, optimum, seconds)
    return row, asdict(result.best), result.history


def result_row(case, algorithm, setting, seed, solution, evaluations, optimum, seconds=None):
    return dict(case=case, algorithm=algorithm, setting=setting, seed=seed,
                feasible=solution.feasible, objective=solution.objective if solution.feasible else None,
                makespan=solution.makespan, energy=solution.energy, violation=solution.violation,
                seconds=seconds, evaluations=evaluations,
                gap_percent=100 * (solution.objective / optimum - 1)
                if solution.feasible and optimum is not None else None)


def baseline_rows(problems, seeds, optima):
    """Re-score archived SA/GA routes with the same evaluator used for ACO."""
    for case, problem in problems.items():
        for algorithm in ('SA', 'GA'):
            for seed in seeds:
                raw = json.loads((BASELINE / f'{case}_{algorithm}_{seed}.json').read_text(encoding='utf-8'))
                archived = raw['metrics']
                solution = evaluate(problem, raw['routes'])
                row = result_row(case, algorithm, 'default', seed, solution, archived['evaluations'], optima.get(case))
                if (archived['feasible'] != row['feasible'] or row['evaluations'] > BASELINE_BUDGET
                        or abs(archived['makespan'] - row['makespan']) > TOLERANCE
                        or abs(archived['energy'] - row['energy']) > TOLERANCE
                        or abs(archived['violation'] - row['violation']) > TOLERANCE
                        or (row['feasible'] and abs(archived['objective'] - row['objective']) > TOLERANCE)):
                    raise ValueError(f'archived evaluation mismatch for {case}, {algorithm}, seed {seed}')
                yield row, asdict(solution), ()


def summarize(outputs):
    groups = {}
    for row, solution, history in outputs:
        key = (row['case'], row['algorithm'], row['setting'])
        groups.setdefault(key, []).append((row, solution, history))
    summaries, examples = [], {}
    for (case, algorithm, setting), entries in groups.items():
        rows = [entry[0] for entry in entries]
        feasible = [row for row in rows if row['feasible']]
        summary = dict(case=case, algorithm=algorithm, setting=setting,
                       feasible_runs=len(feasible), runs=len(rows))
        for field in ('objective', 'makespan', 'energy', 'violation', 'seconds', 'evaluations', 'gap_percent'):
            included = feasible if field in ('objective', 'makespan', 'energy', 'gap_percent') else rows
            samples = [row[field] for row in included if row[field] is not None]
            summary[field + '_mean'] = mean(samples) if samples else None
            summary[field + '_sd'] = stdev(samples) if len(samples) > 1 else None
        summaries.append(summary)
        if setting == 'default':
            row, solution, history = min(entries, key=lambda entry: (
                0.0 if entry[0]['feasible'] else entry[0]['violation'], entry[1]['objective']))
            examples.setdefault(case, {})[algorithm] = dict(metrics=row, solution=solution, history=history)
    return summaries, examples


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--budget', type=int, default=BASELINE_BUDGET)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--no-sweep', action='store_true')
    parser.add_argument('--aco-only', action='store_true', help='skip archived baselines for an alternate budget')
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / 'milestone5')
    args = parser.parse_args()
    if not 1 <= args.seeds or min(args.budget, args.workers) < 1:
        parser.error('seeds, budget and workers must be positive')
    if not args.aco_only and (args.seeds > 5 or args.budget != BASELINE_BUDGET):
        parser.error('matched comparison needs at most five seeds and budget 3000; use --aco-only otherwise')
    out = args.output
    if out.resolve() == (ROOT / 'results' / 'milestone5').resolve() and (
            tuple(args.cases) != CASES or args.seeds != 5 or args.budget != BASELINE_BUDGET
            or args.no_sweep or args.aco_only):
        parser.error('use a separate --output directory for a modified study')

    seeds = range(args.seeds)
    problems = {name: load_problem(name) for name in args.cases}
    exact = {name: exact_optimum(problem) for name, problem in problems.items() if name.startswith('exact')}
    if any(solution is None for solution in exact.values()):
        raise ValueError('an exact reference case has no feasible solution')
    optima = {name: solution.objective for name, solution in exact.items()}
    config = replace(DEFAULT, evaluations=args.budget)
    settings = {'default': config}
    if REFERENCE in problems and not args.no_sweep:
        for field, values in SWEEP.items():
            for value in values:
                settings[f'{field}={value:g}'] = replace(config, **{field: value})
    jobs = [(case, label, problem, configuration, seed, optima.get(case))
            for case, problem in problems.items() for label, configuration in settings.items()
            if label == 'default' or case == REFERENCE for seed in seeds]

    outputs = [] if args.aco_only else list(baseline_rows(problems, seeds, optima))

    def collect(iterator):
        for output in iterator:
            row = output[0]
            print(f"{row['case']} {row['setting']} seed={row['seed']} feasible={row['feasible']} "
                  f"F={row['objective']} ({row['seconds']:.2f}s)", flush=True)
            outputs.append(output)

    if args.workers == 1:
        collect(map(measure, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            collect(executor.map(measure, jobs))

    summary, examples = summarize(outputs)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'runs.csv', [output[0] for output in outputs])
    write_csv(out / 'summary.csv', summary)
    study = dict(configurations={label: asdict(item) for label, item in settings.items()}, workers=args.workers,
                 exact={name: asdict(solution) for name, solution in exact.items()}, examples=examples,
                 baseline_source='results/milestone4' if not args.aco_only else None)
    (out / 'solutions.json').write_text(json.dumps(study, indent=2), encoding='utf-8')
    write_dashboard(out / 'study.html', problems, summary, study)
    print(f'Saved {len(outputs)} runs and {len(summary)} groups to {out}')


if __name__ == '__main__':
    main()
