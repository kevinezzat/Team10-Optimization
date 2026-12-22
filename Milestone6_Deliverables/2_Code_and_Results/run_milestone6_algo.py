"""Reproduce the Milestone 6 TLBO study, 4-algorithm comparison, and validation."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from aco import TOLERANCE, evaluate, exact_optimum
from milestone6_visuals import write_html_dashboard, write_matplotlib_figures
from run_milestone5 import BASELINE_BUDGET, CASES, REFERENCE, baseline_rows, load_problem, result_row, summarize, write_csv
from tlbo import TLBOConfig, solve_tlbo
from tlbo_validation import run_continuous_benchmarks


ROOT = Path(__file__).resolve().parent
M5_RESULTS = ROOT / 'results' / 'milestone5'
DEFAULT_OUT = ROOT / 'results' / 'milestone6' / 'algo'
DEFAULT = TLBOConfig()

SWEEP = {
    'population': (15, 60),
    'elites': (0, 5),
    'teaching_factor': (1, 2),
    'seeded_fraction': (0.0, 1.0),
}


def measure_tlbo(job):
    case, setting, problem, config, seed, optimum = job
    start = perf_counter()
    result = solve_tlbo(problem, config, seed)
    seconds = perf_counter() - start
    row = result_row(case, 'TLBO', setting, seed, result.best, result.evaluations, optimum, seconds)
    return row, asdict(result.best), result.history


def archived_aco_outputs(problems, seeds, optima):
    """Load archived Milestone 5 ACO runs and verify representative solutions."""
    m5_runs_path = M5_RESULTS / 'runs.csv'
    m5_sol_path = M5_RESULTS / 'solutions.json'
    m5_study = json.loads(m5_sol_path.read_text(encoding='utf-8'))
    seed_set = set(seeds)

    with m5_runs_path.open('r', newline='', encoding='utf-8') as f:
        for raw in csv.DictReader(f):
            if raw['algorithm'] != 'ACO' or raw['setting'] != 'default':
                continue
            case = raw['case']
            seed = int(raw['seed'])
            if case not in problems or seed not in seed_set:
                continue
            feasible = raw['feasible'] == 'True'
            objective = float(raw['objective']) if raw['objective'] else None
            row = dict(
                case=case,
                algorithm='ACO',
                setting='default',
                seed=seed,
                feasible=feasible,
                objective=objective,
                makespan=float(raw['makespan']),
                energy=float(raw['energy']),
                violation=float(raw['violation']),
                seconds=float(raw['seconds']) if raw['seconds'] else None,
                evaluations=int(raw['evaluations']),
                gap_percent=100 * (objective / optima[case] - 1)
                if feasible and case in optima else None,
            )
            aco_example = m5_study['examples'][case]['ACO']
            sol_dict = aco_example['solution']
            history = tuple(tuple(pt) for pt in aco_example['history'])
            # Re-verify the representative ACO route against the common evaluator once per case.
            if seed == aco_example['metrics']['seed']:
                checked = evaluate(problems[case], sol_dict['routes'])
                if abs(checked.objective - aco_example['solution']['objective']) > TOLERANCE:
                    raise ValueError(f'ACO archive mismatch on {case}')
            yield row, sol_dict, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--budget', type=int, default=BASELINE_BUDGET)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--no-sweep', action='store_true')
    parser.add_argument('--no-png', action='store_true')
    parser.add_argument('--tlbo-only', action='store_true')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if args.seeds < 1 or min(args.budget, args.workers) < 1:
        parser.error('seeds, budget and workers must be positive')
    if not args.tlbo_only and (args.seeds > 5 or args.budget != BASELINE_BUDGET):
        parser.error('matched 4-algorithm comparison needs <=5 seeds and budget=3000; pass --tlbo-only otherwise')

    seeds = range(args.seeds)
    problems = {name: load_problem(name) for name in args.cases}
    exact = {name: exact_optimum(problem) for name, problem in problems.items() if name.startswith('exact')}
    if any(sol is None for sol in exact.values()):
        raise ValueError('an exact reference case has no feasible solution')
    optima = {name: sol.objective for name, sol in exact.items()}

    config = replace(DEFAULT, evaluations=args.budget)
    settings = {'default': config}
    if REFERENCE in problems and not args.no_sweep:
        for field, values in SWEEP.items():
            for value in values:
                label = f'{field}={value:g}' if isinstance(value, float) else f'{field}={value}'
                settings[label] = replace(config, **{field: value})

    jobs = [
        (case, label, problem, cfg, seed, optima.get(case))
        for case, problem in problems.items()
        for label, cfg in settings.items()
        if label == 'default' or case == REFERENCE
        for seed in seeds
    ]

    outputs = []
    if not args.tlbo_only:
        outputs.extend(baseline_rows(problems, seeds, optima))
        outputs.extend(archived_aco_outputs(problems, seeds, optima))

    def collect(iterator):
        for output in iterator:
            row = output[0]
            obj_str = f"{row['objective']:.5f}" if row['objective'] is not None else 'None'
            print(f"{row['case']:12s} {row['setting']:19s} seed={row['seed']} "
                  f"feasible={str(row['feasible']):5s} F={obj_str} ({row['seconds']:.2f}s)", flush=True)
            outputs.append(output)

    if args.workers == 1:
        collect(map(measure_tlbo, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            collect(executor.map(measure_tlbo, jobs))

    summary, examples = summarize(outputs)
    # Preserve Milestone 5 ACO representative history/solution cleanly in examples
    if not args.tlbo_only:
        m5_study = json.loads((M5_RESULTS / 'solutions.json').read_text(encoding='utf-8'))
        for case in problems:
            if case in m5_study['examples'] and 'ACO' in m5_study['examples'][case]:
                examples.setdefault(case, {})['ACO'] = m5_study['examples'][case]['ACO']

    continuous_val = run_continuous_benchmarks(seeds=args.seeds, population=DEFAULT.population, elites=DEFAULT.elites)

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'runs.csv', [entry[0] for entry in outputs])
    write_csv(out / 'summary.csv', summary)
    write_csv(out / 'continuous_validation.csv', continuous_val)
    (out / 'continuous_validation.json').write_text(json.dumps(continuous_val, indent=2), encoding='utf-8')

    study = dict(
        configurations={label: asdict(cfg) for label, cfg in settings.items()},
        workers=args.workers,
        exact={name: asdict(sol) for name, sol in exact.items()},
        examples=examples,
        continuous_validation=continuous_val,
        baseline_sources=['results/milestone4', 'results/milestone5'] if not args.tlbo_only else None,
    )
    (out / 'solutions.json').write_text(json.dumps(study, indent=2), encoding='utf-8')
    write_html_dashboard(out / 'study.html', problems, summary, study, continuous_val)

    if not args.no_png:
        write_matplotlib_figures(out / 'figures', problems, summary, study)

    print(f'Saved {len(outputs)} total runs, {len(summary)} summary groups, and visuals to {out}')


if __name__ == '__main__':
    main()
