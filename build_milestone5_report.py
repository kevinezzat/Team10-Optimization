"""Generate the tables and vector figure inputs for the GUC LaTeX report."""

import csv
import json
from pathlib import Path

from run_milestone5 import CASES, load_problem


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results' / 'milestone5'
REPORT_DATA = ROOT / 'Optimization_Report' / 'milestone5_data'


def table(columns, headers, rows):
    lines = [r'\begin{center}', r'\small', rf'\begin{{tabular}}{{{columns}}}', r'\toprule',
             ' & '.join(headers) + r' \\', r'\midrule']
    lines.extend(' & '.join(map(str, row)) + r' \\' for row in rows)
    return '\n'.join([*lines, r'\bottomrule', r'\end{tabular}', r'\end{center}', ''])


def number(row, field, digits):
    return f'{float(row[field]):.{digits}f}' if row[field] else '--'


def case_table(problems):
    rows = [(case, problem.n, f'{problem.m_g}+{problem.m_a}', f'{problem.t_max:g}',
             problem.ttype.count(1), problem.ttype.count(2), '0.12' if case == 'battery75' else '1.00')
            for case, problem in problems.items()]
    return table('lrrrrrr', ('Case', 'Tasks', 'G+A', 'Deadline (s)', 'UGV only', 'UAV only', 'UAV battery factor'), rows)


def comparison_table(summaries):
    rows = []
    for case in CASES:
        for algorithm in ('SA', 'GA', 'ACO'):
            row = next(item for item in summaries if (item['case'], item['algorithm'], item['setting']) ==
                       (case, algorithm, 'default'))
            rows.append((case, algorithm, row['feasible_runs'] + '/' + row['runs'], number(row, 'objective_mean', 5),
                         number(row, 'makespan_mean', 1), number(row, 'energy_mean', 1)))
    return table('llrrrr', ('Case', 'Method', 'Feasible', 'Mean $F$', 'Makespan (s)', 'Energy (kJ)'), rows)


def parameter_table(summaries):
    rows = []
    for row in summaries:
        if row['case'] != 'reference30' or row['algorithm'] != 'ACO':
            continue
        label = row['setting'].replace('beta', r'$\beta$').replace('evaporation', r'$\rho$')
        rows.append((label, number(row, 'objective_mean', 5), number(row, 'objective_sd', 5),
                     number(row, 'makespan_mean', 1), number(row, 'energy_mean', 1)))
    return table('lrrrr', ('Setting', 'Mean $F$', 'SD $F$', 'Makespan (s)', 'Energy (kJ)'), rows)


def route_diagram(problem, routes):
    colors = ('blue!78!black', 'red!75!black', 'teal!80!black', 'orange!85!black', 'violet!90!black',
              'cyan!65!black', 'brown!90!black', 'magenta!80!black', 'olive!90!black', 'gray!90!black')
    span = max(max(axis) - min(axis) for axis in zip(*problem.coords))
    minimum = [min(axis) for axis in zip(*problem.coords)]
    points = [f'({(x - minimum[0]) * 3.8 / span:.3f},{(y - minimum[1]) * 3.8 / span:.3f})'
              for x, y in problem.coords]
    lines = [r'\begin{tikzpicture}[line cap=round,line join=round]',
             r'\filldraw[fill=blue!3,draw=gray!45] (-0.15,-0.15) rectangle (3.95,3.95);']
    for k, route in enumerate(routes):
        if route:
            style = 'dashed' if k >= problem.m_g else 'solid'
            color = colors[k]
            legs = '--'.join(points[t] for t in (0, *route, 0))
            lines.append(rf'\draw[{color},{style},line width=0.65pt] {legs};')
            lines.extend(rf'\fill[{color}] {points[t]} circle (1.2pt);' for t in route)
    lines.extend([rf'\node[fill=black,inner sep=2pt] at {points[0]} {{}};', r'\end{tikzpicture}'])
    return '\n'.join(lines)


def route_figures(problem, examples):
    lines = [r'\begin{figure}[H]', r'\centering']
    for algorithm in ('SA', 'GA', 'ACO'):
        example = examples[algorithm]
        lines.extend([r'\begin{minipage}{0.31\textwidth}', r'\centering',
                      route_diagram(problem, example['solution']['routes']), r'\par\smallskip',
                      rf"\small {algorithm}, seed {example['metrics']['seed']}", r'\end{minipage}'])
    lines.extend([r'\caption{Best feasible reference30 routes for each method. Colors identify vehicles. '
                  r'Ground routes are solid, aerial routes are dashed, and the black square is the common depot.}',
                  r'\end{figure}', ''])
    return '\n'.join(lines)


def main():
    summaries = list(csv.DictReader((RESULTS / 'summary.csv').read_text(encoding='utf-8').splitlines()))
    study = json.loads((RESULTS / 'solutions.json').read_text(encoding='utf-8'))
    problems = {name: load_problem(name) for name in CASES}
    REPORT_DATA.mkdir(parents=True, exist_ok=True)
    figures = route_figures(problems['reference30'], study['examples']['reference30'])
    sources = dict(cases=case_table(problems), comparison=comparison_table(summaries),
                   sweep=parameter_table(summaries), routes=figures)
    for name, content in sources.items():
        (REPORT_DATA / f'{name}.tex').write_text(content, encoding='ascii')


if __name__ == '__main__':
    main()
