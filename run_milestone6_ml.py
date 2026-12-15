"""Run the Milestone 6 Bonus ML (Linear Q-Learning) study and 5-method comparison."""

import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from aco import exact_optimum
from milestone5_visuals import COLORS
from ml_qlearning import (
    FEATURE_NAMES,
    QLearningConfig,
    confidence_interval_95,
    rollout_qpolicy,
    train_qlearning,
)
from run_milestone5 import CASES, load_problem, write_csv


ROOT = Path(__file__).resolve().parent
ALGO_SUMMARY = ROOT / 'results' / 'milestone6' / 'algo' / 'summary.csv'
OUT_DIR = ROOT / 'results' / 'milestone6' / 'ml'
FIG_DIR = OUT_DIR / 'figures'

METHOD_ORDER = ('SA', 'GA', 'ACO', 'TLBO', 'Q-Learn')
METHOD_COLORS = {
    'SA': '#4b56a8',
    'GA': '#aa3c00',
    'ACO': '#007e73',
    'TLBO': '#be2a54',
    'Q-Learn': '#d97706',
}


def make_figures(problems, ml_summary, train_curve, policies, ml_examples, comp_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.size': 9,
        'axes.titlesize': 10,
        'axes.labelsize': 9,
        'legend.fontsize': 8,
        'figure.dpi': 300,
    })

    # 1. Training curve with 95% CI + learned feature weights
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.3))
    eps = [row['episode'] for row in train_curve if row['mean_objective'] is not None]
    mus = np.array([row['mean_objective'] for row in train_curve if row['mean_objective'] is not None])
    hws = np.array([row['ci95_half_width'] for row in train_curve if row['mean_objective'] is not None])
    ax1.plot(eps, mus, color='#d97706', linewidth=1.8, label='Mean Training $F$')
    ax1.fill_between(eps, mus - hws, mus + hws, color='#d97706', alpha=0.22, label='95% CI (5 seeds)')
    ax1.set_xlabel('Training Episode')
    ax1.set_ylabel('Training Objective $F$')
    ax1.set_title('Q-Learning Offline Training Convergence')
    ax1.grid(True, linestyle='--', alpha=0.35)
    ax1.legend(frameon=True)

    w_mat = np.array([p.weights for p in policies])
    w_mu = w_mat.mean(axis=0)
    w_sd = w_mat.std(axis=0, ddof=1)
    y = np.arange(len(FEATURE_NAMES))
    ax2.barh(y, w_mu, xerr=w_sd, capsize=2.5, color='#0f2942', alpha=0.88)
    ax2.axvline(0.0, color='gray', linewidth=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(FEATURE_NAMES, fontsize=7.5)
    ax2.invert_yaxis()
    ax2.set_xlabel('Learned Weight (Mean ± SD)')
    ax2.set_title('Learned Linear Q-Function Weights')
    ax2.grid(axis='x', linestyle='--', alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'ml_training_ci.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    # 2. 5-Method comparison: Objective F + Log-scale Runtime (ACO, TLBO, Q-Learn)
    by_key = {(r['case'], r['algorithm']): r for r in comp_rows}
    cases = list(CASES)
    x = np.arange(len(cases))
    width = 0.16

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.4, 5.8), sharex=True)
    for idx, algo in enumerate(METHOD_ORDER):
        vals, errs, infeas_x = [], [], []
        for ci, case in enumerate(cases):
            row = by_key.get((case, algo))
            if row and row['objective_mean'] is not None:
                vals.append(float(row['objective_mean']))
                errs.append(float(row['objective_sd']) if row['objective_sd'] is not None else 0.0)
            else:
                vals.append(0.0)
                errs.append(0.0)
                infeas_x.append(ci + (idx - 2.0) * width)
        ax1.bar(
            x + (idx - 2.0) * width, vals, width, yerr=errs, capsize=1.8,
            label=algo, color=METHOD_COLORS[algo], alpha=0.92, edgecolor='white', linewidth=0.4,
        )
        for ix in infeas_x:
            ax1.text(ix, 0.02, 'X', ha='center', va='bottom', fontsize=6.5,
                     color=METHOD_COLORS[algo], fontweight='bold')
    ax1.set_ylabel('Mean Objective $F$ (± SD)')
    ax1.set_title('Five-Method Comparison: Four Meta-Heuristics vs. Zero-Shot Q-Learning (X = 0/5 Feasible)')
    ax1.grid(axis='y', linestyle='--', alpha=0.35)
    ax1.legend(ncol=5, loc='upper left', frameon=True)

    for algo, marker in (('ACO', 'o'), ('TLBO', 's'), ('Q-Learn', '^')):
        ts = [float(by_key[(c, algo)]['seconds_mean']) for c in cases]
        lbl = f'{algo} (inference)' if algo == 'Q-Learn' else algo
        ax2.plot(x, ts, marker=marker, linewidth=1.8, color=METHOD_COLORS[algo], label=lbl)
    ax2.set_yscale('log')
    ax2.set_ylabel('Mean Runtime per Run (s, log scale)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(cases, rotation=20, ha='right')
    ax2.grid(True, which='both', linestyle='--', alpha=0.35)
    ax2.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'ml_vs_4algos.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    # 3. Representative zero-shot Q-Learning route maps
    route_cases = ('reference30', 'battery75', 'restricted90', 'gao100')
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.2))
    for ax, case in zip(axes.flat, route_cases):
        prob = problems[case]
        ex = ml_examples[case]
        coords = prob.coords
        for k, route in enumerate(ex['routes']):
            if not route:
                continue
            col = COLORS[k % len(COLORS)]
            aerial = k >= prob.m_g
            pts = [coords[t] for t in (0, *route, 0)]
            px, py = zip(*pts)
            ax.plot(px, py, linestyle='--' if aerial else '-', color=col, linewidth=1.2)
            ax.scatter(px[1:-1], py[1:-1], color=col, s=14, zorder=3)
        ax.scatter([coords[0][0]], [coords[0][1]], color='#101828', marker='s', s=40, zorder=4)
        ax.set_title(f"{case} (F={ex['objective']:.4f}, T={ex['makespan']:.0f}s, {ex['seconds']*1000:.1f} ms)")
        ax.set_aspect('equal', adjustable='datalim')
        ax.grid(True, linestyle=':', alpha=0.35)
    fig.suptitle('Zero-Shot Q-Learning UAV-UGV Routes (Solid = UGV, Dashed = UAV)', y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'ml_routes.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    seeds = range(5)
    cfg = QLearningConfig()
    problems = {c: load_problem(c) for c in CASES}
    optima = {c: exact_optimum(problems[c]).objective for c in CASES if c.startswith('exact')}

    policies = []
    train_times = []
    for seed in seeds:
        t0 = perf_counter()
        policy = train_qlearning(config=cfg, seed=seed)
        dt = perf_counter() - t0
        policies.append(policy)
        train_times.append(dt)
        print(f'Trained Q-Learning seed={seed} in {dt:.2f}s', flush=True)

    train_mu, train_ci = confidence_interval_95(train_times)

    # Aggregate training curve with 95% CI across the 5 seeds
    train_curve = []
    for ep_idx in range(cfg.episodes):
        objs = [p.train_history[ep_idx][1] for p in policies if p.train_history[ep_idx][1] is not None]
        feas = [p.train_history[ep_idx][2] for p in policies]
        mu, hw = confidence_interval_95(objs)
        train_curve.append(dict(
            episode=ep_idx + 1,
            mean_objective=mu,
            ci95_half_width=hw,
            mean_feasible_rate=mean(feas),
        ))

    # Zero-shot evaluation on all 8 unseen benchmark cases
    ml_runs = []
    ml_summary = []
    ml_examples = {}
    for case in CASES:
        prob = problems[case]
        case_rows = []
        best_pair = None
        for seed, policy in zip(seeds, policies):
            t0 = perf_counter()
            sol = rollout_qpolicy(prob, policy, seed=seed, rollouts=1)
            dt = perf_counter() - t0
            gap = 100.0 * (sol.objective / optima[case] - 1.0) if (sol.feasible and case in optima) else None
            row = dict(
                case=case, algorithm='Q-Learn', setting='zero-shot', seed=seed,
                feasible=sol.feasible, objective=sol.objective if sol.feasible else None,
                makespan=sol.makespan, energy=sol.energy, violation=sol.violation,
                seconds=dt, evaluations=1, gap_percent=gap,
            )
            ml_runs.append(row)
            case_rows.append(row)
            if best_pair is None or sol.rank < best_pair[0].rank:
                best_pair = (sol, dt)

        feas_rows = [r for r in case_rows if r['feasible']]
        objs = [r['objective'] for r in feas_rows]
        obj_mu, obj_ci = confidence_interval_95(objs)
        ms_mu, ms_ci = confidence_interval_95([r['makespan'] for r in feas_rows])
        en_mu, en_ci = confidence_interval_95([r['energy'] for r in feas_rows])
        sec_mu, sec_ci = confidence_interval_95([r['seconds'] for r in case_rows])
        gaps = [r['gap_percent'] for r in feas_rows if r['gap_percent'] is not None]
        gap_mu, _ = confidence_interval_95(gaps) if gaps else (None, None)

        summary_row = dict(
            case=case, algorithm='Q-Learn', setting='zero-shot',
            feasible_runs=len(feas_rows), runs=len(case_rows),
            objective_mean=obj_mu,
            objective_sd=stdev(objs) if len(objs) > 1 else (0.0 if objs else None),
            objective_ci95=obj_ci,
            makespan_mean=ms_mu,
            makespan_ci95=ms_ci,
            energy_mean=en_mu,
            energy_ci95=en_ci,
            violation_mean=mean(r['violation'] for r in case_rows),
            seconds_mean=sec_mu,
            seconds_ci95=sec_ci,
            evaluations_mean=1,
            gap_percent_mean=gap_mu,
        )
        ml_summary.append(summary_row)
        best_sol, best_dt = best_pair
        ml_examples[case] = dict(
            routes=best_sol.routes, objective=best_sol.objective, makespan=best_sol.makespan,
            energy=best_sol.energy, violation=best_sol.violation, feasible=best_sol.feasible,
            seconds=best_dt,
        )
        print(f"{case:12s} | feas={len(feas_rows)}/5 | F={obj_mu:.5f} +/- {obj_ci:.5f} (95% CI) "
              f"| {sec_mu*1000:.2f} ms", flush=True)

    # Merge with SA, GA, ACO, TLBO default summaries
    comp_rows = []
    with ALGO_SUMMARY.open('r', newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['setting'] != 'default':
                continue
            comp_rows.append(dict(
                case=row['case'], algorithm=row['algorithm'],
                feasible_runs=int(row['feasible_runs']), runs=int(row['runs']),
                objective_mean=float(row['objective_mean']) if row['objective_mean'] else None,
                objective_sd=float(row['objective_sd']) if row['objective_sd'] else None,
                makespan_mean=float(row['makespan_mean']) if row['makespan_mean'] else None,
                energy_mean=float(row['energy_mean']) if row['energy_mean'] else None,
                seconds_mean=float(row['seconds_mean']) if row['seconds_mean'] else None,
                evaluations_mean=float(row['evaluations_mean']) if row['evaluations_mean'] else None,
                gap_percent_mean=float(row['gap_percent_mean']) if row['gap_percent_mean'] else None,
            ))
    for r in ml_summary:
        comp_rows.append(dict(
            case=r['case'], algorithm='Q-Learn',
            feasible_runs=r['feasible_runs'], runs=r['runs'],
            objective_mean=r['objective_mean'], objective_sd=r['objective_sd'],
            makespan_mean=r['makespan_mean'], energy_mean=r['energy_mean'],
            seconds_mean=r['seconds_mean'], evaluations_mean=1,
            gap_percent_mean=r['gap_percent_mean'],
        ))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / 'ml_runs.csv', ml_runs)
    write_csv(OUT_DIR / 'ml_summary.csv', ml_summary)
    write_csv(OUT_DIR / 'train_curve.csv', train_curve)
    write_csv(OUT_DIR / 'comparison_5methods.csv', comp_rows)

    payload = dict(
        config=asdict(cfg),
        feature_names=FEATURE_NAMES,
        training_seconds_mean=train_mu,
        training_seconds_ci95=train_ci,
        policies=[dict(seed=p.seed, weights=p.weights) for p in policies],
        examples=ml_examples,
    )
    (OUT_DIR / 'ml_solutions.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    make_figures(problems, ml_summary, train_curve, policies, ml_examples, comp_rows)
    print(f'Saved ML study, 5-method comparison, and 3 PNG figures to {OUT_DIR}')


if __name__ == '__main__':
    main()
