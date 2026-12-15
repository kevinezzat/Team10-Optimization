"""Generate HTML/SVG dashboard and IEEE-ready Matplotlib PNG figures for Milestone 6 (TLBO)."""

from html import escape
from pathlib import Path

from milestone5_visuals import COLORS, convergence, route_map


ALGO_ORDER = ('SA', 'GA', 'ACO', 'TLBO')
ALGO_COLORS = {
    'SA': '#4b56a8',
    'GA': '#aa3c00',
    'ACO': '#007e73',
    'TLBO': '#be2a54',
}


def _fmt(value, digits=4):
    if value is None or value == '':
        return '--'
    return f'{float(value):.{digits}f}'


def write_html_dashboard(path, problems, summaries, study, continuous_validation):
    """Write a self-contained HTML/SVG dashboard comparing SA, GA, ACO, and TLBO."""
    by_key = {(row['case'], row['algorithm'], row['setting']): row for row in summaries}
    cases = list(problems)

    comp_rows = []
    for case in cases:
        for algo in ALGO_ORDER:
            row = by_key.get((case, algo, 'default'))
            if row is None:
                continue
            comp_rows.append(
                f"<tr><td>{escape(case)}</td><td><b>{algo}</b></td>"
                f"<td>{row['feasible_runs']}/{row['runs']}</td>"
                f"<td>{_fmt(row['objective_mean'], 5)}</td>"
                f"<td>{_fmt(row['objective_sd'], 5)}</td>"
                f"<td>{_fmt(row['makespan_mean'], 1)}</td>"
                f"<td>{_fmt(row['energy_mean'], 1)}</td>"
                f"<td>{_fmt(row['seconds_mean'], 2)}</td>"
                f"<td>{_fmt(row['gap_percent_mean'], 2)}</td></tr>"
            )

    sweep_rows = []
    for row in summaries:
        if row['case'] == 'reference30' and row['algorithm'] == 'TLBO':
            sweep_rows.append(
                f"<tr><td>{escape(row['setting'])}</td>"
                f"<td>{row['feasible_runs']}/{row['runs']}</td>"
                f"<td>{_fmt(row['objective_mean'], 5)}</td>"
                f"<td>{_fmt(row['objective_sd'], 5)}</td>"
                f"<td>{_fmt(row['makespan_mean'], 1)}</td>"
                f"<td>{_fmt(row['energy_mean'], 1)}</td>"
                f"<td>{_fmt(row['seconds_mean'], 2)}</td></tr>"
            )

    val_rows = []
    for item in continuous_validation:
        val_rows.append(
            f"<tr><td>{escape(item['benchmark'])}</td><td>{escape(item['bounds'])}</td>"
            f"<td>{item['evaluations']}</td><td>{item['known_optimum']}</td>"
            f"<td>{item['best_val']:.3e}</td><td>{item['mean_val']:.3e}</td>"
            f"<td>{item['sd_val']:.3e}</td></tr>"
        )

    cards = []
    for case in cases:
        examples = study['examples'].get(case, {})
        tlbo_ex = examples.get('TLBO')
        if not tlbo_ex:
            continue
        metrics = tlbo_ex['metrics']
        status = 'Feasible' if metrics['feasible'] else f"Infeasible (V={metrics['violation']:.4f})"
        cards.append(
            f"<section class='card'><h3>{escape(case)} — TLBO ({status})</h3>"
            f"<p>F={_fmt(metrics['objective'], 5)} | Makespan={_fmt(metrics['makespan'], 1)} s | "
            f"Energy={_fmt(metrics['energy'], 1)} kJ | Time={_fmt(metrics['seconds'], 2)} s</p>"
            f"<div class='grid2'><div>{route_map(problems[case], tlbo_ex['solution']['routes'])}</div>"
            f"<div>{convergence(tlbo_ex['history'])}</div></div></section>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Milestone 6 — TLBO &amp; 4-Algorithm Study</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px auto; max-width: 1120px; color: #101828; line-height: 1.45; }}
h1, h2, h3 {{ color: #0f2942; }}
table {{ border-collapse: collapse; width: 100%; margin: 12px 0 24px; font-size: 13px; }}
th, td {{ border: 1px solid #d0d7de; padding: 6px 8px; text-align: right; }}
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
th {{ background: #eef4fa; }}
.card {{ border: 1px solid #d0d7de; border-radius: 10px; padding: 14px 16px; margin: 16px 0; background: #fff; }}
.grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: start; }}
.legend {{ font-size: 12px; margin-top: 6px; }}
svg {{ width: 100%; height: auto; }}
</style>
</head>
<body>
<h1>Milestone 6: Teaching-Learning-Based Optimization (TLBO) Study</h1>
<p>Matched 3,000-evaluation budget, 5 seeds per case, common <code>aco.evaluate()</code> scoring across SA, GA, ACO, and TLBO.</p>

<h2>1. Four-Algorithm Comparison (SA, GA, ACO, TLBO)</h2>
<table>
<thead><tr><th>Case</th><th>Algorithm</th><th>Feasible</th><th>Mean F</th><th>SD F</th><th>Makespan (s)</th><th>Energy (kJ)</th><th>Time (s)</th><th>Gap (%)</th></tr></thead>
<tbody>{''.join(comp_rows)}</tbody>
</table>

<h2>2. TLBO Parameter Study (OFAT on reference30)</h2>
<table>
<thead><tr><th>Setting</th><th>Feasible</th><th>Mean F</th><th>SD F</th><th>Makespan (s)</th><th>Energy (kJ)</th><th>Time (s)</th></tr></thead>
<tbody>{''.join(sweep_rows)}</tbody>
</table>

<h2>3. Continuous Literature Benchmark Validation (Rao 2011)</h2>
<table>
<thead><tr><th>Benchmark</th><th>Bounds</th><th>Budget</th><th>f*</th><th>Best</th><th>Mean</th><th>SD</th></tr></thead>
<tbody>{''.join(val_rows)}</tbody>
</table>

<h2>4. Representative TLBO Routes &amp; Convergence</h2>
{''.join(cards)}
</body>
</html>
"""
    Path(path).write_text(html, encoding='utf-8')


def write_matplotlib_figures(fig_dir, problems, summaries, study):
    """Generate 300-DPI PNG figures for the 6-page IEEE report."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.size': 9,
        'axes.titlesize': 10,
        'axes.labelsize': 9,
        'legend.fontsize': 8,
        'figure.dpi': 300,
    })

    by_key = {(row['case'], row['algorithm'], row['setting']): row for row in summaries}
    cases = list(problems)

    # 1. Four-algorithm Objective F, Makespan, Energy comparison across all 8 cases
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8.2), sharex=True)
    x = np.arange(len(cases))
    width = 0.2
    metrics = [
        ('objective_mean', 'objective_sd', 'Scalar Objective $F$ (lower is better)'),
        ('makespan_mean', 'makespan_sd', 'Makespan $T_{\\max}$ (s)'),
        ('energy_mean', 'energy_sd', 'Total Energy $E$ (kJ)'),
    ]
    for ax, (field, sd_field, ylabel) in zip(axes, metrics):
        for idx, algo in enumerate(ALGO_ORDER):
            vals, errs, infeas_x = [], [], []
            for c_i, case in enumerate(cases):
                row = by_key.get((case, algo, 'default'))
                if row and row[field] is not None:
                    vals.append(float(row[field]))
                    errs.append(float(row[sd_field]) if row[sd_field] is not None else 0.0)
                else:
                    vals.append(0.0)
                    errs.append(0.0)
                    infeas_x.append(c_i + (idx - 1.5) * width)
            bars = ax.bar(
                x + (idx - 1.5) * width, vals, width, yerr=errs, capsize=2,
                label=algo, color=ALGO_COLORS[algo], alpha=0.9, edgecolor='white', linewidth=0.5,
            )
            for ix in infeas_x:
                ax.text(ix, 0.02 * (ax.get_ylim()[1] or 1.0), 'X', ha='center', va='bottom',
                        fontsize=7, color=ALGO_COLORS[algo], fontweight='bold')
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', linestyle='--', alpha=0.35)
    axes[0].set_title('Four-Algorithm Performance Comparison Across All 8 Case Studies (X = 0/5 Feasible)')
    axes[0].legend(ncol=4, loc='upper left', frameon=True)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(cases, rotation=20, ha='right')
    fig.tight_layout()
    fig.savefig(fig_dir / 'comparison_4algo.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    # 2. TLBO vs ACO Convergence curves on key cases
    conv_cases = [c for c in ('reference30', 'gao50', 'battery75', 'gao100') if c in study['examples']]
    if conv_cases:
        fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.8))
        for ax, case in zip(axes.flat, conv_cases):
            for algo in ('ACO', 'TLBO'):
                ex = study['examples'][case].get(algo)
                if not ex or not ex.get('history'):
                    continue
                pts = [(pt[0], pt[1]) for pt in ex['history'] if pt[1] is not None]
                if pts:
                    xs_p, ys_p = zip(*pts)
                    ax.plot(xs_p, ys_p, label=algo, color=ALGO_COLORS[algo], linewidth=1.8)
            ax.set_title(case)
            ax.set_xlabel('Evaluations')
            ax.set_ylabel('Best Feasible $F$')
            ax.grid(True, linestyle='--', alpha=0.35)
            ax.legend(frameon=True)
        fig.suptitle('Convergence Comparison: ACO vs. TLBO (3,000-Evaluation Budget)', y=1.01)
        fig.tight_layout()
        fig.savefig(fig_dir / 'tlbo_convergence.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

    # 3. Representative TLBO route maps on 4 key cases
    route_cases = [c for c in ('reference30', 'battery75', 'restricted90', 'gao100') if c in study['examples']]
    if route_cases:
        fig, axes = plt.subplots(2, 2, figsize=(8.4, 7.6))
        for ax, case in zip(axes.flat, route_cases):
            problem = problems[case]
            ex = study['examples'][case].get('TLBO')
            if not ex:
                continue
            coords = problem.coords
            for k, route in enumerate(ex['solution']['routes']):
                if not route:
                    continue
                color = COLORS[k % len(COLORS)]
                aerial = k >= problem.m_g
                style = '--' if aerial else '-'
                pts = [coords[t] for t in (0, *route, 0)]
                px, py = zip(*pts)
                label = f'UAV {k - problem.m_g + 1}' if aerial else f'UGV {k + 1}'
                ax.plot(px, py, linestyle=style, color=color, linewidth=1.2, label=label)
                ax.scatter(px[1:-1], py[1:-1], color=color, s=14, zorder=3)
            ax.scatter([coords[0][0]], [coords[0][1]], color='#101828', marker='s', s=42, zorder=4, label='Depot')
            m = ex['metrics']
            ax.set_title(f"{case} (F={_fmt(m['objective'], 4)}, T={_fmt(m['makespan'], 0)}s, E={_fmt(m['energy'], 0)}kJ)")
            ax.set_aspect('equal', adjustable='datalim')
            ax.grid(True, linestyle=':', alpha=0.35)
            ax.legend(fontsize=6.5, ncol=2, loc='best', framealpha=0.8)
        fig.suptitle('Representative TLBO UAV-UGV Routes (Solid = UGV, Dashed = UAV)', y=1.01)
        fig.tight_layout()
        fig.savefig(fig_dir / 'tlbo_routes.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

    # 4. TLBO OFAT parameter study chart on reference30
    sweep = [row for row in summaries if row['case'] == 'reference30' and row['algorithm'] == 'TLBO']
    if sweep:
        labels = [row['setting'] for row in sweep]
        means = [float(row['objective_mean']) for row in sweep]
        sds = [float(row['objective_sd']) if row['objective_sd'] is not None else 0.0 for row in sweep]
        y = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        colors = ['#0f2942' if lbl == 'default' else '#be2a54' for lbl in labels]
        ax.barh(y, means, xerr=sds, capsize=3, color=colors, alpha=0.88)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel('Mean Objective $F$ on reference30 (5 seeds, ± SD)')
        ax.set_title('TLBO One-Factor-at-a-Time (OFAT) Parameter Sensitivity')
        ax.grid(axis='x', linestyle='--', alpha=0.35)
        ax.set_xlim(min(means) * 0.92, max(means) * 1.05)
        fig.tight_layout()
        fig.savefig(fig_dir / 'tlbo_parameters.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

    # 5. Runtime vs Objective Scaling (ACO vs TLBO)
    aco_times, tlbo_times, valid_cases = [], [], []
    for case in cases:
        r_aco = by_key.get((case, 'ACO', 'default'))
        r_tlbo = by_key.get((case, 'TLBO', 'default'))
        if r_aco and r_tlbo and r_aco['seconds_mean'] is not None and r_tlbo['seconds_mean'] is not None:
            valid_cases.append(case)
            aco_times.append(float(r_aco['seconds_mean']))
            tlbo_times.append(float(r_tlbo['seconds_mean']))
    if valid_cases:
        fig, ax = plt.subplots(figsize=(7.6, 3.8))
        xc = np.arange(len(valid_cases))
        ax.bar(xc - 0.18, aco_times, 0.36, label='ACO (Milestone 5)', color=ALGO_COLORS['ACO'])
        ax.bar(xc + 0.18, tlbo_times, 0.36, label='TLBO (Milestone 6)', color=ALGO_COLORS['TLBO'])
        ax.set_xticks(xc)
        ax.set_xticklabels(valid_cases, rotation=20, ha='right')
        ax.set_ylabel('Mean Runtime per Run (s)')
        ax.set_title('Wall-Clock Runtime Scaling (3,000 Evaluations, Pure Python Stdlib)')
        ax.grid(axis='y', linestyle='--', alpha=0.35)
        ax.legend(frameon=True)
        fig.tight_layout()
        fig.savefig(fig_dir / 'runtime_scaling.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
