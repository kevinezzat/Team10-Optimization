"""Write self-contained route maps, convergence plots and tables using HTML/SVG."""

from html import escape


COLORS = ('#086399', '#aa3c00', '#507019', '#8545ac', '#007e73',
          '#be2a54', '#644925', '#4b56a8', '#1f7450', '#903a73')


def route_map(problem, routes):
    # Equal axis scaling preserves the geometry of the instance map.
    xs, ys = zip(*problem.coords)
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1)
    points = [(28 + (x - min(xs)) * 264 / span, 292 - (y - min(ys)) * 264 / span)
              for x, y in problem.coords]
    parts = ['<svg viewBox="0 0 320 320" role="img" aria-label="Depot and closed vehicle routes">',
             '<rect x="12" y="12" width="296" height="296" rx="8" fill="#f5f8fc"/>']
    labels = []
    for k, route in enumerate(routes):
        if not route:
            continue
        color = COLORS[k % len(COLORS)]
        aerial = k >= problem.m_g
        dash = ' stroke-dasharray="6 3"' if aerial else ''
        nodes = ' '.join(f'{points[t][0]:.1f},{points[t][1]:.1f}' for t in (0, *route, 0))
        parts.append(f'<polyline points="{nodes}" fill="none" stroke="{color}" stroke-width="2"{dash}/>')
        for task in route:
            x, y = points[task]
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}" stroke="white">'
                         f'<title>Task {task}, vehicle {k + 1}</title></circle>')
        kind = f'UAV {k - problem.m_g + 1}' if aerial else f'UGV {k + 1}'
        labels.append(f'<span style="color:{color}">{kind}</span>')
    x, y = points[0]
    parts.append(f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" fill="#101828">'
                 '<title>Depot</title></rect></svg>')
    return ''.join(parts) + '<div class="legend">' + ' · '.join(labels) + '</div>'


def convergence(history):
    values = [(count, cost) for count, cost, _ in history if cost is not None]
    if not values:
        return '<p>This run found no feasible solution.</p>'
    width, height = 490, 140
    lo, hi = min(cost for _, cost in values), max(cost for _, cost in values)
    if hi - lo < 1e-9:
        lo, hi = lo - 0.001, hi + 0.001
    end = history[-1][0]
    coordinates = [(74 + count / end * width, 16 + (hi - cost) / (hi - lo) * height)
                   for count, cost in values]
    x0, y0 = coordinates[0]
    path = f'M{x0:.1f},{y0:.1f}' + ''.join(f' H{x:.1f} V{y:.1f}' for x, y in coordinates[1:])
    return f'''<svg viewBox="0 0 600 206" role="img" aria-label="Best feasible objective by evaluations">
      <path d="M74,16 V156 H564" fill="none" stroke="#748296"/>
      <path d="{path}" fill="none" stroke="#086399" stroke-width="2.4"/>
      <circle cx="{x0:.1f}" cy="{y0:.1f}" r="3" fill="#086399"/>
      <g fill="#344054" font-size="13">
        <text x="68" y="21" text-anchor="end">{hi:.5f}</text>
        <text x="68" y="159" text-anchor="end">{lo:.5f}</text>
        <text x="74" y="176" text-anchor="middle">0</text>
        <text x="564" y="176" text-anchor="middle">{end}</text>
        <text x="320" y="196" text-anchor="middle">Evaluations</text>
        <text x="2" y="101">F</text>
      </g></svg>'''


def number(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def table(rows, label, show_timing=False):
    headers = [label, 'Feasible runs', 'Mean F', 'SD F', 'Makespan (s)', 'Energy (kJ)', 'Exact gap (%)']
    if show_timing:
        headers.append('Mean runtime (s)')
    body = ['<table><thead><tr>' + ''.join(f'<th scope="col">{cell}</th>' for cell in headers)
            + '</tr></thead><tbody>']
    for row in rows:
        values = [f"{row['feasible_runs']}/{row['runs']}", number(row['objective_mean'], 5),
                  number(row['objective_sd'], 5), number(row['makespan_mean'], 1),
                  number(row['energy_mean'], 1), number(row['gap_percent_mean'], 3)]
        if show_timing:
            values.append(number(row['seconds_mean'], 2))
        key = row['algorithm' if label == 'Algorithm' else 'setting']
        body.append('<tr><th scope="row">' + escape(key) + '</th>'
                    + ''.join(f'<td>{cell}</td>' for cell in values) + '</tr>')
    return ''.join(body) + '</tbody></table>'


def write_dashboard(path, problems, summaries, study):
    page = ['''<!doctype html><html lang="en"><head><meta charset="utf-8">
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <title>Team 10 · Milestone 5 study</title><style>
      *{box-sizing:border-box}body{margin:0;background:#eef3f8;color:#182942;font:16px/1.5 system-ui,sans-serif}
      main{max-width:1080px;margin:auto;padding:36px 20px 70px}h1,h2,h3{line-height:1.15}h1{font-size:clamp(2rem,6vw,3.4rem);margin:0}
      h2{margin-top:0}header p{max-width:72ch}a{color:#075784}nav{display:flex;flex-wrap:wrap;gap:10px 18px;margin:24px 0}
      section{background:white;border-radius:12px;padding:clamp(14px,3vw,30px);margin:22px 0;box-shadow:0 2px 10px #162d4614}
      .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(225px,1fr));gap:12px}figure{margin:8px 0}
      svg{display:block;width:100%;max-width:600px;height:auto;font-family:system-ui,sans-serif}figcaption{font-weight:650}
      .legend{font-size:.83rem;font-weight:650;min-height:2.5em}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;margin:12px 0}
      th,td{padding:7px 10px;border-bottom:1px solid #d9e2ec;text-align:right;white-space:nowrap}th:first-child{text-align:left}
      thead{background:#e6edf5}code{font-size:inherit}footer{margin:26px 0}</style></head><body><main>
      <header><h1>UAV–UGV routing study</h1><p>Team 10 · MCTR 1021 · Milestone 5</p></header>''']
    if study['baseline_source']:
        page.append('<p>SA and GA routes come from the archived Milestone 4 runs and are re-scored on the'
                    ' same instances as ACO. Each algorithm shares a 3,000-evaluation cap. Quality means'
                    ' include feasible runs. ACO runtime is available in the CSV. Runtime comparisons are omitted.</p>')
    page.append('<nav aria-label="Cases">' + ''.join(f'<a href="#{name}">{name}</a>' for name in problems)
                + '<a href="runs.csv">Raw runs</a><a href="summary.csv">Summary CSV</a></nav>')
    for name, problem in problems.items():
        examples = study['examples'][name]
        rows = [row for row in summaries if row['case'] == name and row['setting'] == 'default']
        page.append(f'<section id="{name}"><h2>{name}</h2><p>{problem.n} tasks · '
                    f'{problem.m_g} UGVs · {problem.m_a} UAVs · {problem.t_max:g} s deadline</p>')
        page.append('<div class="scroll">' + table(rows, 'Algorithm') + '</div>')
        if name in study['exact']:
            page.append(f"<p>Exhaustive optimum F = {study['exact'][name]['objective']:.9f}.</p>")
        page.append('<p>Routes shown for the lowest-F feasible seed of each algorithm. '
                    'If all seeds are infeasible, the least-violation seed is shown. '
                    'The black square is the depot. Ground routes are solid and aerial routes are dashed.</p><div class="grid">')
        for algorithm, entry in examples.items():
            row = entry['metrics']
            status = 'feasible' if row['feasible'] else f"violation {row['violation']:.4f}"
            page.append(f'<figure><figcaption>{algorithm} · seed {row["seed"]} · {status}</figcaption>'
                        + route_map(problem, entry['solution']['routes']) + '</figure>')
        page.append('</div><figure><figcaption>ACO best feasible F by evaluations</figcaption>'
                    + convergence(examples['ACO']['history']) + '</figure></section>')
    sweep = [row for row in summaries if row['setting'] != 'default']
    if sweep:
        default = next(row for row in summaries if row['case'] == 'reference30'
                       and row['algorithm'] == 'ACO' and row['setting'] == 'default')
        page.append('<section><h2>ACO parameter study</h2><p>Single-factor changes on reference30 '
                    'with the same seeds and evaluation budget.</p><div class="scroll">'
                    + table([default, *sweep], 'Setting', show_timing=True) + '</div></section>')
    page.append('</main></body></html>')
    path.write_text('\n'.join(page), encoding='utf-8')
