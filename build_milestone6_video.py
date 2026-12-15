"""Build a 1080p narrated screen-recording demo video for Milestone 6 (TLBO).

Generates output/video/Milestone6-TLBO-Demo.mp4 combining:
- Real code walkthrough frames from tlbo.py
- Real captured terminal runs of test_tlbo*.py and tlbo_demo.py (animated line-by-line)
- Generated 300-DPI visual figures from results/milestone6/algo/figures/
- Synchronized neural voiceover (edge-tts) muxed via imageio-ffmpeg.

Usage:
    .venv\\Scripts\\python.exe build_milestone6_video.py --tts-only --work-dir <tmp>
    .venv\\Scripts\\python.exe build_milestone6_video.py --render-only --work-dir <tmp>
"""

import argparse
import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / 'results' / 'milestone6' / 'algo' / 'figures'
OUT_MP4 = ROOT / 'output' / 'video' / 'Milestone6-TLBO-Demo.mp4'

WIDTH, HEIGHT = 1920, 1080
FPS = 24
VOICE = 'en-US-AndrewNeural'

BG = (15, 23, 42)         # Deep slate navy
PANEL = (24, 34, 58)      # Card surface
TERM_BG = (13, 17, 23)    # GitHub Dark terminal
BORDER = (51, 65, 85)
ACCENT = (225, 29, 72)    # Crimson-rose (TLBO color)
TEAL = (20, 184, 166)     # Highlight teal
TEXT = (241, 245, 249)
MUTED = (148, 163, 184)
GREEN = (74, 222, 128)
YELLOW = (250, 204, 21)

SCENES = [
    dict(
        id='01_intro',
        title='Milestone 6 — 4th Algorithm Demonstration',
        subtitle='Elitist Hybrid Teaching-Learning-Based Optimization (TLBO, Rao 2011/2012)',
        narration=(
            'Welcome to Team 10s Milestone 6 demonstration for MCTR 1021. '
            'In this video, we present our fourth meta-heuristic algorithm: '
            'Elitist Hybrid Teaching-Learning-Based Optimization, or TLBO, introduced by Rao in 2011, '
            'applied to heterogeneous UAV and UGV cooperative task allocation and routing. '
            'Our objective minimizes a balanced scalar combination of mission makespan and total fleet energy '
            'subject to vehicle capability, payload, battery, and deadline constraints. '
            'The entire solver is implemented in pure Python standard library with a strict 3,000-evaluation budget '
            'and shares the exact same evaluator used for Simulated Annealing, Genetic Algorithm, and Ant Colony Optimization.'
        ),
    ),
    dict(
        id='02_code_decode',
        title='Code Walkthrough — Hybrid Continuous-to-Routing Decoder (tlbo.py)',
        subtitle='Continuous vector x in [0, 1]^(2n) decoded via min-distance insertion + feasibility fallback',
        narration=(
            'Let us inspect tlbo.py. Each learner is represented as a continuous vector x in the unit hypercube of length 2n. '
            'The first n keys determine task insertion priority within compatibility groups, inserting more restricted tasks first. '
            'The second n keys choose each tasks preferred compatible vehicle. '
            'In decode_vector, every task is inserted at its shortest-detour slot on the preferred vehicle. '
            'If that insertion would increase a payload, battery, or deadline violation, a feasibility-preserving fallback '
            'automatically checks the other compatible vehicles and selects the one with minimal violation increase.'
        ),
    ),
    dict(
        id='03_code_loop',
        title='Code Walkthrough — Teacher Phase, Learner Phase & Elitism (tlbo.py)',
        subtitle='Exact Rao (2011/2012) continuous updates with 50/50 initialization and strict 3,000-eval cap',
        narration=(
            'In solve_tlbo, half of the initial population of 30 learners is heuristic-seeded and encoded back into the continuous space, '
            'while the other half is uniformly random. '
            'Each generation saves the top two elites, then runs the Teacher Phase, moving every learner toward the best solution '
            'relative to the class mean with stochastic teaching factor 1 or 2. '
            'Next, the Learner Phase pairs each learner with a random peer for mutual improvement. '
            'Greedy rank selection ensures feasibility always outranks infeasibility, and elitism preserves the best solutions at zero extra evaluations.'
        ),
    ),
    dict(
        id='04_live_tests',
        title='Live Verification — Routing & Continuous Literature Validation Tests',
        subtitle='Running python -m unittest discover -s tests -p "test_tlbo*.py" -v',
        narration=(
            'Now we run the automated verification suite for TLBO. '
            'All seven tests execute in under a second using only the Python standard library. '
            'They confirm deterministic reproducibility, strict budget compliance, exact global optimality on both exact6 and exact7, '
            'feasibility on the tight battery75 stress case, and convergence on Rao 2011 continuous literature benchmarks: '
            'reaching 10 to the minus 35 mean error on 10-dimensional Sphere and exact zero on Rastrigin.'
        ),
    ),
    dict(
        id='05_live_demo',
        title='Live Execution — Running TLBO Across Scaling & Stress Cases',
        subtitle='Running python tlbo_demo.py (3,000 evaluations, pure Python stdlib)',
        narration=(
            'Next, we run tlbo_demo.py live across four representative cases of increasing size and difficulty. '
            'On exact6, TLBO hits the exact optimum with a 0.00 percent gap in just 0.13 seconds. '
            'On reference30, it reaches a feasible objective of 0.18484 in half a second. '
            'Crucially, on the hard battery75 stress test where both SA and GA failed to find any feasible solution, '
            'TLBO finds a fully feasible plan in 2.1 seconds, and scales to 100 tasks on gao100 in 2.2 seconds.'
        ),
    ),
    dict(
        id='06_routes',
        title='Solution Visualization — Representative UAV & UGV Route Maps',
        subtitle='Solid lines = UGV routes | Dashed lines = UAV routes | Square = Depot',
        narration=(
            'Here are the resulting UAV and UGV routes produced by TLBO across reference30, battery75, restricted90, and gao100. '
            'Solid lines show ground vehicles and dashed lines show aerial vehicles departing from and returning to the common depot. '
            'Even under the 12 percent UAV battery factor in battery75 and tight compatibility splits in restricted90, '
            'TLBO balances workload cleanly across the heterogeneous fleet without violating any resource limits.'
        ),
    ),
    dict(
        id='07_convergence',
        title='Convergence Behavior — TLBO vs. ACO Across 3,000 Evaluations',
        subtitle='Fast initial descent from hybrid initialization followed by steady Teacher-Learner refinement',
        narration=(
            'Looking at the convergence profiles across 3,000 evaluations on reference30, gao50, battery75, and gao100, '
            'TLBO establishes high-quality feasible solutions immediately during initialization and continues refining them '
            'monotonically through the Teacher and Learner phases. '
            'Across all five seeds on exact6 and exact7, the optimality gap is 0.00 percent with zero variance.'
        ),
    ),
    dict(
        id='08_comparison',
        title='Four-Algorithm Comparison — Optimality, Feasibility & Runtime Scaling',
        subtitle='Matched 3,000-evaluation budget, 5 seeds per case, common aco.evaluate() scoring',
        narration=(
            'Comparing all four implemented algorithms under the exact same evaluator and 3,000-evaluation budget reveals a clear trade-off. '
            'TLBO decisively outperforms Simulated Annealing and Genetic Algorithm on every medium and large case, '
            'and achieves 5 out of 5 feasibility on battery75 where SA and GA score 0 out of 5. '
            'While Ant Colony Optimization edges out TLBO by 1 to 3 percent in scalar objective on large instances, '
            'TLBO runs 19 to 27 times faster in wall-clock time, solving gao100 in 1.9 seconds versus 51.6 seconds for ACO.'
        ),
    ),
    dict(
        id='09_parameters',
        title='Parametric Study (OFAT) & Conclusions',
        subtitle='8-variant one-factor-at-a-time sensitivity analysis on reference30 (5 seeds)',
        narration=(
            'Finally, our 8-variant one-factor-at-a-time parameter study on reference30 shows that TLBO is robust across all settings, '
            'with 100 percent feasibility throughout. '
            'Notably, increasing the population size from 30 to 60 improves the mean objective from 0.19286 to 0.18199 '
            'and cuts the standard deviation in half, highlighting that greater population diversity prevents premature convergence in 60 dimensions. '
            'Thank you for watching Team 10s Milestone 6 TLBO demonstration.'
        ),
    ),
]


def load_font(size, mono=False, bold=False):
    candidates = (
        ['consolab.ttf', 'consola.ttf', 'CascadiaMono.ttf', 'cour.ttf']
        if mono else
        (['segoeuib.ttf', 'arialbd.ttf'] if bold else ['segoeui.ttf', 'arial.ttf'])
    )
    font_dirs = [Path('C:/Windows/Fonts')]
    for name in candidates:
        for d in font_dirs:
            p = d / name
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def wrap_text(draw, text, font, max_width):
    words = text.split()
    lines, cur = [], []
    for w in words:
        test = ' '.join([*cur, w])
        if draw.textbbox((0, 0), test, font=font)[2] <= max_width:
            cur.append(w)
        else:
            if cur:
                lines.append(' '.join(cur))
            cur = [w]
    if cur:
        lines.append(' '.join(cur))
    return lines


def base_canvas(title, subtitle, scene_idx, total_scenes):
    img = Image.new('RGB', (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(img)
    # Header bar
    draw.rectangle([0, 0, WIDTH, 112], fill=PANEL)
    draw.rectangle([0, 112, WIDTH, 116], fill=ACCENT)
    f_title = load_font(34, bold=True)
    f_sub = load_font(20)
    f_badge = load_font(18, bold=True)
    draw.text((48, 20), title, fill=TEXT, font=f_title)
    draw.text((48, 66), subtitle, fill=MUTED, font=f_sub)
    badge = f'TEAM 10  |  MCTR 1021  |  SCENE {scene_idx}/{total_scenes}'
    bw = draw.textbbox((0, 0), badge, font=f_badge)[2]
    draw.rounded_rectangle([WIDTH - bw - 72, 34, WIDTH - 40, 76], radius=8, fill=BG, outline=BORDER, width=2)
    draw.text((WIDTH - bw - 56, 44), badge, fill=TEAL, font=f_badge)
    return img, draw


def add_caption_bar(img, text):
    draw = ImageDraw.Draw(img)
    bar_y = HEIGHT - 96
    draw.rectangle([0, bar_y, WIDTH, HEIGHT], fill=(10, 15, 28))
    draw.line([(0, bar_y), (WIDTH, bar_y)], fill=BORDER, width=2)
    f_cap = load_font(21)
    lines = wrap_text(draw, text, f_cap, WIDTH - 120)[:2]
    for idx, line in enumerate(lines):
        draw.text((60, bar_y + 18 + idx * 30), line, fill=TEXT, font=f_cap)
    return img


def paste_fit(canvas, img_path, box):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    src = Image.open(img_path).convert('RGB')
    scale = min(bw / src.width, bh / src.height)
    nw, nh = max(1, int(src.width * scale)), max(1, int(src.height * scale))
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = x0 + (bw - nw) // 2
    oy = y0 + (bh - nh) // 2
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([ox - 8, oy - 8, ox + nw + 8, oy + nh + 8], radius=12, fill=(255, 255, 255))
    canvas.paste(resized, (ox, oy))


def render_intro(scene, idx, total):
    img, draw = base_canvas(scene['title'], scene['subtitle'], idx, total)
    f_big = load_font(54, bold=True)
    f_h = load_font(28, bold=True)
    f_b = load_font(23)

    draw.text((80, 180), 'Heterogeneous UAV–UGV Task Allocation & Routing', fill=TEXT, font=f_big)
    draw.text((80, 256), '4th Meta-Heuristic Algorithm: Elitist Hybrid TLBO (Rao et al., 2011; Rao & Patel, 2012)',
              fill=TEAL, font=f_h)

    cards = [
        ('Problem & Objective', [
            '• Minimize F = 0.5 · (Makespan / T_max) + 0.5 · (Total Energy / Total Battery)',
            '• Four hard constraints: Capability, Payload, Battery, Mission Deadline',
            '• 8 matched benchmark cases: exact6, exact7, small10, reference30, gao50, battery75, restricted90, gao100',
        ]),
        ('Elitist Hybrid TLBO Highlights', [
            '• Population-based, >=2005, not taught in MCTR 1021 (pure Python 3.10+ stdlib)',
            '• Continuous x in [0,1]^(2n) + min-distance insertion & feasibility fallback',
            '• Matched 3,000-evaluation budget, 5 seeds, common aco.evaluate() scoring',
            '• 5/5 feasible on battery75 & up to 27x faster than ACO on gao100',
        ]),
    ]
    y = 340
    for heading, bullets in cards:
        draw.rounded_rectangle([80, y, WIDTH - 80, y + 250], radius=14, fill=PANEL, outline=BORDER, width=2)
        draw.text((112, y + 22), heading, fill=YELLOW, font=f_h)
        for bi, b in enumerate(bullets):
            draw.text((112, y + 72 + bi * 40), b, fill=TEXT, font=f_b)
        y += 285

    return add_caption_bar(img, 'Deliverable 3: Live demonstration of Elitist Hybrid TLBO code, validation, execution, and results.')


def render_code_scene(scene, idx, total, start_line, end_line, callout_title, callout_bullets):
    img, draw = base_canvas(scene['title'], scene['subtitle'], idx, total)
    code_lines = (ROOT / 'tlbo.py').read_text(encoding='utf-8').splitlines()[start_line - 1:end_line]

    # Left editor panel
    draw.rounded_rectangle([48, 146, 1290, HEIGHT - 120], radius=12, fill=TERM_BG, outline=BORDER, width=2)
    draw.rectangle([48, 146, 1290, 186], fill=(30, 41, 59))
    f_tab = load_font(18, mono=True, bold=True)
    draw.text((68, 156), f'tlbo.py  (lines {start_line}–{end_line})', fill=TEAL, font=f_tab)

    f_code = load_font(17, mono=True)
    y = 200
    for offset, line in enumerate(code_lines):
        lno = f'{start_line + offset:3d}  '
        draw.text((64, y), lno, fill=(100, 116, 139), font=f_code)
        color = TEXT
        stripped = line.lstrip()
        if stripped.startswith('#'):
            color = (125, 211, 252)
        elif stripped.startswith(('def ', 'class ', 'for ', 'if ', 'while ', 'return ')):
            color = YELLOW
        draw.text((116, y), line[:105], fill=color, font=f_code)
        y += 23
        if y > HEIGHT - 150:
            break

    # Right callout panel
    draw.rounded_rectangle([1324, 146, WIDTH - 48, HEIGHT - 120], radius=12, fill=PANEL, outline=BORDER, width=2)
    f_ch = load_font(26, bold=True)
    f_cb = load_font(21)
    draw.text((1354, 174), callout_title, fill=YELLOW, font=f_ch)
    cy = 230
    for bullet in callout_bullets:
        wrapped = wrap_text(draw, f'• {bullet}', f_cb, WIDTH - 1354 - 76)
        for wl in wrapped:
            draw.text((1354, cy), wl, fill=TEXT, font=f_cb)
            cy += 32
        cy += 18

    return add_caption_bar(img, scene['subtitle'])


def render_terminal_frame(scene, idx, total, cmd_text, output_lines, visible_count, cursor_on=True):
    img, draw = base_canvas(scene['title'], scene['subtitle'], idx, total)
    draw.rounded_rectangle([64, 146, WIDTH - 64, HEIGHT - 124], radius=14, fill=TERM_BG, outline=BORDER, width=2)
    draw.rectangle([64, 146, WIDTH - 64, 192], fill=(30, 41, 59))
    # Window dots
    for di, col in enumerate(((239, 68, 68), (234, 179, 8), (34, 197, 94))):
        draw.ellipse([88 + di * 26, 162, 104 + di * 26, 178], fill=col)
    f_tab = load_font(18, mono=True, bold=True)
    draw.text((180, 159), 'Windows PowerShell — Team10-Optimization (milestone-6-algo)', fill=MUTED, font=f_tab)

    f_term = load_font(20, mono=True)
    y = 216
    draw.text((92, y), f'PS C:\\Team10-Optimization> {cmd_text}', fill=TEAL, font=f_term)
    y += 38

    shown = output_lines[:visible_count]
    for line in shown:
        color = TEXT
        if line.strip().endswith('ok') or line.strip() == 'OK':
            color = GREEN
        elif '===' in line or '---' in line:
            color = YELLOW
        elif 'True' in line and '0.00%' in line:
            color = GREEN
        draw.text((92, y), line[:132], fill=color, font=f_term)
        y += 30
        if y > HEIGHT - 165:
            break

    if cursor_on:
        draw.rectangle([92, min(y, HEIGHT - 165), 106, min(y + 22, HEIGHT - 143)], fill=GREEN)

    return add_caption_bar(img, f'Real captured terminal run: {cmd_text}')


def render_figure_scene(scene, idx, total, fig_paths, side_notes=None):
    img, draw = base_canvas(scene['title'], scene['subtitle'], idx, total)
    if len(fig_paths) == 1 and not side_notes:
        paste_fit(img, fig_paths[0], (64, 140, WIDTH - 64, HEIGHT - 116))
    elif len(fig_paths) == 1 and side_notes:
        paste_fit(img, fig_paths[0], (56, 144, 1340, HEIGHT - 118))
        draw.rounded_rectangle([1372, 144, WIDTH - 48, HEIGHT - 118], radius=12, fill=PANEL, outline=BORDER, width=2)
        f_h = load_font(25, bold=True)
        f_b = load_font(20)
        draw.text((1400, 172), side_notes[0], fill=YELLOW, font=f_h)
        y = 226
        for item in side_notes[1:]:
            for wl in wrap_text(draw, f'• {item}', f_b, WIDTH - 1400 - 74):
                draw.text((1400, y), wl, fill=TEXT, font=f_b)
                y += 30
            y += 16
    else:
        # Two figures side by side
        paste_fit(img, fig_paths[0], (48, 144, 1020, HEIGHT - 118))
        paste_fit(img, fig_paths[1], (1052, 144, WIDTH - 48, HEIGHT - 118))
    return add_caption_bar(img, scene['subtitle'])


async def synthesize_all_tts(audio_dir):
    import edge_tts

    audio_dir.mkdir(parents=True, exist_ok=True)
    for scene in SCENES:
        out_mp3 = audio_dir / f"{scene['id']}.mp3"
        if out_mp3.exists() and out_mp3.stat().st_size > 1000:
            print(f'Skipping existing {out_mp3.name}', flush=True)
            continue
        last_err = None
        for attempt in range(1, 4):
            try:
                comm = edge_tts.Communicate(scene['narration'], VOICE, rate='+4%')
                await comm.save(str(out_mp3))
                print(f'Synthesized {out_mp3.name}', flush=True)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                if out_mp3.exists():
                    out_mp3.unlink()
                print(f'Attempt {attempt} failed for {scene["id"]}: {exc}', flush=True)
                await asyncio.sleep(1.5 * attempt)
        if last_err is not None:
            raise last_err


def get_audio_duration(ffmpeg_exe, mp3_path):
    proc = subprocess.run([ffmpeg_exe, '-i', str(mp3_path)], capture_output=True, text=True)
    m = re.search(r'Duration:\s*(\d+):(\d+):(\d+\.\d+)', proc.stderr)
    if not m:
        raise RuntimeError(f'Could not parse duration for {mp3_path}: {proc.stderr}')
    h, mn, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600 + mn * 60 + s


def capture_live_output(cmd):
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
    combined = (proc.stdout + '\n' + proc.stderr).strip()
    return [line for line in combined.splitlines() if line.strip() != '']


def encode_static_segment(ffmpeg_exe, img_path, mp3_path, duration, seg_mp4):
    subprocess.run([
        ffmpeg_exe, '-y',
        '-loop', '1', '-i', str(img_path),
        '-i', str(mp3_path),
        '-c:v', 'libx264', '-tune', 'stillimage', '-pix_fmt', 'yuv420p',
        '-r', str(FPS), '-t', f'{duration:.3f}',
        '-c:a', 'aac', '-b:a', '128k', '-shortest',
        str(seg_mp4),
    ], check=True, capture_output=True)


def encode_animated_segment(ffmpeg_exe, frames_dir, mp3_path, duration, seg_mp4):
    subprocess.run([
        ffmpeg_exe, '-y',
        '-framerate', str(FPS),
        '-i', str(frames_dir / 'frame_%05d.png'),
        '-i', str(mp3_path),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
        '-t', f'{duration:.3f}',
        '-c:a', 'aac', '-b:a', '128k', '-shortest',
        str(seg_mp4),
    ], check=True, capture_output=True)


def render_video(work_dir):
    import imageio_ffmpeg

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    audio_dir = work_dir / 'audio'
    seg_dir = work_dir / 'segments'
    frame_root = work_dir / 'frames'
    seg_dir.mkdir(parents=True, exist_ok=True)
    frame_root.mkdir(parents=True, exist_ok=True)

    # Capture real live runs right now
    print('Capturing live unit test output...', flush=True)
    test_lines = capture_live_output([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_tlbo*.py', '-v'])
    print('Capturing live tlbo_demo.py output...', flush=True)
    demo_lines = capture_live_output([sys.executable, 'tlbo_demo.py'])

    segment_paths = []
    total_scenes = len(SCENES)
    total_duration = 0.0

    for idx, scene in enumerate(SCENES, start=1):
        sid = scene['id']
        mp3_path = audio_dir / f'{sid}.mp3'
        dur = get_audio_duration(ffmpeg_exe, mp3_path) + 0.6
        total_duration += dur
        seg_mp4 = seg_dir / f'{sid}.mp4'
        print(f'Rendering scene {idx}/{total_scenes}: {sid} ({dur:.1f}s)...', flush=True)

        if sid == '01_intro':
            img = render_intro(scene, idx, total_scenes)
            p = frame_root / f'{sid}.png'
            img.save(p)
            encode_static_segment(ffmpeg_exe, p, mp3_path, dur, seg_mp4)

        elif sid == '02_code_decode':
            img = render_code_scene(
                scene, idx, total_scenes, 74, 134,
                'Hybrid Decoding Design',
                [
                    'x[0:n]: task insertion priority inside compatibility tiers.',
                    'x[n:2n]: preferred compatible vehicle selection.',
                    'Minimum-distance insertion keeps detours & energy low.',
                    'Feasibility fallback prevents payload, battery, and deadline excess.',
                    'Zero external libraries — 100% Python 3.10+ stdlib.',
                ],
            )
            p = frame_root / f'{sid}.png'
            img.save(p)
            encode_static_segment(ffmpeg_exe, p, mp3_path, dur, seg_mp4)

        elif sid == '03_code_loop':
            img = render_code_scene(
                scene, idx, total_scenes, 200, 260,
                'TLBO Core Mechanics',
                [
                    '50% heuristic-seeded + 50% random initial population (N=30).',
                    'Teacher Phase: moves learners toward best minus T_F * mean.',
                    'Learner Phase: pairwise peer interaction for exploration.',
                    'Elitism (E=2): preserves top learners at zero extra evals.',
                    'Strict 3,000-evaluation cap matching SA, GA, and ACO.',
                ],
            )
            p = frame_root / f'{sid}.png'
            img.save(p)
            encode_static_segment(ffmpeg_exe, p, mp3_path, dur, seg_mp4)

        elif sid in ('04_live_tests', '05_live_demo'):
            lines = test_lines if sid == '04_live_tests' else demo_lines
            cmd_str = (
                'python -m unittest discover -s tests -p "test_tlbo*.py" -v'
                if sid == '04_live_tests' else 'python tlbo_demo.py'
            )
            sdir = frame_root / sid
            sdir.mkdir(parents=True, exist_ok=True)
            n_frames = max(1, int(round(dur * FPS)))
            reveal_frames = max(1, int(n_frames * 0.72))
            for f_i in range(n_frames):
                progress = min(1.0, f_i / reveal_frames)
                vis = int(progress * len(lines))
                cursor_on = (f_i // 10) % 2 == 0
                img = render_terminal_frame(scene, idx, total_scenes, cmd_str, lines, vis, cursor_on)
                img.save(sdir / f'frame_{f_i:05d}.png')
            encode_animated_segment(ffmpeg_exe, sdir, mp3_path, dur, seg_mp4)

        elif sid == '06_routes':
            img = render_figure_scene(scene, idx, total_scenes, [FIG_DIR / 'tlbo_routes.png'])
            p = frame_root / f'{sid}.png'
            img.save(p)
            encode_static_segment(ffmpeg_exe, p, mp3_path, dur, seg_mp4)

        elif sid == '07_convergence':
            img = render_figure_scene(
                scene, idx, total_scenes, [FIG_DIR / 'tlbo_convergence.png'],
                side_notes=[
                    'Validation Summary',
                    'exact6: 5/5 feasible, 0.00% gap (0.26 s)',
                    'exact7: 5/5 feasible, 0.00% gap (0.30 s)',
                    'Sphere (D=10): mean 1.11e-35 (f* = 0)',
                    'Rastrigin (D=10): best 0.000 exact optimum',
                    'Rosenbrock (D=10): mean 5.30 +/- 0.38',
                ],
            )
            p = frame_root / f'{sid}.png'
            img.save(p)
            encode_static_segment(ffmpeg_exe, p, mp3_path, dur, seg_mp4)

        elif sid == '08_comparison':
            img = render_figure_scene(
                scene, idx, total_scenes,
                [FIG_DIR / 'comparison_4algo.png', FIG_DIR / 'runtime_scaling.png'],
            )
            p = frame_root / f'{sid}.png'
            img.save(p)
            encode_static_segment(ffmpeg_exe, p, mp3_path, dur, seg_mp4)

        elif sid == '09_parameters':
            img = render_figure_scene(
                scene, idx, total_scenes, [FIG_DIR / 'tlbo_parameters.png'],
                side_notes=[
                    'Key OFAT Takeaways',
                    '100% feasibility across all 9 settings on reference30.',
                    'population=60 achieved best mean F = 0.18199 +/- 0.00502.',
                    'Halved standard deviation vs default population=30.',
                    'Stochastic TF in {1,2} & 50% seeding balance speed & quality.',
                    'All outputs saved in results/milestone6/algo/.',
                ],
            )
            p = frame_root / f'{sid}.png'
            img.save(p)
            encode_static_segment(ffmpeg_exe, p, mp3_path, dur, seg_mp4)

        segment_paths.append(seg_mp4)

    # Concatenate all segments into final MP4
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    concat_file = work_dir / 'concat.txt'
    concat_file.write_text(
        '\n'.join(f"file '{p.resolve().as_posix()}'" for p in segment_paths),
        encoding='utf-8',
    )
    subprocess.run([
        ffmpeg_exe, '-y', '-f', 'concat', '-safe', '0',
        '-i', str(concat_file),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '21',
        '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart',
        str(OUT_MP4),
    ], check=True, capture_output=True)

    meta = dict(output=str(OUT_MP4), scenes=total_scenes, total_duration_seconds=round(total_duration, 2),
                size_bytes=OUT_MP4.stat().st_size)
    (work_dir / 'video_meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'Rendered {OUT_MP4} ({meta["total_duration_seconds"]}s, {meta["size_bytes"] / 1e6:.2f} MB)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--tts-only', action='store_true')
    parser.add_argument('--render-only', action='store_true')
    args = parser.parse_args()

    if args.tts_only:
        asyncio.run(synthesize_all_tts(args.work_dir / 'audio'))
    elif args.render_only:
        render_video(args.work_dir)
    else:
        asyncio.run(synthesize_all_tts(args.work_dir / 'audio'))
        render_video(args.work_dir)


if __name__ == '__main__':
    main()
