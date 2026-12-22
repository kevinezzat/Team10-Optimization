"""Classic continuous benchmark validation for Rao (2011/2012) Elitist TLBO.

Validates the core continuous Teacher-Learner-Elitism update equations against
known analytical global optima (f* = 0) on standard literature benchmarks
(Sphere, Rastrigin, Rosenbrock) using only the Python 3.10+ standard library.
"""

from dataclasses import dataclass
from math import cos, pi
from random import Random
from statistics import mean, stdev
from time import perf_counter


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    dim: int
    low: float
    high: float
    optimum: float
    evaluations: int


def sphere(x):
    return sum(v * v for v in x)


def rastrigin(x):
    return 10.0 * len(x) + sum(v * v - 10.0 * cos(2.0 * pi * v) for v in x)


def rosenbrock(x):
    return sum(100.0 * (b - a * a) ** 2 + (a - 1.0) ** 2 for a, b in zip(x, x[1:]))


BENCHMARKS = (
    (BenchmarkSpec('Sphere (D=10)', 10, -100.0, 100.0, 0.0, 10000), sphere),
    (BenchmarkSpec('Rastrigin (D=10)', 10, -5.12, 5.12, 0.0, 15000), rastrigin),
    (BenchmarkSpec('Rosenbrock (D=10)', 10, -30.0, 30.0, 0.0, 20000), rosenbrock),
)


def solve_continuous_tlbo(func, dim, low, high, population=30, evaluations=10000, elites=2, seed=0):
    """Run Elitist TLBO on a continuous box-constrained minimization benchmark."""
    rng = Random(seed)
    span = high - low

    def clamp(val):
        return low if val < low else (high if val > high else val)

    init_size = min(population, evaluations)
    pop = []
    best_val = float('inf')
    evals = 0

    for _ in range(init_size):
        vec = [low + span * rng.random() for _ in range(dim)]
        val = func(vec)
        evals += 1
        pop.append((vec, val))
        if val < best_val:
            best_val = val

    pop_size = len(pop)
    while evals < evaluations and pop_size >= 2:
        saved_elites = sorted(pop, key=lambda item: item[1])[:elites] if elites else []

        # Teacher Phase
        teacher_vec = min(pop, key=lambda item: item[1])[0]
        mean_vec = [sum(vec[d] for vec, _ in pop) / pop_size for d in range(dim)]
        for i in range(pop_size):
            if evals >= evaluations:
                break
            vec_i, val_i = pop[i]
            tf = rng.randint(1, 2)
            cand = [clamp(vec_i[d] + rng.random() * (teacher_vec[d] - tf * mean_vec[d])) for d in range(dim)]
            cand_val = func(cand)
            evals += 1
            if cand_val < val_i:
                pop[i] = (cand, cand_val)
                if cand_val < best_val:
                    best_val = cand_val

        if evals >= evaluations:
            break

        # Learner Phase
        for i in range(pop_size):
            if evals >= evaluations:
                break
            j = rng.randrange(pop_size - 1)
            if j >= i:
                j += 1
            vec_i, val_i = pop[i]
            vec_j, val_j = pop[j]
            if val_i < val_j:
                cand = [clamp(vec_i[d] + rng.random() * (vec_i[d] - vec_j[d])) for d in range(dim)]
            else:
                cand = [clamp(vec_i[d] + rng.random() * (vec_j[d] - vec_i[d])) for d in range(dim)]
            cand_val = func(cand)
            evals += 1
            if cand_val < val_i:
                pop[i] = (cand, cand_val)
                if cand_val < best_val:
                    best_val = cand_val

        if saved_elites:
            pop = sorted(pop + saved_elites, key=lambda item: item[1])[:pop_size]

    return best_val, evals


def run_continuous_benchmarks(seeds=5, population=30, elites=2):
    """Evaluate continuous TLBO across classic Rao (2011) benchmarks."""
    results = []
    for spec, func in BENCHMARKS:
        vals = []
        times = []
        for seed in range(seeds):
            t0 = perf_counter()
            best_val, _ = solve_continuous_tlbo(
                func, spec.dim, spec.low, spec.high,
                population=population, evaluations=spec.evaluations, elites=elites, seed=seed,
            )
            times.append(perf_counter() - t0)
            vals.append(best_val)
        results.append(dict(
            benchmark=spec.name,
            dim=spec.dim,
            bounds=f'[{spec.low:g}, {spec.high:g}]',
            evaluations=spec.evaluations,
            known_optimum=spec.optimum,
            runs=seeds,
            best_val=min(vals),
            mean_val=mean(vals),
            sd_val=stdev(vals) if len(vals) > 1 else 0.0,
            mean_seconds=mean(times),
        ))
    return results


if __name__ == '__main__':
    for row in run_continuous_benchmarks():
        print(f"{row['benchmark']:18s} | best={row['best_val']:.3e} | mean={row['mean_val']:.3e} "
              f"+/- {row['sd_val']:.3e} | {row['mean_seconds']:.2f}s")
