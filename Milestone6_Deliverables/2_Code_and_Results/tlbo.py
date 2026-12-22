"""Teaching-Learning-Based Optimization (TLBO) for Team 10's UAV-UGV routing model.

Implements Rao et al. (2011) TLBO with Rao & Patel (2012) elitism over a
continuous vector x in [0, 1]^(2n), coupled with a priority-order and
vehicle-preference minimum-distance insertion decoder with feasibility fallback.
Uses only the Python 3.10+ standard library and reuses the shared Problem and
evaluate() contract from aco.py so all four algorithms are scored identically.
"""

from dataclasses import dataclass
from math import isfinite
from random import Random

from aco import Problem, Solution, TOLERANCE, evaluate, resource_excess


@dataclass(frozen=True)
class TLBOConfig:
    """Hyperparameters for Elitist Hybrid TLBO under a fixed evaluation cap."""

    population: int = 30
    evaluations: int = 3000
    elites: int = 2
    seeded_fraction: float = 0.5
    teaching_factor: int | None = None

    def __post_init__(self):
        if type(self.population) is not int or self.population < 2:
            raise ValueError('population must be an integer >= 2')
        if type(self.evaluations) is not int or self.evaluations < 1:
            raise ValueError('evaluations must be a positive integer')
        if type(self.elites) is not int or not 0 <= self.elites < self.population:
            raise ValueError('elites must be an integer in [0, population - 1]')
        if not 0.0 <= self.seeded_fraction <= 1.0:
            raise ValueError('seeded_fraction must be in [0, 1]')
        if self.teaching_factor not in (None, 1, 2):
            raise ValueError('teaching_factor must be None (stochastic {1, 2}), 1, or 2')


@dataclass(frozen=True)
class TLBOResult:
    """Output container matching ACOResult for unified benchmarking."""

    best: Solution
    history: tuple
    evaluations: int


def _best_insertion(route, matrix, task):
    """Return (extra_distance, insert_index) minimizing detour length on route."""
    to_task = matrix[task]
    best_extra = float('inf')
    position = 0
    for idx in range(len(route) - 1):
        a, b = route[idx], route[idx + 1]
        extra = to_task[a] + to_task[b] - matrix[a][b]
        if extra < best_extra - 1e-10:
            best_extra = extra
            position = idx
    return best_extra, position


def _candidate_insertion(problem, k, route, matrix, task, cur_time, cur_energy, cur_load, makespan, battery_total):
    """Evaluate inserting task at its shortest-detour slot on vehicle k."""
    extra, pos = _best_insertion(route, matrix, task)
    dt = extra / problem.speed[k] + problem.service[task - 1]
    de = extra * problem.e_rate[k]
    new_time = cur_time + dt
    new_energy = cur_energy + de
    new_load = cur_load + problem.demand[task - 1]
    old_excess = resource_excess(problem, k, cur_time, cur_energy, cur_load)
    new_excess = resource_excess(problem, k, new_time, new_energy, new_load)
    delta_excess = max(0.0, new_excess - old_excess)
    time_inc = max(0.0, new_time - makespan) + 0.25 * dt
    delta_cost = 0.5 * (time_inc / problem.t_max + de / battery_total)
    return delta_excess, delta_cost, pos, new_time, new_energy, new_load


def decode_vector(problem, vector, allowed=None, distances=None):
    """Decode continuous vector x in [0, 1]^(2n) into complete vehicle routes.

    - x[0:n] determines task insertion priority within compatibility groups
      (more restricted tasks are inserted first so tight constraints are met).
    - x[n:2n] selects a preferred compatible vehicle for each task.
    - Each task is inserted at its minimum-distance position in the preferred
      vehicle; if that increases resource violation, a feasibility-preserving
      fallback selects the compatible vehicle with minimal violation increase.
    """
    n = problem.n
    if len(vector) != 2 * n:
        raise ValueError(f'expected vector of length {2 * n}, got {len(vector)}')
    if allowed is None:
        allowed = [()] + [tuple(k for k in range(problem.m) if problem.compatible(k, t))
                          for t in range(1, n + 1)]
    if distances is None:
        distances = [problem.distance(k) for k in range(problem.m)]

    tasks = list(range(1, n + 1))
    tasks.sort(key=lambda t: (len(allowed[t]), vector[t - 1], t))

    routes = [[0, 0] for _ in range(problem.m)]
    times = [0.0] * problem.m
    energies = [0.0] * problem.m
    loads = [0.0] * problem.m
    battery_total = sum(problem.battery)

    for task in tasks:
        compat = allowed[task]
        pref_key = min(max(vector[n + task - 1], 0.0), 1.0)
        pref_idx = min(int(pref_key * len(compat)), len(compat) - 1)
        pref_k = compat[pref_idx]
        makespan = max(times)

        pref_eval = _candidate_insertion(
            problem, pref_k, routes[pref_k], distances[pref_k], task,
            times[pref_k], energies[pref_k], loads[pref_k], makespan, battery_total,
        )
        chosen_k = pref_k
        chosen_eval = pref_eval

        if pref_eval[0] > TOLERANCE and len(compat) > 1:
            best_key = (pref_eval[0], pref_eval[1])
            for k in compat:
                if k == pref_k:
                    continue
                cand_eval = _candidate_insertion(
                    problem, k, routes[k], distances[k], task,
                    times[k], energies[k], loads[k], makespan, battery_total,
                )
                if cand_eval[0] < chosen_eval[0] - TOLERANCE or (
                    abs(cand_eval[0] - chosen_eval[0]) <= TOLERANCE and (cand_eval[0], cand_eval[1]) < best_key
                ):
                    chosen_k = k
                    chosen_eval = cand_eval
                    best_key = (cand_eval[0], cand_eval[1])

        _, _, pos, times[chosen_k], energies[chosen_k], loads[chosen_k] = chosen_eval
        routes[chosen_k].insert(pos + 1, task)

    return tuple(tuple(route[1:-1]) for route in routes)


def _seeded_learner(problem, rng, allowed, distances):
    """Build a randomized greedy-insertion solution and encode it in [0, 1]^(2n)."""
    n = problem.n
    tasks = list(range(1, n + 1))
    rng.shuffle(tasks)
    tasks.sort(key=lambda t: len(allowed[t]))

    routes = [[0, 0] for _ in range(problem.m)]
    times = [0.0] * problem.m
    energies = [0.0] * problem.m
    loads = [0.0] * problem.m
    battery_total = sum(problem.battery)

    vector = [0.0] * (2 * n)
    for rank, task in enumerate(tasks):
        compat = allowed[task]
        makespan = max(times)
        best_choice = None
        for idx, k in enumerate(compat):
            delta_excess, delta_cost, pos, new_t, new_e, new_l = _candidate_insertion(
                problem, k, routes[k], distances[k], task,
                times[k], energies[k], loads[k], makespan, battery_total,
            )
            noisy_cost = delta_cost * (0.85 + 0.30 * rng.random())
            score = (round(delta_excess, 9), noisy_cost)
            if best_choice is None or score < best_choice[0]:
                best_choice = (score, idx, k, pos, new_t, new_e, new_l)

        _, idx, k, pos, times[k], energies[k], loads[k] = best_choice
        routes[k].insert(pos + 1, task)
        vector[task - 1] = min(1.0, max(0.0, (rank + rng.random()) / n))
        vector[n + task - 1] = min(1.0, max(0.0, (idx + 0.1 + 0.8 * rng.random()) / len(compat)))

    return vector


def _clamp01(value):
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)


def solve_tlbo(problem, config=TLBOConfig(), seed=0):
    """Run Elitist Hybrid TLBO under a strict evaluation budget."""
    if not isfinite(problem.t_max) or problem.t_max <= 0 or min(problem.battery) <= 0:
        raise ValueError('TLBO requires a positive finite deadline and positive batteries')
    allowed = [()] + [tuple(k for k in range(problem.m) if problem.compatible(k, t))
                      for t in range(1, problem.n + 1)]
    if any(not vehicles for vehicles in allowed[1:]):
        raise ValueError('a task has no compatible vehicle')

    distances = [problem.distance(k) for k in range(problem.m)]
    dim = 2 * problem.n
    rng = Random(seed)

    def eval_vec(vec):
        routes = decode_vector(problem, vec, allowed, distances)
        return evaluate(problem, routes)

    init_size = min(config.population, config.evaluations)
    n_seeded = int(round(init_size * config.seeded_fraction))
    population = []
    best = None
    evals = 0
    history = []

    for idx in range(init_size):
        if idx < n_seeded:
            vec = _seeded_learner(problem, rng, allowed, distances)
        else:
            vec = [rng.random() for _ in range(dim)]
        sol = eval_vec(vec)
        evals += 1
        population.append((vec, sol))
        if best is None or sol.rank < best.rank:
            best = sol

    history.append((evals, best.objective if best.feasible else None, best.violation))

    pop_size = len(population)
    while evals < config.evaluations and pop_size >= 2:
        # Save elites before Teacher and Learner phases (Rao & Patel, 2012).
        elites = sorted(population, key=lambda item: item[1].rank)[:config.elites] if config.elites else []

        # --- Teacher Phase ---
        teacher_vec = min(population, key=lambda item: item[1].rank)[0]
        mean_vec = [sum(vec[d] for vec, _ in population) / pop_size for d in range(dim)]

        for i in range(pop_size):
            if evals >= config.evaluations:
                break
            vec_i, sol_i = population[i]
            tf = config.teaching_factor if config.teaching_factor is not None else rng.randint(1, 2)
            cand = [
                _clamp01(vec_i[d] + rng.random() * (teacher_vec[d] - tf * mean_vec[d]))
                for d in range(dim)
            ]
            cand_sol = eval_vec(cand)
            evals += 1
            if cand_sol.rank < sol_i.rank:
                population[i] = (cand, cand_sol)
                if cand_sol.rank < best.rank:
                    best = cand_sol

        history.append((evals, best.objective if best.feasible else None, best.violation))
        if evals >= config.evaluations:
            break

        # --- Learner Phase ---
        for i in range(pop_size):
            if evals >= config.evaluations:
                break
            j = rng.randrange(pop_size - 1)
            if j >= i:
                j += 1
            vec_i, sol_i = population[i]
            vec_j, sol_j = population[j]
            if sol_i.rank < sol_j.rank:
                cand = [
                    _clamp01(vec_i[d] + rng.random() * (vec_i[d] - vec_j[d]))
                    for d in range(dim)
                ]
            else:
                cand = [
                    _clamp01(vec_i[d] + rng.random() * (vec_j[d] - vec_i[d]))
                    for d in range(dim)
                ]
            cand_sol = eval_vec(cand)
            evals += 1
            if cand_sol.rank < sol_i.rank:
                population[i] = (cand, cand_sol)
                if cand_sol.rank < best.rank:
                    best = cand_sol

        # --- Elitism Replacement (zero extra evaluations) ---
        if elites:
            combined = sorted(population + elites, key=lambda item: item[1].rank)
            population = combined[:pop_size]

        history.append((evals, best.objective if best.feasible else None, best.violation))

    return TLBOResult(best, tuple(history), evals)
