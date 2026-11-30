"""Ant colony optimization for Team 10's heterogeneous routing model."""

from dataclasses import dataclass
from itertools import permutations
from math import isfinite, sqrt
from random import Random


TOLERANCE = 1e-9


@dataclass(frozen=True)
class Problem:
    """Fields use the same units and indexing as the saved Milestone 4 cases."""

    n: int
    coords: list
    demand: list
    service: list
    ttype: list
    m_g: int
    m_a: int
    speed: list
    payload: list
    e_rate: list
    battery: list
    t_max: float
    D_ugv: list
    D_uav: list

    @property
    def m(self):
        return self.m_g + self.m_a

    def distance(self, vehicle):
        return self.D_ugv if vehicle < self.m_g else self.D_uav

    def compatible(self, vehicle, task):
        return self.ttype[task - 1] in (0, 1 if vehicle < self.m_g else 2)


@dataclass(frozen=True)
class Metrics:
    distance: float
    time: float
    energy: float
    load: float


@dataclass(frozen=True)
class Solution:
    routes: tuple
    vehicle_metrics: tuple
    makespan: float
    energy: float
    violation: float
    objective: float

    @property
    def feasible(self):
        return self.violation <= TOLERANCE

    @property
    def rank(self):
        return (0.0 if self.feasible else self.violation, self.objective)


def resource_excess(problem, vehicle, time, energy, load):
    return (max(0.0, load / problem.payload[vehicle] - 1)
            + max(0.0, energy / problem.battery[vehicle] - 1)
            + max(0.0, time / problem.t_max - 1))


def route_metrics(problem, vehicle, route):
    distance = problem.distance(vehicle)
    closed = (0, *route, 0)
    length = sum(distance[a][b] for a, b in zip(closed, closed[1:]))
    return Metrics(length,
                   length / problem.speed[vehicle] + sum(problem.service[t - 1] for t in route),
                   length * problem.e_rate[vehicle],
                   sum(problem.demand[t - 1] for t in route))


def evaluate(problem, routes):
    """Evaluate a complete assignment against the original four constraints."""
    routes = tuple(tuple(route) for route in routes)
    if len(routes) != problem.m or sorted(t for route in routes for t in route) != list(range(1, problem.n + 1)):
        raise ValueError('expected one route per vehicle and each task exactly once')
    metrics = tuple(route_metrics(problem, k, route) for k, route in enumerate(routes))
    makespan = max(entry.time for entry in metrics)
    energy = sum(entry.energy for entry in metrics)
    violation = sum(not problem.compatible(k, t) for k, route in enumerate(routes) for t in route) / problem.n
    violation += sum(resource_excess(problem, k, r.time, r.energy, r.load) for k, r in enumerate(metrics))
    objective = 0.5 * (makespan / problem.t_max + energy / sum(problem.battery))
    return Solution(routes, metrics, makespan, energy, violation, objective)


@dataclass(frozen=True)
class ACOConfig:
    ants: int = 20
    evaluations: int = 3000
    alpha: float = 1.0
    beta: float = 3.0
    evaporation: float = 0.2

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in (self.ants, self.evaluations)):
            raise ValueError('ants and evaluations must be positive integers')
        if not 0 <= self.alpha <= 10 or not 0 <= self.beta <= 10:
            raise ValueError('alpha and beta must be in [0, 10]')
        if not 0 < self.evaporation <= 1:
            raise ValueError('evaporation must be in (0, 1]')


@dataclass(frozen=True)
class ACOResult:
    best: Solution
    history: tuple
    evaluations: int


def construct(problem, config, rng, allowed, trails, scale, initial_trail):
    """Insert more restricted tasks first and sample a compatible vehicle."""
    tasks = list(range(1, problem.n + 1))
    rng.shuffle(tasks)
    tasks.sort(key=lambda task: len(allowed[task]))
    routes = [[0, 0] for _ in range(problem.m)]
    times, energies, loads = ([0.0] * problem.m for _ in range(3))
    battery_total = sum(problem.battery)
    distances = [problem.distance(k) for k in range(problem.m)]
    for task in tasks:
        candidates = []
        makespan = max(times)
        for k in allowed[task]:
            route, matrix = routes[k], distances[k]
            # A minimum-distance insertion minimizes all resource increments
            # on this vehicle. Seeded tie-breaking gives either orientation a chance.
            to_task = matrix[task]
            start = rng.randrange(len(route) - 1)
            best_extra, position = float('inf'), 0
            for offset in range(len(route) - 1):
                index = (start + offset) % (len(route) - 1)
                a, b = route[index], route[index + 1]
                extra = to_task[a] + to_task[b] - matrix[a][b]
                if extra < best_extra - 1e-10:
                    best_extra, position = extra, index
            dt = best_extra / problem.speed[k] + problem.service[task - 1]
            de = best_extra * problem.e_rate[k]
            time = times[k] + dt
            energy = energies[k] + de
            load = loads[k] + problem.demand[task - 1]
            excess = resource_excess(problem, k, time, energy, load)
            old_excess = resource_excess(problem, k, times[k], energies[k], loads[k])
            a, b = route[position:position + 2]
            trail = sqrt(max(0.05, trails[k].get((a, task), initial_trail) * scale)
                         * max(0.05, trails[k].get((task, b), initial_trail) * scale))
            # The second time term gives preference among moves that would
            # leave the current makespan unchanged.
            time_increment = max(0.0, time - makespan) + 0.25 * dt
            heuristic = 0.002 + 0.5 * (time_increment / problem.t_max + de / battery_total)
            weight = trail ** config.alpha / heuristic ** config.beta
            candidates.append((max(0.0, excess - old_excess), weight, k, position, time, energy, load))
        min_excess = min(item[0] for item in candidates)
        choices = [item for item in candidates if item[0] <= min_excess + TOLERANCE]
        _, _, k, position, times[k], energies[k], loads[k] = rng.choices(
            choices, weights=[item[1] for item in choices], k=1)[0]
        routes[k].insert(position + 1, task)
    return [route[1:-1] for route in routes]


def solve_aco(problem, config=ACOConfig(), seed=0):
    """Run bounded batches of ants and reinforce the best ant in each batch."""
    if not isfinite(problem.t_max) or problem.t_max <= 0 or min(problem.battery) <= 0:
        raise ValueError('ACO requires a positive finite deadline and positive batteries')
    allowed = [()] + [tuple(k for k in range(problem.m) if problem.compatible(k, task))
                      for task in range(1, problem.n + 1)]
    if any(not vehicles for vehicles in allowed[1:]):
        raise ValueError('a task has no compatible vehicle')

    rng = Random(seed)
    trails = [{} for _ in range(problem.m)]
    scale = 1.0
    initial_trail = 1.0
    history = []
    best = None
    for start in range(0, config.evaluations, config.ants):
        count = min(start + config.ants, config.evaluations)
        winner = min((evaluate(problem, construct(problem, config, rng, allowed, trails, scale, initial_trail))
                      for _ in range(start, count)), key=lambda solution: solution.rank)
        if best is None or winner.rank < best.rank:
            best = winner
        history.append((count, best.objective if best.feasible else None, best.violation))

        # A shared scale evaporates all stored and unseen edges. Rebase before
        # the scale gets too small to represent the next deposit accurately.
        scale *= 1 - config.evaporation
        if scale < 1e-8:
            trails = [{edge: value * scale for edge, value in table.items()} for table in trails]
            initial_trail *= scale
            scale = 1.0
        deposit = 1 / (1 + winner.objective + 10 * winner.violation)
        for table, route in zip(trails, winner.routes):
            if route:
                closed = (0, *route, 0)
                edges = {tuple(sorted(edge)) for edge in zip(closed, closed[1:])}
                for a, b in edges:
                    value = min(5.0, max(0.05, table.get((a, b), initial_trail) * scale) + deposit) / scale
                    table[a, b] = table[b, a] = value
    return ACOResult(best, tuple(history), config.evaluations)


def exact_optimum(problem):
    """Enumerate shortest subset tours and disjoint assignments for small cases."""
    if not 1 <= problem.n <= 8:
        raise ValueError('exact enumeration supports one to eight tasks')
    tables = []
    for k in range(problem.m):
        table = {0: ()}
        for mask in range(1, 1 << problem.n):
            tasks = tuple(i + 1 for i in range(problem.n) if mask & (1 << i))
            if all(problem.compatible(k, task) for task in tasks):
                route = min(permutations(tasks), key=lambda order: route_metrics(problem, k, order).distance)
                metrics = route_metrics(problem, k, route)
                if resource_excess(problem, k, metrics.time, metrics.energy, metrics.load) <= TOLERANCE:
                    table[mask] = route
        tables.append(table)

    def partitions(k, remaining):
        if k == problem.m:
            if remaining == 0:
                yield ()
            return
        for mask, route in tables[k].items():
            if mask & remaining == mask:
                for rest in partitions(k + 1, remaining ^ mask):
                    yield (route, *rest)

    candidates = (evaluate(problem, routes) for routes in partitions(0, (1 << problem.n) - 1))
    return min((item for item in candidates if item.feasible), key=lambda item: item.objective, default=None)
