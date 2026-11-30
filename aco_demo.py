"""Standalone ant colony optimization demo for the four-city square TSP."""

import argparse
from dataclasses import dataclass
from itertools import permutations
from math import dist
from random import Random


CITIES = ((0, 0), (1, 0), (1, 1), (0, 1))
DISTANCES = tuple(tuple(dist(a, b) for b in CITIES) for a in CITIES)
START = 0
OTHER_CITIES = tuple(range(1, len(CITIES)))
ALPHA = 1.0
BETA = 2.0
EVAPORATION = 0.3


@dataclass(frozen=True)
class ACOResult:
    tour: tuple[int, ...]
    cost: float
    history: tuple[float, ...]


def tour_length(tour: tuple[int, ...]) -> float:
    """Measure the given path, including its explicit return edge."""
    return sum(DISTANCES[a][b] for a, b in zip(tour, tour[1:]))


def exact_optimum() -> tuple[tuple[int, ...], float]:
    """Enumerate every visit order after fixing city 0 as the start."""
    tours = ((START, *order, START) for order in permutations(OTHER_CITIES))
    tour = min(tours, key=tour_length)
    return tour, tour_length(tour)


def sample_tour(pheromone: list[list[float]], rng: Random) -> tuple[int, ...]:
    """Choose only among unvisited cities, then return to the starting city."""
    tour = [START]
    unvisited = list(OTHER_CITIES)
    while unvisited:
        current = tour[-1]
        weights = [
            pheromone[current][city] ** ALPHA / DISTANCES[current][city] ** BETA
            for city in unvisited
        ]
        next_city = rng.choices(unvisited, weights=weights, k=1)[0]
        tour.append(next_city)
        unvisited.remove(next_city)
    tour.append(START)
    return tuple(tour)


def update_pheromone(
    pheromone: list[list[float]], colony: list[tuple[tuple[int, ...], float]]
) -> None:
    """Evaporate every edge, then reinforce both directions used by each ant."""
    for city in range(len(CITIES)):
        for neighbor in range(len(CITIES)):
            pheromone[city][neighbor] *= 1.0 - EVAPORATION

    for tour, cost in colony:
        deposit = 1.0 / cost
        for a, b in zip(tour, tour[1:]):
            pheromone[a][b] += deposit
            pheromone[b][a] += deposit


def solve_aco(seed: int = 0, ants: int = 8, iterations: int = 20) -> ACOResult:
    """Run a seeded colony and record the best cost after each iteration."""
    if ants < 1 or iterations < 1:
        raise ValueError("ants and iterations must be positive")

    rng = Random(seed)
    pheromone = [[float(a != b) for b in range(len(CITIES))] for a in range(len(CITIES))]
    best_tour = ()
    best_cost = float("inf")
    history = []

    for _ in range(iterations):
        colony = []
        for _ in range(ants):
            tour = sample_tour(pheromone, rng)
            cost = tour_length(tour)
            colony.append((tour, cost))
            if cost < best_cost:
                best_tour, best_cost = tour, cost
        update_pheromone(pheromone, colony)
        history.append(best_cost)

    return ACOResult(best_tour, best_cost, tuple(history))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ants", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    try:
        result = solve_aco(args.seed, args.ants, args.iterations)
    except ValueError as exc:
        parser.error(str(exc))

    exact_tour, exact_cost = exact_optimum()
    gap = 100 * (result.cost - exact_cost) / exact_cost
    print(f"Seed {args.seed} | Ants {args.ants} | Iterations {args.iterations}")
    print(f"ACO tour: {' -> '.join(map(str, result.tour))} (length {result.cost:.6f})")
    print(f"Exact tour: {' -> '.join(map(str, exact_tour))} (length {exact_cost:.6f})")
    print(f"Optimality gap: {gap:.2f}%")
    print("Best-so-far history:", ", ".join(f"{cost:.6f}" for cost in result.history))


if __name__ == "__main__":
    main()
