"""Linear-Feature Q-Learning (Reinforcement Learning) for Team 10's UAV-UGV problem.

Implements an offline-trained, size-invariant TD(0) linear Q-learning policy in
pure Python 3.10+ stdlib (zero external ML toolboxes). The learned 8-feature
weight vector generalizes zero-shot to unseen benchmark instances of any size
and fleet mix, evaluated with the exact shared aco.evaluate() contract.
"""

from dataclasses import dataclass
from math import hypot, sqrt
from random import Random

from aco import Problem, Solution, TOLERANCE, evaluate, resource_excess


FEATURE_NAMES = (
    'remaining_frac',
    'delta_makespan_norm',
    'delta_time_norm',
    'delta_energy_norm',
    'battery_risk',
    'payload_risk',
    'delta_violation',
    'is_uav',
)


@dataclass(frozen=True)
class QLearningConfig:
    """Hyperparameters for offline TD(0) linear-feature Q-learning."""

    episodes: int = 100
    alpha: float = 0.08
    alpha_decay: float = 0.99
    gamma: float = 0.5
    epsilon_start: float = 0.35
    epsilon_end: float = 0.02
    violation_penalty: float = 8.0

    def __post_init__(self):
        if type(self.episodes) is not int or self.episodes < 1:
            raise ValueError('episodes must be a positive integer')
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError('alpha must be in (0, 1]')
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError('gamma must be in [0, 1]')


@dataclass(frozen=True)
class TrainedQPolicy:
    """Learned linear Q-function weights and training episode history."""

    weights: tuple
    train_history: tuple  # tuple of (episode, mean_objective, feasible_rate)
    episodes: int
    seed: int


def generate_synthetic_training_problem(n, m_g, m_a, seed, battery_scale=1.0, restricted_frac=0.35):
    """Create a synthetic UAV-UGV training instance (disjoint from the 8 benchmark cases)."""
    rng = Random(seed)
    area = 1000.0 + 15.0 * n
    coords = [[area / 2.0, area / 2.0]] + [
        [rng.uniform(0.0, area), rng.uniform(0.0, area)] for _ in range(n)
    ]
    demand = [rng.uniform(2.0, 10.0) for _ in range(n)]
    service = [rng.uniform(15.0, 45.0) for _ in range(n)]
    ttype = []
    for _ in range(n):
        r = rng.random()
        if r < restricted_frac * 0.5:
            ttype.append(1)  # UGV-only
        elif r < restricted_frac:
            ttype.append(2)  # UAV-only
        else:
            ttype.append(0)  # Either

    speed = [6.0] * m_g + [16.0] * m_a
    payload = [max(45.0, 1.8 * sum(demand) / max(1, m_g))] * m_g + [
        max(15.0, 0.9 * sum(demand) / max(1, m_a))
    ] * m_a
    e_rate = [0.08] * m_g + [0.045] * m_a
    battery = [900.0] * m_g + [260.0 * battery_scale] * m_a
    t_max = max(1400.0, 28.0 * n + 600.0)

    size = n + 1
    d_uav = [[0.0] * size for _ in range(size)]
    d_ugv = [[0.0] * size for _ in range(size)]
    for i in range(size):
        xi, yi = coords[i]
        for j in range(i + 1, size):
            dist = hypot(xi - coords[j][0], yi - coords[j][1])
            d_uav[i][j] = d_uav[j][i] = dist
            d_ugv[i][j] = d_ugv[j][i] = 1.2 * dist

    return Problem(
        n=n, coords=coords, demand=demand, service=service, ttype=ttype,
        m_g=m_g, m_a=m_a, speed=speed, payload=payload, e_rate=e_rate,
        battery=battery, t_max=t_max, D_ugv=d_ugv, D_uav=d_uav,
    )


def default_training_suite(base_seed=1000):
    """Build a diverse 6-instance synthetic training set (never touching benchmark cases)."""
    return (
        generate_synthetic_training_problem(12, 2, 2, base_seed + 1, battery_scale=1.0, restricted_frac=0.30),
        generate_synthetic_training_problem(20, 2, 3, base_seed + 2, battery_scale=1.0, restricted_frac=0.35),
        generate_synthetic_training_problem(25, 2, 3, base_seed + 3, battery_scale=0.30, restricted_frac=0.35),
        generate_synthetic_training_problem(30, 3, 3, base_seed + 4, battery_scale=1.0, restricted_frac=0.50),
        generate_synthetic_training_problem(35, 3, 4, base_seed + 5, battery_scale=0.22, restricted_frac=0.40),
        generate_synthetic_training_problem(40, 3, 4, base_seed + 6, battery_scale=1.0, restricted_frac=0.60),
    )


def _best_insertion(route, matrix, task):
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


def _action_features(problem, k, route, matrix, task, times, energies, loads, makespan, battery_total, rem_frac):
    """Compute normalized state-action features phi(s, k) and immediate step reward."""
    extra, pos = _best_insertion(route, matrix, task)
    dt = extra / problem.speed[k] + problem.service[task - 1]
    de = extra * problem.e_rate[k]
    new_t = times[k] + dt
    new_e = energies[k] + de
    new_l = loads[k] + problem.demand[task - 1]
    old_ex = resource_excess(problem, k, times[k], energies[k], loads[k])
    new_ex = resource_excess(problem, k, new_t, new_e, new_l)
    delta_ex = max(0.0, new_ex - old_ex)
    delta_ms = max(0.0, new_t - makespan)

    feats = (
        rem_frac,
        min(2.0, delta_ms / problem.t_max),
        min(2.0, dt / problem.t_max),
        min(2.0, de / battery_total),
        min(2.0, max(0.0, new_e / problem.battery[k] - 0.65)),
        min(2.0, max(0.0, new_l / problem.payload[k] - 0.65)),
        min(4.0, delta_ex),
        1.0 if k >= problem.m_g else 0.0,
    )
    step_cost = 0.5 * (delta_ms / problem.t_max + de / battery_total)
    return feats, step_cost, delta_ex, pos, new_t, new_e, new_l


def _dot(weights, feats):
    return sum(w * f for w, f in zip(weights, feats))


def _prepare_problem(problem):
    allowed = [()] + [tuple(k for k in range(problem.m) if problem.compatible(k, t))
                      for t in range(1, problem.n + 1)]
    if any(not vehicles for vehicles in allowed[1:]):
        raise ValueError('a task has no compatible vehicle')
    distances = [problem.distance(k) for k in range(problem.m)]
    return allowed, distances


def train_qlearning(training_problems=None, config=QLearningConfig(), seed=0):
    """Train a size-invariant linear Q-learning policy via TD(0) updates."""
    if training_problems is None:
        training_problems = default_training_suite(base_seed=1000 + 100 * seed)
    prepared = [(p, *_prepare_problem(p)) for p in training_problems]
    rng = Random(seed)

    # Small random initialization around zero
    weights = [rng.uniform(-0.05, 0.05) for _ in range(len(FEATURE_NAMES))]
    history = []
    alpha = config.alpha

    for ep in range(1, config.episodes + 1):
        frac = (ep - 1) / max(1, config.episodes - 1)
        epsilon = config.epsilon_start + frac * (config.epsilon_end - config.epsilon_start)

        ep_objs = []
        ep_feas = 0
        order = list(range(len(prepared)))
        rng.shuffle(order)

        for p_idx in order:
            problem, allowed, distances = prepared[p_idx]
            tasks = list(range(1, problem.n + 1))
            rng.shuffle(tasks)
            tasks.sort(key=lambda t: len(allowed[t]))

            routes = [[0, 0] for _ in range(problem.m)]
            times = [0.0] * problem.m
            energies = [0.0] * problem.m
            loads = [0.0] * problem.m
            battery_total = sum(problem.battery)

            for step_i, task in enumerate(tasks):
                compat = allowed[task]
                makespan = max(times)
                rem_frac = (problem.n - step_i) / problem.n
                candidates = []
                for k in compat:
                    feats, step_cost, delta_ex, pos, new_t, new_e, new_l = _action_features(
                        problem, k, routes[k], distances[k], task,
                        times, energies, loads, makespan, battery_total, rem_frac,
                    )
                    q_val = _dot(weights, feats)
                    candidates.append((q_val, k, feats, step_cost, delta_ex, pos, new_t, new_e, new_l))

                if rng.random() < epsilon:
                    chosen = rng.choice(candidates)
                else:
                    chosen = max(candidates, key=lambda item: item[0])

                q_cur, k, feats, step_cost, delta_ex, pos, new_t, new_e, new_l = chosen
                reward = -(step_cost + config.violation_penalty * delta_ex)

                # Apply transition
                routes[k].insert(pos + 1, task)
                times[k], energies[k], loads[k] = new_t, new_e, new_l

                # Bootstrap next state max Q
                if step_i + 1 < len(tasks):
                    next_task = tasks[step_i + 1]
                    next_ms = max(times)
                    next_rem = (problem.n - step_i - 1) / problem.n
                    next_q = max(
                        _dot(
                            weights,
                            _action_features(
                                problem, nk, routes[nk], distances[nk], next_task,
                                times, energies, loads, next_ms, battery_total, next_rem,
                            )[0],
                        )
                        for nk in allowed[next_task]
                    )
                else:
                    next_q = 0.0

                td_error = reward + config.gamma * next_q - q_cur
                clipped = max(-1.0, min(1.0, td_error))
                for d in range(len(weights)):
                    weights[d] = max(-15.0, min(15.0, weights[d] + alpha * clipped * feats[d]))

            sol = evaluate(problem, [r[1:-1] for r in routes])
            if sol.feasible:
                ep_feas += 1
                ep_objs.append(sol.objective)

        alpha *= config.alpha_decay
        mean_obj = sum(ep_objs) / len(ep_objs) if ep_objs else None
        history.append((ep, mean_obj, ep_feas / len(prepared)))

    return TrainedQPolicy(tuple(weights), tuple(history), config.episodes, seed)


def rollout_qpolicy(problem, policy, seed=0, rollouts=1):
    """Run zero-shot greedy policy rollout(s) on an unseen UAV-UGV instance.

    With rollouts=1 (pure deterministic greedy inference, O(n * m)), tasks are
    ordered by compatibility tightness then descending demand. With rollouts>1,
    random tie-breaking across task orderings returns the best feasible rollout.
    """
    allowed, distances = _prepare_problem(problem)
    rng = Random(seed)
    weights = policy.weights
    battery_total = sum(problem.battery)
    best = None

    for r_idx in range(rollouts):
        tasks = list(range(1, problem.n + 1))
        if r_idx == 0:
            tasks.sort(key=lambda t: (len(allowed[t]), -problem.demand[t - 1], t))
        else:
            rng.shuffle(tasks)
            tasks.sort(key=lambda t: len(allowed[t]))

        routes = [[0, 0] for _ in range(problem.m)]
        times = [0.0] * problem.m
        energies = [0.0] * problem.m
        loads = [0.0] * problem.m

        for step_i, task in enumerate(tasks):
            compat = allowed[task]
            makespan = max(times)
            rem_frac = (problem.n - step_i) / problem.n
            candidates = []
            for k in compat:
                feats, _, delta_ex, pos, new_t, new_e, new_l = _action_features(
                    problem, k, routes[k], distances[k], task,
                    times, energies, loads, makespan, battery_total, rem_frac,
                )
                q_val = _dot(weights, feats)
                candidates.append((delta_ex, q_val, k, pos, new_t, new_e, new_l))
            # Safe RL action masking: select highest-Q action among minimal-violation candidates
            min_ex = min(item[0] for item in candidates)
            safe = [item for item in candidates if item[0] <= min_ex + TOLERANCE]
            _, _, k, pos, times[k], energies[k], loads[k] = max(safe, key=lambda item: item[1])
            routes[k].insert(pos + 1, task)

        sol = evaluate(problem, [r[1:-1] for r in routes])
        if best is None or sol.rank < best.rank:
            best = sol

    return best


def confidence_interval_95(samples):
    """Return (mean, half_width_95) using Student-t critical value for small n."""
    n = len(samples)
    if n == 0:
        return None, None
    mu = sum(samples) / n
    if n == 1:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in samples) / (n - 1)
    sd = sqrt(var)
    # Two-tailed t_{0.975, df=n-1} lookup for small sample sizes, 1.96 otherwise
    t_table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
    t_crit = t_table.get(n - 1, 1.96)
    return mu, t_crit * sd / sqrt(n)
