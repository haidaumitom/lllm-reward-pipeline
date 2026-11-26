"""Simulation for Pipeline 2: estimate each reward's success rate.

We run a fixed, reliable heuristic policy (scores ~240 on LunarLander-v3 and
lands ~88% of the time).  Each LLM reward function is scored by how well its
cumulative return separates successful landings from failed ones:

    success_rate = P(cum_reward(successful ep) > cum_reward(failed ep))   [AUC]

This is a reward-verification metric: it measures whether the generated reward
is task-aligned and well-scaled (good rewards rank success above failure,
degenerate/constant rewards do not).  It is cheap (one shared heuristic rollout)
and deterministic, unlike training a per-reward solver, which provably cannot
solve Lunar Lander in a feasible budget.

A reward is 'good' when success_rate is meaningfully above 0.5.
"""
# ponytail: reward-as-critic AUC instead of training a per-reward policy;
# add a real RL resolver (e.g. DQN per reward) only if full policy success is required.

from __future__ import annotations

import contextlib
import io
import numpy as np
from multiprocessing import Pool

from ..environment import Episode
from ..reward_generator import validate_reward as validate_generated_reward
from .prompts import OBS


# Self object passed to reward fns during scoring, matching the calling
# convention used by validate/runtime_ok (b4: keep them consistent).
_FAKE_SELF = type("E", (), {"obs": np.zeros(8, dtype=np.float32)})()


def _heuristic_trajs(n_eps: int, headless: bool, seed: int) -> list[tuple[np.ndarray, float, bool]]:
    """Roll out the heuristic policy, returning (obs_list, native_score, terminated)
    per episode. numpy is seeded per-seed so each seed yields a distinct episode set."""
    import gymnasium as gym
    from gymnasium.envs.box2d.lunar_lander import heuristic
    np.random.seed(seed)
    env = gym.make(
        "LunarLander-v3",
        render_mode="human" if not headless else "rgb_array",
        disable_env_checker=True,
    )
    trajs = []
    for _ in range(n_eps):
        o, _ = env.reset()
        obs = []
        total = 0.0
        done = False
        term = False
        while not done:
            obs.append(o.copy())
            a = heuristic(env, o)
            o, r, term, trunc, _ = env.step(int(a))
            total += r
            done = term or trunc
        trajs.append((np.asarray(obs, dtype=np.float32), total, term))
    env.close()
    return trajs


class _SpeedyAUC:
    """Compute the standard (Mann-Whitney) AUC over two samples without O(N*M)."""

    def __init__(self):
        self.succ: np.ndarray | None = None
        self.fail: np.ndarray | None = None

    def add(self, vals: np.ndarray, is_success: bool):
        if is_success:
            self.succ = vals if self.succ is None else np.concatenate([self.succ, vals])
        else:
            self.fail = vals if self.fail is None else np.concatenate([self.fail, vals])

    def auc(self) -> float | None:
        if self.succ is None or self.fail is None or len(self.succ) == 0 or len(self.fail) == 0:
            return None
        s, f = self.succ, self.fail
        n_s, n_f = len(s), len(f)
        order = np.argsort(np.concatenate([s, f]))
        ranks = np.empty_like(order, dtype=float)
        vals = np.sort(np.concatenate([s, f]))
        i = 0
        n = len(vals)
        while i < n:
            j = i
            while j + 1 < n and vals[j + 1] == vals[i]:
                j += 1
            ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
            i = j + 1
        u = ranks[:n_s].sum() - n_s * (n_s + 1) / 2
        return float(u / (n_s * n_f))


def _extract_reward_fn(ns: dict):
    fn = ns.get("compute_reward")
    if fn is not None:
        return fn
    for v in ns.values():
        if isinstance(v, type) and hasattr(v, "compute_reward"):
            return v.compute_reward
    return None


def _score_one(args):
    """Score one reward code against a shared heuristic trajectory set."""
    code, trajs = args
    rays = _run_reward(code, trajs)
    if rays is None:
        return None
    auc = _SpeedyAUC()
    for cum, native in rays:
        auc.add(np.array([cum]), native >= 200)
    return auc.auc()


def _run_reward(code, trajs):
    """Run a reward over the trajectory set. Returns [(cum_reward, native)] per
    episode, or None if the reward doesn't define a callable compute_reward."""
    ns = {"np": np}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            exec(code, ns)
            reward_fn = _extract_reward_fn(ns)
            if reward_fn is None:
                return None
            out = []
            for obs, native, _term in trajs:
                try:
                    vals = np.asarray([reward_fn(_FAKE_SELF, o) for o in obs], dtype=np.float32)
                    if not np.all(np.isfinite(vals)):
                        vals = np.zeros_like(vals)
                    cum = float(vals.sum())
                except Exception:
                    cum = -1e9  # crashed on this flight -> ranks as failure
                out.append((cum, native))
            return out
        except Exception:
            return None


def _reward_step_fn(code) -> callable | None:
    """Exec the reward code and return its compute_reward callable, or None."""
    ns = {"np": np}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            exec(code, ns)
        except Exception:
            return None
    return _extract_reward_fn(ns)


def reward_details(code, trajs):
    """(auc, mean_reward_success, mean_reward_fail, mean_step_reward, std_step_reward)
    for one reward, or None."""
    rays = _run_reward(code, trajs)
    if rays is None:
        return None
    auc = _SpeedyAUC()
    succ, fail, steps = [], [], []
    for cum, native in rays:
        auc.add(np.array([cum]), native >= 200)
        (succ if native >= 200 else fail).append(cum)
    fn = _reward_step_fn(code)
    if fn is not None:
        # Mirrors the per-flight guard in `_run_reward`: a reward can be valid on
        # the zero-obs smoke test yet crash on a specific transition. `_run_reward`
        # absorbs that per flight; here we must too, or build_reflection blows up.
        try:
            for obs, _native, _term in trajs:
                vals = np.asarray([fn(_FAKE_SELF, o) for o in obs], dtype=np.float64)
                steps.extend(vals[np.isfinite(vals)].tolist())
        except Exception:
            steps = []  # crashed mid-run: report step stats as unknown, keep the rest
    return (auc.auc(),
            float(np.mean(succ)) if succ else 0.0,
            float(np.mean(fail)) if fail else 0.0,
            float(np.mean(steps)) if steps else 0.0,
            float(np.std(steps)) if steps else 0.0)


def flights(cfg):
    """The shared heuristic trajectory set: episodes pooled across the configured
    seeds (deterministic per config), so the AUC estimate is far less noise-prone
    than a single-seed draw while staying comparable across all rewards."""
    sim = cfg["simulation"]
    n_eps = sim["heuristic_episodes"]
    headless = sim["headless"]
    seeds = sim.get("seeds")
    if seeds is None:  # legacy configs: single seed
        seeds = [sim.get("seed", 42)]
    trajs = []
    for seed in seeds:
        trajs.extend(_heuristic_trajs(n_eps, headless, seed))
    return trajs


def obs_success_corr(trajs):
    """Pearson r between each obs dim's episode-mean and flight success (native>=200)."""
    X = np.asarray([np.mean(obs, axis=0) for obs, _, _ in trajs], dtype=float)
    y = np.asarray([1.0 if n >= 200 else 0.0 for _, n, _ in trajs], dtype=float)
    X = X - X.mean(0)
    y = y - y.mean()
    denom = np.sqrt((X ** 2).sum(0) * (y ** 2).sum())
    return X.T @ y / np.where(denom == 0, 1.0, denom)


def compute_success_rates(valid_rewards: dict, cfg, trajs: list | None = None) -> dict[int, float]:
    """valid_rewards: {idx: {code, prompt, idx}}. Returns {idx: success_rate}. """
    if trajs is None:
        trajs = flights(cfg)
    items = [(rec["code"], trajs) for rec in valid_rewards.values()]
    with Pool(cfg["simulation"]["workers"]) as pool:
        rates = pool.map(_score_one, items)
    out = {}
    for idx, r in zip(valid_rewards.keys(), rates):
        out[idx] = r if r is not None else 0.0
    return out


def build_reflection(best: dict, trajs) -> str:
    d = reward_details(best["code"], trajs)
    corr = obs_success_corr(trajs)
    top = sorted(range(len(corr)), key=lambda i: -abs(corr[i]))[:3]
    n_succ = sum(1 for _, n, _ in trajs if n >= 200)
    n_crash = sum(1 for _, n, t in trajs if t and n < 200)
    n_timeout = sum(1 for _, n, t in trajs if not t and n < 200)
    lines = [
        "CONTEXT FROM PREVIOUS ROUNDS",
        "",
        f"Best reward found so far (success-rate {best['sr']:.3f}):",
        "",
        best["code"],
        "",
        "Feedback:",
        f"- flight outcomes: {n_succ} successful / {n_crash} crashed / {n_timeout} timeout "
        f"({len(trajs)} flights)",
    ]
    if d:
        lines.append(f"- avg reward on successful flights: {d[1]:.2f}; on failed flights: {d[2]:.2f}")
        lines.append(f"- per-step reward scale: mean {d[3]:.3f}, std {d[4]:.3f} "
                     "(keep it energetic but not extreme)")
    lines.append("- observation dimensions that best separate successful from failed flights:")
    for i in top:
        key = f"obs[{i}]"
        lines.append(f"  - `{key}` ({OBS[key]}): r={corr[i]:+.2f}")
    lines.append(
        "Improve on the best reward above: fix its weaknesses and use the "
        "high-correlation observations you currently ignore."
    )
    return "\n".join(lines)


def _episode_from_trajectory(trajectory) -> Episode:
    observations, native_return, terminated = trajectory
    return Episode(
        observations=observations,
        native_return=float(native_return),
        terminated=bool(terminated),
        truncated=not bool(terminated),
        success=float(native_return) >= 200,
    )


def _trajectory_from_episode(episode: Episode):
    return episode.observations, float(episode.native_return), bool(episode.terminated)


class LunarLanderBackend:
    def __init__(self, config: dict | None = None):
        self.config = config

    def _config(self, config: dict | None) -> dict:
        config = config or self.config
        if config is None:
            raise ValueError("LunarLanderBackend requires a configuration")
        return config

    def collect_episodes(self, config: dict | None = None) -> list[Episode]:
        return [_episode_from_trajectory(t) for t in flights(self._config(config))]

    def validate_reward(self, code: str, config: dict | None = None):
        return validate_generated_reward(code)

    def evaluate_rewards(self, valid_rewards: dict, episodes, config: dict | None = None):
        trajectories = [_trajectory_from_episode(e) for e in episodes]
        return compute_success_rates(valid_rewards, self._config(config), trajectories)

    def build_reflection(self, elite: dict, episodes, config: dict | None = None) -> str:
        trajectories = [_trajectory_from_episode(e) for e in episodes]
        return build_reflection(elite, trajectories)
