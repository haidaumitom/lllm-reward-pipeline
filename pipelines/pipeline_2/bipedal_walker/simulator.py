"""Simulation for Pipeline 2: BipedalWalker-v3 reward scoring.

Same design as the Lunar Lander simulator: run a fixed, varied policy over the
environment, then score each LLM reward by how well its cumulative return
separates good episodes from bad ones:

    success_rate = P(cum_reward(good ep) > cum_reward(bad ep))   [AUC]

Instead of Lunar's single strong heuristic, BipedalWalker uses a family of
parameterized sinusoidal gait controllers. Each seed draws its own gait
(frequencies, amplitudes, phases, PD gains over the four joints), so the pooled
episode set contains both steady walkers and stumblers/fallers. That mixed
outcome spread is exactly what the AUC reward-verification metric needs: good
rewards rank walking episodes above falling ones, degenerate/constant rewards
do not.

A reward is 'good' when success_rate is meaningfully above 0.5.

Smoke test (no GPU, no vLLM):
    python -m pipelines.pipeline_2.bipedal_walker.simulator --episodes 2
"""

from __future__ import annotations

import contextlib
import io
import numpy as np
from multiprocessing import Pool

from ..environment import Episode
from ..reward_generator import validate_reward as validate_generated_reward
from .prompts import OBS


# Self object passed to reward fns during scoring, matching the calling
# convention used by validate/runtime_ok. 24-dim zero obs: enough for the
# smoke test; real scoring runs on actual walker observations.
_FAKE_SELF = type("E", (), {"obs": np.zeros(24, dtype=np.float32)})()


# --------------------------------------------------------------------------
# Gait controller
# --------------------------------------------------------------------------

def _gait_params(seed: int) -> dict:
    """Per-seed gait parameters. Deterministic per seed.

    The controller is the env's built-in contact-driven walking heuristic
    (BipedalWalkerHeuristics state machine: STAY_ON_ONE_LEG -> PUT_OTHER_DOWN
    -> PUSH_OFF) with only ±3% per-seed gain jitter — enough to make gaits
    measurably distinct, far too little to destabilize the walk. The bulk of
    the outcome spread (walking far vs stumbling vs falling) comes from the
    environment seed itself: different terrain + physics draws produce both
    steady walkers and early fallers, which is exactly what the AUC metric
    needs."""
    rng = np.random.RandomState(seed)
    jitter = lambda base, frac=0.03: base * rng.uniform(1.0 - frac, 1.0 + frac)
    return {
        "speed": jitter(0.29),                       # walking speed setpoint
        "support_knee": jitter(0.1),                 # supporting-knee angle
        "hip_kp": jitter(0.9),
        "hip_kd": jitter(0.25),
        "knee_kp": jitter(4.0),
        "knee_kd": jitter(0.25),
        "torso_kp": jitter(0.9),
        "torso_kd": jitter(1.5),
        "knee_damp": jitter(15.0),                   # vertical-velocity damping
        "hip_targ": jitter(1.1),                     # moving-hip swing target
    }


class _GaitController:
    """Contact-driven walking heuristic with per-seed jittered gains.

    Mirrors BipedalWalkerHeuristics.step_heuristic but holds its state per
    episode (the gymnasium class shares mutable class attributes across
    episodes) and reads its PD constants from the per-seed parameter dict."""

    STAY_ON_ONE_LEG, PUT_OTHER_DOWN, PUSH_OFF = 1, 2, 3

    def __init__(self, params: dict):
        self.p = params
        self.reset()

    def reset(self):
        self.state = self.STAY_ON_ONE_LEG
        self.moving_leg = 0
        self.supporting_leg = 1
        self.supporting_knee_angle = self.p["support_knee"]

    def action(self, s: np.ndarray) -> np.ndarray:
        p = self.p
        moving_s_base = 4 + 5 * self.moving_leg
        supporting_s_base = 4 + 5 * self.supporting_leg

        hip_targ = [None, None]  # -0.8 .. +1.1
        knee_targ = [None, None]  # -0.6 .. +0.9
        hip_todo = [0.0, 0.0]
        knee_todo = [0.0, 0.0]

        if self.state == self.STAY_ON_ONE_LEG:
            hip_targ[self.moving_leg] = p["hip_targ"]
            knee_targ[self.moving_leg] = -0.6
            self.supporting_knee_angle += 0.03
            if s[2] > p["speed"]:
                self.supporting_knee_angle += 0.03
            self.supporting_knee_angle = min(
                self.supporting_knee_angle, p["support_knee"]
            )
            knee_targ[self.supporting_leg] = self.supporting_knee_angle
            if s[supporting_s_base + 0] < 0.10:  # supporting leg is behind
                self.state = self.PUT_OTHER_DOWN
        if self.state == self.PUT_OTHER_DOWN:
            hip_targ[self.moving_leg] = +0.1
            knee_targ[self.moving_leg] = p["support_knee"]
            knee_targ[self.supporting_leg] = self.supporting_knee_angle
            if s[moving_s_base + 4]:
                self.state = self.PUSH_OFF
                self.supporting_knee_angle = min(
                    s[moving_s_base + 2], p["support_knee"]
                )
        if self.state == self.PUSH_OFF:
            knee_targ[self.moving_leg] = self.supporting_knee_angle
            knee_targ[self.supporting_leg] = +1.0
            if s[supporting_s_base + 2] > 0.88 or s[2] > 1.2 * p["speed"]:
                self.state = self.STAY_ON_ONE_LEG
                self.moving_leg = 1 - self.moving_leg
                self.supporting_leg = 1 - self.moving_leg

        if hip_targ[0]:
            hip_todo[0] = p["hip_kp"] * (hip_targ[0] - s[4]) - p["hip_kd"] * s[5]
        if hip_targ[1]:
            hip_todo[1] = p["hip_kp"] * (hip_targ[1] - s[9]) - p["hip_kd"] * s[10]
        if knee_targ[0]:
            knee_todo[0] = p["knee_kp"] * (knee_targ[0] - s[6]) - p["knee_kd"] * s[7]
        if knee_targ[1]:
            knee_todo[1] = p["knee_kp"] * (knee_targ[1] - s[11]) - p["knee_kd"] * s[12]

        hip_todo[0] -= p["torso_kp"] * (0 - s[0]) - p["torso_kd"] * s[1]
        hip_todo[1] -= p["torso_kp"] * (0 - s[0]) - p["torso_kd"] * s[1]
        knee_todo[0] -= p["knee_damp"] * s[3]  # vertical speed, damp oscillations
        knee_todo[1] -= p["knee_damp"] * s[3]

        a = np.array([hip_todo[0], knee_todo[0], hip_todo[1], knee_todo[1]])
        return np.clip(0.5 * a, -1.0, 1.0)


def _rollout_gait(n_eps: int, headless: bool, seed: int, max_steps: int,
                  success_threshold: float) -> list[tuple[np.ndarray, float, bool]]:
    """Roll out the seeded gait controller, returning (obs_list, native_score,
    terminated) per episode. numpy is seeded per-seed so each seed yields a
    distinct episode set."""
    import gymnasium as gym

    np.random.seed(seed)
    env = gym.make(
        "BipedalWalker-v3",
        render_mode="human" if not headless else "rgb_array",
        disable_env_checker=True,
    )
    params = _gait_params(seed)
    trajs = []
    for ep in range(n_eps):
        o, _ = env.reset(seed=seed * 1000 + ep)
        controller = _GaitController(params)
        obs = []
        total = 0.0
        done = False
        term = False
        t = 0
        while not done and t < max_steps:
            obs.append(o.copy())
            o, r, term, trunc, _ = env.step(controller.action(o))
            total += float(r)
            done = term or trunc
            t += 1
        trajs.append((np.asarray(obs, dtype=np.float32), total, term))
    env.close()
    return trajs


def walker_flights(cfg: dict) -> list[tuple[np.ndarray, float, bool]]:
    """The shared gait trajectory set: episodes pooled across the configured
    seeds (deterministic per config)."""
    sim = cfg["simulation"]
    n_eps = sim["heuristic_episodes"]
    headless = sim["headless"]
    max_steps = sim.get("max_steps", 1600)
    threshold = sim.get("success_threshold", 200.0)
    seeds = sim.get("seeds")
    if seeds is None:  # legacy configs: single seed
        seeds = [sim.get("seed", 42)]
    trajs = []
    for seed in seeds:
        trajs.extend(_rollout_gait(n_eps, headless, seed, max_steps, threshold))
    return trajs


# --------------------------------------------------------------------------
# AUC reward scoring (same machinery as lunar_lander/simulator.py)
# --------------------------------------------------------------------------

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


def _is_success(native: float, threshold: float) -> bool:
    return native >= threshold


def _run_reward(code, trajs, threshold: float):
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


def _score_one(args):
    """Score one reward code against a shared gait trajectory set."""
    code, trajs, threshold = args
    rays = _run_reward(code, trajs, threshold)
    if rays is None:
        return None
    auc = _SpeedyAUC()
    for cum, native in rays:
        auc.add(np.array([cum]), _is_success(native, threshold))
    return auc.auc()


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


def reward_details(code, trajs, threshold: float = 200.0):
    """(auc, mean_reward_success, mean_reward_fail, mean_step_reward, std_step_reward)
    for one reward, or None."""
    rays = _run_reward(code, trajs, threshold)
    if rays is None:
        return None
    auc = _SpeedyAUC()
    succ, fail, steps = [], [], []
    for cum, native in rays:
        ok = _is_success(native, threshold)
        auc.add(np.array([cum]), ok)
        (succ if ok else fail).append(cum)
    fn = _reward_step_fn(code)
    if fn is not None:
        # Mirrors the per-episode guard in `_run_reward`: a reward can be valid
        # on the zero-obs smoke test yet crash on a specific observation.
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


def obs_success_corr(trajs, threshold: float = 200.0):
    """Pearson r between each obs dim's episode-mean and episode success."""
    X = np.asarray([np.mean(obs, axis=0) for obs, _, _ in trajs], dtype=float)
    y = np.asarray([1.0 if _is_success(n, threshold) else 0.0 for _, n, _ in trajs], dtype=float)
    X = X - X.mean(0)
    y = y - y.mean()
    denom = np.sqrt((X ** 2).sum(0) * (y ** 2).sum())
    return X.T @ y / np.where(denom == 0, 1.0, denom)


def compute_success_rates(valid_rewards: dict, cfg: dict,
                          trajs: list | None = None) -> dict[int, float]:
    """valid_rewards: {idx: {code, prompt, idx}}. Returns {idx: success_rate}. """
    if trajs is None:
        trajs = walker_flights(cfg)
    threshold = cfg["simulation"].get("success_threshold", 200.0)
    items = [(rec["code"], trajs, threshold) for rec in valid_rewards.values()]
    with Pool(cfg["simulation"]["workers"]) as pool:
        rates = pool.map(_score_one, items)
    out = {}
    for idx, r in zip(valid_rewards.keys(), rates):
        out[idx] = r if r is not None else 0.0
    return out


def build_reflection(best: dict, trajs: list, threshold: float = 200.0) -> str:
    d = reward_details(best["code"], trajs, threshold)
    corr = obs_success_corr(trajs, threshold)
    top = sorted(range(len(corr)), key=lambda i: -abs(corr[i]))[:3]
    n_succ = sum(1 for _, n, _ in trajs if _is_success(n, threshold))
    n_crash = sum(1 for _, n, t in trajs if t and not _is_success(n, threshold))
    n_timeout = sum(1 for _, n, t in trajs if not t and not _is_success(n, threshold))
    lines = [
        "CONTEXT FROM PREVIOUS ROUNDS",
        "",
        f"Best reward found so far (success-rate {best['sr']:.3f}):",
        "",
        best["code"],
        "",
        "Feedback:",
        f"- episode outcomes: {n_succ} successful / {n_crash} fell / {n_timeout} timed out "
        f"({len(trajs)} episodes)",
    ]
    if d:
        lines.append(f"- avg reward on successful episodes: {d[1]:.2f}; on failed episodes: {d[2]:.2f}")
        lines.append(f"- per-step reward scale: mean {d[3]:.3f}, std {d[4]:.3f} "
                     "(keep it energetic but not extreme)")
    lines.append("- observation dimensions that best separate successful from failed episodes:")
    for i in top:
        key = f"obs[{i}]"
        lines.append(f"  - `{key}` ({OBS[key]}): r={corr[i]:+.2f}")
    lines.append(
        "Improve on the best reward above: fix its weaknesses and use the "
        "high-correlation observations you currently ignore."
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Episode conversion + backend
# --------------------------------------------------------------------------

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


class BipedalWalkerBackend:
    """SimulationBackend for Gymnasium BipedalWalker-v3."""

    def __init__(self, config: dict | None = None):
        self.config = config

    def _config(self, config: dict | None) -> dict:
        config = config or self.config
        if config is None:
            raise ValueError("BipedalWalkerBackend requires a configuration")
        return config

    def collect_episodes(self, config: dict | None = None) -> list[Episode]:
        return [_episode_from_trajectory(t) for t in walker_flights(self._config(config))]

    def validate_reward(self, code: str, config: dict | None = None):
        return validate_generated_reward(code, obs_dim=24)

    def evaluate_rewards(self, valid_rewards: dict, episodes, config: dict | None = None):
        cfg = self._config(config)
        threshold = cfg["simulation"].get("success_threshold", 200.0)
        trajectories = [_trajectory_from_episode(e) for e in episodes]
        return compute_success_rates(valid_rewards, cfg, trajectories)

    def build_reflection(self, elite: dict, episodes, config: dict | None = None) -> str:
        cfg = self._config(config)
        threshold = cfg["simulation"].get("success_threshold", 200.0)
        trajectories = [_trajectory_from_episode(e) for e in episodes]
        return build_reflection(elite, trajectories, threshold)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="BipedalWalker gait rollout smoke test")
    p.add_argument("--episodes", type=int, default=2, help="episodes per seed")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--show", action="store_true", help="render the pygame window")
    a = p.parse_args()

    cfg = {"simulation": {
        "heuristic_episodes": a.episodes,
        "headless": not a.show,
        "seeds": [a.seed],
        "max_steps": 1600,
        "success_threshold": 100.0,  # matches config.yaml
    }}
    trajs = walker_flights(cfg)
    threshold = 100.0
    print(f"\n{len(trajs)} episodes, seed {a.seed}:")
    for i, (obs, native, term) in enumerate(trajs):
        if native >= threshold:
            outcome = "WALKED "
        elif term:
            outcome = "FELL    "
        else:
            outcome = "TIMEOUT"
        print(f"  ep {i}: native_return={native:8.2f}  steps={len(obs):4d}  {outcome}")
