from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence


@dataclass
class Episode:
    observations: Sequence[Any]
    native_return: float
    terminated: bool = False
    truncated: bool = False
    success: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class SimulationBackend(Protocol):
    def collect_episodes(self, config: dict) -> Sequence[Episode]:
        ...

    def validate_reward(self, code: str, config: dict) -> tuple[bool, str, dict]:
        ...

    def evaluate_rewards(self, valid_rewards: dict, episodes: Sequence[Episode],
                         config: dict) -> dict[int, float]:
        ...

    def build_reflection(self, elite: dict, episodes: Sequence[Episode],
                         config: dict) -> str:
        ...


class ExternalSimulationBackend:
    def __init__(self, collect_episodes: Callable[[dict], Sequence[Episode]],
                 validate_reward: Callable[[str, dict], tuple[bool, str, dict]],
                 evaluate_rewards: Callable[[dict, Sequence[Episode], dict], dict[int, float]],
                 build_reflection: Callable[[dict, Sequence[Episode], dict], str]):
        self._collect_episodes = collect_episodes
        self._validate_reward = validate_reward
        self._evaluate_rewards = evaluate_rewards
        self._build_reflection = build_reflection

    def collect_episodes(self, config: dict) -> Sequence[Episode]:
        return list(self._collect_episodes(config))

    def validate_reward(self, code: str, config: dict) -> tuple[bool, str, dict]:
        return self._validate_reward(code, config)

    def evaluate_rewards(self, valid_rewards: dict, episodes: Sequence[Episode],
                         config: dict) -> dict[int, float]:
        return self._evaluate_rewards(valid_rewards, episodes, config)

    def build_reflection(self, elite: dict, episodes: Sequence[Episode],
                         config: dict) -> str:
        return self._build_reflection(elite, episodes, config)
