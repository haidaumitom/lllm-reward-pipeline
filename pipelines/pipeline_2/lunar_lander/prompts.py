"""1000 diverse prompts for the Lunar Lander reward model.

Adapted from test_prompts.py: mixes formal / informal / unstructured phrasing and
optionally omits subsets of the 8 obs components to test generalization.

Each prompt asks for a syntactically valid reward function with the signature:

    def compute_reward(self, obs: np.ndarray) -> float

``TEST_PROMPTS`` is a fixed, deduplicated 1000-prompt list (seed 42). obs is the
8-vector [x, y, vx, vy, angle, ang_vel, leg1_contact, leg2_contact].
"""

from __future__ import annotations

import random

OBS = {
    "obs[0]": "horizontal position of the lander (0 = pad center)",
    "obs[1]": "vertical position (height above the pad)",
    "obs[2]": "horizontal velocity",
    "obs[3]": "vertical velocity (negative = falling)",
    "obs[4]": "angle of the lander from horizontal",
    "obs[5]": "angular velocity",
    "obs[6]": "1 if left leg touches ground else 0",
    "obs[7]": "1 if right leg touches ground else 0",
}
ALL = list(OBS.keys())
OPTIONAL = ["obs[2]", "obs[4]", "obs[5]", "obs[6]", "obs[7]"]
MANDATORY = ["obs[0]", "obs[1]", "obs[3]"]

ALL_MASKS = [frozenset(o for i, o in enumerate(OPTIONAL) if mask_bits >> i & 1)
             for mask_bits in range(2 ** len(OPTIONAL))]

TASKS = [
    "lunar lander task",
    "lunar landing task",
    "lunar lander",
    "a lunar lander control task",
    "a Moon lander task",
]

ENVS = ["Gymnasium LunarLander-v3", "Gymnasium LunarLander", "LunarLander-v3", ""]

GOALS = [
    "land softly on the landing pad",
    "touch down gently near the pad center",
    "land safely without crashing",
    "descend steadily and land on the pad",
    "make a controlled landing on the pad",
    "land upright on the pad and stop moving",
]

MODS = {
    "obs[2]": [
        "limiting horizontal drift",
        "not moving sideways too fast",
        "keeping horizontal speed low",
    ],
    "obs[4]": [
        "keeping the lander level",
        "avoiding large tilt",
        "staying upright",
    ],
    "obs[5]": [
        "damping rotation",
        "not spinning too fast",
        "with gentle angular motion",
    ],
    "obs[6]": [
        "encouraging the left leg to touch down",
        "rewarding left-leg ground contact",
    ],
    "obs[7]": [
        "encouraging the right leg to touch down",
        "rewarding right-leg ground contact",
    ],
}

TAILS = [
    "while keeping the reward bounded and well-scaled",
    "with a reward that stays bounded",
    "while keeping the reward easy to tune",
]

INTROS = [
    "Available observations:",
    "Available state:",
    "You can read these from the environment:",
    "State available to the reward function:",
]

FORMATS = [
    "Return ONLY the raw Python code. No explanations or markdown.",
    "Output ONLY the raw Python code. No explanations or markdown.",
    "Return ONLY the raw Python code, with no explanations or markdown.",
    "Output the function as raw Python code only.",
]

CONTRACT = (
    "STRICT INSTRUCTIONS — ALL MUST BE SATISFIED:\n"
    "1. Define exactly ONE function with EXACTLY this signature:\n"
    "   `def compute_reward(self, obs: np.ndarray) -> float:`\n"
    "2. `obs` is a plain numpy array of length 8 (indices 0-7, described above). "
    "Read state ONLY via `obs[i]` indexing inside the function. "
    "Do NOT destructure, unpack, or slice `obs`.\n"
    "3. The function is STATELESS: never store or read anything on `self`, never "
    "make `self` attribute calls, never reference objects or helper methods. "
    "All local state lives in local variables inside the function.\n"
    "4. Constants (weights, thresholds, limits) are local variables with concrete "
    "numeric values. Never import or reference `gym`, `gymnasium`, `env`, `math`, "
    "or any module other than `numpy` (use `import numpy as np`).\n"
    "5. The function body must be COMPLETE and syntactically valid (balanced "
    "brackets, every `if`/`for`/`while` block and every `def` indented correctly).\n"
    "6. Return a single finite float (a plain Python number, or `np.float32`).\n"
    "7. Output ONLY the raw Python code. No explanations, no markdown fences, "
    "no class, no extra helper functions, no placeholder comments."
)
FUNC_INST = CONTRACT

INFORMAL_TEMPLATES = [
    "hey, can you write me a reward for my lunar lander? it should {goal}. "
    "i can use:\n{attrs}",
    "I'm training a lunar lander to {goal}. What reward should I use? I have:\n{attrs}",
    "need a reward fn for a lunar lander. it should {goal}. available:\n{attrs}",
    "Write a reward for a lander that should {goal}. You can read these from the env:\n{attrs}",
    "help me out - reward for a lunar lander. goal: {goal}. here's what's available:\n{attrs}",
]

INFORMAL_ENDINGS = [
    "just paste the raw python code, nothing else.",
    "give me only the code, no explanation.",
    "only the python function please.",
    "just the code.",
    "",
]

UNSTRUCTURED_TEMPLATES = [
    "I want my lunar lander to {goal}. I'm using LunarLander-v3 and can read {attrs}.",
    "My lander needs to {goal}. The env gives me these observations to build a reward from: {attrs}.",
    "I need a reward function. The task is to {goal}, and the state available is {attrs}. Write the code.",
    "Lunar lander training. Goal: {goal}. I can use these observations: {attrs}.",
    "{goal_cap}. That's the task. You have {attrs} to work with. Give me the reward function.",
    "Setting up RL for a lunar lander. It has to {goal}. State I can access: {attrs}.",
]

DETAIL_LEVELS = ["low", "medium", "high"]


def _join(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _available(excluded: set[str]) -> list[str]:
    return list(MANDATORY) + [a for a in OPTIONAL if a not in excluded]


def _build_goal(rng, excluded, detail):
    goal = rng.choice(GOALS)
    mods = []
    avail = [o for o in OPTIONAL if o not in excluded]
    k = 2 if detail == "high" else (1 if detail == "medium" else 0)
    rng.shuffle(avail)
    for o in avail[:k]:
        mods.append(rng.choice(MODS[o]))
    if mods:
        goal = goal + " " + _join(mods)
    if rng.random() < {"high": 0.6, "medium": 0.3, "low": 0.1}[detail]:
        goal = goal + ", " + rng.choice(TAILS)
    return goal


def _attr_lines(rng, excluded, style):
    attrs = _available(excluded)
    rng.shuffle(attrs)
    if style == "described":
        return "\n".join(f"- `{a}` : {OBS[a]}" for a in attrs)
    if style == "bare":
        return "\n".join(f"- `{a}`" for a in attrs)
    half = max(1, len(attrs) // 2)
    return "\n".join(
        f"- `{a}` : {OBS[a]}" if i < half else f"- `{a}`"
        for i, a in enumerate(attrs)
    )


def _attr_inline(rng, excluded, described):
    attrs = _available(excluded)
    rng.shuffle(attrs)
    if described:
        return ", ".join(f"`{a}` ({OBS[a]})" for a in attrs)
    return ", ".join(f"`{a}`" for a in attrs)


def _sample(rng):
    excluded = set(rng.choice(ALL_MASKS))
    detail = rng.choice(DETAIL_LEVELS)
    goal = _build_goal(rng, excluded, detail)
    goal_cap = goal[0].upper() + goal[1:]
    if rng.random() < 0.7:
        closing = rng.choice(FORMATS)
    else:
        closing = None

    roll = rng.random()
    attr_style = rng.choice(["described", "bare", "mixed"])

    if roll < 0.30:
        env = rng.choice(ENVS)
        first = f"Design a reward function for a {rng.choice(TASKS)}."
        if env:
            first = f"Design a reward function for a {rng.choice(TASKS)} in {env}."
        block = rng.choice(INTROS) + "\n" + _attr_lines(rng, excluded, attr_style)
        prompt = "\n".join([
            first, "", f"Objective:\n{goal}", "", block, "", FUNC_INST,
        ] + (["", closing] if closing else []))
    elif roll < 0.60:
        described = attr_style != "bare"
        attrs = _attr_inline(rng, excluded, described)
        prompt = rng.choice(INFORMAL_TEMPLATES).format(goal=goal, attrs=attrs)
        if rng.random() < 0.7:
            prompt += "\n" + rng.choice(INFORMAL_ENDINGS)
        prompt += "\n" + FUNC_INST
    else:
        described = attr_style != "bare"
        attrs = _attr_inline(rng, excluded, described)
        prompt = rng.choice(UNSTRUCTURED_TEMPLATES).format(
            goal=goal, goal_cap=goal_cap, attrs=attrs
        )
        prompt += "\n" + FUNC_INST

    return prompt


def generate_prompts(n: int = 1000, seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    out: list[str] = []
    seen: set[str] = set()
    attempts = 0
    while len(out) < n and attempts < n * 100:
        attempts += 1
        p = _sample(rng)
        if p not in seen:
            seen.add(p)
            out.append(p)
    if len(out) < n:
        raise RuntimeError(f"Only {len(out)}/{n} distinct prompts")
    return out


TEST_PROMPTS = generate_prompts(1000)


def with_context(prompts: list[str], context: str | None) -> list[str]:
    """Prepend previous-round elite + reflection context to every prompt."""
    if not context:
        return list(prompts)
    block = context.strip()
    return [f"{block}\n\n{p}" for p in prompts]


if __name__ == "__main__":
    print(f"total: {len(TEST_PROMPTS)}, distinct: {len(set(TEST_PROMPTS))}")
    print("sample:\n" + TEST_PROMPTS[0])
