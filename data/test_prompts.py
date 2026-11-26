"""1,000 diverse test prompts for the finetuned quadcopter-reward model.

Mix of the training distribution (TASK/Objective + attribute list) and
out-of-distribution phrasings: informal human requests, unstructured prose,
and prompts that omit the IsaacLab and/or DirectRLEnv context.

Attribute masks mirror the SFT dataset: the 3 optional attributes are excluded
in all 8 combinations, and the task wording never references an excluded
attribute except in ``adversarial`` prompts, which deliberately tempt a missing
attribute to test hallucination resistance.

``TEST_PROMPTS`` is a fixed, deduplicated 1,000-prompt list (seed 42).
"""

from __future__ import annotations

import random

MANDATORY = [
    "self._robot.data.root_pos_w",
    "self._desired_pos_w",
    "self.step_dt",
]

OPTIONAL = [
    "self._robot.data.root_lin_vel_b",
    "self._robot.data.root_ang_vel_b",
    "self._robot.data.projected_gravity_b",
]

OPTIONAL_SUFFIXES = ["root_lin_vel_b", "root_ang_vel_b", "projected_gravity_b"]

DESCRIPTIONS = {
    "self._robot.data.root_pos_w": "global position",
    "self._robot.data.root_lin_vel_b": "base-frame linear velocity",
    "self._robot.data.root_ang_vel_b": "base-frame angular velocity",
    "self._robot.data.projected_gravity_b": "gravity vector in the base frame",
    "self._desired_pos_w": "target position",
    "self.step_dt": "simulation time step",
}

ALL_MASKS: list[frozenset[str]] = [
    frozenset(
        OPTIONAL_SUFFIXES[i] for i in range(3) if mask_bits >> i & 1
    )
    for mask_bits in range(8)
]

TASKS = [
    "quadcopter hover-and-navigation task",
    "quadcopter hover and navigation task",
    "quadcopter navigation task",
    "drone hover-and-navigation task",
    "quadcopter hover-and-navigation",
]

ENVS = ["IsaacLab DirectRLEnv", "IsaacLab", "DirectRLEnv", ""]

POSITION_GOALS = [
    "steer the quadcopter to a 3D target position",
    "fly the quadcopter to a 3D target",
    "hover and navigate to a 3D target position",
    "reach a 3D target position",
    "guide the quadcopter to a target point in 3D space",
    "move to a 3D target position and stay there",
]

MODS = {
    "root_lin_vel_b": [
        "without moving too fast",
        "avoiding high linear velocity",
        "without aggressive maneuvers",
        "keeping linear speed moderate",
    ],
    "root_ang_vel_b": [
        "with smooth, stable flight",
        "while damping fast rotation",
        "without spinning too fast",
        "with gentle angular motion",
        "without oscillating",
    ],
    "projected_gravity_b": [
        "staying upright",
        "without tipping over",
        "while keeping level",
        "with minimal tilt",
        "without rolling too much",
    ],
}

TAILS = [
    "while keeping the reward bounded and well-scaled",
    "with a reward that stays bounded",
    "while keeping the reward easy to tune and bounded",
]

INTROS = [
    "Available attributes:",
    "Available state:",
    "Attributes you can use:",
    "You have access to:",
    "State observations available:",
    "Here is what you can read from the environment:",
]

CLOSINGS = [
    "Write the complete reward function for the `from_scratch` variant.",
    "Implement the complete reward function for the `from_scratch` variant.",
    "Provide the full reward function for the `from_scratch` variant.",
    "Write the `from_scratch` variant of the reward function.",
]

FORMATS = [
    "Return ONLY the raw Python code. Do not include explanations or markdown.",
    "Output ONLY the raw Python code. No explanations or markdown.",
    "Return ONLY the raw Python code, with no explanations or markdown.",
    "Output the complete function as raw Python code only.",
]

FUNC_NAME_INST = (
    "The reward function must be named `_get_rewards` with signature "
    "`def _get_rewards(self) -> torch.Tensor:`."
)

INFORMAL_TEMPLATES = [
    "hey, can you write me a reward function for my quadcopter? it should "
    "{goal}. i can use these:\n{attrs}",
    "I'm training a drone to {goal}. What reward should I use? You have "
    "access to:\n{attrs}",
    "need a reward fn for a quadcopter. it should {goal}. available:\n{attrs}",
    "Write a reward for a drone that {goal}. You can read these from the "
    "env:\n{attrs}",
    "help me out - reward function for a quadcopter. goal: {goal}. here's "
    "what's available:\n{attrs}",
    "can you make a reward function so my drone {goal}? I've got:\n{attrs}",
]

INFORMAL_ENDINGS = [
    "just paste the raw python code, nothing else.",
    "give me only the code, no explanation.",
    "only the python function please.",
    "just the code.",
    "",
]

UNSTRUCTURED_TEMPLATES = [
    "I want my quadcopter to {goal}. I'm using IsaacLab DirectRLEnv and can "
    "read the following state: {attrs}.",
    "My drone needs to {goal}. The environment gives me these observations "
    "to build a reward from: {attrs}.",
    "I need a reward function. The task is to {goal}, and the state "
    "available is {attrs}. Write the code.",
    "Quadcopter training in IsaacLab. Goal: {goal}. I can use these "
    "attributes: {attrs}.",
    "{goal_cap}. That's the task. You have {attrs} to work with. Give me "
    "the reward function.",
    "Setting up RL for a quadcopter. It has to {goal}. State I can access: "
    "{attrs}.",
]

DETAIL_LEVELS = ["low", "medium", "high"]


def _join(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _available_attrs(excluded: set[str]) -> list[str]:
    return list(MANDATORY) + [
        a for a in OPTIONAL if a.split(".")[-1] not in excluded
    ]


def _build_goal(
    rng: random.Random,
    excluded: set[str],
    adversarial: bool,
    detail: str,
) -> str:
    goal = rng.choice(POSITION_GOALS)
    mods: list[str] = []
    if adversarial and excluded:
        mods.append(rng.choice(MODS[rng.choice(sorted(excluded))]))
    else:
        avail = [o for o in OPTIONAL_SUFFIXES if o not in excluded]
        rng.shuffle(avail)
        k = 2 if detail == "high" else (1 if detail == "medium" else 0)
        for o in avail[:k]:
            mods.append(rng.choice(MODS[o]))
    if mods:
        goal = goal + " " + _join(mods)
    tail_prob = {"high": 0.6, "medium": 0.3, "low": 0.1}[detail]
    if adversarial:
        tail_prob = max(tail_prob, 0.5)
    if rng.random() < tail_prob:
        goal = goal + ", " + rng.choice(TAILS)
    return goal


def _attr_lines(rng: random.Random, excluded: set[str], style: str) -> str:
    attrs = _available_attrs(excluded)
    rng.shuffle(attrs)
    if style == "described":
        return "\n".join(f"- `{a}` : {DESCRIPTIONS[a]}" for a in attrs)
    if style == "bare":
        return "\n".join(f"- `{a}`" for a in attrs)
    half = max(1, len(attrs) // 2)
    lines = []
    for i, a in enumerate(attrs):
        lines.append(
            f"- `{a}` : {DESCRIPTIONS[a]}" if i < half else f"- `{a}`"
        )
    return "\n".join(lines)


def _attr_inline(rng: random.Random, excluded: set[str], described: bool) -> str:
    attrs = _available_attrs(excluded)
    rng.shuffle(attrs)
    if described:
        return ", ".join(
            f"`{a}` ({DESCRIPTIONS[a]})" for a in attrs
        )
    return ", ".join(f"`{a}`" for a in attrs)


def _formal_prompt(
    rng: random.Random,
    task: str,
    env: str,
    goal: str,
    attr_block: str,
    closing: str | None,
    fmt: str | None,
    name_line: bool = True,
) -> str:
    first = f"Design a reward function for a {task}."
    if env:
        first = f"Design a reward function for a {task} in {env}."
    parts = ["TASK:", first, "", f"Objective:\n{goal}", "", attr_block]
    if closing:
        parts += ["", closing]
    if name_line:
        parts += ["", FUNC_NAME_INST]
    if fmt:
        parts += ["", fmt]
    return "\n".join(parts)


def _semi_prompt(
    rng: random.Random,
    task: str,
    env: str,
    goal: str,
    attr_block: str,
    closing: str | None,
    fmt: str | None,
    name_line: bool = True,
) -> str:
    first = f"Design a reward function for a {task}."
    if env:
        first = f"Design a reward function for a {task} in {env}."
    parts = [first, "", f"Objective: {goal}", "", attr_block]
    if closing:
        parts += ["", closing]
    if name_line:
        parts += ["", FUNC_NAME_INST]
    if fmt:
        parts += ["", fmt]
    return "\n".join(parts)


def _sample(
    rng: random.Random,
    forced_excluded: frozenset[str] | set[str] | None = None,
    instructions: bool = True,
) -> dict:
    """Build one prompt and return it together with its generation metadata.

    ``forced_excluded`` pins the excluded-attribute mask (the DPO dataset
    builder uses it so a prompt's attribute list always matches the code it is
    paired with). Default ``None`` keeps the original random behaviour that
    ``TEST_PROMPTS`` is built from.

    ``instructions=False`` (DPO training prompts) strips every hard instruction
    - the function-name line, the format line ("Return ONLY the raw Python
    code..."), the ``from_scratch`` closing and the informal "only the code"
    endings - so a prompt carries ONLY the task description and the available
    attributes. The output contract is then taught by chosen/rejected instead
    of being dictated by the prompt. Default ``True`` keeps ``TEST_PROMPTS``
    byte-identical (the fixed eval benchmark).
    """
    excluded = set(forced_excluded) if forced_excluded is not None else set(rng.choice(ALL_MASKS))
    adversarial = bool(excluded) and rng.random() < 0.22
    detail = rng.choice(DETAIL_LEVELS)
    goal = _build_goal(rng, excluded, adversarial, detail)
    goal_cap = goal[0].upper() + goal[1:]
    attr_style = rng.choice(["described", "bare", "mixed"])
    roll = rng.random()
    env_mentioned: str | None = None
    closing = None
    fmt = None
    ending = None

    if roll < 0.22:
        structure = "formal"
        task = rng.choice(TASKS)
        env = rng.choice(ENVS)
        env_mentioned = env or None
        intro = rng.choice(INTROS)
        block = intro + "\n" + _attr_lines(rng, excluded, attr_style)
        closing = rng.choice(CLOSINGS) if instructions and rng.random() < 0.85 else None
        fmt = rng.choice(FORMATS) if instructions and rng.random() < 0.9 else None
        prompt = _formal_prompt(rng, task, env, goal_cap, block, closing, fmt,
                                name_line=instructions)
    elif roll < 0.40:
        structure = "semi"
        task = rng.choice(TASKS)
        env = rng.choice(ENVS)
        env_mentioned = env or None
        intro = rng.choice(INTROS)
        block = intro + "\n" + _attr_lines(rng, excluded, attr_style)
        closing = rng.choice(CLOSINGS) if instructions and rng.random() < 0.85 else None
        fmt = rng.choice(FORMATS) if instructions and rng.random() < 0.9 else None
        prompt = _semi_prompt(rng, task, env, goal_cap, block, closing, fmt,
                              name_line=instructions)
    elif roll < 0.70:
        structure = "informal"
        described = attr_style != "bare"
        attrs = _attr_inline(rng, excluded, described)
        tmpl = rng.choice(INFORMAL_TEMPLATES)
        prompt = tmpl.format(goal=goal, attrs=attrs)
        if instructions and rng.random() < 0.7:
            ending = rng.choice(INFORMAL_ENDINGS)
            prompt = prompt + "\n" + ending
        if instructions:
            prompt = prompt + "\n" + FUNC_NAME_INST
        elif "reward" not in prompt.lower():
            prompt += "\nWrite a reward function."
    else:
        structure = "unstructured"
        described = attr_style != "bare"
        attrs = _attr_inline(rng, excluded, described)
        tmpl = rng.choice(UNSTRUCTURED_TEMPLATES)
        prompt = tmpl.format(goal=goal, goal_cap=goal_cap, attrs=attrs)
        if "IsaacLab" in prompt and "DirectRLEnv" in prompt:
            env_mentioned = "IsaacLab DirectRLEnv"
        elif "IsaacLab" in prompt:
            env_mentioned = "IsaacLab"
        elif "DirectRLEnv" in prompt:
            env_mentioned = "DirectRLEnv"
        if not instructions:
            # drop the form-prescribing tail ("... Write the code.") - shared
            # templates stay untouched so TEST_PROMPTS remains byte-identical.
            # Several templates only mention the deliverable via the name line,
            # so state the task itself when it would otherwise be lost.
            prompt = prompt.removesuffix(". Write the code.")
            if "reward" not in prompt.lower():
                prompt += "\nWrite a reward function."
        if instructions:
            prompt = prompt + "\n" + FUNC_NAME_INST

    return {
        "prompt": prompt,
        "structure": structure,
        "detail": detail,
        "excluded": excluded,
        "adversarial": adversarial,
        "attr_style": attr_style,
        "env": env_mentioned,
        "closing": closing is not None,
        "format_line": fmt is not None,
        "informal_ending": ending is not None,
    }


def generate_prompts_with_meta(n: int = 1000, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    out: list[dict] = []
    seen: set[str] = set()
    attempts = 0
    while len(out) < n and attempts < n * 100:
        attempts += 1
        rec = _sample(rng)
        if rec["prompt"] not in seen:
            seen.add(rec["prompt"])
            out.append(rec)
    if len(out) < n:
        raise RuntimeError(f"Could only generate {len(out)}/{n} distinct prompts")
    return out


def generate_prompts(n: int = 1000, seed: int = 42) -> list[str]:
    return [rec["prompt"] for rec in generate_prompts_with_meta(n, seed)]


TEST_PROMPTS = generate_prompts(1000)
TEST_PROMPTS_META = generate_prompts_with_meta(1000)


if __name__ == "__main__":
    from collections import Counter

    meta = TEST_PROMPTS_META
    print(f"total: {len(TEST_PROMPTS)}, distinct: {len(set(TEST_PROMPTS))}")
    print()
    print("structure:", dict(Counter(r["structure"] for r in meta)))
    print("detail:", dict(Counter(r["detail"] for r in meta)))
    print("attr_style:", dict(Counter(r["attr_style"] for r in meta)))
    print("adversarial:", dict(Counter(r["adversarial"] for r in meta)))
    print("has_closing:", dict(Counter(r["closing"] for r in meta)))
    print("has_format_line:", dict(Counter(r["format_line"] for r in meta)))
    print("env_mentioned:", dict(Counter(r["env"] for r in meta)))
    masks = Counter(len(r["excluded"]) for r in meta)
    print("mask_size:", dict(sorted(masks.items())))
    specific = Counter(
        tuple(sorted(r["excluded"])) for r in meta
    )
    print("mask_specific:", dict(sorted(specific.items())))
