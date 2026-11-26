"""Prompt-aware attribute compliance check.

The static/runtime validators are prompt-agnostic: they only know what exists
in the sandbox. This fourth check verifies the opposite direction - that a
reward function reads ONLY the attributes the prompt listed as available, so a
prompt that excludes ``root_ang_vel_b`` is answered with code that does not
touch it.

Dataset-build only - the eval harness never runs it, so the ``validators/``
package stays byte-identical to what the pipeline ships. Returns the
same ``(ok, message)`` shape as the other validators; syntax errors are handed
to ``ast_validator`` (mirrors ``diversity_checker``).
"""

import ast


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def check_attr_compliance(code: str, excluded_leaves: set[str] | frozenset[str]) -> tuple[bool, str]:
    """Fail if the code reads any attribute whose leaf name is in ``excluded_leaves``."""
    if not excluded_leaves:
        return True, "OK"
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return True, "skip — syntax error handled by ast_validator"

    bad = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in excluded_leaves:
            bad.add(_dotted(node))

    if bad:
        return (
            False,
            "Reads attribute(s) the prompt did not list as available: "
            + ", ".join(sorted(bad)),
        )
    return True, "OK"
