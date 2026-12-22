"""What people read: the engine's eight species as cybersecurity dimensions.

The engine computes with the species codes of the Agent Mechanics treatise, and
the NX-1 file keeps them. Everything shown in the web UI and in the report uses
the matching security dimension instead. ``to_dimensions`` rewrites a run event
or result just before it leaves the server; it touches only fields the engine
writes in its own notation, never policy text ("Guest Wi-Fi" stays as it is).
"""

from __future__ import annotations

import re
from typing import Any

from .mechanics import LABEL_TO_STACK, SPECIES

# code -> (short token used in agent names, label)
DIMENSIONS: dict[str, tuple[str, str]] = {
    "Ni": ("forecast", "threat forecasting"),
    "Ne": ("testing", "red-team testing"),
    "Si": ("audit", "audit logging"),
    "Se": ("monitoring", "monitoring & alerting"),
    "Ti": ("access", "access rules"),
    "Te": ("response", "incident response"),
    "Fi": ("identity", "identity & least privilege"),
    "Fe": ("coordination", "coordination & rollout"),
}

_CODE = "|".join(SPECIES)
_ATOM = re.compile(rf"(?<![A-Za-z])({_CODE})(?![A-Za-z])")
_STACK = re.compile(rf"(?<![A-Za-z])({'|'.join(sorted(LABEL_TO_STACK))})(?![A-Za-z])")
_OP_REF = re.compile(rf"(add_control-)({_CODE})(?=-)")
_VALUE_KEYS = frozenset({"hero", "species", "function"})


def token(code: str) -> str:
    return DIMENSIONS[code][0] if code in DIMENSIONS else code


def label(code: str) -> str:
    return DIMENSIONS[code][1] if code in DIMENSIONS else code


def notation(text: str) -> str:
    """An agent name, ensemble string or event line with dimensions for species."""
    text = _STACK.sub(lambda m: ">".join(LABEL_TO_STACK[m.group(1)]), text)

    def swap(m: re.Match[str]) -> str:
        spaced = text[m.end() : m.end() + 1].isdigit()  # w=Si2.95 -> w=audit 2.95
        return token(m.group(1)) + (" " if spaced else "")

    return _ATOM.sub(swap, text)


def _is_notation(key: str, d: dict[str, Any]) -> bool:
    if key == "name":  # agents, findings and bred structures; not policy rules
        return "hero" in d or "species" in d or "klein_close" in d
    if key == "text":  # ensembles and events; not clauses or controls
        return "climate" in d or ("agent" in d and "kind" in d and "t" in d)
    return False


def to_dimensions(obj: Any) -> Any:
    """A copy of a run event or result with species codes read as dimensions."""
    if isinstance(obj, str):
        return _OP_REF.sub(lambda m: m.group(1) + token(m.group(2)), obj)
    if isinstance(obj, (list, tuple)):
        return [to_dimensions(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    out: dict[Any, Any] = {}
    by_species = bool(obj) and all(k in DIMENSIONS for k in obj)
    for k, v in obj.items():
        if by_species:
            out[token(k)] = to_dimensions(v)
        elif k in _VALUE_KEYS and isinstance(v, str):
            out[k] = token(v)
        elif k == "missing" and isinstance(v, (list, tuple)):
            out[k] = [token(s) for s in v]
        elif k == "edges" and isinstance(v, (list, tuple)):  # [source, target, type, species]
            out[k] = [
                [*e[:3], token(e[3]), *e[4:]] if isinstance(e, (list, tuple)) and len(e) > 3 else e
                for e in v
            ]
        elif isinstance(v, str) and _is_notation(k, obj):
            out[k] = notation(v)
        else:
            out[k] = to_dimensions(v)
    return out
