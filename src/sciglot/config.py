"""YAML config loading with environment-variable expansion.

Strings may contain ``${VAR}`` (required) or ``${VAR:-default}``; this keeps site paths out of committed configs:

    store: ${SCIGLOT_WORK:-runs}/supermock/store
    source: ${SUPERMOCK_DATA}
    lanes: [{name: fm, fm_ckpt: "${SCIGLOT_WORK:-runs}/fm/ckpt_best.pt"}]   # quote inside [...] / {...}
"""

from __future__ import annotations

import os
import re

import yaml

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand(obj, where: str = "config"):
    """Recursively expand ``${VAR}`` / ``${VAR:-default}`` in every string of a YAML-loaded object."""
    if isinstance(obj, dict):
        return {k: expand(v, where) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand(v, where) for v in obj]
    if not isinstance(obj, str) or "${" not in obj:
        return obj

    def sub(m):
        val = os.environ.get(m.group(1))
        if val:
            return val
        if m.group(2) is not None:
            return m.group(2)
        raise KeyError(f"{where}: environment variable {m.group(1)} is not set (used in '{obj}')")
    return _VAR.sub(sub, obj)


def load_yaml(path, expand_vars: bool = True):
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return expand(data, str(path)) if expand_vars else data
