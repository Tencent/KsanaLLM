"""Shared env-var injection helpers used by all platform modules.

Mirrors the C++ side (env_setup_helper.cpp) pipeline:
  * A platform provides a default env vector (list of DefaultEnv tuples).
  * YAML overrides are a dict parsed from environment_variable_config.<section>.
  * For each default var: YAML override wins over default; shell export wins
    over both (setdefault semantics).
  * For each YAML-only var (not in the default vector): inject with
    recommended=<no default>.
  * Every var is logged with recommended / yaml / actual in a single line;
    when actual != recommended (and the var is not unset) a WARNING is emitted
    mentioning "may cause performance regression".
  * A summary line is printed at the end, matching the C++ side's summary.

Sentinels printed in logs. Kept as strings (not None) so log lines are
uniform across Python and C++ sides.
"""

import os
import sys
from typing import Dict, Iterable, NamedTuple, Optional

YAML_NOT_CONFIGURED = "<not configured>"
NO_DEFAULT = "<no default>"
UNSET = "<unset>"


class DefaultEnv(NamedTuple):
    """A single default env var, mirroring C++ EnvVar (without condition)."""
    name: str
    default_value: str
    description: str = ""


def inject_envs(
    default_envs: Iterable[DefaultEnv],
    yaml_overrides: Dict[str, str],
    stream=None,
):
    """Inject env vars following the C++ InjectEnvVars pipeline.

    Priority: shell export > YAML environment_variable_config > platform defaults.

    Args:
        default_envs: iterable of DefaultEnv tuples (name, default_value, ...).
            Pass an empty iterable for platforms that have no defaults.
        yaml_overrides: dict parsed from environment_variable_config.<section>.
        stream: output stream for logs (default: sys.stderr).
    """
    if stream is None:
        stream = sys.stderr

    # Materialize the default vector once so we can build a name set.
    default_list = list(default_envs)
    default_names = {d.name for d in default_list}

    # Pass A: YAML-only vars (not in defaults). Use setdefault so shell wins.
    yaml_only_count = 0
    for name, value in yaml_overrides.items():
        if name in default_names:
            continue  # handled in Pass B
        os.environ.setdefault(name, value)
        _log_one(name, default_value=None, yaml_overrides=yaml_overrides, stream=stream)
        yaml_only_count += 1

    # Pass B: default vars, applying YAML override if present.
    yaml_override_count = 0
    for d in default_list:
        if d.name in yaml_overrides:
            yaml_override_count += 1
        value_to_set = yaml_overrides.get(d.name, d.default_value)
        os.environ.setdefault(d.name, value_to_set)
        _log_one(d.name, default_value=d.default_value, yaml_overrides=yaml_overrides, stream=stream)

    # Summary line — matches C++ env_setup_helper.cpp summary.
    total = len(default_list) + yaml_only_count
    print(
        f"[INFO][Env Setup] {total} env vars processed "
        f"(defaults={len(default_list)}, yaml-only={yaml_only_count}, "
        f"yaml-overrides={yaml_override_count})",
        file=stream, flush=True,
    )


def _log_one(
    name: str,
    default_value: Optional[str],
    yaml_overrides: Dict[str, str],
    stream,
):
    """Print recommended / yaml / actual for one var, warn on shell override."""
    has_yaml = name in yaml_overrides
    yaml_val = yaml_overrides.get(name, YAML_NOT_CONFIGURED)
    recommended = default_value if default_value is not None else NO_DEFAULT
    actual = os.environ.get(name, UNSET)

    # Determine the "expected" value: YAML if present, else default.
    expected = yaml_overrides[name] if has_yaml else default_value
    shell_overrode = (
        expected is not None
        and actual != expected
        and actual != UNSET
    )

    if shell_overrode:
        print(
            f"[WARNING][Env Setup] {name} mismatch: recommended={recommended}, "
            f"yaml={yaml_val}, actual={actual}. "
            f"Shell export overrode the configured value — this may cause performance regression.",
            file=stream, flush=True,
        )
    else:
        print(
            f"[INFO][Env Setup] {name} recommended={recommended}, "
            f"yaml={yaml_val}, actual={actual}",
            file=stream, flush=True,
        )
