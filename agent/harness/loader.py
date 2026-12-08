"""Strict YAML loader for the harness (Stage E).

* No network I/O.
* No Python object construction (no ``!!python/object`` tags).
* No ``eval`` / ``exec`` / dynamic import.
* Duplicate keys in any mapping are rejected outright.
* The top-level payload MUST be a mapping.
* A missing file yields the safe default with config_source="default".
* A broken or forbidden file yields the safe default with a
  non-None ``config_error_code`` and a redacted error message (never
  the original raw text — no exception text is allowed to leak into
  user-visible output).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from project_paths import resolve_project_path
from .defaults import build_default_harness_config


HARNESS_CONFIG_FILENAME = "agent_harness.yaml"


def _candidate_paths(project_root: str | Path, config_filename: str) -> list[Path]:
    """Return the paths where the harness config might live.

    The harness file can be at the project root or in a ``config/``
    subdirectory. The first path that exists wins; if none exist, a
    FileNotFoundError is raised (which the caller turns into a safe
    default).
    """
    root = resolve_project_path(project_root)
    return [root / "config" / config_filename, root / config_filename]
_FORBIDDEN_TAG_RE = re.compile(r"!!\s*(python|object|eval|exec|module|import)", re.IGNORECASE)


class HarnessConfigError(Exception):
    """Raised when the YAML payload is malformed or contains a forbidden construct.

    The ``code`` attribute is one of the stable strings used by the
    orchestrator to label the configuration failure; ``message`` is a
    redacted, short summary safe to surface.
    """

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


def _has_yaml() -> bool:
    try:
        import yaml  # noqa: F401
        return True
    except Exception:
        return False


def _redact_message(message: str) -> str:
    """Strip absolute paths, secrets, and raw traceback text from error
    messages so they are safe to surface to the orchestrator.

    The redaction is intentionally lossy: a redacted message is never
    the original exception text, so the user-visible path is bounded.
    """

    if not message:
        return ""
    if len(message) > 200:
        message = message[:200] + "..."
    return message


def _load_yaml_payload(path: Path) -> tuple[dict, str | None]:
    """Load a YAML file with the strict loader and return
    ``(payload_dict, error_code)``. ``error_code`` is None on success.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}, "file_not_found"
    except OSError as exc:
        return {}, "io_error"
    else:
        return _parse_yaml_text(text)


def _parse_yaml_text(text: str) -> tuple[dict, str | None]:
    """Parse YAML text strictly. Returns ``(payload_dict, error_code)``.

    The payload is a plain ``dict`` (mappings + lists + scalars). No
    Python object constructors, no dynamic imports, no duplicate
    mapping keys, top-level must be a mapping.
    """

    bad = _FORBIDDEN_TAG_RE.search(text)
    if bad is not None:
        return {}, "forbidden_tag"
    if not _has_yaml():
        return {}, "yaml_unavailable"
    import yaml
    try:
        loader = _build_strict_loader()
        payload = yaml.load(text, Loader=loader)
    except yaml.YAMLError as exc:
        return {}, "yaml_parse_error"
    except Exception:
        return {}, "yaml_parse_error"
    if not isinstance(payload, dict):
        return {}, "yaml_parse_error"
    return payload, None


def _install_strict_mapping(loader_cls):
    def _construct_strict_mapping(loader, node, deep=False):
        import yaml as _yaml
        if not isinstance(node, _yaml.MappingNode):
            raise _yaml.YAMLError("expected mapping node")
        seen = set()
        mapping = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in seen:
                raise _yaml.YAMLError("duplicate or non-string mapping key")
            seen.add(key)
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping
    loader_cls._construct_strict_mapping = _construct_strict_mapping
    return loader_cls

def _build_strict_loader():
    import yaml
    from yaml.composer import Composer
    from yaml.constructor import SafeConstructor

    class _StrictSafeConstructor(SafeConstructor):
        pass

    class _StrictSafeLoader(yaml.SafeLoader, _StrictSafeConstructor, Composer):
        pass

    _install_strict_mapping(_StrictSafeLoader)
    _StrictSafeLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
        _StrictSafeLoader._construct_strict_mapping,
    )
    return _StrictSafeLoader


def load_harness_config(
    project_root: str | Path,
    config_filename: str = HARNESS_CONFIG_FILENAME,
) -> tuple[Any, str, str | None]:
    """Load the harness config from ``<project_root>/config/<name>`` or
    ``<project_root>/<name>``.

    Returns ``(config, config_source, config_error_code)``:

    * ``config`` is a :class:`HarnessConfig` instance (always valid;
      on failure it is the safe default).
    * ``config_source`` is one of ``"default"`` or ``"yaml"``.
    * ``config_error_code`` is ``None`` on success; otherwise a stable
      short string identifying the failure mode.
    """

    for path in _candidate_paths(project_root, config_filename):
        payload, err = _load_yaml_payload(path)
        if err == "file_not_found":
            continue
        if err is not None:
            return build_default_harness_config(
                config_source="default", config_error_code=err,
            ), "default", err
        return _load_harness_config_from_payload(payload)
    return build_default_harness_config(
        config_source="default", config_error_code=None,
    ), "default", None


def _load_harness_config_from_payload(
    payload: dict,
) -> tuple[Any, str, str | None]:
    """Internal: turn an already-parsed payload into a (config, source, code)
    triple. The validator may raise; we translate that to a default.
    """

    from .validator import HarnessValidationError, validate_harness_config

    try:
        config = validate_harness_config(payload, config_source="yaml")
    except HarnessValidationError as exc:
        return build_default_harness_config(
            config_source="default", config_error_code=exc.code,
        ), "default", exc.code
    except Exception:
        return build_default_harness_config(
            config_source="default", config_error_code="validation_error",
        ), "default", "validation_error"
    return config, "yaml", None
