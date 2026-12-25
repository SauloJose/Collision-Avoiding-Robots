"""Configuration files of the benchmark: the options of the command line, saved in a YAML.

A configuration file holds the same options as the command line. Each key is the name of an
option without the leading dashes, with ``_`` or ``-`` (``max_steps`` or ``max-steps`` for
``--max-steps``):

    method: orca
    environment: [0, 1]
    episodes: 30
    steptime: 50

Without ``--config``, the runner reads ``projects/BENCHMARK/configs/default.yaml`` (the folder of
``entry.py``). ``--config <name>`` reads ``configs/<name>.yaml`` in its place, and
``--config <path>`` any other file (a relative path starts at the folder where the command
runs). Each value is read as if it had been typed on the command line: same types, same
choices, and paths that the runner resolves as it does those of the command line. ``null``, or
a key left out, keeps the default of the command line.

The values come, in order of priority: the command line, the file, the defaults of the parser.
An option typed on the command line replaces the value of the file, as a parameter given with
``-p`` replaces the one of the ``--params-file`` in ROS 2. When it belongs to a mutually
exclusive group (``--method``/``--many-methods``, ``--environment``/``--scenarios``), it
replaces the whole group of the file.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
# Folder of the configuration files that --config finds by name, and of the one read without it.
CONFIG_DIR = ROOT_DIR / "projects" / "BENCHMARK" / "configs"
DEFAULT_CONFIG = "default.yaml"
# Destination of --config in the parser: it cannot be set inside a file.
CONFIG_DEST = "config"

_UNSET = object()  # marks the options that were not typed on the command line


class ConfigFileError(ValueError):
    """A configuration file that does not exist or has an invalid option."""


def resolve_config(name_or_path: str | Path, config_dir: Path = CONFIG_DIR) -> Path:
    """Path of a configuration file: a file, or the name of one of config_dir.

    ``default`` and ``default.yaml`` are ``config_dir/default.yaml``, unless a file with that
    name exists in the current folder.
    """
    path = Path(name_or_path).expanduser()  # PowerShell does not replace the ~, as bash does
    if not path.is_file() and path.parent == Path("."):
        path = config_dir / (path.name if path.suffix else f"{path.name}.yaml")
    if not path.is_file():
        available = ", ".join(sorted(p.stem for p in Path(config_dir).glob("*.yaml"))) or "none"
        raise ConfigFileError(
            f"Configuration file not found: {name_or_path} "
            f"(the ones of {config_dir}: {available})."
        )
    return path.resolve()


def file_options(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    """Keys a configuration file accepts: the long options of the parser, without the dashes.

    The negative form of a boolean option (``--no-render``) is not a key: the file gives
    ``render: false``. ``--help`` and ``--config`` are not keys either.
    """
    options: dict[str, argparse.Action] = {}
    for action in parser._actions:
        if action.dest in (argparse.SUPPRESS, "help", CONFIG_DEST):
            continue
        for flag in action.option_strings:
            negative = isinstance(action, argparse.BooleanOptionalAction) and flag.startswith(
                "--no-"
            )
            if flag.startswith("--") and not negative:
                options[flag[2:].replace("-", "_")] = action
    return options


def _convert(action: argparse.Action, key: str, value: Any) -> Any:
    """Value of a key of the file, converted and checked as the command line does."""
    if action.nargs == 0:  # flag: --render / --no-render
        if not isinstance(value, bool):
            raise ConfigFileError(f"{key}: expected true or false, got {value!r}.")
        return value

    many = action.nargs in ("+", "*") or isinstance(action.nargs, int)
    if many:
        items = list(value) if isinstance(value, list) else [value]
        if isinstance(action.nargs, int) and len(items) != action.nargs:
            raise ConfigFileError(f"{key}: expected a list of {action.nargs} values, got {value!r}.")
        if action.nargs == "+" and not items:
            raise ConfigFileError(f"{key}: expected at least one value.")
    elif isinstance(value, list):
        raise ConfigFileError(f"{key}: expected a single value, got the list {value!r}.")
    else:
        items = [value]

    converted = []
    for item in items:
        if isinstance(item, (list, dict)):
            raise ConfigFileError(f"{key}: invalid value {item!r}.")
        # Same conversion as a value typed on the command line (2.5 is not a valid int).
        text = str(item)
        try:
            item = action.type(text) if action.type is not None else text
        except (TypeError, ValueError):
            raise ConfigFileError(f"{key}: invalid value {text!r}.") from None
        if action.choices is not None and item not in action.choices:
            choices = ", ".join(str(choice) for choice in action.choices)
            raise ConfigFileError(f"{key}: invalid choice {item!r} (choose from {choices}).")
        converted.append(item)
    return converted if many else converted[0]


def read_config(path: str | Path, parser: argparse.ArgumentParser) -> dict[str, Any]:
    """Values of a configuration file, by destination of the parser (keys set to null are left out)."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigFileError(f"{path}: invalid YAML: {exc}") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigFileError(f"{path}: expected one option per line (key: value).")

    options = file_options(parser)
    values: dict[str, Any] = {}
    keys: dict[str, str] = {}  # destination -> key of the file
    for raw_key, value in data.items():
        key = str(raw_key).replace("-", "_")
        action = options.get(key)
        if action is None:
            raise ConfigFileError(
                f"{path}: unknown option {raw_key!r}. Options: {', '.join(sorted(options))}."
            )
        if action.dest in keys:  # e.g. environment and cenario
            raise ConfigFileError(f"{path}: {raw_key!r} and {keys[action.dest]!r} are the same option.")
        keys[action.dest] = str(raw_key)
        if value is not None:
            try:
                values[action.dest] = _convert(action, str(raw_key), value)
            except ConfigFileError as exc:
                raise ConfigFileError(f"{path}: {exc}") from None

    for group in parser._mutually_exclusive_groups:
        both = [keys[a.dest] for a in group._group_actions if a.dest in values]
        if len(both) > 1:
            raise ConfigFileError(f"{path}: {' and '.join(both)} cannot be used together.")
    return values


def parse_args(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
    config_dir: Path = CONFIG_DIR,
) -> tuple[argparse.Namespace, Path | None]:
    """Parses the command line over a configuration file.

    The file is the one of --config or, without it, config_dir/DEFAULT_CONFIG, if it exists.
    Returns the options, as ``parser.parse_args`` does, and the path of the file that was read
    (None when there is none). The parser must have a ``--config`` option whose destination is
    CONFIG_DEST.
    """
    # Only what was typed: the options that were left out keep _UNSET instead of the default.
    blank = {a.dest: _UNSET for a in parser._actions if a.default is not argparse.SUPPRESS}
    typed = parser.parse_args(argv, namespace=argparse.Namespace(**blank))
    given = {dest: value for dest, value in vars(typed).items() if value is not _UNSET}

    if given.get(CONFIG_DEST) is not None:
        config_path = resolve_config(given[CONFIG_DEST], config_dir)
    else:
        default = Path(config_dir) / DEFAULT_CONFIG
        config_path = default.resolve() if default.is_file() else None
    from_file: dict[str, Any] = {}
    if config_path is not None:
        from_file = read_config(config_path, parser)
        # One option of a group typed on the command line replaces the whole group of the file.
        for group in parser._mutually_exclusive_groups:
            dests = {a.dest for a in group._group_actions}
            if dests & given.keys():
                for dest in dests:
                    from_file.pop(dest, None)

    values = vars(parser.parse_args([]))  # the defaults, converted by argparse
    values.update(from_file)
    values.update(given)
    return argparse.Namespace(**values), config_path
