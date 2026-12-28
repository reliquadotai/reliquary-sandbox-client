"""The env spec (`reliquary-env/1`) a `reliquary-tools/3` session signs in record 0.

The gateway builds it from the frozen task: the functions the model may call (JSON
schemas, `$ref` inlined), the first user message as text and image blocks, and the
modalities those blocks use. Miner and validator both render from the signed copy.

Standard library only (the size check imports `attest.canonical` when it runs).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

ENV_SPEC_FORMAT = "reliquary-env/1"
MAX_ENV_SPEC_BYTES = 8 * 1024**2
"""Bound on the canonical JSON of a spec."""
MAX_FUNCTIONS = 256
MAX_FIRST_MESSAGE_IMAGES = 8
ROUTES = frozenset({"exec", "step", "mcp", "task"})
"""How the gateway runs a function: a command in the box, an OpenEnv action, an MCP call, a tool of a customer
task (its in-box runner, as the grader uid)."""

FUNCTION_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}")
DATA_URI = re.compile(r"data:image/(?:png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/]+={0,2}")
"""An inline image, as prompts and tool outputs carry them."""

_KEYS = frozenset({"format", "instructions", "functions", "first_message", "modalities"})
_FUNCTION_KEYS = frozenset({"name", "description", "parameters"})
_MODALITIES = (["text"], ["image", "text"])


class EnvSpecError(ValueError):
    """An env spec does not have the documented shape."""


def is_data_uri(value: Any) -> bool:
    return isinstance(value, str) and DATA_URI.fullmatch(value) is not None


def _has_ref(value: Any) -> bool:
    if isinstance(value, Mapping):
        return "$ref" in value or any(_has_ref(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_ref(item) for item in value)
    return False


def _check_function(function: Any) -> str:
    if not isinstance(function, Mapping) or set(function) != _FUNCTION_KEYS:
        raise EnvSpecError("a function is exactly {name, description, parameters}")
    name, parameters = function["name"], function["parameters"]
    if not isinstance(name, str) or not FUNCTION_NAME.fullmatch(name):
        raise EnvSpecError(f"invalid function name {name!r}")
    if not isinstance(function["description"], str):
        raise EnvSpecError(f"function {name!r}: the description must be a string")
    if not isinstance(parameters, Mapping) or parameters.get("type") != "object":
        raise EnvSpecError(f"function {name!r}: parameters must be an object schema")
    if _has_ref(parameters):
        raise EnvSpecError(f"function {name!r}: parameters must have every $ref inlined")
    return name


def _block_type(block: Any) -> str:
    if isinstance(block, Mapping) and block.get("type") == "text" and set(block) == {"type", "text"}:
        if isinstance(block["text"], str):
            return "text"
    if isinstance(block, Mapping) and block.get("type") == "image" and set(block) == {"type", "data"}:
        if is_data_uri(block["data"]):
            return "image"
    raise EnvSpecError("a first-message block is {type: text, text} or {type: image, data: <data URI>}")


def check_env_spec(value: Any) -> dict[str, Any]:
    """`value` unchanged when it is a well-formed `reliquary-env/1` spec; EnvSpecError otherwise."""
    if not isinstance(value, Mapping) or set(value) != _KEYS:
        raise EnvSpecError(f"an env spec has exactly the keys {sorted(_KEYS)}")
    if value["format"] != ENV_SPEC_FORMAT:
        raise EnvSpecError(f"unknown env spec format {value['format']!r}")
    if not isinstance(value["instructions"], str):
        raise EnvSpecError("instructions must be a string")
    functions = value["functions"]
    if not isinstance(functions, list) or len(functions) > MAX_FUNCTIONS:
        raise EnvSpecError(f"functions must be a list of at most {MAX_FUNCTIONS}")
    names = [_check_function(function) for function in functions]
    if len(set(names)) != len(names):
        raise EnvSpecError("function names must be distinct")
    first = value["first_message"]
    if not isinstance(first, list) or not first:
        raise EnvSpecError("the first message must be a non-empty list of blocks")
    types = [_block_type(block) for block in first]
    if types.count("image") > MAX_FIRST_MESSAGE_IMAGES:
        raise EnvSpecError(f"the first message has more than {MAX_FIRST_MESSAGE_IMAGES} images")
    modalities = value["modalities"]
    if modalities not in _MODALITIES or modalities != sorted(set(types)):
        raise EnvSpecError("modalities must be the first message's block types, sorted")
    from .attest.canonical import CanonicalError, canonical_json

    try:
        size = len(canonical_json(value if isinstance(value, dict) else dict(value)))
    except (CanonicalError, TypeError, RecursionError) as exc:
        raise EnvSpecError("an env spec must be canonical JSON") from exc
    if size > MAX_ENV_SPEC_BYTES:
        raise EnvSpecError(f"an env spec is at most {MAX_ENV_SPEC_BYTES} bytes")
    return value


def function_names(env_spec: Mapping[str, Any]) -> tuple[str, ...]:
    """The spec's function names, sorted: the offered set of a `reliquary-tools/3` session."""
    return tuple(sorted(function["name"] for function in env_spec["functions"]))


def blocks_from_text(text: str) -> list[dict[str, str]]:
    """`text` as first-message blocks: each inline image URI cut out as an image block, in
    order, up to MAX_FIRST_MESSAGE_IMAGES (later ones stay in the text); empty text dropped."""
    blocks: list[dict[str, str]] = []
    position = 0
    for count, match in enumerate(DATA_URI.finditer(text)):
        if count == MAX_FIRST_MESSAGE_IMAGES:
            break
        if match.start() > position:
            blocks.append({"type": "text", "text": text[position:match.start()]})
        blocks.append({"type": "image", "data": match.group()})
        position = match.end()
    if position < len(text):
        blocks.append({"type": "text", "text": text[position:]})
    return blocks
