"""Qwen4's chat format as a `renderers`-style renderer: what the native harness renders a Qwen4 turn with.

Token ids follow Qwen4's official encoder (`encoding_qwen4.py`, Qwen/Qwen4-35B-A3B at c93e56b8), not its
compat Jinja template: each protocol segment is tokenized on its own, and message text with control tokens
disabled (a `<|im_end|>` in a tool output stays text). Layout, reasoning effort `high` (the encoder's default)::

    <|im_start|>system\\nReasoning effort is set to high.[\\n\\n# Tools ...]<|im_end|>\\n
    <|im_start|>system\\n{system prompt}<|im_end|>\\n
    <|im_start|>user\\n{text}<|im_end|>\\n
    <|im_start|>assistant\\n<think>{reasoning}</think>{content}<tool_call>\\n<function=..>..</tool_call><|im_end|>\\n
    <|im_start|>tool\\n{output}\\n<|im_end|>\\n                    (one turn per call, no <tool_response>)
    <|im_start|>assistant\\n<think>                                (generation prompt)

History keeps its reasoning (the encoder's `preserve_thinking` default), so a turn's next prompt is its own
prompt and sampled ids, closed, then the tool turns and the generation prompt (`bridge_to_next_turn`): every
prompt extends the one before it. Calls are read as Qwen4's own tool parser reads them (`qwen4_detector.py`:
values verbatim, typed by the tool's schema). Images: a user or tool message's image part renders as Qwen4's
processor expands it, `<|vision_start|>` + N x `<|image_pad|>` + `<|vision_end|>` with N = (w/32)(h/32); an image's
sides must be multiples of 32 within the processor's pixel bounds (never resized), so N is the image's own. A
message without an image part renders as before, byte for byte. Other media parts are refused.

Importing it registers the `qwen4` family (the package's `__init__` does), so that no byte of the modules
native@1's digest covers changes: every other digest stays. The entry carries this module's sha256, which
the qwen4 digest hashes with it (`spec.harness_digest`)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import families as _families

IM_START, IM_END, THINK_O, THINK_C = "<|im_start|>", "<|im_end|>", "<think>", "</think>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
VISION_START, VISION_END, IMAGE_PAD = "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"
IMAGE_FACTOR = 32                         # patch 16 x spatial merge 2: one token per 32x32 pixels
MIN_PIXELS, MAX_PIXELS = 65536, 16777216  # the image processor's size bounds (preprocessor_config.json)
EFFORTS = ("xhigh", "high", "low", "off")
TOOLS_PROSE = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
TOOLS_PROSE2 = "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
TOOLS_EXAMPLE = ("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n"
                 "</function>\n")


def tokenizer_dir(checkpoint_dir: str) -> str:
    """Qwen4's own tokenizer is remote code; its plain one (same ids) is in `tokenizer-compat/`."""
    compat = Path(checkpoint_dir) / "tokenizer-compat"
    return str(compat) if (compat / "tokenizer.json").is_file() else str(checkpoint_dir)


def _text(content: Any) -> str:
    """A message's text: a string, or text parts joined; any media part is refused (text-only family)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                out.append(part.get("text") or "")
            else:
                raise ValueError(f"the Qwen4 renderer is text only, not a {part.get('type')!r} part"
                                 if isinstance(part, dict) else "unexpected content part")
        return "".join(out)
    return json.dumps(content, ensure_ascii=False)


def _image_uri(part: dict) -> str | None:
    """The data URI of an image part (`{type: image, image}` as native@1 gives it, or `{type: image_url}`)."""
    if part.get("type") == "image":
        return part.get("image") if isinstance(part.get("image"), str) else None
    if part.get("type") == "image_url" and isinstance(part.get("image_url"), dict):
        return part["image_url"].get("url")
    return None


def image_tokens(uri: str) -> int:
    """How many `<|image_pad|>` an image expands to; ValueError for an image the processor would resize."""
    import base64
    import io

    from PIL import Image

    from .images import is_image_uri

    if not is_image_uri(uri):
        raise ValueError("an image part holds an inline image data URI")
    try:
        width, height = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).size
    except Exception as exc:  # noqa: BLE001 - any undecodable image is the env's error
        raise ValueError(f"an image part does not decode: {exc}") from None
    if width % IMAGE_FACTOR or height % IMAGE_FACTOR or not MIN_PIXELS <= width * height <= MAX_PIXELS:
        raise ValueError(f"a {width}x{height} image: sides are multiples of {IMAGE_FACTOR} and the area is within "
                         f"[{MIN_PIXELS}, {MAX_PIXELS}] pixels")
    return (width // IMAGE_FACTOR) * (height // IMAGE_FACTOR)


def has_image(content: Any) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in ("image", "image_url")
                                             for p in content)


def _media_data(previous, media: list):
    """The prompt's images as a `MultiModalData` sidecar, the previous turns' then these ((offset, count, URI));
    no pixels (the engine processes the URIs). None for a prompt without images, as for text."""
    if previous is None and not media:
        return None
    from renderers.base import MultiModalData, PlaceholderRange

    hashes = list((previous.mm_hashes.get("image") or []) if previous is not None else [])
    places = list((previous.mm_placeholders.get("image") or []) if previous is not None else [])
    items = list((previous.mm_items.get("image") or []) if previous is not None else [])
    for offset, count, uri in media:
        hashes.append(hashlib.sha256(uri.encode()).hexdigest()[:32])
        places.append(PlaceholderRange(offset=offset, length=count))
        items.append({"uri": uri})
    return MultiModalData(mm_hashes={"image": hashes}, mm_placeholders={"image": places}, mm_items={"image": items})


def _value(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _arguments(arguments: Any) -> list[tuple[str, Any]]:
    """Ordered (key, value) of a call's arguments: a JSON object string or a dict (the encoder, strict)."""
    if arguments is None or (isinstance(arguments, str) and not arguments.strip()):
        return []
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            raise ValueError(f"tool arguments are not valid JSON: {arguments!r}") from None
    if not isinstance(arguments, dict):
        raise ValueError(f"tool arguments are a JSON object, not {type(arguments).__name__}")
    return list(arguments.items())


def _tool(tool: dict) -> dict:
    if tool.get("type") == "function" and "function" in tool:
        return tool
    return {"type": "function", "function": tool["function"] if "function" in tool else tool}


class Qwen4Renderer:
    """Render, bridge and parse Qwen4 turns with the interface the harness uses from a `renderers`
    renderer (`render`, `bridge_to_next_turn`, `parse_response`, `get_stop_token_ids`, `_token_id`,
    `_tokenizer`). `effort`: the reasoning effort the system turn states (`off` prefills `<think></think>`)."""

    supports_tools = True

    def __init__(self, tokenizer, *, effort: str = "high") -> None:
        from tokenizers import Tokenizer

        if effort not in EFFORTS:
            raise ValueError(f"reasoning effort {effort!r}: one of {EFFORTS}")
        self.effort = effort
        self._tokenizer = tokenizer
        # Private copies, one per setting: the shared tokenizer's split_special_tokens is a toggle (not thread safe).
        self._markup = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
        self._plain = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
        self._markup.encode_special_tokens, self._plain.encode_special_tokens = False, True
        self._im_start, self._im_end = self._token_id(IM_START), self._token_id(IM_END)
        self._endoftext = self._token_id("<|endoftext|>")
        self._think, self._think_end = self._token_id(THINK_O), self._token_id(THINK_C)
        self._tool_call, self._tool_call_end = self._token_id(TOOL_CALL_O), self._token_id(TOOL_CALL_C)
        self._image_pad = self._token_id(IMAGE_PAD)

    def _token_id(self, token: str) -> int:
        tid = self._tokenizer.convert_tokens_to_ids(token)
        if not isinstance(tid, int) or tid == self._tokenizer.unk_token_id:
            raise ValueError(f"special token {token!r} is not in the tokenizer")
        return tid

    def get_stop_token_ids(self) -> list[int]:
        return [self._im_end, self._endoftext]

    # -- segments ----------------------------------------------------------------------------------------------

    def _sp(self, out: list[int], text: str) -> None:
        """Protocol markup: control tokens recognized."""
        if text:
            out.extend(self._markup.encode(text, add_special_tokens=False).ids)

    def _dt(self, out: list[int], text: str) -> None:
        """Message text: control tokens never recognized."""
        if text:
            out.extend(self._plain.encode(text, add_special_tokens=False).ids)

    def _system(self, out: list[int], text: str, tools: list[dict] | None) -> None:
        self._sp(out, f"{IM_START}system\n")
        self._dt(out, text)
        if tools:
            if text:
                self._sp(out, "\n\n")
            self._sp(out, TOOLS_PROSE)
            for tool in tools:
                self._dt(out, json.dumps(_tool(tool), ensure_ascii=False))
                self._sp(out, "\n")
            self._sp(out, TOOLS_PROSE2)
            self._sp(out, f"{TOOL_CALL_O}\n")
            self._dt(out, TOOLS_EXAMPLE)
            self._sp(out, TOOL_CALL_C)
        self._sp(out, f"{IM_END}\n")

    def _message(self, out: list[int], message: dict, media: list | None = None) -> None:
        role = message.get("role")
        if role == "developer":
            role = "system"
        if role == "system":
            self._sp(out, f"{IM_START}system\n")
            self._dt(out, _text(message.get("content")))
            self._sp(out, f"{IM_END}\n")
        elif role == "user":
            self._sp(out, f"{IM_START}user\n")
            self._content(out, message.get("content"), media)
            self._sp(out, f"{IM_END}\n")
        elif role == "tool":
            self._sp(out, f"{IM_START}tool\n")
            self._content(out, message.get("content"), media)
            self._sp(out, f"\n{IM_END}\n")
        elif role == "assistant":
            self._assistant(out, message)
        else:
            raise ValueError(f"unsupported message role {role!r}")

    def _content(self, out: list[int], content: Any, media: list | None = None) -> None:
        """A user or tool message's content: as text, or (with an image part) part by part as the encoder
        segments it, each text part on its own and each image expanded; each image's (offset, count, URI) goes
        to ``media``."""
        if not has_image(content):
            self._dt(out, _text(content))
            return
        for part in content:
            if isinstance(part, str):
                self._dt(out, part)
            elif part.get("type") == "text":
                self._dt(out, part.get("text") or "")
            elif part.get("type") in ("image", "image_url"):
                uri = _image_uri(part)
                if uri is None:
                    raise ValueError("an image part holds an inline image data URI")
                n = image_tokens(uri)
                self._sp(out, VISION_START)
                if media is not None:
                    media.append((len(out), n, uri))
                out.extend([self._image_pad] * n)
                self._sp(out, VISION_END)
            else:
                raise ValueError(f"the Qwen4 renderer reads text and image parts, not a {part.get('type')!r} part")

    def _assistant(self, out: list[int], message: dict) -> None:
        # One tight think block per historical turn; reasoning and content lose their outer whitespace.
        reasoning = message.get("reasoning_content", message.get("reasoning"))
        reasoning = _text(reasoning).strip()
        content = _text(message.get("content")).strip()
        self._sp(out, f"{IM_START}assistant\n")
        self._sp(out, THINK_O)
        self._dt(out, reasoning)
        self._sp(out, THINK_C)
        self._dt(out, content)
        for call in message.get("tool_calls") or []:
            function = call["function"] if isinstance(call.get("function"), dict) else call
            body = ["<function=", function.get("name", ""), ">\n"]
            for key, value in _arguments(function.get("arguments")):
                body += ["<parameter=", _value(key), ">\n", _value(value), "\n</parameter>\n"]
            body.append("</function>\n")
            self._sp(out, f"{TOOL_CALL_O}\n")
            self._dt(out, "".join(body))
            self._sp(out, TOOL_CALL_C)
        self._sp(out, IM_END)
        self._sp(out, "\n")

    def _generation_prompt(self, out: list[int]) -> None:
        self._sp(out, f"{IM_START}assistant\n")
        self._sp(out, THINK_O)
        if self.effort == "off":
            self._sp(out, THINK_C)

    # -- the renderer interface ----------------------------------------------------------------------------------

    def render(self, messages: list[dict], *, tools: list[dict] | None = None, add_generation_prompt: bool = False):
        """A whole conversation: the effort system turn (with the tools), then each message in order."""
        from renderers.base import RenderedTokens

        if not messages:
            raise ValueError("No messages provided.")
        ids: list[int] = []
        indices: list[int] = []

        def emit(k: int, render) -> None:
            start = len(ids)
            render(ids)
            indices.extend([k] * (len(ids) - start))

        media: list = []
        emit(-1, lambda out: self._system(out, f"Reasoning effort is set to {self.effort}.", tools))
        for k, message in enumerate(messages):
            emit(k, lambda out, m=message: self._message(out, m, media))
        if add_generation_prompt:
            emit(-1, self._generation_prompt)
        return RenderedTokens(token_ids=ids, message_indices=indices,
                              message_roles=[m.get("role") or "" for m in messages],
                              multi_modal_data=_media_data(None, media))

    def render_ids(self, messages, *, tools=None, add_generation_prompt: bool = False) -> list[int]:
        return self.render(messages, tools=tools, add_generation_prompt=add_generation_prompt).token_ids

    def bridge_to_next_turn(self, previous_prompt_ids, previous_completion_ids, new_messages, *, tools=None,
                            previous_multi_modal_data=None):
        """The next prompt: the previous prompt and its sampled ids up to their last close (a capped turn
        gets `<|im_end|>`), then the new non-assistant messages and the generation prompt. None when there
        is nothing to bridge from or to, or a new message is an assistant turn."""
        from renderers.base import RenderedTokens, trim_to_turn_close

        if not previous_prompt_ids or not new_messages or any(m.get("role") == "assistant" for m in new_messages):
            return None
        ids = trim_to_turn_close(list(previous_prompt_ids), list(previous_completion_ids),
                                 {self._im_end, self._endoftext}, synthesize_close=self._im_end)
        self._sp(ids, "\n")                           # the closed turn's trailing newline
        indices = [-1] * len(ids)
        media: list = []
        for k, message in enumerate(new_messages):
            mark = len(ids)
            self._message(ids, message, media)
            indices += [k] * (len(ids) - mark)
        mark = len(ids)
        self._generation_prompt(ids)
        indices += [-1] * (len(ids) - mark)
        return RenderedTokens(token_ids=ids, message_indices=indices,
                              message_roles=[m.get("role") or "" for m in new_messages],
                              multi_modal_data=_media_data(previous_multi_modal_data, media))

    def _decode(self, ids) -> str:
        return self._tokenizer.decode(list(ids), skip_special_tokens=False) if ids else ""

    def parse_response(self, token_ids, *, tools=None):
        """Reasoning, content and calls of a turn's sampled ids, read as Qwen4's own parser reads them
        (`qwen4_detector.py`): a parameter's value is verbatim (no whitespace stripped), typed by its schema.
        The ids start inside the reasoning (the prompt opened `<think>`; a leading `<think>` is skipped):
        with no `</think>` the turn is all reasoning and calls nothing. Every `<tool_call>` block is one
        attempt: unclosed, or not `<function=name>` markup, it has no name (never a call)."""
        from renderers.base import ParsedResponse, ParsedToolCall, ToolCallParseStatus

        ids = [int(t) for t in token_ids]
        stops = {self._im_end, self._endoftext}
        ids = next((ids[:k] for k, t in enumerate(ids) if t in stops), ids)
        start, reasoning = 0, None
        if self.effort != "off" or self._think in ids[:1]:
            skip = 1 if ids[:1] == [self._think] else 0
            if self._think_end not in ids:
                return ParsedResponse(content="", reasoning_content=self._decode(ids[skip:]), tool_calls=[])
            close = ids.index(self._think_end)
            reasoning, start = self._decode(ids[skip:close]), close + 1
        first = next((k for k in range(start, len(ids)) if ids[k] == self._tool_call), len(ids))
        calls, k = [], first
        while k < len(ids):
            end = next((j for j in range(k + 1, len(ids)) if ids[j] == self._tool_call_end), None)
            if end is None:
                calls.append(ParsedToolCall(raw=self._decode(ids[k + 1:]), token_span=(k, len(ids)),
                                            status=ToolCallParseStatus.UNCLOSED_BLOCK))
                break
            raw = self._decode(ids[k + 1:end])
            calls.append(_call(raw, (k, end + 1), tools))
            k = next((j for j in range(end + 1, len(ids)) if ids[j] == self._tool_call), len(ids))
        return ParsedResponse(content=self._decode(ids[start:first]), reasoning_content=reasoning, tool_calls=calls)


_CALL_RE = re.compile(r"\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n", re.DOTALL)
_ARG_RE = re.compile(r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>", re.DOTALL)


def _schema_type(schema: Any) -> str | None:
    """The JSON-Schema type a parameter value is read as (`qwen4_detector._schema_type`)."""
    if not isinstance(schema, dict):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(item).lower() for item in direct if item != "null"), "null")
    for union in ("anyOf", "oneOf"):
        if isinstance(schema.get(union), list):
            kinds = [_schema_type(choice) for choice in schema[union]]
            return next((kind for kind in kinds if kind and kind != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if isinstance(schema.get("enum"), list):
        values = [item for item in schema["enum"] if item is not None]
        if not values:
            return "null"
        for kind, test in (("string", lambda v: isinstance(v, str)), ("boolean", lambda v: isinstance(v, bool)),
                           ("integer", lambda v: isinstance(v, int) and not isinstance(v, bool)),
                           ("number", lambda v: isinstance(v, (int, float)) and not isinstance(v, bool))):
            if all(test(item) for item in values):
                return kind
    return None


_TYPED = {"integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
          "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
          "boolean": lambda v: isinstance(v, bool), "object": lambda v: isinstance(v, dict),
          "array": lambda v: isinstance(v, list), "null": lambda v: v is None}


def _value_of(raw: str, schema: Any) -> tuple[Any, bool]:
    """A parameter's value (`qwen4_detector._decode_value`), and whether a typed parameter fell back to its
    raw text."""
    kind = _schema_type(schema)
    if kind == "string":
        return raw, False
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw, kind is not None
    if kind == "integer" and isinstance(value, float) and value.is_integer():
        return int(value), False
    if kind in _TYPED and not _TYPED[kind](value):
        return raw, True
    return value, False


def _properties(name: str, tools) -> dict:
    for tool in tools or []:
        function = tool.get("function", tool) if isinstance(tool, dict) else {}
        if function.get("name") == name:
            properties = (function.get("parameters") or {}).get("properties") or {}
            return properties if isinstance(properties, dict) else {}
    return {}


def _call(raw: str, span: tuple[int, int], tools):
    """One closed `<tool_call>` block: its name and arguments, or a nameless attempt."""
    from renderers.base import ParsedToolCall, ToolCallParseStatus

    match = _CALL_RE.fullmatch(raw)
    if match is None:
        return ParsedToolCall(raw=raw, token_span=span, status=ToolCallParseStatus.MALFORMED_STRUCTURE)
    name = match.group("name").strip()
    if not name:
        return ParsedToolCall(raw=raw, token_span=span, status=ToolCallParseStatus.MISSING_NAME)
    schemas, arguments, fallback = _properties(name, tools), {}, False
    for parameter in _ARG_RE.finditer(match.group("body").replace("\r\n", "\n")):
        value, fell_back = _value_of(parameter.group("value"), schemas.get(parameter.group("key")))
        arguments[parameter.group("key")] = value
        fallback = fallback or fell_back
    return ParsedToolCall(raw=raw, name=name, arguments=arguments, token_span=span,
                          status=ToolCallParseStatus.INVALID_JSON if fallback else ToolCallParseStatus.OK)


def build_renderer(checkpoint_dir: str, *, effort: str = "high") -> Qwen4Renderer:
    """The Qwen4 renderer over a checkpoint's plain tokenizer (`tokenizer_dir`)."""
    from importlib.metadata import version

    from .qwen import RENDERERS_VERSION

    installed = version("renderers")
    if installed != RENDERERS_VERSION:  # its parse records and turn-close helper
        raise ValueError(f"the Qwen4 renderer parses with renderers=={RENDERERS_VERSION}, not the installed {installed}")
    from transformers import AutoTokenizer

    return Qwen4Renderer(AutoTokenizer.from_pretrained(tokenizer_dir(checkpoint_dir)), effort=effort)


@dataclass(frozen=True)
class ModuleFamily(_families.Family):
    """A family rendered by a module of this package: the entry carries the module's sha256."""

    renderer_sha256: str = ""


QWEN4_RENDERER = "reliquary-harness:qwen4@1"
QWEN4 = ModuleFamily("qwen4", QWEN4_RENDERER, True, hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
"""Reads images: native@1 shows an env's image blocks as images (a text env renders as before)."""


def register() -> None:
    """Add `qwen4` to `families.FAMILIES` and `Qwen/Qwen4-` to its model prefixes (idempotent)."""
    _families.FAMILIES.setdefault(QWEN4.name, QWEN4)
    if all(name != QWEN4.name for _, name in _families.MODEL_PREFIXES):
        _families.MODEL_PREFIXES = (*_families.MODEL_PREFIXES, ("Qwen/Qwen4-", QWEN4.name))


register()

__all__ = ["EFFORTS", "IMAGE_PAD", "QWEN4", "QWEN4_RENDERER", "ModuleFamily", "Qwen4Renderer", "build_renderer",
           "has_image", "image_tokens", "register", "tokenizer_dir"]
