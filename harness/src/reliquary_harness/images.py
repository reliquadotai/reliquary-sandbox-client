"""Images in an env server's observation, as a vision model is shown them.

A `step` call's signed output is the server's answer as JSON text; an image in it is a data URI string
(`data:image/png;base64,...`) or an object `{"type": "image", "data": <base64>, "mime": "image/png"}`, and with
`mcp` (openenv-mcp-vl@2) also an MCP tool's ImageContent `{"type": "image", "data", "mimeType"[, "annotations",
"_meta"]}`. A harness
that shows images (`observation.images`) turns that text into content parts: the JSON with each image replaced by
`<image k>` (k from 1, in the order a canonical walk meets them: object keys sorted, list items in order), then
the images in that order. A function of the signed text alone: miner and validator render the same parts.
"""
from __future__ import annotations

import json
import re
from typing import Any

_DATA_URI = re.compile(r"\Adata:image/(png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/=\s]+\Z")
MAX_IMAGES = 32


_MCP_IMAGE_KEYS = {"type", "data", "mimeType", "annotations", "_meta"}


def is_image_uri(value: Any) -> bool:
    """`value` is an inline image (png, jpeg, webp or gif data URI)."""
    return isinstance(value, str) and _DATA_URI.match(value) is not None


def _image_uri(value: Any, mcp: bool = False) -> str | None:
    if isinstance(value, str) and _DATA_URI.match(value):
        return value
    if not isinstance(value, dict) or value.get("type") != "image" or not isinstance(value.get("data"), str):
        return None
    if set(value) <= {"type", "data", "mime"}:
        mime = value.get("mime", "image/png")
    elif mcp and set(value) <= _MCP_IMAGE_KEYS and isinstance(value.get("mimeType"), str):
        mime = value["mimeType"]
    else:
        return None
    uri = f"data:{mime};base64,{value['data']}"
    return uri if _DATA_URI.match(uri) else None


def split_images(text: str, mcp: bool = False) -> tuple[str, list[str]]:
    """The observation with its images replaced by `<image k>`, and the images as data URIs. Text that is not
    JSON, or holds no image, comes back as it is."""
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return text, []
    images: list[str] = []

    def walk(node: Any) -> Any:
        uri = _image_uri(node, mcp)
        if uri is not None and len(images) < MAX_IMAGES:
            images.append(uri)
            return f"<image {len(images)}>"
        if isinstance(node, dict):
            return {key: walk(node[key]) for key in sorted(node)}
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node

    replaced = walk(value)
    if not images:
        return text, []
    return json.dumps(replaced, sort_keys=True, separators=(",", ":"), ensure_ascii=False), images


_URI_IN_TEXT = re.compile(r"data:image/(?:png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/=]+")


def prompt_images(text: str) -> tuple[str, list[str]]:
    """A task prompt with every data URI in it replaced by `<image k>` (in order), and those images: how an image
    harness shows a task whose prompt holds images (an env's initial observation, frozen into its prompt)."""
    images: list[str] = []

    def take(match: re.Match) -> str:
        if len(images) >= MAX_IMAGES:
            return match.group(0)
        images.append(match.group(0))
        return f"<image {len(images)}>"

    stripped = _URI_IN_TEXT.sub(take, text)
    return stripped, images


def content_parts(text: str, mcp: bool = False) -> str | list[dict[str, Any]]:
    """A tool message's content: the text as is, or text and image parts when it carries images."""
    stripped, images = split_images(text, mcp)
    if not images:
        return text
    return [{"type": "text", "text": stripped}, *({"type": "image", "image": uri} for uri in images)]


def engine_prompt(ids: list[int], image_pad_id: int) -> list[int]:
    """What a vLLM engine is given for a prompt holding images: each run of image placeholder tokens collapsed to
    one, which the engine expands again from the images it is passed (measured on vLLM 0.29 with Qwen3.5: the
    engine's prompt then equals the rendered one, token for token)."""
    return [t for i, t in enumerate(ids) if not (t == image_pad_id and i > 0 and ids[i - 1] == image_pad_id)]


def decode_image(uri: str):
    """A data URI's image, as an engine takes it (PIL, RGB)."""
    import base64
    import io

    from PIL import Image

    return Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert("RGB")


__all__ = ["MAX_IMAGES", "content_parts", "decode_image", "engine_prompt", "is_image_uri", "prompt_images", "split_images"]
