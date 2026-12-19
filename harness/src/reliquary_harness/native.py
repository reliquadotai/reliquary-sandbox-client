"""`native@1`: the generic harness. The env spec signed in record 0 (`reliquary_sandbox.env_spec`)
names the instructions, the functions and the first message; the model's family names the
template. Each call goes out under the name the model wrote.

Content blocks (`reliquary-content/1`: the first message, each call's answer) are `{"type": "text", "text"}`
or `{"type": "image", "data": <data URI>}`. A family that reads images is shown image blocks as images;
any other is shown IMAGE_NOT_READ in their place."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .families import QWEN4_RENDERER, Family, get_family
from .images import is_image_uri
from .qwen import QwenTurnRenderer, build_renderer, locked
from .spec import BASH_VF_B2E4E81, HarnessSpec
from .variant import variant as variant_of

NATIVE_SENTENCE = ("You are an agent acting in an environment through the functions it offers: each call acts on the "
                   "environment and returns its answer. Stop when the task is done.")
IMAGE_NOT_READ = "[image: this model does not read images]"

NATIVE_V1 = HarnessSpec(
    id="native", version="1", family="native", renderer="family", tools=(), tool_sets=(("functions",),),
    system_prompt={"text": NATIVE_SENTENCE}, network_notice=BASH_VF_B2E4E81.network_notice,
    parse={"filter": "named-calls", "arguments": "raw-string-or-json-dumps", "on_error": "refuse-span"},
    observation={"format": "reliquary-content/1", "tools_versions": ["reliquary-tools/3"],
                 "tool_message": {"role": "tool", "tool_call_id": "call_<k>"}},
    stops=BASH_VF_B2E4E81.stops, think=BASH_VF_B2E4E81.think, actions={"mode": "native"})


def _block(block: Any) -> tuple[str, str]:
    """`(type, text or data URI)` of a content block; ValueError for any other shape."""
    if isinstance(block, Mapping) and block.get("type") == "text" and isinstance(block.get("text"), str):
        return "text", block["text"]
    if isinstance(block, Mapping) and block.get("type") == "image" and is_image_uri(block.get("data")):
        return "image", block["data"]
    raise ValueError("a content block is {type: text, text} or {type: image, data: <image data URI>}")


def content_of(blocks: Sequence[Mapping[str, Any]], family: Family) -> str | list[dict[str, Any]]:
    """A message's content for content blocks: text and image parts when the family reads images and
    the blocks hold one; otherwise one text, each image block as IMAGE_NOT_READ on its own line (text
    blocks join with nothing between them, as the template joins parts)."""
    if not isinstance(blocks, (list, tuple)):
        raise ValueError("content blocks are a list")
    read = [_block(block) for block in blocks]
    if family.vision and any(kind == "image" for kind, _ in read):
        return [{"type": "text", "text": value} if kind == "text" else {"type": "image", "image": value}
                for kind, value in read]
    out = ""
    for k, (kind, value) in enumerate(read):
        if k and "image" in (kind, read[k - 1][0]):
            out += "\n"
        out += value if kind == "text" else IMAGE_NOT_READ
    return out


def _images_of(blocks: Sequence[Mapping[str, Any]]) -> list[str]:
    return [value for kind, value in map(_block, blocks) if kind == "image"]


class NativeTurnRenderer(QwenTurnRenderer):
    """`QwenTurnRenderer` for `native@1`: the env spec's functions and first message, rendered with the
    family's renderer. Calls are read by the names the model wrote (`plan_call(offered=function_names)`
    refuses any the env does not offer); an answer is a list of content blocks."""

    def __init__(self, renderer, env_spec: Mapping[str, Any], *, family: Family,
                 refuse: Callable[[BaseException], BaseException] | None = None) -> None:
        self.spec = NATIVE_V1
        self.variant = variant_of(NATIVE_V1, 0)
        self.family = family
        self.env_spec = env_spec
        self._canonical, self._hidden = {}, frozenset()
        self.observation_format = "plain"
        self._text, self._translator, self._mcp = False, None, False
        functions = env_spec["functions"]
        names = [function["name"] for function in functions]
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:
            raise ValueError(f"the env spec offers more than one function named {', '.join(twice)}")
        self._offered = tuple(sorted(names))
        self._bind(renderer, refuse)
        self._tools = [{"type": "function", "function": dict(function)} for function in functions]
        instructions = env_spec["instructions"]
        self._system_prompt = NATIVE_SENTENCE + (f"\n\n{instructions}" if instructions else "")
        self._images, self._mcp_images = family.vision, False
        self.image_pad_id = int(renderer._token_id("<|image_pad|>")) if family.vision else None

    @locked
    def initial_ids(self, prompt: str | None = None) -> list[int]:
        if prompt is not None:
            raise ValueError("native@1 shows the env spec's first message; it takes no task prompt")
        first = self.env_spec["first_message"]
        content = content_of(first, self.family)
        self.images, self.multi_modal_data = (_images_of(first) if self._images else []), None
        rendered = self._r.render([{"role": "system", "content": self._system_prompt},
                                   {"role": "user", "content": content}],
                                  tools=self._shown_tools, add_generation_prompt=True)
        if self.images:
            self.multi_modal_data = getattr(rendered, "multi_modal_data", None)
        return [int(t) for t in rendered.token_ids]

    def tool_messages(self, observations: Sequence[Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
        """One tool message per call, its content the call's answer blocks (`content_of`)."""
        return [{"role": "tool", "tool_call_id": f"call_{i}", "content": content_of(blocks, self.family)}
                for i, blocks in enumerate(observations)]

    def _observation_images(self, observations) -> list[str]:
        return [uri for blocks in observations for uri in _images_of(blocks)]


def episode_images(env_spec: Mapping[str, Any], call_bodies: Sequence[Mapping[str, Any]],
                   family: Family) -> list[str]:
    """The images an episode showed, in prompt order: the first message's, then each call record's
    `images`; none for a family that does not read images."""
    if not family.vision:
        return []
    calls = [{"type": "image", "data": uri} for body in call_bodies for uri in (body.get("images") or ())]
    return [*_images_of(env_spec["first_message"]), *_images_of(calls)]


def build_family_renderer(checkpoint_dir: str, family: Family):
    """The base renderer native@1 renders a family's turns with: Qwen4's (`qwen4.py`), any other family's
    `renderers` one (`qwen.build_renderer`)."""
    if family.renderer == QWEN4_RENDERER:
        from .qwen4 import build_renderer as build_qwen4

        return build_qwen4(checkpoint_dir)
    return build_renderer(checkpoint_dir, NATIVE_V1, family=family)


def load_native_renderer(checkpoint_dir: str, env_spec: Mapping[str, Any], *, family: str,
                         refuse: Callable[[BaseException], BaseException] | None = None) -> NativeTurnRenderer:
    model_family = get_family(family)
    return NativeTurnRenderer(build_family_renderer(checkpoint_dir, model_family), env_spec,
                              family=model_family, refuse=refuse)


__all__ = ["IMAGE_NOT_READ", "NATIVE_SENTENCE", "NATIVE_V1", "NativeTurnRenderer", "build_family_renderer", "content_of",
           "episode_images", "load_native_renderer"]
