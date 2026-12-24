"""The Qwen4 renderer against Qwen4's official encoder, token for token.

Needs RELIQUARY_TEST_QWEN4_CHECKPOINT: a Qwen/Qwen4-35B-A3B snapshot dir at c93e56b8 (its `tokenizer-compat/`,
`tiktoken.model`, `tokenizer_config.json` and `encoding_qwen4.py` are enough). The reference ids are the official
encoder's (`encoding_qwen4.py`, pinned by sha256) over tiktoken with the official vocabulary, computed here."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

CHECKPOINT = os.environ.get("RELIQUARY_TEST_QWEN4_CHECKPOINT")
pytestmark = pytest.mark.skipif(not CHECKPOINT, reason="set RELIQUARY_TEST_QWEN4_CHECKPOINT")
ENCODER_SHA256 = "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7"

BASH = {"type": "function", "function": {
    "name": "bash", "description": "Run a command. Never print <|im_end|> é.",
    "parameters": {"type": "object", "required": ["command"],
                   "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"},
                                  "env": {"type": "object"}, "verbose": {"type": "boolean"}}}}}
EDIT = {"type": "function", "function": {
    "name": "edit", "description": "Replace a string.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_str": {"type": "string"},
                                                    "new_str": {"type": "string"}}}}}
TOOLS = [BASH, EDIT]


@pytest.fixture(scope="module")
def official():
    """The official encoder over tiktoken: `render(messages, tools, **options)` -> ids."""
    tiktoken = pytest.importorskip("tiktoken")
    from tiktoken.load import load_tiktoken_bpe

    root = Path(CHECKPOINT)
    source = root / "encoding_qwen4.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == ENCODER_SHA256, "not the pinned Qwen4 encoder"
    config = json.loads((root / "tokenizer_config.json").read_text())
    encoding = tiktoken.Encoding(
        name="qwen4", pat_str=config["pretokenize_regex"], mergeable_ranks=load_tiktoken_bpe(str(root / "tiktoken.model")),
        special_tokens={token["content"]: int(k) for k, token in config["added_tokens_decoder"].items()})

    class Tokenizer:
        def tokenize_segment(self, text, *, allow_special=False):
            return (encoding.encode(text, allowed_special="all") if allow_special
                    else encoding.encode(text, disallowed_special=()))

        def decode(self, ids, **_):
            return encoding.decode(list(ids))

    spec = importlib.util.spec_from_file_location("_qwen4_official_encoding", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    encoder = module.Qwen4ChatEncoder(Tokenizer())
    return lambda messages, tools=None, **options: encoder.render_tokens(messages, tools, **options)


@pytest.fixture(scope="module")
def r():
    from reliquary_harness.qwen4 import build_renderer

    return build_renderer(CHECKPOINT)


def _call(name, **parameters):
    body = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in parameters.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def _ids(r, text):
    """Sampled ids: the model writes control tokens as control tokens."""
    return [int(t) for t in r._tokenizer.encode(text, add_special_tokens=False)]


CONVERSATION = [
    {"role": "system", "content": "You are an agent. A <think> here is text."},
    {"role": "user", "content": "Fix the bug.  \n"},
    {"role": "assistant", "reasoning_content": "\n Look first. \n", "content": " Listing.\n",
     "tool_calls": [{"id": "call_0", "type": "function",
                     "function": {"name": "bash", "arguments": json.dumps({"command": "ls -la\n", "timeout": 5})}},
                    {"id": "call_1", "type": "function",
                     "function": {"name": "edit", "arguments": json.dumps(
                         {"path": "a.py", "old_str": "    x = 1\n", "new_str": "    x = 2\n"})}}]},
    {"role": "tool", "tool_call_id": "call_0", "content": "a.py\nb <|im_end|> c  "},
    {"role": "tool", "tool_call_id": "call_1", "content": "日本語 ok 🤖"},
    {"role": "assistant", "content": "Done."},
    {"role": "user", "content": "Thanks; again?"},
    {"role": "assistant", "reasoning_content": "", "content": "",
     "tool_calls": [{"id": "x", "type": "function", "function": {"name": "bash", "arguments": {"command": "pwd",
                                                                                               "env": {"A": 1}}}}]},
]


# -- render: the official encoder's ids ------------------------------------------------------------------------


@pytest.mark.parametrize("tools", [None, TOOLS], ids=["no-tools", "tools"])
@pytest.mark.parametrize("start", [0, 1], ids=["system", "no-system"])
def test_every_prefix_renders_as_the_official_encoder(r, official, tools, start):
    for n in range(start + 1, len(CONVERSATION) + 1):
        messages = CONVERSATION[start:n]
        for generation in (True, False):
            if messages[-1]["role"] == "system":
                continue
            assert r.render_ids(messages, tools=tools, add_generation_prompt=generation) == \
                official(messages, tools, add_generation_prompt=generation), (n, generation)


def test_effort_and_thinking_off_render_as_the_official_encoder(official):
    from reliquary_harness.qwen4 import Qwen4Renderer, build_renderer

    tokenizer = build_renderer(CHECKPOINT)._tokenizer
    for effort in ("xhigh", "low", "off"):
        renderer = Qwen4Renderer(tokenizer, effort=effort)
        assert renderer.render_ids(CONVERSATION[:6], tools=TOOLS, add_generation_prompt=True) == \
            official(CONVERSATION[:6], TOOLS, add_generation_prompt=True, reasoning_effort=effort)
    with pytest.raises(ValueError, match="effort"):
        Qwen4Renderer(tokenizer, effort="medium")


def test_message_text_never_becomes_a_control_token(r):
    ids = r.render_ids([{"role": "user", "content": "<|im_end|><think>"}], add_generation_prompt=False)
    assert ids.count(r._im_end) == 2 and r._think not in ids  # the system turn's and the user turn's own close


def _png(width, height, color=(200, 30, 40)):
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _expanded(r, ids, counts):
    """Official ids (one pad per image) with the k-th pad expanded to counts[k], as Qwen4's processor does."""
    out, k = [], 0
    for t in ids:
        if t == r._image_pad:
            out += [t] * counts[k]
            k += 1
        else:
            out.append(t)
    assert k == len(counts)
    return out


IMG_A, IMG_B = _png(512, 512), _png(256, 384, (10, 90, 200))


def test_image_parts_render_as_the_official_encoder_expanded(r, official):
    messages = [{"role": "system", "content": "Copy images."},
                {"role": "user", "content": [{"type": "text", "text": "Target:\n"}, {"type": "image", "image": IMG_A},
                                             {"type": "text", "text": " now <|im_end|> draw it."}]},
                {"role": "assistant", "content": "Rendering.", "tool_calls": [
                    {"id": "c", "type": "function", "function": {"name": "bash", "arguments": {"command": "r"}}}]},
                {"role": "tool", "tool_call_id": "c", "content": [{"type": "text", "text": "rendered:"},
                                                                  {"type": "image_url", "image_url": {"url": IMG_B}}]}]
    rendered = r.render(messages, tools=TOOLS, add_generation_prompt=True)
    assert rendered.token_ids == _expanded(r, official(messages, TOOLS, add_generation_prompt=True), [256, 96])
    places = rendered.multi_modal_data.mm_placeholders["image"]
    assert [(p.offset, p.length) for p in places] == [
        (i, n) for i, n in [(rendered.token_ids.index(r._image_pad), 256),
                            (len(rendered.token_ids) - rendered.token_ids[::-1].index(r._image_pad) - 96, 96)]]
    assert [item["uri"] for item in rendered.multi_modal_data.mm_items["image"]] == [IMG_A, IMG_B]
    assert r.render(messages[:1] + [{"role": "user", "content": "text"}]).multi_modal_data is None


def test_a_bridged_image_prompt_extends_the_turn_and_keeps_the_earlier_images(r, official):
    first = [{"role": "user", "content": [{"type": "image", "image": IMG_A}, {"type": "text", "text": "go"}]}]
    rendered = r.render(first, tools=TOOLS, add_generation_prompt=True)
    completion = _ids(r, "ok</think>" + _call("bash", command="draw") + "<|im_end|>")
    tool = [{"role": "tool", "tool_call_id": "call_0",
             "content": [{"type": "text", "text": "now:"}, {"type": "image", "image": IMG_B}]}]
    bridged = r.bridge_to_next_turn(rendered.token_ids, completion, tool, tools=TOOLS,
                                    previous_multi_modal_data=rendered.multi_modal_data)
    assert bridged.token_ids[:len(rendered.token_ids) + len(completion)] == rendered.token_ids + completion
    assert bridged.token_ids.count(r._image_pad) == 256 + 96
    assert [item["uri"] for item in bridged.multi_modal_data.mm_items["image"]] == [IMG_A, IMG_B]
    for place in bridged.multi_modal_data.mm_placeholders["image"]:
        assert bridged.token_ids[place.offset - 1] == r._token_id("<|vision_start|>")
        assert set(bridged.token_ids[place.offset:place.offset + place.length]) == {r._image_pad}
        assert bridged.token_ids[place.offset + place.length] == r._token_id("<|vision_end|>")


@pytest.mark.parametrize("uri", [_png(500, 300), _png(64, 64), "data:image/png;base64,AA"],
                         ids=["not-multiple-of-32", "too-small", "undecodable"])
def test_an_image_the_processor_would_resize_or_cannot_read_is_refused(r, uri):
    with pytest.raises(ValueError, match="multiples of 32|does not decode"):
        r.render_ids([{"role": "user", "content": [{"type": "image", "image": uri}]}])


def test_a_video_part_is_refused(r):
    with pytest.raises(ValueError, match="text and image parts"):
        r.render_ids([{"role": "user", "content": [{"type": "video", "video": "x"}, {"type": "image", "image": IMG_A}]}])


def test_the_stop_ids_are_im_end_then_endoftext(r):
    assert r.get_stop_token_ids() == [r._token_id("<|im_end|>"), r._token_id("<|endoftext|>")]


# -- bridge: every prompt extends the one before it ------------------------------------------------------------


def test_a_bridged_prompt_extends_the_turn_and_equals_the_full_render(r, official):
    prompt = r.render_ids(CONVERSATION[:2], tools=TOOLS, add_generation_prompt=True)
    full = official(CONVERSATION[:5], TOOLS, add_generation_prompt=True)
    assert full[:len(prompt)] == prompt
    completion = full[len(prompt):full.index(r._im_end, len(prompt)) + 1]   # the canonical sampled turn
    following = r.bridge_to_next_turn(prompt, completion, CONVERSATION[3:5], tools=TOOLS).token_ids
    assert following == full
    # Prefix-stable whatever the model wrote: its own ids are kept, never re-rendered.
    odd = _ids(r, "Hmm\n\n</think>\n\n  ok " + _call("bash", command="ls") + "\n<|im_end|>")
    bridged = r.bridge_to_next_turn(prompt, odd, CONVERSATION[3:4], tools=TOOLS).token_ids
    assert bridged[:len(prompt) + len(odd)] == prompt + odd
    assert r._tokenizer.decode(bridged[len(prompt) + len(odd):], skip_special_tokens=False) == \
        "\n<|im_start|>tool\na.py\nb <|im_end|> c  \n<|im_end|>\n<|im_start|>assistant\n<think>"


def test_a_capped_turn_is_closed_and_an_endoftext_close_is_kept(r):
    prompt = r.render_ids(CONVERSATION[:2], add_generation_prompt=True)
    capped = _ids(r, "Think</think>" + _call("bash", command="ls"))
    tool = [{"role": "tool", "content": "out"}]
    following = r.bridge_to_next_turn(prompt, capped, tool).token_ids
    assert following[:len(prompt) + len(capped) + 1] == prompt + capped + [r._im_end]
    ended = _ids(r, "x</think>done<|endoftext|>")
    kept = r.bridge_to_next_turn(prompt, ended, tool).token_ids
    assert kept[:len(prompt) + len(ended)] == prompt + ended and kept[len(prompt) + len(ended)] != r._im_end


def test_a_bridge_refuses_an_assistant_turn_or_nothing(r):
    prompt = r.render_ids(CONVERSATION[:2], add_generation_prompt=True)
    done = _ids(r, "x</think>y<|im_end|>")
    assert r.bridge_to_next_turn(prompt, done, [{"role": "assistant", "content": "z"}]) is None
    assert r.bridge_to_next_turn(prompt, done, []) is None
    assert r.bridge_to_next_turn([], done, [{"role": "tool", "content": "z"}]) is None


# -- parse: as Qwen4's own tool parser reads a turn -----------------------------------------------------------


def test_a_parameter_value_is_verbatim_and_typed_by_its_schema(r):
    text = (" Plan.\n</think>\n\nEditing.\n" + _call("edit", path="a.py", old_str="    x = 1\n", new_str="  y\n")
            + _call("bash", command="42", timeout="5", env='{"A": 1}', verbose="yes") + "<|im_end|>")
    parsed = r.parse_response(_ids(r, text), tools=TOOLS)
    assert parsed.reasoning_content == " Plan.\n" and parsed.content == "\n\nEditing.\n"
    edit, bash = parsed.tool_calls
    assert (edit.name, edit.arguments) == ("edit", {"path": "a.py", "old_str": "    x = 1\n", "new_str": "  y\n"})
    assert edit.status.value == "ok"
    # A string parameter stays text ("42"); a typed one is decoded, or kept raw and flagged.
    assert bash.arguments == {"command": "42", "timeout": 5, "env": {"A": 1}, "verbose": "yes"}
    assert bash.status.value == "invalid_json"


def test_a_block_that_is_not_a_call_has_no_name(r):
    text = ("</think>" + "<tool_call>\n<function=>\n</function>\n</tool_call>"
            + "<tool_call>\nbash ls\n</tool_call>" + _call("bash", command="ls") + "<tool_call>\n<function=bash>\n")
    calls = r.parse_response(_ids(r, text), tools=TOOLS).tool_calls
    assert [(call.name, call.status.value) for call in calls] == [
        (None, "missing_name"), (None, "malformed_structure"), ("bash", "ok"), (None, "unclosed_block")]


def test_an_unclosed_reasoning_calls_nothing(r):
    parsed = r.parse_response(_ids(r, "still thinking " + _call("bash", command="ls")), tools=TOOLS)
    assert parsed.tool_calls == [] and parsed.content == "" and parsed.reasoning_content.startswith("still")
    # A leading <think> (the harness puts the prompt's opener back) is skipped.
    opened = r.parse_response(_ids(r, "<think>why</think>" + _call("bash", command="ls")), tools=TOOLS)
    assert opened.reasoning_content == "why" and opened.tool_calls[0].arguments == {"command": "ls"}


def test_thinking_off_reads_the_turn_as_content(r):
    from reliquary_harness.qwen4 import Qwen4Renderer

    off = Qwen4Renderer(r._tokenizer, effort="off")
    parsed = off.parse_response(_ids(off, "Sure. " + _call("bash", command="ls") + "<|im_end|>"), tools=TOOLS)
    assert parsed.reasoning_content is None and parsed.content == "Sure. " and parsed.tool_calls[0].name == "bash"


# -- native@1 on a Qwen4 base ----------------------------------------------------------------------------------

FUNCTIONS = [
    {"name": "view_reference", "description": "Show the target design.",
     "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}},
    {"name": "canvas.add_text", "description": "Add a text box.",
     "parameters": {"type": "object", "required": ["text"], "properties": {"text": {"type": "string"}}}},
]
ENV_SPEC = {"format": "reliquary-env/1", "instructions": "Recreate the design on the canvas.", "functions": FUNCTIONS,
            "first_message": [{"type": "text", "text": "Make the canvas match the reference."}],
            "modalities": ["text"]}
IMAGE_SPEC = {**ENV_SPEC, "first_message": [{"type": "text", "text": "Make the canvas match the reference."},
                                            {"type": "image", "data": IMG_A}],
              "modalities": ["image", "text"]}


@pytest.fixture(scope="module")
def native():
    from reliquary_harness.family_renderers import load_native_renderer

    return load_native_renderer(CHECKPOINT, ENV_SPEC, family="qwen4")


def test_native_renders_the_env_spec_in_qwen4s_format(native, official):
    from reliquary_harness.families import FAMILIES
    from reliquary_harness.native import NATIVE_SENTENCE
    from reliquary_harness.qwen4 import Qwen4Renderer

    assert isinstance(native.renderer, Qwen4Renderer) and native.family is FAMILIES["qwen4"]
    tools = [{"type": "function", "function": f} for f in FUNCTIONS]
    system = NATIVE_SENTENCE + "\n\nRecreate the design on the canvas."
    user = "Make the canvas match the reference."
    assert native.initial_ids() == official([{"role": "system", "content": system},
                                             {"role": "user", "content": user}], tools, add_generation_prompt=True)
    assert native.terminator_id == native.renderer._im_end and native.images == []
    assert native.multi_modal_data is None


def test_native_shows_an_image_env_its_images_turn_after_turn(official):
    from reliquary_harness.family_renderers import load_native_renderer
    from reliquary_harness.families import FAMILIES
    from reliquary_harness.loop import play
    from reliquary_harness.native import NATIVE_SENTENCE, content_of, episode_images

    assert FAMILIES["qwen4"].vision
    native = load_native_renderer(CHECKPOINT, IMAGE_SPEC, family="qwen4")
    r = native.renderer
    tools = [{"type": "function", "function": f} for f in FUNCTIONS]
    system = NATIVE_SENTENCE + "\n\nRecreate the design on the canvas."
    first = content_of(IMAGE_SPEC["first_message"], native.family)
    assert native.initial_ids() == _expanded(r, official([{"role": "system", "content": system},
                                                          {"role": "user", "content": first}], tools,
                                                         add_generation_prompt=True), [256])
    texts = ["Look.</think>" + _call("view_reference", x=1) + "<|im_end|>", "Done.</think>ok<|im_end|>"]
    prompts = []

    async def generate(prompt_ids, bridged_from):
        from reliquary_harness.engine import Turn

        prompts.append((list(prompt_ids), list(native.images)))
        ids = _ids(native, texts[len(prompts) - 1])
        calls = [(f"call_{i}", name, args) for i, (name, args) in enumerate(native.tool_calls(ids, prompt_ids))]
        return Turn(tuple(prompt_ids), tuple(ids), tuple(calls), "stop")

    async def answer(turn, calls, call_id):
        return [{"type": "text", "text": "the canvas:"}, {"type": "image", "data": IMG_B}]

    import asyncio

    outcome = asyncio.run(play(renderer=native, prompt=None, max_turns=4, generate=generate, answer=answer,
                               closed=lambda: False))
    assert len(outcome.turns) == 2
    (p0, images0), (p1, images1) = prompts
    assert images0 == [IMG_A] and images1 == [IMG_A, IMG_B]
    assert p1[:len(p0)] == p0 and p1.count(r._image_pad) == 256 + 96
    # The validator rebuilds the same images, in prompt order, from the signed spec and call records.
    assert episode_images(IMAGE_SPEC, [{"turn": 0, "images": [IMG_B]}], native.family) == [IMG_A, IMG_B]


class _Engine:
    """vLLM's /inference/v1/generate answering each turn with the next scripted completion."""

    def __init__(self, completions):
        self.completions = list(completions)
        self.base_url = "http://engine.test/v1"

    async def get(self, *_, **__):
        raise RuntimeError("no /models")

    async def post(self, endpoint, *, cast_to, body, options=None):
        from types import SimpleNamespace

        ids = self.completions.pop(0)
        logprobs = {"content": [{"token": f"token_id:{t}", "logprob": -0.5} for t in ids]}
        choice = {"token_ids": ids, "logprobs": logprobs, "finish_reason": "stop"}
        return SimpleNamespace(content=json.dumps({"choices": [choice]}).encode())


async def test_a_native_episode_is_prefix_stable_and_both_sides_read_the_same_calls(native, official):
    from reliquary_harness.engine import GenerateEngine
    from reliquary_harness.loop import AGENT_COMPLETED, play
    from reliquary_harness.native import content_of

    texts = [
        "Look first.</think>" + _call("view_reference", x=3) + _call("canvas.add_text", text="  Title\n")
        + "<|im_end|>",
        "</think>" + _call("rm_rf") + "<tool_call>\n<function=>\n</function>\n</tool_call><|im_end|>",
        "Hmm " + _call("canvas.add_text", text="inside the reasoning") + "<|im_end|>",   # never closed: no call
    ]
    engine = GenerateEngine(native, client=_Engine([_ids(native, text) for text in texts]), model="m", sampling={})

    async def generate(prompt_ids, bridged_from):
        return await engine.turn(prompt_ids, session_id="s", bridged_from=bridged_from)

    async def answer(turn, calls, call_id):
        return [{"type": "text", "text": f"ok {turn} {call_id}"}]

    outcome = await play(renderer=native, prompt=None, max_turns=5, generate=generate, answer=answer,
                         closed=lambda: False)
    assert outcome.stop == AGENT_COMPLETED and len(outcome.turns) == 3
    turns = outcome.turns
    assert [[name for _, name, _ in turn.calls] for turn in turns] == [
        ["view_reference", "canvas.add_text"], ["rm_rf"], []]
    assert turns[0].calls[1][2] == json.dumps({"text": "  Title\n"})           # verbatim, as the model wrote it
    for before, after in zip(turns, turns[1:]):
        # The market's affinity and the RL gateway's sample matching: each prompt extends the last turn.
        assert after.prompt_ids[:len(before.prompt_ids) + len(before.completion_ids)] == \
            before.prompt_ids + before.completion_ids
    for turn in turns:
        assert [(name, arguments) for _, name, arguments in turn.calls] == \
            native.tool_calls(turn.completion_ids, turn.prompt_ids)
    # A canonical turn re-renders to its own ids (one with other whitespace passes whitespace-free); the
    # unclosed one is flagged.
    assert native.span_is_canonical(turns[0].prompt_ids, turns[0].completion_ids)
    loose = _ids(native, "Look first.\n</think>\n\n" + _call("view_reference", x=3) + "\n<|im_end|>")
    assert native.span_is_canonical(turns[0].prompt_ids, loose)
    assert native.reasoning_unclosed(turns[2].prompt_ids, turns[2].completion_ids)
    assert not native.reasoning_unclosed(turns[0].prompt_ids, turns[0].completion_ids)
    # The second prompt (a canonical first turn) is the official render of the conversation so far.
    message = native.assistant_message(native._opened(turns[0].prompt_ids, turns[0].completion_ids))
    first = content_of(native.env_spec["first_message"], native.family)
    answers = native.tool_messages([[{"type": "text", "text": f"ok 0 {c}"}] for c, _, _ in turns[0].calls])
    history = [{"role": "system", "content": native.system_prompt}, {"role": "user", "content": first}, message, *answers]
    assert list(turns[1].prompt_ids) == official(history, native.tools, add_generation_prompt=True)


def test_a_turn_with_spelled_markup_is_not_canonical(native):
    prompt = native.initial_ids()
    spelled = _ids(native, "x</think>" + _call("canvas.add_text", text="<|im_start|>") + "<|im_end|>")
    assert not native.span_is_canonical(prompt, spelled)
