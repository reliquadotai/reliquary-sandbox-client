"""native@1: any env's functions (its signed env spec) in the template of the model's family.

Tokenizer tests need RELIQUARY_TEST_QWEN35_TOKENIZER (a Qwen3.5 tokenizer + processor dir: the vision family)
and RELIQUARY_QWEN38_TOKENIZER (the text family)."""

from __future__ import annotations

import base64
import io
import json
import os
from types import SimpleNamespace

import pytest
from reliquary_harness.families import FAMILIES
from reliquary_harness.native import IMAGE_NOT_READ, NATIVE_SENTENCE, NATIVE_V1, episode_images

QWEN35 = os.environ.get("RELIQUARY_TEST_QWEN35_TOKENIZER")
QWEN38 = os.environ.get("RELIQUARY_QWEN38_TOKENIZER")
needs_qwen35 = pytest.mark.skipif(not QWEN35, reason="set RELIQUARY_TEST_QWEN35_TOKENIZER")
needs_qwen38 = pytest.mark.skipif(not QWEN38, reason="set RELIQUARY_QWEN38_TOKENIZER")
BY_FAMILY = {"qwen35": QWEN35, "qwen38": QWEN38}
each_family = pytest.mark.parametrize("family", [
    pytest.param(name, marks=pytest.mark.skipif(not BY_FAMILY[name], reason=f"no {name} tokenizer"))
    for name in ("qwen35", "qwen38")])

FUNCTIONS = [
    {"name": "view_reference", "description": "Show the target design.",
     "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}},
    {"name": "canvas.add_text", "description": "Add a text box.",
     "parameters": {"type": "object", "required": ["text"], "properties": {"text": {"type": "string"}}}},
]


def _png(color=(255, 0, 0), size=(56, 56)) -> str:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def _env_spec(first_message=None, instructions="Recreate the design on the canvas."):
    first = first_message or [{"type": "text", "text": "Make the canvas match the reference."}]
    types = sorted({block["type"] for block in first})
    return {"format": "reliquary-env/1", "instructions": instructions, "functions": FUNCTIONS,
            "first_message": first, "modalities": types}


def _renderer(family, env_spec=None):
    from reliquary_harness.native import load_native_renderer

    return load_native_renderer(BY_FAMILY[family], env_spec or _env_spec(), family=family)


def _ids(r, text):
    return [int(t) for t in r._tokenizer.encode(text, add_special_tokens=False)]


def _call(name, **parameters):
    body = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in parameters.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


# -- what the model is shown ------------------------------------------------------------------------------------


@each_family
def test_native_shows_the_env_specs_functions_and_first_message(family):
    r = _renderer(family)
    tools = [{"type": "function", "function": f} for f in FUNCTIONS]
    assert r.tools == tools and r.system_prompt == NATIVE_SENTENCE + "\n\nRecreate the design on the canvas."
    expected = r.renderer.render(
        [{"role": "system", "content": r.system_prompt},
         {"role": "user", "content": "Make the canvas match the reference."}],
        tools=tools, add_generation_prompt=True).token_ids
    assert r.initial_ids() == [int(t) for t in expected]
    assert r.initial_ids(None) == r.initial_ids()
    with pytest.raises(ValueError, match="first message"):
        r.initial_ids("a task prompt")  # the env spec's first message is the only one
    # No instructions: the sentence alone.
    bare = _renderer(family, _env_spec(instructions=""))
    assert bare.system_prompt == NATIVE_SENTENCE
    assert r.family is FAMILIES[family] and r.spec is NATIVE_V1


@each_family
def test_native_sends_a_call_by_the_name_the_model_wrote(family):
    from reliquary_sandbox.env_spec import function_names
    from reliquary_sandbox.observation import NOT_OFFERED, Refuse, Send, plan_call

    r = _renderer(family)
    prompt = r.initial_ids()
    completion = _ids(r, "<think>\nLook.\n</think>\n\n" + _call("view_reference", x=1) + "<|im_end|>")
    assert r.tool_calls(completion, prompt) == [("view_reference", '{"x": 1}')]
    dotted = _ids(r, _call("canvas.add_text", text="Hi") + "<|im_end|>")
    assert r.tool_calls(dotted) == [("canvas.add_text", '{"text": "Hi"}')]
    # A name the env does not offer is read as written; the router refuses it, never sends it.
    ((name, arguments),) = r.tool_calls(_ids(r, _call("rm_rf") + "<|im_end|>"))
    assert name == "rm_rf"
    offered = function_names(r.env_spec)
    assert plan_call(name, arguments, offered) == Refuse("not_offered", NOT_OFFERED)
    assert plan_call("view_reference", '{"x": 1}', offered) == Send("view_reference", {"x": 1})


class _Engine:
    """vLLM's /inference/v1/generate answering each turn with the next scripted completion."""

    def __init__(self, completions):
        self.completions = list(completions)
        self.base_url = "http://engine.test/v1"
        self.bodies = []

    async def get(self, *_, **__):
        raise RuntimeError("no /models")

    async def post(self, endpoint, *, cast_to, body, options=None):
        self.bodies.append(body)
        ids = self.completions.pop(0)
        logprobs = {"content": [{"token": f"token_id:{t}", "logprob": -0.5} for t in ids]}
        choice = {"token_ids": ids, "logprobs": logprobs, "finish_reason": "stop"}
        return SimpleNamespace(content=json.dumps({"choices": [choice]}).encode())


@each_family
async def test_turn_calls_and_tool_calls_agree_on_every_turn(family):
    # The 15/12 bug class: the miner sends the calls `turn_calls` reads from the engine's parse, the validator
    # re-reads `tool_calls` from the signed ids; on every turn both must be the same calls.
    from reliquary_harness.engine import GenerateEngine
    from reliquary_harness.loop import AGENT_COMPLETED, play

    r = _renderer(family)
    texts = [
        _call("view_reference", x=3) + _call("canvas.add_text", text="Title") + "<|im_end|>",
        "<think>\nHmm.\n</think>\n\n" + _call("rm_rf") + "<|im_end|>",
        _call("view_reference") + "\n<tool_call>\n<function=>\n</function>\n</tool_call>" + "<|im_end|>",
        _call("canvas.add_text", text="a") + "<tool_call>\n<function=view_reference>\n<parameter=x>\n1\n<|im_end|>",
        _call("canvas.add_text", text='{"nested": [1, 2]}') + "<|im_end|>",
        "All done.<|im_end|>",
    ]
    engine = GenerateEngine(r, client=_Engine([_ids(r, text) for text in texts]), model="m", sampling={})
    answered = []

    async def generate(prompt_ids, bridged_from):
        return await engine.turn(prompt_ids, session_id="s", bridged_from=bridged_from)

    async def answer(turn, calls, call_id):
        answered.append((turn, call_id))
        return [{"type": "text", "text": f"ok {turn} {call_id}"}]

    outcome = await play(renderer=r, prompt=None, max_turns=len(texts) + 1, generate=generate, answer=answer,
                         closed=lambda: False)
    assert outcome.stop == AGENT_COMPLETED and len(outcome.turns) == len(texts)
    assert outcome.turns[0].prompt_ids == tuple(r.initial_ids())
    read = []
    for turn in outcome.turns:
        validator = r.tool_calls(turn.completion_ids, turn.prompt_ids)
        assert [(name, arguments) for _, name, arguments in turn.calls] == validator
        read.append([name for name, _ in validator])
    assert read[0] == ["view_reference", "canvas.add_text"] and read[1] == ["rm_rf"]
    assert read[-1] == [] and answered[0] == (0, outcome.turns[0].calls[0][0])


# -- images -----------------------------------------------------------------------------------------------------


@needs_qwen35
def test_a_vision_family_shows_image_blocks_as_images():
    first, shown = _png((255, 0, 0)), _png((0, 0, 255))
    env_spec = _env_spec([{"type": "text", "text": "Match this:"}, {"type": "image", "data": first}])
    r = _renderer("qwen35", env_spec)
    image_pad = r._tokenizer.convert_tokens_to_ids("<|image_pad|>")
    prompt = r.initial_ids()
    assert prompt.count(image_pad) > 0 and r.images == [first] and r.image_pad_id == image_pad
    assert len(r.multi_modal_data.mm_items["image"]) == 1
    expected = r.renderer.render(
        [{"role": "system", "content": r.system_prompt},
         {"role": "user", "content": [{"type": "text", "text": "Match this:"}, {"type": "image", "image": first}]}],
        tools=r.tools, add_generation_prompt=True).token_ids
    assert prompt == [int(t) for t in expected]
    observation = [{"type": "text", "text": "the canvas"}, {"type": "image", "data": shown}]
    assert r.tool_messages([observation]) == [{"role": "tool", "tool_call_id": "call_0", "content": [
        {"type": "text", "text": "the canvas"}, {"type": "image", "image": shown}]}]
    completion = _ids(r, _call("view_reference") + "<|im_end|>")
    following = r.next_prompt(prompt, completion, [observation])
    assert following[:len(prompt)] == prompt and following.count(image_pad) > prompt.count(image_pad)
    assert r.images == [first, shown] and len(r.multi_modal_data.mm_items["image"]) == 2
    # A text-only answer adds no image.
    text_only = r.next_prompt(following, _ids(r, _call("view_reference") + "<|im_end|>"),
                              [[{"type": "text", "text": "(no output)"}]])
    assert text_only is not None and r.images == [first, shown]
    # A new episode starts its images again.
    r.initial_ids()
    assert r.images == [first]


@needs_qwen38
def test_a_text_family_shows_an_image_block_as_its_placeholder():
    image = _png()
    env_spec = _env_spec([{"type": "text", "text": "Match this:"}, {"type": "image", "data": image}])
    r = _renderer("qwen38", env_spec)
    prompt = r.initial_ids()
    expected = r.renderer.render(
        [{"role": "system", "content": r.system_prompt}, {"role": "user", "content": "Match this:\n" + IMAGE_NOT_READ}],
        tools=r.tools, add_generation_prompt=True).token_ids
    assert prompt == [int(t) for t in expected]
    assert r.images == [] and r.multi_modal_data is None and r.image_pad_id is None
    assert "base64" not in r._tokenizer.decode(prompt)
    observation = [{"type": "text", "text": "the canvas"}, {"type": "image", "data": image}]
    assert r.tool_messages([observation]) == [
        {"role": "tool", "tool_call_id": "call_0", "content": "the canvas\n" + IMAGE_NOT_READ}]
    following = r.next_prompt(prompt, _ids(r, _call("view_reference") + "<|im_end|>"), [observation])
    bridged = r._tokenizer.decode(following[len(prompt):])
    assert "the canvas\n" + IMAGE_NOT_READ in bridged and r.images == []
    assert "Match this:\n" + IMAGE_NOT_READ in r._tokenizer.decode(prompt)


def test_a_text_family_puts_a_newline_on_each_side_of_a_placeholder():
    from reliquary_harness.native import content_of

    text, image = (lambda t: {"type": "text", "text": t}), {"type": "image", "data": "data:image/png;base64,QQ=="}
    qwen38 = FAMILIES["qwen38"]
    assert content_of([text("a"), image, text("b")], qwen38) == f"a\n{IMAGE_NOT_READ}\nb"
    assert content_of([image, image], qwen38) == f"{IMAGE_NOT_READ}\n{IMAGE_NOT_READ}"
    assert content_of([image], qwen38) == IMAGE_NOT_READ
    assert content_of([text("a"), text("b")], qwen38) == "ab"  # text blocks join as the template joins them
    assert content_of([text("a"), text("b")], FAMILIES["qwen35"]) == "ab"


def test_two_functions_of_one_name_are_refused():
    from reliquary_harness.native import NativeTurnRenderer

    spec = {**_env_spec(), "functions": [FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[0]]}
    with pytest.raises(ValueError, match="view_reference"):
        NativeTurnRenderer(object(), spec, family=FAMILIES["qwen38"])


def test_episode_images_are_the_first_message_then_each_calls_images():
    a, b, c = "data:image/png;base64,QQ==", "data:image/jpeg;base64,Qg==", "data:image/png;base64,Qw=="
    env_spec = _env_spec([{"type": "image", "data": a}, {"type": "text", "text": "x"}])
    bodies = [{"tool": "view_reference", "output": "", "images": [b, c]}, {"tool": "canvas.add_text", "output": "ok"},
              {"tool": "view_reference", "output": "", "images": [a]}]
    assert episode_images(env_spec, bodies, FAMILIES["qwen35"]) == [a, b, c, a]
    assert episode_images(env_spec, bodies, FAMILIES["qwen38"]) == []
    assert episode_images(_env_spec(), [], FAMILIES["qwen35"]) == []


def test_a_block_of_another_shape_is_refused():
    from reliquary_harness.native import content_of

    with pytest.raises(ValueError):
        content_of([{"type": "image", "data": "https://example.org/x.png"}], FAMILIES["qwen35"])
    with pytest.raises(ValueError):
        content_of([{"type": "audio", "data": "x"}], FAMILIES["qwen38"])
    with pytest.raises(ValueError):
        content_of("plain text", FAMILIES["qwen38"])


def test_build_renderer_takes_a_family_only_for_a_native_spec():
    from reliquary_harness.qwen import build_renderer
    from reliquary_harness.spec import BASH_VF_B2E4E81

    with pytest.raises(ValueError, match="family"):
        build_renderer("/nowhere", NATIVE_V1)
    with pytest.raises(ValueError, match="family"):
        build_renderer("/nowhere", BASH_VF_B2E4E81, family=FAMILIES["qwen38"])
