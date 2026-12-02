"""Images in an env server's observation: placeholders and parts, and the Qwen3.5 rendering of them."""

import base64
import io
import json
import os

import pytest
from reliquary_harness.images import content_parts, split_images


def _png(color=(255, 0, 0), size=(56, 56)) -> str:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


def test_images_become_placeholders_in_canonical_order():
    pytest.importorskip("PIL")
    a, b = _png((255, 0, 0)), _png((0, 0, 255))
    text = json.dumps({"z": f"data:image/png;base64,{a}", "a": {"type": "image", "data": b, "mime": "image/png"},
                       "url": "https://example.org", "done": False})
    stripped, images = split_images(text)
    assert json.loads(stripped) == {"a": "<image 1>", "done": False, "url": "https://example.org", "z": "<image 2>"}
    assert images == [f"data:image/png;base64,{b}", f"data:image/png;base64,{a}"]
    parts = content_parts(text)
    assert parts[0] == {"type": "text", "text": stripped} and [p["type"] for p in parts[1:]] == ["image", "image"]


def test_text_without_images_is_unchanged():
    for text in ('{"observation": {"total": 3}}', "plain text", '{"x": "data:text/plain;base64,QQ=="}'):
        assert content_parts(text) == text and split_images(text) == (text, [])


QWEN35 = os.environ.get("RELIQUARY_QWEN35_PROCESSOR")


@pytest.mark.skipif(not QWEN35, reason="set RELIQUARY_QWEN35_PROCESSOR to a Qwen3.5 tokenizer+processor dir")
def test_the_vl_harness_renders_an_observation_image_as_vision_tokens():
    from reliquary_harness.qwen import QwenTurnRenderer
    from reliquary_harness.spec import OPENENV_STEP_VL_V1
    from renderers import create_renderer
    from renderers.configs import Qwen35RendererConfig
    from transformers import AutoProcessor, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(QWEN35)
    renderer = create_renderer(tokenizer, Qwen35RendererConfig(enable_thinking=False))
    renderer._processor = AutoProcessor.from_pretrained(QWEN35)
    turns = QwenTurnRenderer(renderer, ("step",), spec=OPENENV_STEP_VL_V1)
    prompt = turns.initial_ids("Click the red square.")
    completion = tokenizer.encode('<tool_call>\n<function=step>\n<parameter=x>\n1\n</parameter>\n</function>\n'
                                  '</tool_call><|im_end|>', add_special_tokens=False)
    observation = json.dumps({"observation": {"screenshot": f"data:image/png;base64,{_png()}"}, "reward": 0,
                              "done": False})
    following = turns.next_prompt(prompt, completion, [observation])
    assert following is not None and following[:len(prompt)] == prompt
    image_pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    assert following.count(image_pad) > 0
    data = turns.multi_modal_data
    assert data is not None and len(data.mm_items.get("image", [])) == 1
    assert "<image 1>" in tokenizer.decode(following[len(prompt) + len(completion):])
    from reliquary_harness.images import engine_prompt

    assert len(turns.images) == 1 and turns.image_pad_id == image_pad
    collapsed = engine_prompt(following, image_pad)
    assert collapsed.count(image_pad) == 1 and len(following) - len(collapsed) == following.count(image_pad) - 1


@pytest.mark.skipif(not QWEN35, reason="set RELIQUARY_QWEN35_PROCESSOR to a Qwen3.5 tokenizer+processor dir")
def test_the_vl_harness_loads_its_renderer_and_processor_from_the_checkpoint():
    from reliquary_harness.qwen import load_turn_renderer
    from reliquary_harness.spec import OPENENV_STEP_VL_V1

    turns = load_turn_renderer(QWEN35, ("step",), spec=OPENENV_STEP_VL_V1)
    assert turns.renderer._processor is not None and turns.image_pad_id is not None
    assert turns.initial_ids("hello")


@pytest.mark.skipif(not QWEN35, reason="set RELIQUARY_QWEN35_PROCESSOR to a Qwen3.5 tokenizer+processor dir")
def test_a_task_prompt_holding_a_screenshot_shows_it_as_an_image():
    from reliquary_harness.images import prompt_images
    from reliquary_harness.qwen import load_turn_renderer
    from reliquary_harness.spec import OPENENV_STEP_VL_V1

    turns = load_turn_renderer(QWEN35, ("step",), spec=OPENENV_STEP_VL_V1)
    uri = "data:image/png;base64," + _png((255, 0, 0))
    prompt = 'Click the button.\\n\\nInitial observation:\\n{"screen":"' + uri + '"}'
    ids = turns.initial_ids(prompt)
    assert turns.images == [uri] and turns.multi_modal_data is not None
    assert ids.count(turns.image_pad_id) > 0 and "base64" not in turns.renderer._tokenizer.decode(ids)
    assert prompt_images(prompt) == ('Click the button.\\n\\nInitial observation:\\n{"screen":"<image 1>"}', [uri])
    text_only = turns.initial_ids("no image here")
    assert turns.images == [] and turns.image_pad_id not in text_only
