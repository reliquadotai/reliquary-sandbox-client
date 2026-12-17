"""Observation rendering: text for tools/1 and /2, content blocks for tools/3."""

import pytest

from reliquary_sandbox.attest.records import FUNCTIONS, FUNCTIONS_TOOLS_VERSION
from reliquary_sandbox.observation import (
    CONTENT_FORMAT,
    NO_OUTPUT,
    TIMED_OUT_NOTE,
    TOOLS_VERSIONS,
    TRUNCATED_NOTE,
    UnsupportedToolsVersion,
    render_content,
    render_observation,
    require_tools_version,
    tools_version,
)


def body(tool="screenshot", output="ok", truncated=False, timed_out=False, **extra):
    return {"tool": tool, "output": output, "truncated": truncated, "timed_out": timed_out, **extra}


def test_the_functions_tools_version_is_known():
    assert "reliquary-tools/3" in TOOLS_VERSIONS
    require_tools_version("reliquary-tools/3")
    with pytest.raises(UnsupportedToolsVersion):
        require_tools_version("reliquary-tools/4")
    assert tools_version((FUNCTIONS,)) == FUNCTIONS_TOOLS_VERSION
    assert tools_version(("bash", "edit")) == "reliquary-tools/1"
    assert tools_version(("step",)) == "reliquary-tools/2"
    assert CONTENT_FORMAT == "reliquary-content/1"


def test_content_is_the_text_then_the_records_images():
    uris = ["data:image/png;base64,AAAA", "data:image/webp;base64,BBBB"]
    assert render_content(body(images=uris)) == [
        {"type": "text", "text": "ok"}, {"type": "image", "data": uris[0]},
        {"type": "image", "data": uris[1]}]
    assert render_content(body(output=" \n")) == [{"type": "text", "text": NO_OUTPUT}]
    assert render_content(body(images=None)) == [{"type": "text", "text": "ok"}]


def test_a_truncated_step_output_says_so_in_its_text():
    text = render_content(body(tool="click", truncated=True, timed_out=True))[0]["text"]
    assert text == f"ok\n{TRUNCATED_NOTE}\n{TIMED_OUT_NOTE}"
    # legacy rendering keeps its bash-only notes
    assert render_observation(body(tool="click", truncated=True)) == "ok"
