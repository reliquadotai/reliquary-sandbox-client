import copy

import pytest
from episode_fixtures import PNG, env_spec

from reliquary_sandbox.env_spec import (
    ENV_SPEC_FORMAT,
    MAX_ENV_SPEC_BYTES,
    MAX_FIRST_MESSAGE_IMAGES,
    MAX_FUNCTIONS,
    ROUTES,
    EnvSpecError,
    blocks_from_text,
    check_env_spec,
    function_names,
)


def test_the_pinned_constants():
    assert ENV_SPEC_FORMAT == "reliquary-env/1"
    assert MAX_ENV_SPEC_BYTES == 8 * 1024**2
    assert (MAX_FUNCTIONS, MAX_FIRST_MESSAGE_IMAGES) == (256, 8)
    assert ROUTES == frozenset({"exec", "step", "mcp", "task"})


def test_a_well_formed_env_spec_is_accepted():
    value = env_spec()
    assert check_env_spec(value) is value
    assert value == env_spec()
    text_only = env_spec(first_message=[{"type": "text", "text": "hi"}], modalities=["text"])
    assert check_env_spec(text_only) is text_only
    assert function_names(value) == ("bash", "view_reference")


def _with_function(**changes):
    value = env_spec()
    value["functions"][0].update(changes)
    return value


@pytest.mark.parametrize("value", [
    _with_function(parameters={"type": "object", "properties": {"x": {"$ref": "#/$defs/X"}}}),
    _with_function(parameters={"type": "object", "items": [{"$ref": "#/$defs/X"}]}),
    env_spec(functions=[env_spec()["functions"][0], env_spec()["functions"][0]]),
])
def test_an_env_spec_with_a_ref_left_or_a_duplicate_name_is_refused(value):
    with pytest.raises(EnvSpecError):
        check_env_spec(value)


@pytest.mark.parametrize("value", [
    None, [], "x",
    {k: v for k, v in env_spec().items() if k != "instructions"},
    env_spec(extra=1),
    env_spec(format="reliquary-env/2"),
    env_spec(instructions=None),
    env_spec(functions={}),
    env_spec(functions=[{"name": "f", "description": "", "parameters": {"type": "object"}}]
             * (MAX_FUNCTIONS + 1)),
    _with_function(name="1bad"),
    _with_function(name="has space"),
    _with_function(name="x" * 65),
    _with_function(description=None),
    _with_function(parameters={"type": "string"}),
    _with_function(parameters=[]),
    _with_function(extra=1),
    env_spec(first_message=[], modalities=["text"]),
    env_spec(first_message=[{"type": "text", "text": 1}], modalities=["text"]),
    env_spec(first_message=[{"type": "image", "data": "https://x/y.png"}, {"type": "text", "text": "a"}]),
    env_spec(first_message=[{"type": "image", "data": "data:image/svg+xml;base64,AAAA"},
                            {"type": "text", "text": "a"}]),
    env_spec(first_message=[{"type": "text", "text": "a", "extra": 1}], modalities=["text"]),
    env_spec(first_message=[{"type": "video", "data": PNG}], modalities=["text"]),
    env_spec(first_message=[{"type": "text", "text": "a"}]
             + [{"type": "image", "data": PNG}] * (MAX_FIRST_MESSAGE_IMAGES + 1)),
    env_spec(instructions="x" * (MAX_ENV_SPEC_BYTES + 1)),
    env_spec(instructions=float("nan")),
])
def test_a_malformed_env_spec_is_refused(value):
    with pytest.raises(EnvSpecError):
        check_env_spec(value)


@pytest.mark.parametrize("first_message, modalities", [
    ([{"type": "text", "text": "a"}], ["image", "text"]),
    ([{"type": "text", "text": "a"}, {"type": "image", "data": PNG}], ["text"]),
    ([{"type": "text", "text": "a"}, {"type": "image", "data": PNG}], ["text", "image"]),
    ([{"type": "image", "data": PNG}], ["image"]),
    ([{"type": "image", "data": PNG}], ["image", "text"]),
])
def test_modalities_must_be_the_first_messages_block_types(first_message, modalities):
    with pytest.raises(EnvSpecError):
        check_env_spec(env_spec(first_message=first_message, modalities=modalities))


def test_blocks_from_text_cuts_the_data_uris_out_in_order():
    assert blocks_from_text("a data:image/png;base64,AAAA b") == [
        {"type": "text", "text": "a "}, {"type": "image", "data": "data:image/png;base64,AAAA"},
        {"type": "text", "text": " b"}]
    assert blocks_from_text(f"{PNG}{PNG}") == [{"type": "image", "data": PNG}] * 2
    assert blocks_from_text("") == []
    assert blocks_from_text("no image") == [{"type": "text", "text": "no image"}]


def test_blocks_from_text_leaves_the_uris_past_the_limit_in_the_text():
    text = " ".join([PNG] * (MAX_FIRST_MESSAGE_IMAGES + 2))
    blocks = blocks_from_text(text)
    assert [b["type"] for b in blocks] == ["image", "text"] * MAX_FIRST_MESSAGE_IMAGES
    assert blocks[-1]["text"] == " " + " ".join([PNG] * 2)


def test_a_sandbox_tasks_routes_name_exactly_its_env_specs_functions():
    from reliquary_sandbox.episode_task import SandboxTask

    async def hook(*_):
        return ""

    base = dict(image="registry.example/task@sha256:" + "a" * 64, workdir="/app", tools=("bash",),
                prepare=hook, extract=hook, grade=hook)
    routes = {"bash": "exec", "view_reference": "mcp"}
    task = SandboxTask(**base, env_spec=env_spec(), function_routes=routes)
    assert task.tools == ("bash",) and task.function_routes == routes
    assert SandboxTask(**base).env_spec is None and SandboxTask(**base).function_routes is None
    bad_spec = copy.deepcopy(env_spec())
    bad_spec["modalities"] = ["text"]
    for spec, function_routes in ((env_spec(), None), (None, routes),
                                  (env_spec(), {"bash": "exec"}),
                                  (env_spec(), {**routes, "other": "exec"}),
                                  (env_spec(), {**routes, "bash": "ssh"}),
                                  (bad_spec, routes)):
        with pytest.raises(ValueError):
            SandboxTask(**base, env_spec=spec, function_routes=function_routes)
