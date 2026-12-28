"""A SandboxTask whose env spec routes functions to the task itself (`task`): its tool program and the user it
runs as come together, and that user is neither the agent's nor root."""

import pytest

from reliquary_sandbox.episode_task import SandboxTask


async def nothing(*_):
    return ""


SPEC = {"format": "reliquary-env/1", "instructions": "", "modalities": ["text"],
        "first_message": [{"type": "text", "text": "Fix it."}],
        "functions": [{"name": "check", "description": "d",
                       "parameters": {"type": "object", "properties": {}}}]}


def task(**fields):
    return SandboxTask(image="registry.example/img@sha256:" + "c" * 64, workdir="/work", tools=("bash",), prepare=nothing, extract=nothing,
                       grade=nothing, **fields)


def command(name, arguments):
    return ["python", "-m", "tool", name]


def test_a_task_route_comes_with_its_program_and_user():
    served = task(env_spec=SPEC, function_routes={"check": "task"}, tool_command=command,
                  tool_user="65533:65533", tool_env={"A": "1"}, user="65534:65534")
    assert served.tool_command("check", {}) == ["python", "-m", "tool", "check"]
    with pytest.raises(ValueError, match="needs tool_command and tool_user"):
        task(env_spec=SPEC, function_routes={"check": "task"})
    with pytest.raises(ValueError, match="set together"):
        task(tool_command=command)


@pytest.mark.parametrize("tool_user, user", [("65534:65534", "65534:65534"), ("0:0", None), ("0", "1000")])
def test_the_tool_user_is_neither_the_agents_nor_root(tool_user, user):
    with pytest.raises(ValueError, match="neither the agent's user nor root"):
        task(tool_command=command, tool_user=tool_user, user=user)
