"""`native@1`: the generic harness. The env spec signed in record 0 (`reliquary_sandbox.env_spec`)
names the instructions, the functions and the first message; the model's family names the
template. Each call goes out under the name the model wrote."""

from __future__ import annotations

from .spec import BASH_VF_B2E4E81, HarnessSpec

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

__all__ = ["IMAGE_NOT_READ", "NATIVE_SENTENCE", "NATIVE_V1"]
