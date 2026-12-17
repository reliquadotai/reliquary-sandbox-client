import pytest
from episode_fixtures import IMAGE, budgets, claims, make_signer

from reliquary_sandbox.attest.canonical import digest
from reliquary_sandbox.attest.records import (
    CallBody,
    FinalBody,
    OpenBody,
    RecordError,
    SessionClaims,
    chain_hash,
    issue_session_token,
    parse_body,
    record_signature_valid,
    sign_record,
    token_sha256,
    verify_session_token,
)
from reliquary_sandbox.attest.signing import public_key_from_b64


@pytest.fixture
def validator(tmp_path):
    return make_signer(tmp_path, "validator", "v-1")[0]


def keys(signer):
    return {signer.key_id: public_key_from_b64(signer.public_key_b64)}


def test_token_round_trip_and_hash(validator):
    session = claims(now=1_000_000)
    token = issue_session_token(session, validator)
    assert verify_session_token(token, keys(validator)) == session
    assert token_sha256(token) == digest(token)


@pytest.mark.parametrize("mutate", [
    lambda t: t["claims"].update(hotkey="other"),
    lambda t: t.update(key_id="unknown"),
    lambda t: t.update(signature=t["signature"][:-4] + "AAAA"),
    lambda t: t.update(v=2),
    lambda t: t.update(extra=1),
])
def test_tampered_tokens_are_refused(validator, mutate):
    token = issue_session_token(claims(), validator)
    mutate(token)
    with pytest.raises(RecordError):
        verify_session_token(token, keys(validator))


@pytest.mark.parametrize("override", [
    {"image": "registry.example/task:latest"},
    {"index": -1},
    {"session_id": ""},
    {"budgets": budgets(max_calls=0)},
])
def test_claims_validate_shape(validator, override):
    token = issue_session_token(claims(**override), validator)
    with pytest.raises(RecordError):
        verify_session_token(token, keys(validator))


def test_claims_refuse_booleans_for_integers():
    data = claims().to_dict()
    data["index"] = True
    with pytest.raises(RecordError):
        SessionClaims.from_dict(data)


def test_records_sign_and_parse(tmp_path):
    machine = make_signer(tmp_path, "machine", "m-1")[0]
    body = CallBody(i=1, session_id="s", turn=0, k=0, tool="bash", arguments={"command": "ls"},
                    output="x", exit_code=0, truncated=False, timed_out=False, cpu_ms=1,
                    wall_ms=2, at=3, prev="0" * 64)
    record = sign_record(machine, "machine-1", body)
    assert parse_body(record["body"]) == body
    assert record_signature_valid(public_key_from_b64(machine.public_key_b64), record)
    assert chain_hash(body) == chain_hash(record["body"])
    record["body"]["output"] = "y"
    assert not record_signature_valid(public_key_from_b64(machine.public_key_b64), record)


@pytest.mark.parametrize("status,reward", [("graded", None), ("expired", 1.0), ("graded", True)])
def test_final_reward_present_exactly_when_graded(status, reward):
    data = FinalBody(i=2, session_id="s", status="expired", reward=None, grading=None,
                     state_sha256=None, cpu_total_ms=0, reason="expired", at=1,
                     prev="0" * 64).to_dict()
    data.update(status=status, reward=reward)
    with pytest.raises(RecordError):
        parse_body(data)


def test_image_constant_is_digest_pinned():
    assert "@sha256:" in IMAGE


def _final_dict(**overrides):
    data = FinalBody(i=2, session_id="s", status="graded", reward=1.0, grading={"t": 1},
                     state_sha256="1" * 64, cpu_total_ms=0, reason=None, at=1,
                     prev="0" * 64).to_dict()
    data.update(overrides)
    return data


@pytest.mark.parametrize("reward", [1, 0, True, False])
def test_non_float_reward_is_rejected(reward):
    with pytest.raises(RecordError):
        parse_body(_final_dict(reward=reward))


def test_chain_hash_and_signature_use_the_raw_received_dict(tmp_path):
    # An int reward would hash differently from its float parse; the parser
    # refuses it, and hashes are only ever computed on the raw dict.
    raw = _final_dict(reward=1.0)
    assert chain_hash(raw) == chain_hash(parse_body(raw))
    machine = make_signer(tmp_path, "machine", "m-1")[0]
    record = sign_record(machine, "machine-1", parse_body(raw))
    assert chain_hash(record["body"]) == chain_hash(raw)


@pytest.mark.parametrize("mutate", [
    lambda t: t.update(v=True),
    lambda t: t.update(v=1.0),
])
def test_token_version_must_be_the_integer_one(validator, mutate):
    token = issue_session_token(claims(), validator)
    mutate(token)
    with pytest.raises(RecordError):
        verify_session_token(token, keys(validator))


@pytest.mark.parametrize("override", [
    {"index": 2**63},
    {"issued_at": -1},
    {"expires_at": 2**63},
])
def test_claim_integers_are_bounded_at_parse_time(override):
    data = claims().to_dict()
    data.update(override)
    with pytest.raises(RecordError):
        SessionClaims.from_dict(data)


@pytest.mark.parametrize("field", ["at", "cpu_ms", "wall_ms", "i", "turn", "k"])
def test_call_integers_are_bounded_at_parse_time(field):
    data = CallBody(i=1, session_id="s", turn=0, k=0, tool="bash", arguments={}, output="",
                    exit_code=0, truncated=False, timed_out=False, cpu_ms=1, wall_ms=2, at=3,
                    prev="0" * 64).to_dict()
    for bad in (2**63, -1):
        data[field] = bad
        with pytest.raises(RecordError):
            parse_body(data)


def test_final_integers_are_bounded_at_parse_time():
    with pytest.raises(RecordError):
        parse_body(_final_dict(cpu_total_ms=2**63))


def test_record_signature_check_never_raises_on_malformed_records(tmp_path):
    machine = make_signer(tmp_path, "machine", "m-1")[0]
    public = public_key_from_b64(machine.public_key_b64)
    for bad in ({}, {"body": {}}, {"body": {}, "machine_id": "m", "key_id": "k"}, None, "x"):
        assert record_signature_valid(public, bad) is False


def test_a_signature_from_another_key_is_refused(tmp_path):
    a = make_signer(tmp_path, "a", "k-a")[0]
    b = make_signer(tmp_path, "b", "k-b")[0]
    body = parse_body(_final_dict())
    record = sign_record(a, "machine-1", body)
    assert record_signature_valid(public_key_from_b64(a.public_key_b64), record)
    assert not record_signature_valid(public_key_from_b64(b.public_key_b64), record)


def test_a_record_signature_is_not_valid_under_the_token_domain(tmp_path):
    from reliquary_sandbox.attest.signing import TOKEN_DOMAIN, signature_valid

    machine = make_signer(tmp_path, "machine", "m-1")[0]
    record = sign_record(machine, "machine-1", parse_body(_final_dict()))
    payload = {"body": record["body"], "machine_id": record["machine_id"],
               "key_id": record["key_id"]}
    assert not signature_valid(public_key_from_b64(machine.public_key_b64), TOKEN_DOMAIN,
                               payload, record["signature"])


def test_box_failed_is_a_final_status_without_a_reward():
    data = FinalBody(i=2, session_id="s", status="box_failed", reward=None, grading=None,
                     state_sha256=None, cpu_total_ms=0, reason="box killed", at=1,
                     prev="0" * 64).to_dict()
    assert parse_body(data).status == "box_failed"
    data["reward"] = 1.0
    with pytest.raises(RecordError):
        parse_body(data)


def open_body(**overrides):
    values = dict(i=0, session_id="s", machine_id="machine-1", token_sha256="0" * 64,
                  image=IMAGE, env="e", env_package="e==1", tools_version="reliquary-tools/1",
                  tools=("bash", "edit"), setup_output_sha256="0" * 64, budgets=budgets(), at=1)
    values.update(overrides)
    return OpenBody(**values)


@pytest.mark.parametrize("tools", [("bash",), ("edit",), ("bash", "edit")])
def test_record_zero_carries_the_offered_tools(tools):
    data = open_body(tools=tools).to_dict()
    assert data["tools"] == list(tools)
    digest(data)  # canonical: a JSON list
    assert parse_body(data) == open_body(tools=tools)


@pytest.mark.parametrize("tools", [
    [], ["edit", "bash"], ["bash", "bash"], ["bash", "python"], "bash", ["bash", 1], None,
])
def test_record_zero_tools_must_be_sorted_unique_known_and_non_empty(tools):
    data = open_body().to_dict()
    data["tools"] = tools
    with pytest.raises(RecordError):
        parse_body(data)
    with pytest.raises(RecordError):
        open_body(tools=tools if not isinstance(tools, list) else tuple(tools))


def test_record_zero_without_tools_is_refused():
    data = open_body().to_dict()
    del data["tools"]
    with pytest.raises(RecordError):
        parse_body(data)


def test_the_known_tools_are_the_tasks_tools():
    from reliquary_sandbox.attest.records import TOOLS
    from reliquary_sandbox.episode_task import TOOLS as TASK_TOOLS

    assert TOOLS == TASK_TOOLS


def test_step_comes_alone_and_with_its_tools_version():
    import dataclasses

    from reliquary_sandbox.attest.records import STEP_TOOLS_VERSION, OpenBody, RecordError

    fields = {f.name for f in dataclasses.fields(OpenBody)}
    base = dict(i=0, session_id="s", machine_id="m", token_sha256="t", image="i", env="e", env_package="p",
                setup_output_sha256="x", budgets=None, at=0)
    base = {k: v for k, v in base.items() if k in fields}
    OpenBody(**base, tools_version=STEP_TOOLS_VERSION, tools=("step",))
    OpenBody(**base, tools_version="reliquary-tools/1", tools=("bash", "edit"))
    for version, tools in ((STEP_TOOLS_VERSION, ("bash",)), ("reliquary-tools/1", ("step",)),
                           (STEP_TOOLS_VERSION, ("bash", "step"))):
        with pytest.raises(RecordError):
            OpenBody(**base, tools_version=version, tools=tools)


def _legacy_bodies():
    from episode_fixtures import budgets

    common = dict(i=0, session_id="s-1", machine_id="machine-1", token_sha256="t" * 64, image=IMAGE,
                  env="fake-env", env_package="fake-env==1.0", setup_output_sha256="0" * 64,
                  budgets=budgets(), at=1_000_010)
    return [
        OpenBody(**common, tools_version="reliquary-tools/1", tools=("bash", "edit")),
        OpenBody(**common, tools_version="reliquary-tools/2", tools=("step",)),
        CallBody(i=1, session_id="s-1", turn=0, k=0, tool="bash", arguments={"command": "echo 0"},
                 output="hello\n", exit_code=0, truncated=False, timed_out=False, cpu_ms=5,
                 wall_ms=40, at=1_000_011, prev="0" * 64),
    ]


# Frozen before reliquary-tools/3: a legacy record must hash exactly as it always did.
_LEGACY_HASHES = [
    "823cf7ccf501000b4b504d4ab33909bab513154905b4be5eacc5b107147b2d99",
    "35b1526a609af5cc0d260ced0a1b5c9fffb5f4d79ede1fd6a6daa098828cf28b",
    "7a29fe2f05a158462749940dc953313ec864b3eee6361874c796a4f203335eca",
]
_LEGACY_CLAIMS_HASH = "1cebd15c4b24a233a5f2d8fc620cb072f1e2d7275ebe38db1c28c99afad3abf3"


def test_a_legacy_record_round_trips_with_the_same_chain_hash():
    for body, frozen in zip(_legacy_bodies(), _LEGACY_HASHES, strict=True):
        data = body.to_dict()
        assert "env_spec" not in data and "images" not in data
        assert parse_body(data) == body
        assert chain_hash(body) == chain_hash(data) == frozen
    data = claims(now=1_000_000).to_dict()
    assert "tools_version" not in data
    assert SessionClaims.from_dict(data) == claims(now=1_000_000)
    assert digest(data) == _LEGACY_CLAIMS_HASH


def _functions_open(**overrides):
    from episode_fixtures import env_spec

    values = dict(tools=("functions",), tools_version="reliquary-tools/3", env_spec=env_spec())
    values.update(overrides)
    return open_body(**values)


def test_a_functions_session_carries_its_env_spec_in_record_zero():
    from episode_fixtures import env_spec

    from reliquary_sandbox.attest.records import FUNCTIONS, FUNCTIONS_TOOLS_VERSION

    assert (FUNCTIONS, FUNCTIONS_TOOLS_VERSION) == ("functions", "reliquary-tools/3")
    body = _functions_open()
    data = body.to_dict()
    assert data["tools"] == ["functions"] and data["env_spec"] == env_spec()
    assert parse_body(data) == body
    assert chain_hash(parse_body(data)) == chain_hash(data)


@pytest.mark.parametrize("overrides", [
    {"env_spec": None},
    {"tools": ("bash",)},
    {"tools_version": "reliquary-tools/1"},
    {"tools_version": "reliquary-tools/2", "tools": ("step",)},
    {"tools": ("bash", "functions")},
])
def test_functions_tools_version_and_env_spec_go_together(overrides):
    with pytest.raises(RecordError):
        _functions_open(**overrides)


def test_a_legacy_record_zero_carrying_an_env_spec_is_refused():
    from episode_fixtures import env_spec

    with pytest.raises(RecordError):
        open_body(env_spec=env_spec())


def test_record_zero_refuses_a_malformed_env_spec():
    data = _functions_open().to_dict()
    data["env_spec"]["modalities"] = ["text"]
    with pytest.raises(RecordError):
        parse_body(data)
    data["env_spec"] = None
    with pytest.raises(RecordError):
        parse_body(data)


def _call(**overrides):
    values = dict(i=1, session_id="s", turn=0, k=0, tool="view_reference", arguments={},
                  output="<image 0>", exit_code=0, truncated=False, timed_out=False, cpu_ms=1,
                  wall_ms=2, at=3, prev="0" * 64)
    values.update(overrides)
    return CallBody(**values)


def test_a_call_record_carries_its_images_apart_from_its_text():
    from episode_fixtures import PNG

    body = _call(images=(PNG, PNG))
    data = body.to_dict()
    assert data["images"] == [PNG, PNG] and data["output"] == "<image 0>"
    assert parse_body(data) == body
    assert chain_hash(parse_body(data)) == chain_hash(data)
    assert "images" not in _call().to_dict()
    assert parse_body(_call(images=()).to_dict()).images == ()


@pytest.mark.parametrize("images", [
    ["https://x/y.png"], ["data:image/png;base64,"], [1], "data:image/png;base64,AAAA", None,
    ["data:image/png;base64,AAAA"] * 9,
])
def test_call_images_must_be_at_most_eight_data_uris(images):
    data = _call().to_dict()
    data["images"] = images
    with pytest.raises(RecordError):
        parse_body(data)
    if isinstance(images, list):
        with pytest.raises(RecordError):
            _call(images=tuple(images))


def test_a_token_may_ask_for_the_functions_tools_version(validator):
    session = claims(tools_version="reliquary-tools/3")
    token = issue_session_token(session, validator)
    assert token["claims"]["tools_version"] == "reliquary-tools/3"
    assert verify_session_token(token, keys(validator)) == session
    for bad in ("reliquary-tools/1", "reliquary-tools/2", None, 3):
        data = session.to_dict()
        data["tools_version"] = bad
        with pytest.raises(RecordError):
            SessionClaims.from_dict(data)
    with pytest.raises(RecordError):
        claims(tools_version="reliquary-tools/2")
