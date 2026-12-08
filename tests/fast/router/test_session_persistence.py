"""The v1 session server calls the ``--session-persistence-path`` backend at each change to a session.

Drives a v1 core in-process, with the scripted SGLang-like backend of the store-refs tests.
"""

import dataclasses
import json

import pytest
from fastapi import FastAPI
from tests.fast.fixtures.session_fixtures import make_session_server_config
from tests.fast.router.test_session_store_refs import HF_CHECKPOINT, _Backend, chat, new_session

from miles.rollout.session.core import SessionCore
from miles.rollout.session.errors import SessionNotFoundError
from miles.rollout.session.linear_trajectory import SessionRegistry
from miles.rollout.session.persistence import load_session_persistence
from miles.rollout.session.samples.codec import decode_samples_and_merge_input_sample
from miles.rollout.session.sessions import setup_session_routes
from miles.utils.chat_template_utils import get_tito_tokenizer
from miles.utils.processing_utils import load_tokenizer
from miles.utils.types import Sample


class _Recorder:
    """A backend that records its calls and keeps a copy of each session at its last commit."""

    def __init__(self, config=None) -> None:
        self.config = config
        self.calls: list[tuple] = []
        self.saved: dict = {}
        self.keep_serving = True
        self.drop_reason: str | None = None

    def on_create(self, session_id, session) -> None:
        self.calls.append(("create", session_id))

    def on_commit(self, session_id, session):
        self.calls.append(("commit", session_id, session.num_assistant, len(session.records)))
        self.saved[session_id] = session.snapshot()
        return None if self.keep_serving else False

    def before_collect(self, session_id, session):
        self.calls.append(("collect", session_id))
        return self.drop_reason

    def on_delete(self, session_id, session) -> None:
        self.calls.append(("delete", session_id))

    def restore(self, session_id):
        self.calls.append(("restore", session_id))
        saved = self.saved.get(session_id)
        # A fresh object, as a backend builds one from what it stored.
        return None if saved is None else dataclasses.replace(saved)


def make_recorder(config) -> _Recorder:
    return _Recorder(config)


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer(HF_CHECKPOINT, chat_template_path=None, trust_remote_code=True)


def build_core(tokenizer, persistence, *, turns: int = 4) -> SessionCore:
    config = make_session_server_config(
        hf_checkpoint=HF_CHECKPOINT, apply_chat_template_kwargs={"enable_thinking": False}
    )
    tito_tokenizer = get_tito_tokenizer(tokenizer, tokenizer_type="default", chat_template_kwargs={})
    registry = SessionRegistry(tokenizer, tito_tokenizer=tito_tokenizer, persistence=persistence)
    return SessionCore(_Backend(tokenizer, ["stop"] * turns), registry, config)


async def test_without_a_backend_the_server_is_unchanged(tokenizer):
    """No setting, no backend: every operation runs as before and nothing is looked up for an unknown id."""
    assert load_session_persistence(make_session_server_config()) is None
    core = build_core(tokenizer, None)
    assert core.registry.persistence is None
    sid = await new_session(core)
    assert (await chat(core, sid)).status_code == 200
    assert (await core.collect_samples(sid, max_seq_len=None)).status_code == 200
    assert (await core.delete_session(sid)).status_code == 204
    with pytest.raises(SessionNotFoundError):
        core.registry.get_session(sid)
    await core.close()


async def test_the_backend_hears_of_every_change_in_order(tokenizer):
    backend = _Recorder()
    core = build_core(tokenizer, backend)
    sid = await new_session(core)
    await chat(core, sid)
    await core.collect_samples(sid, max_seq_len=None)
    await core.delete_session(sid)
    # The commit call sees the turn already in the session: one checkpoint, one record.
    assert backend.calls == [("create", sid), ("commit", sid, 1, 1), ("collect", sid), ("delete", sid)]
    await core.close()


async def test_a_restarted_server_serves_a_session_the_backend_restores(tokenizer):
    backend = _Recorder()
    first = build_core(tokenizer, backend)
    sid = await new_session(first)
    await chat(first, sid)

    restarted = build_core(tokenizer, backend)  # a new process: its registry is empty
    assert (await chat(restarted, sid)).status_code == 200
    assert ("restore", sid) in backend.calls
    session = restarted.registry.get_session(sid)
    assert session.num_assistant == 1  # the re-sent first turn rolled back and regenerated
    assert backend.calls.count(("restore", sid)) == 1  # held from then on

    with pytest.raises(SessionNotFoundError):
        await chat(restarted, "0" * 32)  # the backend knows nothing of it: a 404 as before
    await first.close()
    await restarted.close()


async def test_a_commit_the_backend_refuses_ends_the_session_on_this_server(tokenizer):
    backend = _Recorder()
    core = build_core(tokenizer, backend)
    sid = await new_session(core)
    backend.keep_serving = False
    assert (await chat(core, sid)).status_code == 200  # the agent still gets this reply
    backend.saved.clear()
    with pytest.raises(SessionNotFoundError):
        await chat(core, sid)
    await core.close()


async def test_the_backend_can_withhold_a_sessions_samples(tokenizer):
    backend = _Recorder()
    core = build_core(tokenizer, backend)
    sid = await new_session(core)
    await chat(core, sid)
    backend.drop_reason = "not_durable"
    response = await core.collect_samples(sid, max_seq_len=None)
    reply = decode_samples_and_merge_input_sample(response.body, Sample())
    assert reply.samples == [] and reply.empty_reason == "not_durable"
    await core.close()


def test_the_session_routes_build_the_backend_from_the_setting(monkeypatch, tokenizer):
    """--session-persistence-path names a factory that gets the server's config."""
    config = make_session_server_config(
        hf_checkpoint=HF_CHECKPOINT,
        session_persistence_path="tests.fast.router.test_session_persistence.make_recorder",
    )
    core = setup_session_routes(FastAPI(), object(), config)
    assert isinstance(core.registry.persistence, _Recorder)
    assert core.registry.persistence.config is config
    assert json.loads(config.model_dump_json())["session_persistence_path"].endswith("make_recorder")
