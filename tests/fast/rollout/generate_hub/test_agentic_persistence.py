"""``agentic_tool_call.generate`` calls the ``--session-persistence-path`` backend around each episode.

The backend of the rollout process is built from the same setting as the session servers' and is asked for a
finished result before a session is created.
"""

import pytest
from tests.fast.rollout.generate_hub.test_agentic_v2 import _generate_input, _patch_agent, _Tracer

import miles.rollout.generate_hub.agentic_tool_call as agentic_tool_call
from miles.rollout.session.persistence import load_rollout_persistence
from miles.rollout.session.samples.codec import SamplesReply
from miles.utils.function_registry import function_registry
from miles.utils.types import Sample

_PATH = "test.make_episode_recorder"


class _Recorder:
    """A backend that records its episode calls and hands back the results it was told to hold."""

    def __init__(self, config) -> None:
        self.config = config
        self.calls: list[tuple] = []
        self.held: dict[int, Sample] = {}

    def find_result(self, input):
        self.calls.append(("find", input.sample.index, input.evaluation))
        return self.held.get(input.sample.index)

    def on_episode_start(self, session_id, input) -> None:
        self.calls.append(("start", session_id, input.sample.index))

    def on_episode_end(self, session_id, input, output) -> None:
        self.calls.append(("end", session_id, input.sample.index, output.samples.status))


@pytest.fixture
def backend():
    built: list[_Recorder] = []

    def make(config):
        built.append(_Recorder(config))
        return built[-1]

    load_rollout_persistence.cache_clear()
    with function_registry.temporary(_PATH, make):
        yield built
    load_rollout_persistence.cache_clear()


def _collected() -> Sample:
    return Sample(status=Sample.Status.COMPLETED, response="done", response_length=1, tokens=[1])


def _input(**kwargs):
    return _generate_input(use_session_server="v1", session_persistence_path=_PATH, **kwargs)


async def test_without_the_setting_no_backend_is_built(monkeypatch, backend):
    tracer = _Tracer(SamplesReply(samples=[_collected()], session_metadata={}, empty_reason=None))
    _patch_agent(monkeypatch, tracer)
    output = await agentic_tool_call.generate(_generate_input(use_session_server="v1"))
    assert output.samples.status == Sample.Status.COMPLETED
    assert backend == []


async def test_the_backend_hears_of_an_episode_from_before_its_session_to_its_result(monkeypatch, backend):
    tracer = _Tracer(SamplesReply(samples=[_collected()], session_metadata={}, empty_reason=None))
    _patch_agent(monkeypatch, tracer)
    output = await agentic_tool_call.generate(_input())
    await agentic_tool_call.generate(_input())
    [recorder] = backend  # one backend for the process, built with no session server config
    assert recorder.config is None
    episode = [("find", 7, False), ("start", "sid-1", 7), ("end", "sid-1", 7, Sample.Status.COMPLETED)]
    assert recorder.calls == episode * 2
    # The end call saw the finished sample: the agent's metadata and the session identity are on it.
    assert output.samples.metadata["agent_result"] == "done"
    assert output.samples.metadata["session_id"] == "sid-1"


async def test_a_result_the_backend_holds_replaces_the_episode(monkeypatch, backend):
    async def no_session(*args, **kwargs):
        pytest.fail("a held result must not create a session")

    async def no_agent(**kwargs):
        pytest.fail("a held result must not call the agent")

    monkeypatch.setattr(agentic_tool_call.OpenAIEndpointTracer, "create", no_session)
    monkeypatch.setattr(agentic_tool_call, "load_function", lambda path: no_agent)
    held = Sample(index=7, group_index=3, status=Sample.Status.TRUNCATED, tokens=[1, 2], response_length=1)
    recorder = load_rollout_persistence(_PATH)
    recorder.held[7] = held
    output = await agentic_tool_call.generate(_input())
    assert output.samples is held
    assert recorder.calls == [("find", 7, False)]  # no session, so no start and no end


async def test_an_episode_without_samples_ends_as_aborted(monkeypatch, backend):
    tracer = _Tracer(SamplesReply(samples=[], session_metadata={}, empty_reason=None))
    _patch_agent(monkeypatch, tracer)
    output = await agentic_tool_call.generate(_input(evaluation=True))
    assert output.samples.status == Sample.Status.ABORTED
    assert backend[0].calls == [("find", 7, True), ("start", "sid-1", 7), ("end", "sid-1", 7, Sample.Status.ABORTED)]
