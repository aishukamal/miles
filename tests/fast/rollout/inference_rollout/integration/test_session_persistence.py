"""A rollout with ``--session-persistence-path``: session servers and the rollout share one backend.

The backend here keeps finished results in memory, where a real one keeps them outside the processes. A run
that restarts loads its data source checkpoint and draws the same samples under the same indices, so the
second rollout below stands for the step a restarted run repeats.
"""

import copy

import pytest
from tests.ci.ci_register import register_cpu_ci
from tests.fast.fixtures.generation_fixtures import extra_argv_for_variant
from tests.fast.fixtures.rollout_fixtures import RolloutEnvConfig
from tests.fast.rollout.inference_rollout.integration.utils import MODULAR_ROLLOUT_BASE_ARGV, load_and_call_rollout

from miles.rollout.session.persistence import load_rollout_persistence
from miles.utils.function_registry import load_function
from miles.utils.test_utils.mock_tools import TwoTurnStub
from miles.utils.types import Sample

register_cpu_ci(est_time=30, suite="stage-b-cpu", labels=["rollout"])


class _MemoryBackend:
    def __init__(self) -> None:
        self.sessions: dict[str, int] = {}  # session id -> committed turns, told by the session server
        self.episodes: dict[str, int] = {}  # session id -> sample index, told by the rollout process
        self.results: dict[int, Sample] = {}
        self.reused: list[int] = []

    def on_create(self, session_id, session) -> None:
        self.sessions[session_id] = 0

    def on_commit(self, session_id, session) -> None:
        self.sessions[session_id] += 1

    def before_collect(self, session_id, session) -> None:
        return None

    def on_delete(self, session_id, session) -> None:
        pass

    def restore(self, session_id) -> None:
        return None

    def on_rollout_start(self, input) -> None:
        pass

    def find_result(self, input):
        if input.sample.index not in self.results:
            return None
        self.reused.append(input.sample.index)
        return copy.deepcopy(self.results[input.sample.index])

    def on_episode_start(self, session_id, input) -> None:
        self.episodes[session_id] = input.sample.index

    def on_episode_end(self, session_id, input, output) -> None:
        if output.samples.status == Sample.Status.COMPLETED:
            self.results[input.sample.index] = copy.deepcopy(output.samples)


_BACKEND = _MemoryBackend()


def make_backend(config) -> _MemoryBackend:
    return _BACKEND


@pytest.fixture
def backend():
    global _BACKEND
    _BACKEND = _MemoryBackend()
    load_rollout_persistence.cache_clear()
    yield _BACKEND
    load_rollout_persistence.cache_clear()


_CONFIG = RolloutEnvConfig(
    extra_argv=MODULAR_ROLLOUT_BASE_ARGV
    + extra_argv_for_variant("agentic_tool_call")
    + ["--use-session-server", "v1"]
    + ["--session-persistence-path", f"{__name__}.make_backend"]
    + ["--rollout-batch-size", "2", "--n-samples-per-prompt", "2"],
    data_rows=[{"input": [{"role": "user", "content": TwoTurnStub.USER_QUESTION}], "label": "2008"}],
)


def _flat(output) -> list[Sample]:
    return [sample for group in output.samples for sample in group]


@pytest.mark.parametrize("rollout_env", [pytest.param(_CONFIG, id="v1")], indirect=True)
def test_a_repeated_rollout_takes_its_finished_episodes_from_the_backend(backend, rollout_env):
    env = rollout_env
    env.mock_server.process_fn = TwoTurnStub.process_fn

    first = _flat(load_and_call_rollout(env.args, env.data_source, mode="train"))
    assert [sample.index for sample in first] == [0, 1, 2, 3]
    # Both sides told the one backend of the same four sessions: two turns each, one sample each.
    assert sorted(backend.episodes.values()) == [0, 1, 2, 3]
    assert {sid: backend.sessions[sid] for sid in backend.episodes} == dict.fromkeys(backend.episodes, 2)
    assert sorted(backend.results) == [0, 1, 2, 3] and backend.reused == []
    engine_requests = len(env.mock_server.request_log)

    # A restarted run: the data source starts again from the same counters.
    repeated = _flat(load_and_call_rollout(env.args, load_function(env.args.data_source_path)(env.args), mode="train"))

    assert sorted(backend.reused) == [0, 1, 2, 3]
    assert len(env.mock_server.request_log) == engine_requests  # nothing was generated again
    assert len(backend.episodes) == 4  # and no session was created
    for sample, again in zip(first, repeated, strict=True):
        assert (again.index, again.group_index, again.status) == (sample.index, sample.group_index, sample.status)
        assert again.tokens == sample.tokens and again.rollout_log_probs == sample.rollout_log_probs
        assert again.metadata["session_id"] == sample.metadata["session_id"]
        assert again.reward == sample.reward and again.lineage == sample.lineage
