"""Optional persistence for v1 sessions and their episodes: ``--session-persistence-path``.

A session server keeps each session's messages, token checkpoints and records in memory, so a server that
restarts has lost every session it held and the agents talking to it fail. A rollout process that restarts has
lost every episode it had finished but not trained. A persistence backend is told about each change to a
session and about each episode, can rebuild a session that the process does not hold, and can hand back the
result of an episode that already finished.

The setting names a factory by import path. It is called once per process and returns an object with the
methods of ``SessionPersistence``: in a session server with the server's ``SessionServerConfig``, and in the
rollout process with ``None``. Each process calls its own group of methods, so the backends of a run share
whatever they keep. Where the backend keeps its data is its own business.

Miles calls the backend and uses its answers. It stores nothing itself, and what counts as a result worth
handing back is the backend's decision. Exceptions are not caught, so a backend that must not fail a session
or an episode catches its own. The one from ``on_episode_start`` ends the episode as an agent error does.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Protocol

from miles.rollout.session.config import SessionServerConfig
from miles.rollout.session.linear_trajectory import LinearTrajectory
from miles.utils.function_registry import load_function

if TYPE_CHECKING:  # the session server does not import the rollout side
    from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput, RolloutFnTrainInput
    from miles.utils.types import Sample


class SessionPersistence(Protocol):
    # ------------------------------------------------------------------------------------------------------
    # Session server process. Every call except ``before_collect`` runs on the server's event loop,
    # ``on_commit`` under the session lock. A slow backend stalls every session of that server, so hand slow
    # work to a thread.
    # ------------------------------------------------------------------------------------------------------

    def on_create(self, session_id: str, session: LinearTrajectory) -> None:
        """A session was created."""

    def on_commit(self, session_id: str, session: LinearTrajectory) -> bool | None:
        """A turn was committed: the checkpoint and its record are the last entries of *session*.

        Return ``False`` when this process must stop serving the session, for example because another
        process restored it. The server then forgets the session.
        """

    def before_collect(self, session_id: str, session: LinearTrajectory) -> str | None:
        """The session's samples are about to be assembled. Runs in a worker thread, so it may block.

        Return a reason to answer with no samples instead (it becomes the reply's ``empty_reason``).
        """

    def on_delete(self, session_id: str, session: LinearTrajectory) -> None:
        """The session was deleted."""

    def restore(self, session_id: str) -> LinearTrajectory | None:
        """A request names a session this process does not hold. Return it rebuilt, or ``None`` for a 404."""

    # ------------------------------------------------------------------------------------------------------
    # Rollout process. ``agentic_tool_call.generate`` makes the three episode calls for every sample, train
    # and eval (``input.evaluation``), whatever the agent function and wherever it runs. Each runs in a
    # worker thread, so it may block, and several run at once.
    # ------------------------------------------------------------------------------------------------------

    def on_rollout_start(self, input: RolloutFnTrainInput) -> None:
        """A training rollout is about to be requested from the rollout function: *input* carries its
        ``rollout_id`` and the ``weight_version`` the engines serve. The samples do not carry either.
        Not called under the legacy rollout interface.
        """

    def find_result(self, input: GenerateFnInput) -> Sample | list[Sample] | None:
        """An episode is about to start for ``input.sample``. No session exists yet.

        ``input.sample`` identifies it: ``index`` and ``group_index`` count up over the run and are saved
        and loaded with the run's checkpoint, so a restarted run draws the same samples under the same
        numbers, and a fully async rollout retries a sample under its number. ``prompt``, ``label`` and
        ``metadata`` are the dataset row. There is no attempt counter.

        Return ``None`` to run the episode. Return the ``output.samples`` that ``on_episode_end`` received
        for an earlier episode of this sample to use them instead: no session is created, the agent is not
        called, and neither of the other two episode calls follows. Miles treats the returned samples as it
        treats generated ones: they get a reward if they have none, and they pass through the same filters,
        metrics and staleness checks.
        """

    def on_episode_start(self, session_id: str, input: GenerateFnInput) -> None:
        """The session of this episode was created. The agent has not been called yet."""

    def on_episode_end(self, session_id: str, input: GenerateFnInput, output: GenerateFnOutput) -> None:
        """The episode is over and its session is deleted. *output* is what ``generate`` returns:
        the collected sample with its ``status`` and the agent's metadata (and so a reward the agent
        reported), or the input sample as ``ABORTED``. A reward model runs after this call. Not called
        when the episode is cancelled: ``on_delete`` is then the last call for its session.
        """


def load_session_persistence(config: SessionServerConfig) -> SessionPersistence | None:
    if config.session_persistence_path is None:
        return None
    return load_function(config.session_persistence_path)(config)


@functools.cache
def load_rollout_persistence(path: str | None) -> SessionPersistence | None:
    """The backend of the rollout process, built on first use."""
    if path is None:
        return None
    return load_function(path)(None)
