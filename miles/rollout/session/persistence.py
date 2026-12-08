"""Optional persistence for v1 sessions: ``--session-persistence-path``.

A session server keeps each session's messages, token checkpoints and records in memory, so a server that
restarts has lost every session it held and the agents talking to it fail. A persistence backend is told about
each change to a session and can rebuild one that the process does not hold.

The setting names a factory by import path. It is called once per session server process with the server's
``SessionServerConfig`` and returns an object with the methods of ``SessionPersistence``. Where the backend keeps
its data is its own business.

Every method except ``before_collect`` runs on the server's event loop, ``on_commit`` under the session lock. A
slow backend stalls every session of that server, so hand slow work to a thread.
"""

from typing import Protocol

from miles.rollout.session.config import SessionServerConfig
from miles.rollout.session.linear_trajectory import LinearTrajectory
from miles.utils.function_registry import load_function


class SessionPersistence(Protocol):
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


def load_session_persistence(config: SessionServerConfig) -> SessionPersistence | None:
    if config.session_persistence_path is None:
        return None
    return load_function(config.session_persistence_path)(config)
