"""CPU unit tests for multi-host TPU placement ordering, discovery timeout, and launcher helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from scripts.tpu import run_multislice_tpu_sync as launcher

from miles.ray.placement_group import sort_key
from miles.ray.rollout.external_engine_provider import (
    DISCOVERY_TIMEOUT_SECONDS,
    _discovery_timeout_seconds,
)


def test_sort_key_respects_tpu_trainer_node_ips(monkeypatch) -> None:
    # Default IP-numerical order puts 10.0.0.2 before 10.0.0.10.
    monkeypatch.delenv("MILES_TPU_TRAINER_NODE_IPS", raising=False)
    items = [
        (0, "10.0.0.10", 0),
        (1, "10.0.0.2", 1),
        (2, "10.0.0.2", 0),
        (3, "10.0.0.5", 0),
    ]
    assert [x[1:] for x in sorted(items, key=sort_key)] == [
        ("10.0.0.2", 0),
        ("10.0.0.2", 1),
        ("10.0.0.5", 0),
        ("10.0.0.10", 0),
    ]

    # Explicit TPU slice topology ordering overrides lexicographical IP order.
    monkeypatch.setenv("MILES_TPU_TRAINER_NODE_IPS", "10.0.0.10,10.0.0.5,10.0.0.2")
    assert [x[1:] for x in sorted(items, key=sort_key)] == [
        ("10.0.0.10", 0),
        ("10.0.0.5", 0),
        ("10.0.0.2", 0),
        ("10.0.0.2", 1),
    ]


def test_sort_key_raises_on_unmatched_node_when_tpu_trainer_node_ips_set(monkeypatch) -> None:
    # A stray NIC IP must fail loudly rather than falling back to IP-tuple sorting and shifting ranks.
    monkeypatch.setenv("MILES_TPU_TRAINER_NODE_IPS", "10.0.0.10,10.0.0.5,10.0.0.2")
    with pytest.raises(ValueError, match="not in MILES_TPU_TRAINER_NODE_IPS"):
        sort_key((0, "10.0.0.99", 0))

    # Hostnames that resolve to a listed IP are accepted.
    monkeypatch.setattr("miles.ray.placement_group.socket.gethostbyname", lambda host: "10.0.0.5")
    assert sort_key((0, "tpu-worker-1", 3)) == ([1], 3)


def test_external_engine_discovery_timeout_env_override(monkeypatch) -> None:
    monkeypatch.delenv("MILES_EXTERNAL_ENGINE_DISCOVERY_TIMEOUT_S", raising=False)
    assert _discovery_timeout_seconds() == DISCOVERY_TIMEOUT_SECONDS == 600.0

    monkeypatch.setenv("MILES_EXTERNAL_ENGINE_DISCOVERY_TIMEOUT_S", "1800")
    assert _discovery_timeout_seconds() == 1800.0


def test_engine_topology_matches_v7x_host_layout() -> None:
    assert launcher._engine_topology(1) == "1,1,1,1"
    assert launcher._engine_topology(2) == "1,1,1,2"
    assert launcher._engine_topology(4) == "1,2,1,2"
    assert launcher._engine_topology(8) == "2,2,1,2"
    with pytest.raises(ValueError, match="Unsupported tp_size"):
        launcher._engine_topology(3)


class _FakeStore:
    def __init__(self, *, fail_check: bool = False) -> None:
        self._data: dict[str, bytes] = {}
        self._fail_check = fail_check
        self.check_calls = 0

    def set(self, key: str, value: str) -> None:
        self._data[key] = value.encode()

    def get(self, key: str) -> bytes:
        return self._data[key]

    def add(self, key: str, amount: int) -> int:
        cur = int(self._data.get(key, b"0").decode()) + amount
        self._data[key] = str(cur).encode()
        return cur

    def check(self, keys: list[str]) -> bool:
        self.check_calls += 1
        if self._fail_check:
            raise RuntimeError("store disconnected")
        return all(k in self._data for k in keys)


def test_resolve_admin_api_key_generates_random_and_shares_via_store(monkeypatch) -> None:
    monkeypatch.delenv("SGLANG_ADMIN_API_KEY", raising=False)
    store = _FakeStore()
    master_key = launcher._resolve_admin_api_key(store, is_master=True)
    assert len(master_key) >= 24
    assert launcher._resolve_admin_api_key(store, is_master=False) == master_key

    # Explicit mismatched env var on a non-master host is rejected.
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "wrong-key")
    with pytest.raises(ValueError, match="does not match trainer host 0"):
        launcher._resolve_admin_api_key(store, is_master=False)


def test_wait_health_fails_fast_when_sglang_exits() -> None:
    dead_proc = SimpleNamespace(poll=lambda: 137, returncode=137)
    with pytest.raises(RuntimeError, match="exited before becoming healthy"):
        launcher._wait_health(30000, dead_proc, timeout_s=60.0, poll_interval_s=0.01)


def test_wait_for_training_done_handles_done_crash_and_store_loss() -> None:
    alive_proc = SimpleNamespace(pid=123, poll=lambda: None, returncode=None)
    store = _FakeStore()
    store.set("training_done", "1")
    launcher._wait_for_training_done(store, [alive_proc], poll_interval_s=0.0)
    assert store.check_calls == 1
    assert store.get("peers_done") == b"1"

    # Child crash exits immediately without waiting on store timeout.
    dead_proc = SimpleNamespace(pid=456, poll=lambda: 1, returncode=1)
    with pytest.raises(RuntimeError, match="exited unexpectedly with rc=1"):
        launcher._wait_for_training_done(_FakeStore(), [dead_proc], poll_interval_s=0.0)

    # Repeated store disconnects abort cleanly so TPU hosts do not hang indefinitely.
    broken_store = _FakeStore(fail_check=True)
    with pytest.raises(RuntimeError, match="Lost connection to coordinator TCPStore"):
        launcher._wait_for_training_done(broken_store, [alive_proc], poll_interval_s=0.0, max_store_errors=3)
    assert broken_store.check_calls == 3
