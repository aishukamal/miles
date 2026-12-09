"""CPU unit tests for multi-host TPU placement ordering and external engine discovery timeout."""

from __future__ import annotations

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


def test_external_engine_discovery_timeout_env_override(monkeypatch) -> None:
    monkeypatch.delenv("MILES_EXTERNAL_ENGINE_DISCOVERY_TIMEOUT_S", raising=False)
    assert _discovery_timeout_seconds() == DISCOVERY_TIMEOUT_SECONDS == 600.0

    monkeypatch.setenv("MILES_EXTERNAL_ENGINE_DISCOVERY_TIMEOUT_S", "1800")
    assert _discovery_timeout_seconds() == 1800.0
