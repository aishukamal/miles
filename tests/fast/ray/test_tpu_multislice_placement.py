"""CPU unit tests for multi-host TPU trainer node ordering and external engine discovery timeout."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import Any

import pytest
import torch
from tests.fast.ray.rollout.conftest import make_args

from miles.platforms import Platform
from miles.ray.placement_group import sort_key
from miles.ray.rollout import external_engine_provider as external_engine_provider_module
from miles.ray.rollout.external_engine_provider import StaticInferenceEngineWorkerProvider
from miles.utils.arguments import parse_args_and_get_parser


def _load_tpu_platform_cls(monkeypatch: pytest.MonkeyPatch):
    """Import TpuPlatform on CPU hosts without torch_tpu installed."""
    if "torch_tpu" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch_tpu", ModuleType("torch_tpu"))
    module = importlib.import_module("miles.platforms.tpu")
    return module.TpuPlatform


def test_sort_key_respects_explicit_host_order(monkeypatch: pytest.MonkeyPatch) -> None:
    items = [
        (0, "10.0.0.10", 0),
        (1, "10.0.0.2", 1),
        (2, "10.0.0.2", 0),
        (3, "10.0.0.5", 0),
    ]
    # Default IP-numerical order puts 10.0.0.2 before 10.0.0.10.
    assert [x[1:] for x in sorted(items, key=sort_key)] == [
        ("10.0.0.2", 0),
        ("10.0.0.2", 1),
        ("10.0.0.5", 0),
        ("10.0.0.10", 0),
    ]

    # Explicit slice host order overrides IP-numerical order.
    host_order = ("10.0.0.10", "10.0.0.5", "10.0.0.2")
    assert [x[1:] for x in sorted(items, key=lambda item: sort_key(item, host_order=host_order))] == [
        ("10.0.0.10", 0),
        ("10.0.0.5", 0),
        ("10.0.0.2", 0),
        ("10.0.0.2", 1),
    ]

    # Hostnames that resolve to a listed IP are accepted.
    monkeypatch.setattr("miles.ray.placement_group.socket.gethostbyname", lambda _host: "10.0.0.5")
    assert sort_key((0, "tpu-worker-1", 3), host_order=host_order) == ([1], 3)


def test_sort_key_raises_on_unmatched_node_when_host_order_given() -> None:
    host_order = ("10.0.0.10", "10.0.0.5", "10.0.0.2")
    with pytest.raises(ValueError, match="not in trainer host order"):
        sort_key((0, "10.0.0.99", 0), host_order=host_order)


def test_default_platform_returns_no_explicit_trainer_node_order() -> None:
    assert Platform().trainer_node_order(num_trainer_nodes=1) is None
    assert Platform().trainer_node_order(num_trainer_nodes=4) is None


def test_tpu_platform_derives_trainer_node_order_from_slicebuilder(monkeypatch: pytest.MonkeyPatch) -> None:
    tpu_platform = _load_tpu_platform_cls(monkeypatch)()

    # Single-host runs need no host ordering even when TORCH_TPU_SLICEBUILDER_ADDRESSES is unset.
    monkeypatch.delenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", raising=False)
    assert tpu_platform.trainer_node_order(num_trainer_nodes=1) is None
    assert tpu_platform.trainer_node_order(num_trainer_nodes=0) is None

    # Multi-host runs assert TORCH_TPU_SLICEBUILDER_ADDRESSES is set.
    with pytest.raises(AssertionError, match="TORCH_TPU_SLICEBUILDER_ADDRESSES"):
        tpu_platform.trainer_node_order(num_trainer_nodes=4)

    # Deduplicates per-device ports while preserving first-seen slice topology order.
    monkeypatch.setenv(
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        "10.0.0.10:8476,10.0.0.10:8477,10.0.0.5:8476,10.0.0.5:8477,[::1]:8476",
    )
    assert tpu_platform.trainer_node_order(num_trainer_nodes=3) == ("10.0.0.10", "10.0.0.5", "::1")

    # Fewer distinct hosts than trainer nodes fails loudly.
    with pytest.raises(AssertionError, match="fewer than --actor-num-nodes 4"):
        tpu_platform.trainer_node_order(num_trainer_nodes=4)


async def test_external_engine_discovery_timeout_launch_arg_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_timeouts: list[float] = []

    async def _fetch(url: str, *, api_key: str | None, timeout_seconds: float) -> dict[str, Any]:
        seen_timeouts.append(timeout_seconds)
        return dict(internal_states=[dict(world_size=2)], disaggregation_mode="null", pp_size=1)

    monkeypatch.setattr(external_engine_provider_module, "_fetch_server_info_with_retry", _fetch)
    args = make_args(
        rollout_external=True,
        rollout_external_engine_addrs=["host1:8000"],
        rollout_num_gpus=2,
        rollout_num_gpus_per_engine=2,
        rollout_external_engine_discovery_timeout=1800.0,
    )
    provider = StaticInferenceEngineWorkerProvider(args=args)
    await provider.init()
    assert seen_timeouts == [1800.0]


def test_external_engine_discovery_timeout_validated_at_startup(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers import Qwen3Config

    Qwen3Config(num_hidden_layers=1).save_pretrained(tmp_path)
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    monkeypatch.setenv("MILES_TPU_SHARED_SLICE", "0,8,localhost:29600")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test",
            "--train-backend",
            "torchtitan",
            "--hf-checkpoint",
            str(tmp_path),
            "--update-weight-transfer-mode",
            "ici",
            "--rollout-external-engine-discovery-timeout",
            "0",
            "--actor-num-gpus-per-node",
            "4",
            "--rollout-num-gpus",
            "4",
            "--rollout-num-gpus-per-engine",
            "4",
            "--rollout-batch-size",
            "2",
            "--num-rollout",
            "1",
            "--micro-batch-size",
            "1",
            "--rollout-max-response-len",
            "1024",
        ],
    )
    with pytest.raises(AssertionError, match="--rollout-external-engine-discovery-timeout"):
        parse_args_and_get_parser()
