"""CPU unit tests for UpdateWeightTpuSync protocol, factory dispatch, and arg validation."""

from __future__ import annotations

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from miles.backends.training_utils.weight_update.protocol import get_weight_transfer_protocol
from miles.backends.training_utils.weight_update.protocols import tpu_sync as proto_mod
from miles.backends.training_utils.weight_update.protocols.tpu_sync import (
    UpdateWeightTpuSync,
    _full_shape,
    _full_shapes,
    _wire_dtypes,
)


class _FakeTransfer:
    async def wait(self) -> None:
        return None


class _FakeController:
    def __init__(self, port: int = 0) -> None:
        self.port = port
        self.registered: set[str] = set()
        self.transfers: list[dict] = []

    def get_registered_units(self) -> set[str]:
        return set(self.registered)

    def start_transfer(self, **kwargs) -> _FakeTransfer:
        self.transfers.append(kwargs)
        return _FakeTransfer()


class _FakeControllerServer:
    def __init__(self, controller: _FakeController) -> None:
        self.controller = controller

    def start(self) -> int:
        return 51234


class _FakeSynchronizer:
    def __init__(self, tensors, *, parallelism: int, bind_ip: str) -> None:
        self.bound = tensors
        self.parallelism = parallelism
        self.bind_ip = bind_ip
        self.local_port = 41000
        self.listener_port = 42000
        self.events: list[str] = []

    def get_local_endpoints(self):
        return [{"endpoint": f"{self.bind_ip}:{self.local_port}"}]

    def bind_weights(self, tensors) -> None:
        self.bound = tensors
        self.events.append("bind")

    def unbind_weights(self) -> None:
        self.bound = None
        self.events.append("unbind")


class _FakeEngine:
    def __init__(self, controller: _FakeController) -> None:
        self.calls: list[tuple[str, dict]] = []
        self._controller = controller

    async def plugin_weight_update(self, handler: str, payload: dict, flush_cache: bool = False) -> dict:
        self.calls.append((handler, payload))
        if handler == "tpu_sync.init_receiver":
            job = payload["job_name"]
            for rank in range(4):
                self._controller.registered.add(f"{job}/{rank}")
        return {"success": True}


class _FakeIterator:
    def __init__(self, weights) -> None:
        self._weights = weights

    def iter_local_weights(self):
        return iter(self._weights)


def test_factory_dispatches_tpu_sync() -> None:
    args = Namespace(update_weight_transfer_mode="tpu-sync", colocate=False)
    protocol = get_weight_transfer_protocol(args)
    assert isinstance(protocol, UpdateWeightTpuSync)
    assert protocol.streams_buckets is False
    assert protocol.use_weight_update_session is True


def test_full_shape_and_wire_dtypes_preserve_mixed_dtypes() -> None:
    sharded = torch.empty(4, 16, dtype=torch.bfloat16)
    gdn_alog = torch.empty(16, dtype=torch.float32)
    weights = [
        ("model.layers.0.mlp.weight", sharded, (8, 3)),
        ("model.layers.0.linear_attn.A_log", gdn_alog, None),
    ]
    assert _full_shape(sharded, (8, 3)) == [32, 16]
    assert _full_shape(gdn_alog, None) == [16]
    assert _full_shapes(weights) == {
        "model.layers.0.mlp.weight": [32, 16],
        "model.layers.0.linear_attn.A_log": [16],
    }
    assert _wire_dtypes(weights) == {
        "model.layers.0.mlp.weight": "bfloat16",
        "model.layers.0.linear_attn.A_log": "float32",
    }


def test_transfer_lifecycle_sync1_and_sync2_with_release_hbm_and_parity(monkeypatch) -> None:
    monkeypatch.setenv("MILES_TPU_SYNC_RELEASE_HBM", "1")
    monkeypatch.setenv("MILES_TPU_SYNC_CHECK_PARITY", "1")
    protocol = UpdateWeightTpuSync(Namespace(update_weight_engine_request_timeout=30, ft_components=()))

    created_controllers: list[_FakeController] = []
    created_ws: list[_FakeSynchronizer] = []

    class _FakeFacade:
        def __init__(self, address: str, name_resolver=None) -> None:
            self.address = address

        def register_work_unit(self, unit_id, *_args, **_kwargs) -> None:
            created_controllers[-1].registered.add(unit_id)

    def _make_controller(port: int = 0) -> _FakeController:
        c = _FakeController(port=port)
        created_controllers.append(c)
        return c

    def _make_ws(tensors, *, parallelism: int, bind_ip: str) -> _FakeSynchronizer:
        ws = _FakeSynchronizer(tensors, parallelism=parallelism, bind_ip=bind_ip)
        created_ws.append(ws)
        return ws

    fake_ctrl_module = SimpleNamespace(
        RaidenController=_make_controller,
        RaidenControllerServer=_FakeControllerServer,
        RaidenControllerClientFacade=_FakeFacade,
        RaidenMemoryType=SimpleNamespace(DRAM="DRAM"),
    )

    # Pre-create controller reference for engine mock registration.
    placeholder_ctrl = _make_controller()
    engine = _FakeEngine(placeholder_ctrl)
    created_controllers.clear()

    def _reuse_controller(port: int = 0) -> _FakeController:
        created_controllers.append(placeholder_ctrl)
        return placeholder_ctrl

    fake_ctrl_module.RaidenController = _reuse_controller

    protocol.connect(
        rollout_engines=[engine],
        engine_gpu_counts=[4],
        engine_gpu_offsets=[0],
        engine_cell_ids=["cell-0"],
        parallel_state=None,
        placement=None,
        selector="all",
    )

    weights = [
        ("model.layers.0.weight", torch.ones(4, 8, dtype=torch.bfloat16), (2, 0)),
        ("model.layers.0.linear_attn.A_log", torch.ones(16, dtype=torch.float32), None),
    ]
    iterator = _FakeIterator(weights)

    with (
        patch.object(proto_mod, "_controller_module", return_value=fake_ctrl_module),
        patch.object(proto_mod, "_new_weight_synchronizer", side_effect=_make_ws),
        patch.object(proto_mod, "_unit_id", side_effect=lambda job, rank: f"{job}/{rank}"),
        patch.object(proto_mod, "_trainer_variable", side_effect=lambda i, n, t, b: (i, n, tuple(t.shape), b)),
        patch.object(proto_mod, "_local_ip", return_value="127.0.0.1"),
        patch.object(proto_mod, "get_gloo_group", return_value=None),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_world_size", return_value=1),
        patch("torch.distributed.barrier"),
        patch("torch.distributed.all_gather_object", side_effect=lambda out, obj, group=None: out.__setitem__(0, obj)),
        patch("torch.distributed.broadcast_object_list"),
    ):
        # Sync #1: init_receiver -> start_transfer -> install -> verify_parity(expect_equal=True) -> unbind.
        protocol.transfer(iterator)
        assert [h for h, _ in engine.calls] == [
            "tpu_sync.init_receiver",
            "tpu_sync.install",
            "tpu_sync.verify_parity",
        ]
        assert engine.calls[2][1]["expect_equal"] is True
        assert engine.calls[2][1]["expect_changed"] is False
        assert created_ws[0].events == ["unbind"]

        engine.calls.clear()
        # Sync #2: prepare_receive -> start_transfer -> install -> verify_parity(expect_changed=True) -> unbind.
        protocol.transfer(iterator)
        assert [h for h, _ in engine.calls] == [
            "tpu_sync.prepare_receive",
            "tpu_sync.install",
            "tpu_sync.verify_parity",
        ]
        assert engine.calls[2][1]["expect_equal"] is False
        assert engine.calls[2][1]["expect_changed"] is True
        assert created_ws[0].events == ["unbind", "bind", "unbind"]

        engine.calls.clear()
        # Sync #3: parity check skipped (zero overhead after Sync #2).
        protocol.transfer(iterator)
        assert [h for h, _ in engine.calls] == [
            "tpu_sync.prepare_receive",
            "tpu_sync.install",
        ]
        assert len(placeholder_ctrl.transfers) == 3
