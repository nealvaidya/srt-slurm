# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""job_scoped_ports: a one-node vLLM job's own public port and worker port bases, from a slot it holds."""

import json
import socket
from dataclasses import replace
from pathlib import Path

import pytest
from marshmallow import ValidationError

from srtctl.cli.do_sweep import SweepOrchestrator, job_ports_for
from srtctl.core import job_ports
from srtctl.core.config import resolve_config_with_defaults
from srtctl.core.runtime import Nodes, RuntimeContext
from srtctl.core.schema import SrtConfig
from srtctl.ports import FRONTEND_PUBLIC_PORT


def recipe(**changes) -> SrtConfig:
    data = {
        "schema": 2,
        "name": "shared",
        "model": {"path": "/models/m", "container": "/images/vllm.sqsh", "precision": "bf16"},
        "resources": {"gpu_type": "b200", "gpus_per_node": 1},
        "engine": "vllm",
        "frontend": {"type": "vllm", "enable_multiple_frontends": False},
        "roles": {"agg": {"nodes": 1, "workers": 1, "gpus": 1, "args": {"tensor-parallel-size": 1}}},
        "benchmark": {"type": "manual"},
        "observability": {"tachometer": {"enabled": False}},
        "job_scoped_ports": True,
        **changes,
    }
    return SrtConfig.Schema().load(resolve_config_with_defaults(data, None))


def runtime(tmp_path: Path, job_id: str = "3341196") -> RuntimeContext:
    return RuntimeContext(
        job_id=job_id,
        run_name="shared",
        nodes=Nodes(head="node0", bench="node0", infra="node0", worker=("node0",)),
        head_node_ip="10.0.0.1",
        infra_node_ip="10.0.0.1",
        log_dir=tmp_path / "logs",
        model_path=Path("/models/m"),
        container_image=Path("/images/vllm.sqsh"),
        gpus_per_node=1,
        network_interface=None,
        container_mounts={},
        environment={},
    )


@pytest.fixture(autouse=True)
def private_locks(tmp_path, monkeypatch):
    directory = tmp_path / "locks"
    directory.mkdir(mode=0o700)
    monkeypatch.setenv("SRTCTL_PORT_SLOT_DIR", str(directory))
    monkeypatch.delenv("SRTCTL_PORT_SLOT", raising=False)


def test_the_job_id_picks_the_first_slot_and_every_slot_follows():
    assert job_ports.candidates("15")[:3] == [1, 2, 3]
    assert job_ports.candidates("29") == [15, *range(1, 15)]
    assert sorted(job_ports.candidates("3341196")) == list(range(1, 16))


def test_a_pinned_slot_is_the_only_candidate(monkeypatch):
    monkeypatch.setenv("SRTCTL_PORT_SLOT", "7")
    assert job_ports.candidates("123") == [7]
    monkeypatch.setenv("SRTCTL_PORT_SLOT", "16")
    with pytest.raises(ValueError):
        job_ports.candidates("123")


def test_slots_never_share_a_port_and_stay_below_the_ephemeral_range():
    taken: dict[int, str] = {}
    for slot in range(1, job_ports.SLOT_COUNT):
        plan = job_ports.JobPorts(slot)
        spans = [("frontend", plan.frontend_port, 1)]
        spans += [(name, first, width) for name, (first, width) in plan.bands().items()]
        for name, first, width in spans:
            for port in range(first, first + width):
                assert port not in taken, f"slot {slot} {name} {port} is also {taken[port]}"
                taken[port] = f"slot {slot} {name}"
    assert max(taken) < job_ports.EPHEMERAL_FLOOR
    assert FRONTEND_PUBLIC_PORT not in taken


def test_a_held_slot_moves_the_next_job_to_another():
    with job_ports.lease("15") as first, job_ports.lease("15") as second:
        assert (first.slot, second.slot) == (1, 2)
    with job_ports.lease("15") as again:
        assert again.slot == 1  # released when the first job ended


def test_a_slot_whose_public_port_is_in_use_is_skipped():
    with socket.socket() as other:
        other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        other.bind(("0.0.0.0", job_ports.JobPorts(1).frontend_port))
        other.listen(1)
        with job_ports.lease("15") as plan:
            assert plan.slot == 2


def test_a_pinned_slot_that_is_held_fails(monkeypatch):
    monkeypatch.setenv("SRTCTL_PORT_SLOT", "4")
    with job_ports.lease("15"), pytest.raises(RuntimeError, match="slot 4"):
        with job_ports.lease("15"):
            pass


def test_the_job_serves_and_is_benchmarked_on_its_slots_port(tmp_path):
    config = recipe()
    with job_ports_for(config, runtime(tmp_path)) as scoped:
        slot = job_ports.JobPorts(job_ports.candidates("3341196")[0])
        assert scoped.frontend_port == slot.frontend_port != FRONTEND_PUBLIC_PORT
        assert scoped.benchmark_port == slot.frontend_port
        assert scoped.port_bases["vllm_scan"] == slot.bases()["vllm_scan"]
        plan = json.loads((tmp_path / "logs/port_plan.json").read_text())
        assert (plan["slot"], plan["frontend_port"]) == (slot.slot, slot.frontend_port)
        orchestrator = SweepOrchestrator(config=config, runtime=scoped)
        topology = orchestrator._compute_frontend_topology()
        assert topology.public_port == topology.frontend_port == slot.frontend_port
        (process,) = orchestrator.backend_processes
        assert process.vllm_scan_port == slot.bases()["vllm_scan"]


def test_without_the_flag_nothing_moves(tmp_path):
    config = recipe(job_scoped_ports=False)
    base = runtime(tmp_path)
    with job_ports_for(config, base) as same:
        assert same is base
        assert same.frontend_port == FRONTEND_PUBLIC_PORT
    assert not (tmp_path / "logs/port_plan.json").exists()
    assert replace(base).frontend_port == FRONTEND_PUBLIC_PORT


@pytest.mark.parametrize(
    "changes, said",
    [
        ({"frontend": {"type": "dynamo"}}, "frontend.type: vllm"),
        ({"observability": {"tachometer": {"enabled": True}}}, "tachometer"),
        ({"roles": {"agg": {"nodes": 2, "workers": 1, "args": {"tensor-parallel-size": 2}}}}, "one node"),
    ],
)
def test_the_recipe_refuses_what_the_slot_does_not_move(changes, said):
    with pytest.raises(ValidationError, match=said):
        recipe(**changes)
