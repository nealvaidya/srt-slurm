# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Job-scoped ports (recipe ``job_scoped_ports: true``) for one-node jobs that share their node with other jobs.

srtctl's listeners default to fixed ports (``vllm serve`` on 8000, vLLM's ``VLLM_PORT`` scan base 20000, ...), so two
jobs on one node collide. With ``job_scoped_ports`` a job takes one of 15 slots: its own public port and its own
band of worker port bases, which no other slot uses. The Slurm job ID picks the first slot tried. A lock file in a
node-local directory, held for the whole job, and a bind probe of the slot's public port move the job to the next
free slot. ``SRTCTL_PORT_SLOT=1..15`` pins one slot (no fallback).

The slots and the public port's place in them (``FIXED_BASE``, ``SERVICE_SLOT_WIDTH``, ``WORKER_BASE``) follow the
fuller design on nealvaidya/srt-slurm ``codex/job-port-allocation``. This version covers what a one-node
``frontend.type: vllm`` job binds: the public port and the worker kinds below. Services, exporters, Dynamo's
discovery plane and multi-node jobs keep their fixed ports, so the schema refuses them with this flag.

Locks coordinate jobs by the same user only; the probe catches other listeners, but only when it runs: a probe
closes its socket before the engine binds the port.
"""

from __future__ import annotations

import fcntl
import os
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from srtctl import ports

SLOT_COUNT = 16  # slots 1..15
FIXED_BASE = 10128
SERVICE_SLOT_WIDTH = 120
FRONTEND_OFFSET = 3  # the frontend's place in a slot's fixed block: etcd-client, etcd-peer, nats, frontend, ...
WORKER_BASE = 12000
# The worker kinds a one-node vLLM job allocates, each with a band per slot as wide as its range needs
WORKER_KINDS: tuple[tuple[ports.PortKind, int], ...] = (
    (ports.HTTP_PORTS, 256),
    (ports.VLLM_SCAN_PORTS, 512),
    (ports.DP_RPC_PORTS, 64),
    (ports.KV_EVENTS_PORTS, 64),
    (ports.NIXL_PORTS, 64),
    (ports.DIST_INIT_PORTS, 64),
    (ports.NCCL_PORTS, 64),
)
EPHEMERAL_FLOOR = 32768  # Linux's default ephemeral range starts here: no band may reach it


@dataclass(frozen=True)
class JobPorts:
    """One slot's ports."""

    slot: int

    def __post_init__(self):
        if type(self.slot) is not int or not 1 <= self.slot < SLOT_COUNT:
            raise ValueError(f"port slot must be an integer in 1..{SLOT_COUNT - 1}, not {self.slot!r}")

    @property
    def frontend_port(self) -> int:
        return FIXED_BASE + (self.slot - 1) * SERVICE_SLOT_WIDTH + FRONTEND_OFFSET

    def bands(self) -> dict[str, tuple[int, int]]:
        """Each worker kind's band in this slot: (first port, width)."""
        out, base = {}, WORKER_BASE
        for kind, width in WORKER_KINDS:
            out[kind.name] = (base + self.slot * width, width)
            base += SLOT_COUNT * width
        if base > EPHEMERAL_FLOOR:
            raise ValueError("job port bands reach the ephemeral port range")
        return out

    def bases(self) -> dict[str, int]:
        """``NodePortAllocator`` bases: each worker kind's first port in this slot."""
        return {name: first for name, (first, _) in self.bands().items()}

    def to_dict(self, job_id: str) -> dict:
        bands = self.bands()
        return {
            "schema_version": 1,
            "job_id": job_id,
            "node": socket.gethostname(),
            "slot": self.slot,
            "frontend_port": self.frontend_port,
            "worker_bands": {name: {"base": first, "size": width} for name, (first, width) in bands.items()},
        }


def candidates(job_id: str) -> list[int]:
    """Slots to try, in order: SRTCTL_PORT_SLOT alone, else every slot from the job ID's."""
    pinned = os.environ.get("SRTCTL_PORT_SLOT")
    if pinned:
        return [JobPorts(int(pinned)).slot]
    if not str(job_id).isdigit():
        raise ValueError(f"job-scoped ports need a numeric Slurm job ID, not {job_id!r}")
    first = int(job_id) % (SLOT_COUNT - 1)
    return [(first + k) % (SLOT_COUNT - 1) + 1 for k in range(SLOT_COUNT - 1)]


def free(port: int) -> bool:
    """Whether a listener could bind PORT on every address now (a probe, not a reservation)."""
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("0.0.0.0", port))
            probe.listen(1)
        except OSError:
            return False
    return True


def lock_dir() -> Path:
    """Node-local, private to this user: never the shared job output folder."""
    directory = Path(os.environ.get("SRTCTL_PORT_SLOT_DIR") or f"/tmp/srtctl-port-slots-{os.getuid()}")
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not directory.is_dir() or directory.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError(f"port-slot lock directory must be private and owned by this user: {directory}")
    return directory


@contextmanager
def lease(job_id: str) -> Iterator[JobPorts]:
    """Hold a slot for the job's life: the first candidate no other job holds and whose public port is free.

    The lock is released when the block exits, or by the kernel when the process dies. Lock files stay: unlinking one
    another process has open would let two jobs hold the same slot.
    """
    directory, tried = lock_dir(), []
    for slot in candidates(job_id):
        plan = JobPorts(slot)
        fd = os.open(directory / f"slot-{slot}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "r+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                tried.append(f"slot {slot}: held by {lock.read().strip() or 'another job'}")
                continue
            try:
                if not free(plan.frontend_port):
                    tried.append(f"slot {slot}: port {plan.frontend_port} in use")
                    continue
                lock.seek(0)
                lock.truncate()
                lock.write(f"job {job_id}\n")
                lock.flush()
                yield plan
                return
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
    raise RuntimeError("no free job port slot on this node: " + "; ".join(tried))
