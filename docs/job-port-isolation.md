# Job-scoped ports

srtctl's listeners default to fixed ports: `vllm serve` on 8000, vLLM's `VLLM_PORT` scan base at 20000, and so on.
Two jobs on one node therefore collide. The second server fails to bind, and its health check and benchmark can
reach the first job's server instead.

`job_scoped_ports: true` lets a one-node `frontend.type: vllm` job share its node:

```yaml
job_scoped_ports: true
resources:
  gpus_per_node: 1   # ask Slurm for the GPUs the job serves on, not the whole node
```

## How a job gets its ports

The job takes one of 15 slots on its node. A slot holds:
- a public port, `10128 + (slot - 1) x 120 + 3` (10131, 10251, ...): `vllm serve --port`, the health check and the
  benchmark's `SRT_FRONTEND_PORT`;
- a band of first ports for each worker kind a one-node vLLM job allocates (HTTP, vLLM's scan base, DP RPC, KV
  events, NIXL, dist-init, NCCL), between 12000 and 32768, apart from every other slot's.

The slot is chosen like this:
1. The Slurm job ID picks the first slot tried (`job_id mod 15 + 1`), then the following slots in order.
2. Before the workers start, the orchestrator takes a lock on `/tmp/srtctl-port-slots-<uid>/slot-N.lock` and holds it
   for the whole job. The kernel releases it if the process dies.
3. It probes the slot's public port with a bind. A slot whose lock is held, or whose port is in use, is skipped.
4. `SRTCTL_PORT_SLOT=1..15` pins one slot, with no fallback; `SRTCTL_PORT_SLOT_DIR` moves the lock directory.

The job writes its slot to `logs/port_plan.json`.

## Limits

- **What the schema refuses with this flag:**
  - `frontend.type` other than `vllm`;
  - more than one node, or a dedicated frontend or benchmark node;
  - `services`;
  - Tachometer or telemetry, whose exporters keep fixed ports.
- **Locks only coordinate one user's jobs.** The probe sees other listeners, but only at the moment it runs: it closes
  its socket before the engine binds the port. A benchmark should still check that the server it measured is the
  one it started, for example from the port in the server's log.
- **Ports this flag does not move** keep their defaults: Dynamo's system port, the KVBM and sidecar ports, and
  anything an engine opens on its own.

The slots and the public port's place in them follow the fuller design on nealvaidya/srt-slurm
`codex/job-port-allocation`. That design adds node-local guards on every node of a multi-node job, service and
exporter ports, and retries after a failed bind.
