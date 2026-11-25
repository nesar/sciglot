"""Device + distributed setup that works under torchrun, mpiexec (PALS / MPICH / OpenMPI) and SLURM srun.

Rank/size/local-rank are read from, in order: torchrun (RANK/WORLD_SIZE/LOCAL_RANK), Aurora PALS
(PALS_RANKID/PALS_LOCAL_RANKID), PMI (PMI_RANK/PMI_SIZE), OpenMPI (OMPI_COMM_WORLD_*), SLURM (SLURM_PROCID/...).
WORLD_SIZE may also be exported by the job script (PALS does not export a size variable).
Device: xpu > cuda > mps > cpu (override with SCIGLOT_DEVICE). Backend: xccl / nccl / gloo.
MASTER_ADDR defaults to this host (single node); multi-node jobs must export it (see jobs/).
"""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass

import torch
import torch.distributed as dist


def _env_int(*names, default=None):
    for n in names:
        if os.environ.get(n) not in (None, ""):
            return int(os.environ[n])
    return default


@dataclass
class DistInfo:
    rank: int
    world: int
    local_rank: int
    device: torch.device

    @property
    def main(self) -> bool:
        return self.rank == 0


def pick_device(local_rank: int = 0) -> torch.device:
    want = os.environ.get("SCIGLOT_DEVICE")
    if want:
        return torch.device(want)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu", local_rank % torch.xpu.device_count())
    if torch.cuda.is_available():
        return torch.device("cuda", local_rank % torch.cuda.device_count())
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def setup() -> DistInfo:
    rank = _env_int("RANK", "PALS_RANKID", "PMI_RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID", default=0)
    world = _env_int("WORLD_SIZE", "PMI_SIZE", "OMPI_COMM_WORLD_SIZE", "SLURM_NTASKS", "PALS_SIZE", default=1)
    local = _env_int("LOCAL_RANK", "PALS_LOCAL_RANKID", "PMI_LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK",
                     "SLURM_LOCALID", default=0)
    device = pick_device(local)
    if device.type == "xpu":
        torch.xpu.set_device(device)
    elif device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1 and not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", socket.gethostname())
        os.environ.setdefault("MASTER_PORT", "29511")
        backend = {"xpu": "xccl", "cuda": "nccl"}.get(device.type, "gloo")
        dist.init_process_group(backend, rank=rank, world_size=world)
    return DistInfo(rank, world, local, device)


def cleanup() -> None:
    """Wait for every rank (rank 0 may still be evaluating), then tear down. Without the barrier, ranks that
    finish early can start the next command of a chained job (`a && b`) and join rank 0's still-open rendezvous."""
    if dist.is_initialized():
        try:
            dist.barrier()
        finally:
            dist.destroy_process_group()


def autocast(device: torch.device, enabled: bool = True):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled and device.type in ("xpu", "cuda"))
