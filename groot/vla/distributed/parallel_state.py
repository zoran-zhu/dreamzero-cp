import torch
from groot.vla.distributed.pynccl import PyNcclCommunicator

_CONTEXT_PARALLEL_GROUP: torch.distributed.ProcessGroup | None = None
_CONTEXT_PARALLEL_SIZE: int = 1
_CONTEXT_PARALLEL_NCCL_COMM: PyNcclCommunicator | None = None
_CFG_PARALLEL_GROUP: torch.distributed.ProcessGroup | None = None
_CFG_PARALLEL_SIZE: int = 1


# default nccl configuration
nccl_options = torch.distributed.ProcessGroupNCCL.Options()
nccl_options.config.cga_cluster_size = 8
nccl_options.config.max_ctas = 32
nccl_options.config.min_ctas = 32

def initialize_model_parallel(
    context_model_parallel_size: int = 1,
    cfg_model_parallel_size: int = 1,
):
    global _CONTEXT_PARALLEL_GROUP, _CONTEXT_PARALLEL_SIZE, _CONTEXT_PARALLEL_NCCL_COMM, _CFG_PARALLEL_GROUP, _CFG_PARALLEL_SIZE

    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group("nccl")

    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()

    assert world_size % cfg_model_parallel_size == 0, f"world_size {world_size} must be divisible by cfg_model_parallel_size {cfg_model_parallel_size}"
    assert world_size % context_model_parallel_size == 0, f"world_size {world_size} must be divisible by context_model_parallel_size {context_model_parallel_size}"
    assert cfg_model_parallel_size == 1 or cfg_model_parallel_size == 2, f"cfg_model_parallel_size {cfg_model_parallel_size} must be 1 or 2"
    assert world_size == cfg_model_parallel_size * context_model_parallel_size, f"world_size {world_size} must be equal to cfg_model_parallel_size {cfg_model_parallel_size} * context_model_parallel_size {context_model_parallel_size}"

    _CONTEXT_PARALLEL_SIZE = context_model_parallel_size
    _CFG_PARALLEL_SIZE = cfg_model_parallel_size

    if context_model_parallel_size > 1:
        context_ranks = [
            list(range(start, start + context_model_parallel_size))
            for start in range(0, world_size, context_model_parallel_size)
        ]

        for ranks in context_ranks:
            context_group = torch.distributed.new_group(ranks=ranks, backend="nccl")

            if rank in ranks:
                _CONTEXT_PARALLEL_GROUP = context_group

        assert _CONTEXT_PARALLEL_GROUP is not None
        _CONTEXT_PARALLEL_NCCL_COMM = PyNcclCommunicator(_CONTEXT_PARALLEL_GROUP)

    if cfg_model_parallel_size > 1:
        cfg_ranks = [
            [start, start + context_model_parallel_size]
            for start in range(0, context_model_parallel_size)
        ]

        for ranks in cfg_ranks:
            cfg_group = torch.distributed.new_group(ranks=ranks, backend="nccl")

            if rank in ranks:
                _CFG_PARALLEL_GROUP = cfg_group


def get_context_parallel_group() -> torch.distributed.ProcessGroup:
    assert _CONTEXT_PARALLEL_GROUP is not None
    return _CONTEXT_PARALLEL_GROUP

def get_context_parallel_size() -> int:
    return _CONTEXT_PARALLEL_SIZE

def get_context_parallel_rank() -> int:
    assert _CONTEXT_PARALLEL_GROUP is not None
    return _CONTEXT_PARALLEL_GROUP.rank()
    

def get_cfg_parallel_group() -> torch.distributed.ProcessGroup:
    assert _CFG_PARALLEL_GROUP is not None
    return _CFG_PARALLEL_GROUP

def get_cfg_parallel_size() -> int:
    return _CFG_PARALLEL_SIZE

def get_cfg_parallel_rank() -> int:
    assert _CFG_PARALLEL_GROUP is not None
    return _CFG_PARALLEL_GROUP.rank()