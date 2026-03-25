import torch
from groot.vla.distributed import parallel_state

full_context_kv: torch.Tensor | None = None
num_heads: int | None = None
head_dim: int | None = None
frame_seqlen: int | None = None
action_horizon: int | None = None
full_seq_len: int | None = None

def shard_context_parallel_sequence(seqs: torch.Tensor) -> torch.Tensor:
    """
    Shard the tensor along the sequence length dimension.
    Args:
        tensor (torch.Tensor): [Batch, Length, Hidden], The tensor to shard.
    Returns:
        torch.Tensor: The sharded tensor.
    """
    seq_len = seqs.shape[1]
    seq_len_per_rank = seq_len // parallel_state.get_context_parallel_size()

    if parallel_state.get_context_parallel_size() == 1:
        return seqs

    begin = parallel_state.get_context_parallel_rank() * seq_len_per_rank
    if parallel_state.get_context_parallel_rank() == parallel_state.get_context_parallel_size() - 1:
        end = seq_len
    else:
        end = begin + seq_len_per_rank

    return seqs[:, begin:end, :]

def initialize_context_parallel_metadata(s: int, a: int, n: int=40, d: int=128):
    global full_context_kv, num_heads, head_dim, action_horizon, full_seq_len
    num_heads = n
    head_dim = d
    action_horizon = a
    full_seq_len = s + a + 1
    full_context_kv = torch.zeros(size=[2, 2, full_seq_len, num_heads, head_dim], device=torch.cuda.current_device())

def gather_full_context_parallel_kv(k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    assert full_context_kv is not None
    assert parallel_state._CONTEXT_PARALLEL_NCCL_COMM is not None
    parallel_state._CONTEXT_PARALLEL_NCCL_COMM.all_gather(full_context_kv[0], k)
    parallel_state._CONTEXT_PARALLEL_NCCL_COMM.all_gather(full_context_kv[1], v)
    return full_context_kv[0], full_context_kv[1]