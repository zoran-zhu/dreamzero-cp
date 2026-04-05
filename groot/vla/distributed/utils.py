import torch
from groot.vla.distributed import parallel_state

def shard_context_parallel_sequence(seqs: torch.Tensor, freqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Shard the tensor along the sequence length dimension.
    Args:
        seqs (torch.Tensor): [batch, seq_len, hidden], The tensor to shard.
        freqs (torch.Tensor): [seq_len, 1, hidden], The frequencies to shard.
    Returns:
        tuple[torch.Tensor, torch.Tensor]: The sharded tensor and frequencies.
    """ 
    seq_len = seqs.shape[1]
    seq_len_per_rank = seq_len // parallel_state.get_context_parallel_size()

    if parallel_state.get_context_parallel_size() == 1:
        return seqs, freqs

    begin = parallel_state.get_context_parallel_rank() * seq_len_per_rank
    end = begin + seq_len_per_rank

    return seqs[:, begin:end], freqs[begin:end]

def shard_context_parallel_time_embedding(e: torch.Tensor, cp_seq_len: int, action_register_length: int | None) -> torch.Tensor:
    """
    Shard the time embedding along the sequence length dimension.
    Args:
        e (torch.Tensor): [Batch, Length, 6, Hidden], The time embedding to shard.
        cp_seq_len (int): The sequence length per context parallel rank.
        action_register_length (int): The length of the action register.
    Returns:
        torch.Tensor: The sharded time embedding.
    """
    if parallel_state.get_context_parallel_size() == 1:
        return e

    begin = parallel_state.get_context_parallel_rank() * cp_seq_len
    end = begin + cp_seq_len

    e_ret = e[:, begin:end]

    if action_register_length is not None:
        e_action = e[:, -action_register_length:]
        e_ret = torch.cat([e_ret, e_action], dim=1)

    return e_ret

def remove_redundant_action_register(tensor: torch.Tensor, action_register_length: int) -> torch.Tensor:
    """
    action register duplicated across context parallel ranks, so we need to remove the redundant action and keep the last rank's action.
    Args:
        tensor (torch.Tensor): [cp_size, batch, seq_len, ...], The tensor to remove redundant action register.
    Returns:
        torch.Tensor: The tensor without redundant action register.
    """
    seq_len_with_action = tensor.shape[2]
    seq_len_without_action = seq_len_with_action - action_register_length

    cp_size = tensor.shape[0]
    batch = tensor.shape[1]
    other_dims = tensor.shape[3:]

    front = tensor[:cp_size - 1, :, :seq_len_without_action]
    front = front.reshape(batch, (cp_size - 1) * seq_len_without_action, *other_dims)

    last = tensor[cp_size - 1, :, :, :]
    last = last.reshape(batch, seq_len_with_action, *other_dims)

    return torch.cat([front, last], dim=1)

def gather_full_context_parallel_tensor(tensor: torch.Tensor) -> torch.Tensor:
    comm = parallel_state._CONTEXT_PARALLEL_NCCL_COMM
    assert comm is not None
    shape = [parallel_state.get_context_parallel_size()] + list(tensor.shape)
    full_tensor = comm.all_gather(tensor).reshape(shape)
    return full_tensor

def flatten_dim_cp_into_sequence(tensor: torch.Tensor) -> torch.Tensor:
    """
    Flatten the dimension of the tensor from [cp_size, batch, seq_len, ...] to [batch, seq_len * cp_size, ...].
    Args:
        tensor (torch.Tensor): [cp_size, batch, seq_len, ...], The tensor to flatten.
    Returns:
        torch.Tensor: The flattened tensor.
    """
    cp_size = tensor.shape[0]
    batch = tensor.shape[1]
    seq_len = tensor.shape[2]
    other_dims = tensor.shape[3:]
    return tensor.reshape(batch, seq_len * cp_size, *other_dims)