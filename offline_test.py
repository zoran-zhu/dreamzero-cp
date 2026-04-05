import logging
import socket
import os
import logging
import time
import torch
import tyro
import datetime
import sys

from groot.vla.model.n1_5.sim_policy import GrootSimPolicy
from groot.vla.data.schema import EmbodimentTag

from tianshou.data import Batch
import torch.distributed as dist

from socket_test_optimized_AR import ARDroidRoboarenaPolicy, Args, init_mesh
from test_client_AR import load_camera_frames, build_frame_schedule, _make_obs_from_video

from groot.vla.distributed.parallel_state import initialize_model_parallel

logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO, stream=sys.stdout)

if os.environ.get("DISABLE_TORCH_COMPILE", "0") == "1":
    import torch._dynamo
    torch._dynamo.config.disable = True
    logger.info(f"!!! torch compile is disabled !!!")
else:
    logger.info(f"!!! torch compile is enabled !!!")

def prepare_observations() -> list[dict]:
    camera_frames = load_camera_frames()

    total_frames = min(v.shape[0] for v in camera_frames.values())

    num_chunks = 15
    prompt = "Move the pan forward and use the brush in the middle of the plates to brush the inside of the pan"
    import uuid
    session_id = str(uuid.uuid4())

    obs_list = []

    # Build frame schedule
    chunks = build_frame_schedule(total_frames, num_chunks)

    # Step 0: initial single frame
    obs = _make_obs_from_video(camera_frames, [0], prompt, session_id)
    obs_list.append(obs)

    # Subsequent chunks: send 4 frames at a time
    for chunk_idx, frame_indices in enumerate(chunks):
        obs = _make_obs_from_video(camera_frames, frame_indices, prompt, session_id)
        obs_list.append(obs)

    return obs_list

def main(args: Args) -> None:
    # Set environment variable for DIT cache.
    os.environ["ENABLE_DIT_CACHE"] = "true" if args.enable_dit_cache else "false"

    # Use TE cuDNN backend for attention.
    os.environ["ATTENTION_BACKEND"] = "FA3"

    os.environ["HF_HUB_OFFLINE"] = "1"

    # Increase the recompile limit to 100 for inference due
    # to autoregressive nature of the model (several possible shapes).
    torch._dynamo.config.recompile_limit = 800

    embodiment_tag = "oxe_droid"
    model_path = args.model_path

    device_mesh = init_mesh()
    rank = dist.get_rank()

    initialize_model_parallel(context_model_parallel_size=args.context_model_parallel_size, cfg_model_parallel_size=args.cfg_model_parallel_size)

    if rank == 0:
        obs_list = prepare_observations()
        logging.info("========== Prepared %d observations ==========", len(obs_list))

    timeout_delta = datetime.timedelta(seconds=args.timeout_seconds)
    signal_group = dist.new_group(backend="gloo", timeout=timeout_delta)
    logger.info(f"Rank {rank} initialized signal_group (gloo)")

    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag(embodiment_tag),
        model_path=model_path,
        device="cuda" if torch.cuda.is_available() else "cpu",
        device_mesh=device_mesh,
    )

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)

    if rank == 0:
        logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)
        parent_dir = os.path.dirname(model_path)
        date_suffix = datetime.datetime.now().strftime("%Y%m%d")
        checkpoint_name = os.path.basename(model_path)
        output_dir = os.path.join(parent_dir, f"real_world_eval_gen_{date_suffix}_{args.index}", checkpoint_name)
        os.makedirs(output_dir, exist_ok=True)
        logging.info("Videos will be saved to: %s", output_dir)
    else:
        output_dir = None
        logging.info(f"Rank {rank} starting as worker for distributed inference...")

    # Create wrapper policy that converts between roboarena and AR_droid formats
    wrapper_policy = ARDroidRoboarenaPolicy(
        groot_policy=policy,
        signal_group=signal_group,
        output_dir=output_dir,
    )

    logging.info("========== Starting inference ==========")

    if rank == 0:
        for i in range(len(obs_list)):
            if i == 11:
                torch.cuda.cudart().cudaProfilerStart()
            if i >= 11:
                torch.cuda.nvtx.range_push(f"round_{i}")
            obs = obs_list[i]
            wrapper_policy.infer(obs)
            if i >= 11:
                torch.cuda.nvtx.range_pop()
            logging.info(f"========== {i} / {len(obs_list)} inference complete ==========")
        
        torch.cuda.cudart().cudaProfilerStop()
        shutdown_tensor = torch.ones(1, dtype=torch.int32, device='cpu')
        dist.broadcast(shutdown_tensor, src=0, group=signal_group)
    else:
        while True:
            signal_tensor = torch.zeros(1, dtype=torch.int32, device='cpu')
            dist.broadcast(signal_tensor, src=0, group=signal_group)
            signal = signal_tensor.item()

            if signal == 1:
                logging.info(f"Rank {dist.get_rank()} received shutdown signal")
                break

            assert signal == 0

            import pickle

            # Receive the size of the pickled data first
            size_tensor = torch.zeros(1, dtype=torch.int64, device='cuda')
            dist.broadcast(size_tensor, src=0)
            data_size = size_tensor.item()

            # Receive the actual data
            data_tensor = torch.zeros(data_size, dtype=torch.uint8, device='cuda')
            dist.broadcast(data_tensor, src=0)

            # Deserialize
            obs = pickle.loads(data_tensor.cpu().numpy().tobytes())
            batch = Batch(obs=obs)

            # Participate in distributed forward pass
            dist.barrier()
            with torch.no_grad():
                result_batch, video_pred = policy.lazy_joint_forward_causal(batch)
            dist.barrier()

    logging.info(f"========== Rank {rank} finish all tests ==========")

        

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    args = tyro.cli(Args)
    main(args)