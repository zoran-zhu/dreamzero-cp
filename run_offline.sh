NSYS="${NSYS:-0}"
DISABLE_TORCH_COMPILE="${DISABLE_TORCH_COMPILE:-0}"

CP="${CP:-2}"
CFG="${CFG:-1}"

NSYS_CMD="
    nsys profile \
    -t cuda,nvtx \
    -o ./profile\
    --stats false \
    --trace-fork-before-exec=true \
    --cuda-graph-trace=node \
    --force-overwrite true \
    --capture-range=cudaProfilerApi \
    --capture-range-end=stop \
"

CMD="\
    env DISABLE_TORCH_COMPILE=${DISABLE_TORCH_COMPILE} python -m torch.distributed.run --standalone --nproc_per_node=2 \
    offline_test.py \
    --enable-dit-cache \
    --model-path /mnt/project_rlinf/liyanghao/data/models/DreamZero-DROID \
    --context-model-parallel-size ${CP} \
    --cfg-model-parallel-size ${CFG} \
"

if [ "$NSYS" = "1" ]; then
    CMD="${NSYS_CMD} ${CMD}"
fi

echo $CMD
$CMD