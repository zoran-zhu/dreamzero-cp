NSYS=1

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

CMD="python -m torch.distributed.run --standalone --nproc_per_node=2 offline_test.py --enable-dit-cache --model-path /mnt/project_rlinf/liyanghao/data/models/DreamZero-DROID"

if [ "$NSYS" = "1" ]; then
    $NSYS_CMD $CMD
else
    $CMD
fi