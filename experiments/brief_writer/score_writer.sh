#!/usr/bin/env bash
# Score one Inkling-2-Mini writer at one seed on the sealed 300-premise WritingPrompts panel.
#
#   bash experiments/brief_writer/score_writer.sh SEED OUT [WRITER]
#
# SEED is 17, 29 or 43. OUT is an empty directory on a disk with about 200 GB free, outside the checkout.
# WRITER is a local folder or a Hugging Face model repository holding `merged/`, the packed checkpoint
# export_vllm.py wrote, and `adapter/`, the PEFT adapter folded last into it. Leave it out for vanilla
# thinkingmachines/Inkling-2-Mini at its pinned revision. Needs Docker with the NVIDIA runtime and one GPU of at
# least 96 GB (measured on an RTX PRO 6000 Blackwell). Every download is public and needs no token.
#
# The stages run the measured pipeline in its two pinned images: the Halo image rebuilds the panel; the vLLM
# image verifies the checkpoint against its adapter and writes one answer per premise; both detectors read every
# full answer. OUT/summary.json gives the first-attempt share passing both detectors at their 5% human cuts. One
# writer takes about 20 minutes on one RTX PRO 6000, downloads included. SCORE_QUALITY=critic also grades every
# answer with the WritingBench critic for the quality mean, which adds 37 minutes for the stage 1 writer and 69 for
# Inkling-2-Mini, whose answers run longer; a pass never reads the grade.
set -euo pipefail

seed=${1:?seed}
out=$(realpath -m "${2:?output directory}")
writer=${3:-}
quality=${SCORE_QUALITY:-reader}
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
halo_image=${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:blackwell-1.3.1}
vllm_image=vllm/vllm-openai@sha256:eaa63fd6ee3aac77f3158e80ed79ec425db3a53f7cd666bf1954e96abfaf19a7
bench=/workspace/experiments/brief_writer
base=/mnt/assets/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
mkdir -p "$out/hf" "$out/pkgs" "$out/home"

in_image() {
    local image=$1
    shift
    docker run --rm --gpus all --ipc=host --shm-size=16g --entrypoint bash -u "$(id -u):$(id -g)" -e HOME="$out/home" \
        -v "$repo:/workspace:ro" -v "$out:$out" -v "$out/hf:/mnt/assets/hf" \
        -e HF_HOME=/mnt/assets/hf -e HF_HUB_DISABLE_TELEMETRY=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
        -e PYTHONPATH="$bench:$out/pkgs" -e PYTHONDONTWRITEBYTECODE=1 -w "$bench" "$image" -lc "$*"
}

model=$base
adapter_args=()
if [ -n "$writer" ]; then
    if [ -d "$writer" ]; then
        mkdir -p "$out/writer"
        for part in merged adapter; do
            rm -rf "${out:?}/writer/$part" && cp -r "$writer/$part" "$out/writer/$part"
        done
    else
        in_image "$halo_image" "python -c 'from huggingface_hub import snapshot_download as d; d(\"$writer\", local_dir=\"$out/writer\")'"
    fi
    model=$out/writer/merged
    adapter_args=(--adapter "$out/writer/adapter")
fi

in_image "$halo_image" "set -e
python final_panel.py --out $out/data
python -c 'from huggingface_hub import snapshot_download as d; from writer_release import BASE, REVISION; d(BASE, revision=REVISION)'"

in_image "$vllm_image" "set -e
python3 -m pip install -q --no-deps --target $out/pkgs loguru==0.7.3
HF_HUB_OFFLINE=1 python3 generate_vllm.py --data $out/data --suite final --seed $seed --max-new-tokens 4096 \
    --model-path $model --base-path $base ${adapter_args[*]} --out $out/seed-$seed"

in_image "$halo_image" "set -e
python evaluate.py --data $out/data --cache $out/sources --suite final --seed $seed --quality $quality \
    --answers $out/seed-$seed/answers.jsonl --out $out/seed-$seed-scored \$( [ -d $out/seed-$seed-scored ] && echo --resume )
for detector in conpara binoculars; do
    python -c \"from pathlib import Path; from transfer_scoring import score; score(Path('$out'), '\$detector', 'seed-$seed', lambda: None)\"
done
python shade_final.py writer --data $out/data --run $out/seed-$seed --seed $seed ${adapter_args[*]} --tokenizer $base > /dev/null"
echo "$out/summary.json"
