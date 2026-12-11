#!/usr/bin/env bash
# Rebuild the Unsloppable Copywriter from its inputs, one phase per command, through the entry points that made it.
#
#   bash experiments/brief_writer/pipeline.sh [--dry-run] PHASE
#
#   data            freeze stage 1's Pedrotti pairs and stage 2's brief pool (Halo image, CPU, no Modal)
#   stage1          sigmoid DPO on Inkling-2-Mini: screened pilot and its gate, 875-step fit, merged export
#   stage2-measure  re-measure stage 2's frozen calibration and length (calibrate, probe, length); not part of `all`
#   stage2          capped-reward GRPO arm G for 512 steps on stage 1's merged writer
#   export          upload both writers to the Hub: stage 1 (judged) to HF_REPO_ID, stage 2 (demo) to HF_REPO_ID-GRPO
#   score           score the writer on the sealed 300-premise panel at SCORE_SEEDS
#   all             data, stage1, stage2, export, score
#
# --dry-run (or DRY_RUN=1) prints every command and checks only the local inputs each phase needs: nothing reaches
# Modal, the Hub or Docker, and no output is verified. Run from anywhere; the script works from the repository root,
# as the controllers' relative paths need.
#
# Credentials, none of which this script reads or writes:
#   Modal         a profile in ~/.modal.toml (`modal token new --profile NAME`) named by MODAL_PROFILE, whose
#                 workspace holds the volumes halo-inkling-writing-v3-assets and halo-inkling-writing-v3-results in
#                 environment `main`.
#   W&B           an API key (`wandb login` or WANDB_API_KEY): stage 1 relays its metrics and confirms its checkpoint
#                 against a private W&B run. WANDB_ENTITY picks the entity, else the key's user.
#   Hugging Face  a write token, twice: on this machine (`hf auth login` or HF_TOKEN) to read the namespace, and as
#                 the Modal secret `hf-write` (holding HF_TOKEN) in environment `main`, which the upload job reads.
#
# Not in git, so a clean checkout cannot rerun every phase:
#   - The assets volume: the pinned Inkling-2-Mini snapshot under /hf/hub, /data-v3, /ifeval, /sources and
#     /mage-python, staged by the earlier baseline iterations (plan 11a).
#   - The results volume's /iteration-17/assets/gpttrace (nakas/gpttrace-v8s-1b at the protocol's revision,
#     downloaded with `hf download --local-dir` and put on the volume by hand in iteration 17) and, for the Modal
#     scorer, /iteration-17/final.
#   - The private tree out/inkling-writing-v1: the evaluation suites (iteration-15/data-v3), the tokenizer copy, the
#     vanilla baseline bundle, iteration 15, 16 and 18's sources and splits that the 19a pool screens against,
#     plan 13's marketing inventory, and compute.json, the ledger stage 1's pilot reservation reads.
#   - Bitwise reproduction: GPU training is not deterministic across runs, so a retrained stage 1 adapter differs
#     from the protocol's parent digest; stage 2 then refuses unless STAGE2_ALLOW_NEW_PARENT=1. Both controllers
#     reattach to the Modal calls recorded under out/inkling-writing-v1 (paper/calls, iteration-19a/controller)
#     instead of repeating them; move those aside to train again.
#
# Settings, read here and nowhere else in this script (default in brackets):
#   MODAL_PROFILE            Modal profile of the workspace holding both volumes [required for Modal phases]
#   MODAL_ENVIRONMENT        Modal environment; the stages name `main` in code, so any other value is refused [main]
#   METERED_CAP_USD          refuse to start a paid phase once the workspace's month-to-date metered spend reaches
#                            this [required for paid phases]; stage 2 also stops its app at the protocol's own cap
#   HALO_PAPER_PILOT_USD     stage 1's pilot allowance, read by paper_control.py [its ledger-derived default]
#   STAGE1_RETRY             1 passes --retry to paper_control.py, resubmitting a confirmed failed Modal call [0]
#   STAGE2_ALLOW_NEW_PARENT  1 lets stage 2 train on a stage 1 adapter other than the protocol's parent [0]
#   HF_REPO_ID               the judged stage 1 writer's Hub repository: deploy_demo.py writes <token
#                            namespace>/Unsloppable-Copywriter, and export refuses another value; stage 2 goes to the
#                            same name with -GRPO [the released GillesJacobs/Unsloppable-Copywriter]
#   EVAL_DATA                the v3 suites published_pairs.py screens against [out/inkling-writing-v1/iteration-15/data-v3]
#   INKLING_TOKENIZER        Mini's tokenizer folder at the pinned revision
#                            [out/inkling-writing-v1/iteration-17/assets/inkling-tokenizer]
#   BASELINE_DIR             the scored vanilla bundle stage 1's evaluation compares against
#                            [~/.local/share/halo-writing-eval/baseline-v3]
#   HALO_VERSION             Halo image release the data phase runs in, the one Modal trains in [1.3.1]
#   CONTROL_PYTHON           interpreter of the Modal controllers
#                            [uv run --no-project --python 3.12 --with modal==1.7.0 --with wandb==0.25.1 --with numpy
#                             --with huggingface_hub python]
#   SCORE_BACKEND            local (score_writer.sh, Docker and one 96 GB GPU) or modal (score_demo_writer.py) [local]
#   SCORE_SEEDS              panel seeds [17 29 43]
#   SCORE_WRITER             local folder, or public Hub repository (the scorer passes no token), holding merged/
#                            and adapter/ [HF_REPO_ID]
#   SCORE_OUT                local scorer output root, one folder per seed, outside the checkout with about 200 GB
#                            free [$HALO_SCRATCH/unsloppable-copywriter-score when HALO_SCRATCH is set, else required]
#   SCORE_BUDGET_USD         metered dollars the Modal scorer may add [required for SCORE_BACKEND=modal]
#   SCORE_IFEVAL             1 also answers and grades the 541 IFEval prompts on Modal [0]
#   SCORE_PYTHON             interpreter of the Modal scorer, which imports torch and transformers
#                            [CONTROL_PYTHON's packages plus pyarrow, torch and transformers]
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
BENCH=experiments/brief_writer
RESULTS=out/inkling-writing-v1
VOLUME=halo-inkling-writing-v3-results
PROTOCOL_FILE=capped-reward-protocol.json
# The Modal stages look their apps, volumes and secrets up in this environment.
CODE_ENVIRONMENT=main
# score_writer.sh's measured footprint: two images, the release, the writer and the detectors.
SCORE_FREE_GB=200

DRY_RUN=${DRY_RUN:-0}
MODAL_PROFILE=${MODAL_PROFILE:-}
MODAL_ENVIRONMENT=${MODAL_ENVIRONMENT:-$CODE_ENVIRONMENT}
METERED_CAP_USD=${METERED_CAP_USD:-}
STAGE1_RETRY=${STAGE1_RETRY:-0}
STAGE2_ALLOW_NEW_PARENT=${STAGE2_ALLOW_NEW_PARENT:-0}
HF_REPO_ID=${HF_REPO_ID:-GillesJacobs/Unsloppable-Copywriter}
EVAL_DATA=${EVAL_DATA:-$RESULTS/iteration-15/data-v3}
INKLING_TOKENIZER=${INKLING_TOKENIZER:-$RESULTS/iteration-17/assets/inkling-tokenizer}
BASELINE_DIR=${BASELINE_DIR:-$HOME/.local/share/halo-writing-eval/baseline-v3}
HALO_VERSION=${HALO_VERSION:-1.3.1}
CONTROL_PYTHON=${CONTROL_PYTHON:-uv run --no-project --python 3.12 --with modal==1.7.0 --with wandb==0.25.1 \
--with numpy --with huggingface_hub python}
SCORE_BACKEND=${SCORE_BACKEND:-local}
SCORE_SEEDS=${SCORE_SEEDS:-17 29 43}
SCORE_WRITER=${SCORE_WRITER:-$HF_REPO_ID}
SCORE_OUT=${SCORE_OUT:-${HALO_SCRATCH:+$HALO_SCRATCH/unsloppable-copywriter-score}}
SCORE_BUDGET_USD=${SCORE_BUDGET_USD:-}
SCORE_IFEVAL=${SCORE_IFEVAL:-0}
SCORE_PYTHON=${SCORE_PYTHON:-uv run --no-project --python 3.12 --with modal==1.7.0 --with numpy --with pyarrow \
--with torch --with transformers python}

read -r -a control <<<"$CONTROL_PYTHON"
read -r -a scorer <<<"$SCORE_PYTHON"

die() {
    printf 'pipeline.sh: %s\n' "$*" >&2
    exit 1
}

run() {
    printf '+'
    printf ' %q' "$@"
    printf '\n'
    [ "$DRY_RUN" = 1 ] || "$@"
}

require_file() {
    [ -f "$1" ] || die "$1 is missing: $2"
}

require_dir() {
    [ -d "$1" ] || die "$1 is missing: $2"
}

require_modal() {
    [ -n "$MODAL_PROFILE" ] || die "set MODAL_PROFILE to the Modal profile whose workspace holds $VOLUME"
    [ "$MODAL_ENVIRONMENT" = "$CODE_ENVIRONMENT" ] ||
        die "MODAL_ENVIRONMENT=$MODAL_ENVIRONMENT, but the Modal stages look everything up in '$CODE_ENVIRONMENT'"
    export MODAL_PROFILE MODAL_ENVIRONMENT
}

# Refuses to start a paid phase once the workspace's month-to-date metered spend reaches METERED_CAP_USD.
require_budget() {
    [ -n "$METERED_CAP_USD" ] || die "set METERED_CAP_USD, the metered spend at which paid phases refuse to start"
    run "${control[@]}" -m modal billing summary --json
    [ "$DRY_RUN" = 1 ] && return
    local spent
    spent=$("${control[@]}" -m modal billing summary --json | jq -r .metered_cost)
    awk -v s="$spent" -v c="$METERED_CAP_USD" 'BEGIN { exit !(s < c) }' ||
        die "metered spend \$$spent has reached METERED_CAP_USD=\$$METERED_CAP_USD"
}

# Refuses when the results volume lacks a path a phase reads.
require_volume() {
    run "${control[@]}" -m modal volume ls "$VOLUME" "$1" --env "$CODE_ENVIRONMENT"
    [ "$DRY_RUN" = 1 ] && return
    "${control[@]}" -m modal volume ls "$VOLUME" "$1" --env "$CODE_ENVIRONMENT" >/dev/null 2>&1 ||
        die "$VOLUME has no $1: $2"
}

deploy() {
    run "${control[@]}" -m modal deploy --env "$CODE_ENVIRONMENT" "$BENCH/$1"
}

# A Python entry point in the Halo image on CPU, with the checkout at /workspace and any outside input mounted at its
# own path.
in_halo() {
    local mounts=() path
    for path in "$EVAL_DATA" "$INKLING_TOKENIZER"; do
        case $path in /*) mounts+=(-v "$path:$path:ro") ;; esac
    done
    run docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e "PYTHONPATH=/workspace/$BENCH" \
        -v "$REPO:/workspace" -w /workspace "${mounts[@]}" --entrypoint python \
        "public.ecr.aws/whitecircle/halo:blackwell-$HALO_VERSION" "$BENCH/$1" "${@:2}"
}

# Stage 2's controller, its Modal stages and the upload read the protocol this names.
use_protocol() {
    export SHADE_PROTOCOL=$PROTOCOL_FILE
    printf '+ export SHADE_PROTOCOL=%s\n' "$SHADE_PROTOCOL"
}

protocol() {
    jq -er "$1" "$BENCH/$PROTOCOL_FILE"
}

verify_published_pairs() {
    run bash -c "cd $RESULTS/paper/published && sha256sum --check --quiet $REPO/$BENCH/published-splits.sha256"
}

# The pool's four files against the digests the protocol froze.
verify_pool() {
    local split sums=""
    for split in train validation calibration copy-panel; do
        sums+="$(protocol ".pool[\"${split}_sha256\"]")  $RESULTS/iteration-19a/pool/$split.jsonl"$'\n'
    done
    run sha256sum --check --quiet <<<"$sums"
}

# Writes paper/published/** (the Pedrotti control_mgt XSum pairs stage 1 trains on: 7,000 training and 256
# validation pairs, plus the other published arms) and iteration-19a/pool/** (stage 2's 528 training, 48 validation,
# 48 calibration and 100 copy-panel briefs), each checked against its committed digests. Downloads the pinned public
# releases on a cold cache.
phase_data() {
    require_dir "$EVAL_DATA" "set EVAL_DATA to the v3 suites (development, holdout, controls, ifeval-full)"
    require_dir "$INKLING_TOKENIZER" "set INKLING_TOKENIZER to Mini's tokenizer folder at the pinned revision"
    in_halo published_pairs.py "$RESULTS/published-sources/raw" "$EVAL_DATA" "$INKLING_TOKENIZER" "$RESULTS"
    verify_published_pairs
    in_halo shade_pool.py "$RESULTS" --tokenizer "$INKLING_TOKENIZER" --plan 19a
    verify_pool
}

# Trains the attention-LoRA sigmoid DPO on Modal (app halo-inkling-paper-dpo, one RTX PRO 6000): the 8-step screened
# pilot must pass the paired development gate against vanilla before the full fit opens; the full fit runs 875
# optimizer steps in hour-long calls that resume from the last checkpoint. Evaluation exports the merged writer to
# /training-v1/full/dpo-pedrotti/merged on the volume, then scores development and, once that passes, the sealed
# WritingBench and Beemo holdout at three seeds and IFEval. Writes the call receipts under paper/calls and the
# adapter, trained.json and comparisons under full/dpo-pedrotti and screened-pilot/dpo-pedrotti.
phase_stage1() {
    local retry=() method=(--method dpo-pedrotti)
    [ "$STAGE1_RETRY" = 1 ] && retry=(--retry)
    require_modal
    require_file "$BASELINE_DIR/vllm-development-scored/complete.json" "set BASELINE_DIR to the scored vanilla bundle"
    require_file "$BASELINE_DIR/ifeval/profile-8/report.json" "the vanilla IFEval report belongs to BASELINE_DIR"
    require_file "$RESULTS/compute.json" "paper_control.py sizes the pilot allowance from this earlier ledger"
    verify_published_pairs
    require_budget
    deploy modal_train.py
    deploy modal_paper.py
    run "${control[@]}" "$BENCH/paper_control.py" fit --size screened-pilot "${method[@]}" "${retry[@]}"
    run "${control[@]}" "$BENCH/paper_control.py" evaluate --size screened-pilot "${method[@]}" \
        --baseline "$BASELINE_DIR" "${retry[@]}"
    run "${control[@]}" "$BENCH/paper_control.py" fit --size full "${method[@]}" "${retry[@]}"
    run "${control[@]}" "$BENCH/paper_control.py" evaluate --size full "${method[@]}" \
        --baseline "$BASELINE_DIR" "${retry[@]}"
}

# Stage 2 trains on the parent the protocol froze; a retrained stage 1 is a different parent.
require_parent() {
    local receipt=$RESULTS/full/dpo-pedrotti/trained.json expected found
    expected=$(protocol .parent.adapter_sha256)
    if [ ! -f "$receipt" ]; then
        [ "$DRY_RUN" = 1 ] && return
        die "$receipt is missing: run stage1"
    fi
    found=$(jq -er .adapter_sha256 "$receipt")
    [ "$found" = "$expected" ] || [ "$STAGE2_ALLOW_NEW_PARENT" = 1 ] ||
        die "stage 1's adapter $found is not the protocol's parent $expected; STAGE2_ALLOW_NEW_PARENT=1 trains on it"
}

stage2_prerequisites() {
    require_modal
    require_budget
    use_protocol
    require_parent
    require_volume /training-v1/full/dpo-pedrotti/merged "run stage1, whose evaluation exports the merged writer"
    require_volume /iteration-17/assets/gpttrace "stage the GPTTrace release the protocol pins"
    verify_pool
    # `modal volume put` refuses to overwrite; the Modal stages refuse a pool whose digests differ from the protocol.
    if [ "$DRY_RUN" = 1 ] || ! "${control[@]}" -m modal volume ls "$VOLUME" /iteration-19a/pool --env "$CODE_ENVIRONMENT" \
        >/dev/null 2>&1; then
        run "${control[@]}" -m modal volume put "$VOLUME" "$RESULTS/iteration-19a/pool" /iteration-19a/pool \
            --env "$CODE_ENVIRONMENT"
    fi
}

# The measurements that froze capped-reward-calibration.json (the reward's word band, repetition limit, lexical
# floor and copy slope, from the parent's 384 calibration drafts) and capped-reward-length.json (512 steps, from the
# probe's 16-step pace). Both files are committed and both commands refuse to write other values, so a rerun is a
# reproduction check: the length check fails unless the pace matches to the last digit.
phase_stage2_measure() {
    stage2_prerequisites
    deploy modal_shade_online.py
    run "${control[@]}" "$BENCH/shade_online_run.py" calibrate
    # The image ships the local source tree, the calibration file included, so the probe needs a fresh deploy.
    deploy modal_shade_online.py
    run "${control[@]}" "$BENCH/shade_online_run.py" probe
    run "${control[@]}" "$BENCH/shade_online_run.py" length
}

# Trains arm G on Modal (app halo-inkling-shade-19a): validates the parent, runs 64 generation batches of 8 briefs x
# 8 draws (512 optimizer steps), and at steps 128, 256, 384 and 512 folds the snapshot (export_step), answers and
# scores the 48 validation briefs under vLLM. Writes /iteration-19a/arm-G/checkpoints/checkpoint-512 and the merged
# writer /iteration-19a/arm-G/snapshots/s0512 on the volume, and controller.jsonl, validation/** and verdict-G.json
# under out/inkling-writing-v1/iteration-19a. The controller stops the app at the protocol's metered cap.
phase_stage2() {
    stage2_prerequisites
    require_file "$BENCH/capped-reward-calibration.json" "run stage2-measure"
    require_file "$BENCH/capped-reward-length.json" "run stage2-measure"
    deploy modal_shade_online.py
    run "${control[@]}" "$BENCH/shade_online_run.py" watch G
}

# Uploads each released writer to its own private Hub repository, with the writeup as its card, and checks the Hub's
# file digests against its export receipt (app halo-inkling-demo-upload). Stage 1, the judged writer, goes to
# HF_REPO_ID: its merged export under merged/ and the DPO adapter under adapter/. Stage 2 goes to HF_REPO_ID-GRPO: its
# merged export (both adapters folded in by stage 2's export_step) under merged/, the GRPO adapter under adapter/ and
# the DPO adapter under adapter/parent/.
phase_export() {
    require_modal
    use_protocol
    [ -n "$HF_REPO_ID" ] || die "set HF_REPO_ID to <your Hub namespace>/Unsloppable-Copywriter"
    run "${control[@]}" -c 'from huggingface_hub import HfApi; print(HfApi().whoami()["name"])'
    if [ "$DRY_RUN" != 1 ]; then
        local namespace
        namespace=$("${control[@]}" -c 'from huggingface_hub import HfApi; print(HfApi().whoami()["name"])')
        [ "$HF_REPO_ID" = "$namespace/Unsloppable-Copywriter" ] ||
            die "deploy_demo.py uploads to $namespace/Unsloppable-Copywriter, not HF_REPO_ID=$HF_REPO_ID"
    fi
    require_volume /training-v1/full/dpo-pedrotti/merged "run stage1"
    require_volume /iteration-19a/arm-G/snapshots/s0512 "run stage2"
    require_volume /iteration-19a/arm-G/checkpoints/checkpoint-512 "run stage2"
    require_budget
    run "${control[@]}" "$BENCH/deploy_demo.py" model --release stage-1
    run "${control[@]}" "$BENCH/deploy_demo.py" model --release stage-2
}

# Local: score_writer.sh rebuilds the public panel, answers each premise in the pinned vLLM image, grades every answer
# with the critic (SCORE_QUALITY=critic) and reads it with ConPara and Binoculars; SCORE_OUT/seed-N/summary.json holds
# the share passing both. Modal: iteration
# 17's final stages answer and score the run A writer (app halo-inkling-shade-17), and score_demo_writer.py compares it
# with vanilla and step 875 in out/inkling-writing-v1/run-a-final.
phase_score() {
    local seed
    case $SCORE_BACKEND in
    local)
        [ -n "$SCORE_WRITER" ] || die "set SCORE_WRITER (or HF_REPO_ID) to the writer's folder or Hub repository"
        [ -n "$SCORE_OUT" ] || die "set SCORE_OUT (or HALO_SCRATCH) to a directory outside the checkout"
        case $(realpath -m "$SCORE_OUT")/ in "$REPO"/*) die "SCORE_OUT must lie outside the checkout" ;; esac
        command -v docker >/dev/null || [ "$DRY_RUN" = 1 ] || die "score_writer.sh needs Docker with the NVIDIA runtime"
        run mkdir -p "$SCORE_OUT"
        if [ "$DRY_RUN" != 1 ]; then
            local free
            free=$(df --output=avail -BG "$SCORE_OUT" | tail -1 | tr -dc 0-9)
            [ "$free" -ge "$SCORE_FREE_GB" ] || die "$SCORE_OUT has ${free} GB free; the scorer needs $SCORE_FREE_GB"
        fi
        for seed in $SCORE_SEEDS; do
            run env SCORE_QUALITY=critic bash "$BENCH/score_writer.sh" "$seed" "$SCORE_OUT/seed-$seed" "$SCORE_WRITER"
        done
        ;;
    modal)
        require_modal
        [ -n "$SCORE_BUDGET_USD" ] || die "set SCORE_BUDGET_USD, the metered dollars the Modal scorer may add"
        require_volume /iteration-19a/arm-G/snapshots/s0512 "run stage2"
        require_volume /iteration-17/final "stage iteration 17's sealed panel"
        require_budget
        deploy modal_shade.py
        local ifeval=()
        [ "$SCORE_IFEVAL" = 1 ] && ifeval=(--ifeval)
        # shellcheck disable=SC2086 # SCORE_SEEDS is a space-separated list
        run "${scorer[@]}" "$BENCH/score_demo_writer.py" --seeds $SCORE_SEEDS --budget "$SCORE_BUDGET_USD" "${ifeval[@]}"
        ;;
    *) die "SCORE_BACKEND is local or modal, not $SCORE_BACKEND" ;;
    esac
}

usage() {
    sed -n '3,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
    exit 2
}

[ "${1:-}" = --dry-run ] && DRY_RUN=1 && shift
[ $# -eq 1 ] || usage
cd "$REPO"
# The experiment's modules import each other by bare name, on the host as in Modal's images.
export PYTHONPATH=$REPO/$BENCH
printf '+ cd %q && export PYTHONPATH=%q\n' "$REPO" "$PYTHONPATH"
case $1 in
data) phase_data ;;
stage1) phase_stage1 ;;
stage2-measure) phase_stage2_measure ;;
stage2) phase_stage2 ;;
export) phase_export ;;
score) phase_score ;;
all)
    phase_data
    phase_stage1
    phase_stage2
    phase_export
    phase_score
    ;;
*) usage ;;
esac
