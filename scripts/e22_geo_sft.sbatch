#!/bin/bash
#SBATCH --job-name=e22-geo-sft
#SBATCH --output=/vast/projects/aribeiro/alelab/jporras/GREP-PRISM/slurm-%x-%j.out
#SBATCH --time=48:00:00
#SBATCH --partition=dgx-b200
# 48 h: on geo_v1 (9905 conversations, 4 epochs = 19812 steps) hop_depth runs
# ~2.3 s/step (~13 h) but text_edges ~5.9 s/step (~32 h; the edge list roughly
# triples the prompt). The first text_edges cell (10019230) was cancelled at 24 h.
#SBATCH --gpus=1
# betty's SLURM cli_filter (2026-08-03) enforces EXACTLY 28 CPUs / 224 GB per
# GPU on dgx-b200.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=224G
#
# e22 — geometric-scale SFT on the geo_v1 corpus (docs/2026-11-02
# e22_geometric_scale_design.md §5). One job = one cell:
#
#   ARM=hop_depth                    e22_geo_hop_depth     (v2c recipe)
#   ARM=text_edges                   e22_geo_text_edges    (edge list in prompt)
#   ARM=greg | greg_a                e22_geo_greg[_a]      (GEGRv2 port: k=3 hop-table
#                                    mask + R-PEARL-tap write on all dense layers;
#                                    scripts/e22_arms.sh, docs/2026-11-05 note)
#   ARM=hop_depth MODEL=<id> STAGE1_LORA=<its stage-1 LoRA>
#                                    e22_geo_hop_depth_<model>  (deferred: no
#                                    sub-31B base has a stage-1 LoRA yet)
#
# KEEP_ROBOT_LOCATION=true keeps each eval graph's own robot_location in the
# prompt (eval.keep_robot_location; the robot sim's convention for set C).
# Tasks flagged keep_robot_location in the corpus keep it regardless.
#
# Recipe = e20_path_only_sft.sbatch DATASET=oracle_v2c (lr 2.5e-4, route_only,
# binary edge weights, no ICL, save_total_limit 1) with 4 epochs.
#
# Built-in per-epoch eval runs on ONE dir, EVAL_GRAPHS (default set A, the
# frozen n60_v3 test graphs, 84 questions). Sets B (geo_test) and C (hospital,
# scripts/hospital_eval_set.py) go through cross_eval on the saved checkpoint;
# checkpoint pick = best epoch on B (§5).
#
# MAX_SEQ_LENGTH: 130-region geo prompts exceed the 8192 base default
# (scripts/e22_corpus_audit.py prints the prompt-length distribution).
#
# Submit:  ARM=hop_depth  sbatch scripts/e22_geo_sft.sbatch
#          ARM=text_edges sbatch scripts/e22_geo_sft.sbatch
#          ARM=greg       sbatch scripts/e22_geo_sft.sbatch
#
# Warm start (e22 naming schemes): INIT_FROM=<finished run dir> loads its LoRA
# (+ gnn_weights.pt for greg) as the init of a NEW run, fresh optimizer and LR
# schedule (trainer.init_from; not RESUME_FROM). LR sets the peak learning rate
# (default 2.5e-4). TRAIN_FRACTION<1 (DATASET=geo_v2_schemes only) trains on a
# seeded subset of whole graphs, stratified by naming scheme and graph size
# (SUBSET_SEED); built once in this job under $PROJ/data/n_geo_v2_schemes/.
# SAVE_STEPS=<n> adds a step-based save every n optimizer steps (default: one
# save per epoch; save_total_limit 1 keeps only the newest).

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

ALELAB=/vast/projects/aribeiro/alelab/jporras
PROJ=$ALELAB/GREP-PRISM
ENV_NAME=${ENV_NAME:-$ALELAB/envs/GREP-PRISM-v3}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-$PROJ/outputs/e22_geometric_scale}
PE_DIR=$PROJ/pretrained_pe

ARM="${ARM:?set ARM=hop_depth|text_edges|greg|greg_a}"
DATASET="${DATASET:-geo_v1}"
MODEL="${MODEL:-google/gemma-4-31B-it}"
MODEL_REVISION="${MODEL_REVISION:-null}"
# The 31B stage-1 LoRA does not fit another base model: a non-default MODEL
# must bring its own STAGE1_LORA.
if [[ "$MODEL" == "google/gemma-4-31B-it" ]]; then
  STAGE1_LORA=${STAGE1_LORA:-$PROJ/outputs/e9_multistage_training/e9_ms_stage1/e9_ms_stage1_sqgk4o3j/checkpoint-100}
else
  STAGE1_LORA="${STAGE1_LORA:?MODEL=$MODEL needs its own STAGE1_LORA}"
fi
INIT_FROM=${INIT_FROM:-null}
if [[ "$INIT_FROM" != null ]]; then
  need=(train_config.json adapter_config.json adapter_model.safetensors)
  [[ "$ARM" == text_edges ]] || need+=(gnn_weights.pt)
  for f in "${need[@]}"; do
    test -f "$INIT_FROM/$f" || { echo "INIT_FROM=$INIT_FROM is missing $f"; exit 2; }
  done
  # The graph arms attach their LoRA via trainer.init_lora_from=$STAGE1_LORA;
  # train_v3 requires it to equal trainer.init_from.
  STAGE1_LORA=$INIT_FROM
fi
case "$DATASET" in
  # geo_v1 = BSP floor-plan skeletons, 40-130 regions, robot-scale long-hop
  # routes (e22_geo_v1_generate.sbatch + e21_merge_shards.py).
  geo_v1) DATA_SPLIT=${DATA_SPLIT:-$PROJ/data/n_geo_v1/split} ;;
  # geo_v2 = geo_v1 (Gemma-named, 40-130) + templated (LLM-free) shards at
  # 40-400 regions, ~40% of conversations on 200-400-region graphs, hop tail to
  # ~40 (scripts/e22_geo_v2_local.sh + e22_geo_v2_merge.py). 400-region
  # text_edges prompts are ~14k tokens, inside the 16384 default.
  geo_v2) DATA_SPLIT=${DATA_SPLIT:-$PROJ/data/n_geo_v2/split} ;;
  # geo_v2_mix = the geo_v2 graphs and per-size totals, route types in thirds
  # (direct / avoid / via), avoid mostly detour (scripts/e22_geo_v2_local.sh mix).
  geo_v2_mix) DATA_SPLIT=${DATA_SPLIT:-$PROJ/data/n_geo_v2_mix/split} ;;
  # geo_v2_schemes = geo_v2_mix rows with a per-graph region naming scheme
  # (50% descriptive, 12.5% each shuffled / region_n / number / random;
  # scripts/e22_geo_v2_schemes.py, scripts/e22_geo_v2_schemes.sbatch).
  geo_v2_schemes) DATA_SPLIT=${DATA_SPLIT:-$PROJ/data/n_geo_v2_schemes/split} ;;
  # geo_v2_thin = 150 thin (hospital-like) floor plans at 30-60 regions: corridor
  # tree + short-loop doors, 16 templated tasks per graph (scripts/e22_geo_v2_local.sh
  # thin; docs/2026-11-30 e22_thin_graph_finetune_pilot.md).
  geo_v2_thin) DATA_SPLIT=${DATA_SPLIT:-$PROJ/data/n_geo_v2_thin/split} ;;
  *) echo "unknown DATASET=$DATASET (geo_v1|geo_v2|geo_v2_mix|geo_v2_schemes|geo_v2_thin)"; exit 2 ;;
esac
EVAL_GRAPHS=${EVAL_GRAPHS:-$PROJ/data/n_60_vllm_v3/gen/nav_n60_gemma_data/split/test_graphs}
POST_TRAIN_GRAPHS=${POST_TRAIN_GRAPHS:-$EVAL_GRAPHS}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-1}

MAX_STEPS=${MAX_STEPS:--1}
# EPOCHS: 4 for geo_v1. geo_v2 text_edges does not fit 4 epochs in 48 h on one
# GPU (larger prompts); see the e22 geo_v2 runbook for the per-arm choice.
EPOCHS=${EPOCHS:-4}
MAX_SEQ_LENGTH=${MAX_SEQ_LENGTH:-16384}
RESPONSE_FORMAT=route_only
MODEL_TAG=${MODEL_TAG:-$( [[ "$MODEL" == "google/gemma-4-31B-it" ]] && echo "" || echo "_${MODEL##*/}" )}
RUN_NAME=${RUN_NAME:-e22_geo_${ARM}${MODEL_TAG}}
TAG=${TAG:-e22_geometric_scale}
EVAL_EPOCH_INTERVAL=${EVAL_EPOCH_INTERVAL:-1}
# Resume / chained jobs: RESUME_FROM = a checkpoint-<step> dir (keep EPOCHS = the
# planned total), STOP_AFTER_EPOCH ends the job at that epoch boundary, and
# OVERWRITE_OK=true lets a follow-up job reuse the run dir (same WANDB_RUN_ID).
RESUME_FROM=${RESUME_FROM:-null}
STOP_AFTER_EPOCH=${STOP_AFTER_EPOCH:-null}
OVERWRITE_OK=${OVERWRITE_OK:-false}
[[ "$RESUME_FROM" == null || -f "$RESUME_FROM/trainer_state.json" ]] || { echo "bad RESUME_FROM=$RESUME_FROM"; exit 2; }
[[ "$INIT_FROM" == null || "$RESUME_FROM" == null ]] || { echo "INIT_FROM and RESUME_FROM are exclusive"; exit 2; }
LR=${LR:-0.00025}
TRAIN_FRACTION=${TRAIN_FRACTION:-1.0}
SUBSET_SEED=${SUBSET_SEED:-20261126}
SAVE_ARGS=()
[[ -z "${SAVE_STEPS:-}" ]] || SAVE_ARGS=(+trainer.sft.save_strategy=steps +trainer.sft.save_steps="$SAVE_STEPS")

export WANDB_ENTITY=${WANDB_ENTITY:-alelab}
# gemma-4-31B-it lives under $ALELAB/.cache/huggingface, not the older hf_cache dir.
export HF_HOME=${HF_HOME:-$ALELAB/.cache/huggingface}
export HF_DATASETS_CACHE="${TMPDIR:-/tmp}/hf_datasets_${SLURM_JOB_ID:-manual}"
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-28}"
# PATH prepend, not `conda activate` (compute-node batch shells have no conda).
export PATH="$ENV_NAME/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# route_only forbids SPINE tool prompts at eval (train_v3 validates this pair).
export PRISM_DISABLE_SPINE_TOOLS=1
# Per-epoch eval generation cap (prism.models.inference). Job 10020785's epoch-1
# eval on set A looped 42/46 answers to the 2048-token default (~5 h per eval,
# 9 OOM samples as the multi-turn prompt grew past 19k tokens).
export PRISM_EVAL_MAX_NEW_TOKENS=${PRISM_EVAL_MAX_NEW_TOKENS:-512}

test -f "$DATA_SPLIT/formatted_all_new__train.json" || { echo "missing $DATA_SPLIT/formatted_all_new__train.json"; exit 2; }
if [[ "$TRAIN_FRACTION" != 1 && "$TRAIN_FRACTION" != 1.0 ]]; then
  [[ "$DATASET" == geo_v2_schemes ]] || { echo "TRAIN_FRACTION needs DATASET=geo_v2_schemes (its manifest)"; exit 2; }
  # CPU-only, seconds; runs here on the compute node. Reuses an identical subset.
  SUB=$PROJ/data/n_geo_v2_schemes/subset_f${TRAIN_FRACTION}_s${SUBSET_SEED}
  python scripts/e22_geo_v2_schemes.py subset --src "$DATA_SPLIT" --out "$SUB" \
      --fraction "$TRAIN_FRACTION" --seed "$SUBSET_SEED"
  DATA_SPLIT=$SUB
fi
test -d "$EVAL_GRAPHS" || { echo "missing $EVAL_GRAPHS"; exit 2; }

# Arm tables: e18_arms.sh supplies mask_a + text_edges, e19_arms.sh the hop overlay,
# e22_arms.sh the GEGRv2 port.
PE_GT="$PE_DIR/path_navigator_gt.pt"
source scripts/e18_arms.sh
source scripts/e19_arms.sh
source scripts/e22_arms.sh
case "$ARM" in
  hop_depth)  e19_arm_args hop_depth ;;
  text_edges) e18_arm_args text_edges ;;
  greg|greg_a) e22_arm_args "$ARM" ;;
  *) echo "unknown ARM=$ARM (hop_depth|text_edges|greg|greg_a)"; exit 2 ;;
esac

echo "[$(date --iso-8601=seconds)] $RUN_NAME arm=$ARM model=$MODEL data=$DATA_SPLIT eval=$EVAL_GRAPHS max_len=$MAX_SEQ_LENGTH epochs=$EPOCHS tag=$TAG resume=$RESUME_FROM stop=$STOP_AFTER_EPOCH init_from=$INIT_FROM lr=$LR train_fraction=$TRAIN_FRACTION save_steps=${SAVE_STEPS:-epoch}"
echo "=== python: $(which python) ==="

srun python -m prism.training.train_v3 \
    --config-name=e9_base_config \
    model.path="$MODEL" \
    model.revision="$MODEL_REVISION" \
    "${ARM_ARGS[@]}" \
    data.train_files="$DATA_SPLIT/formatted_all_new__train.json" \
    data.val_files="$DATA_SPLIT/formatted_all_new__val.json" \
    data.edge_weights=binary \
    data.response_format="$RESPONSE_FORMAT" \
    data.max_seq_length="$MAX_SEQ_LENGTH" \
    data.spine_tools=none data.icl_examples=0 \
    trainer.freeze_lora=false trainer.freeze_pe=false \
    trainer.learning_rate="$LR" trainer.epochs="$EPOCHS" trainer.max_steps="$MAX_STEPS" \
    +trainer.sft.save_total_limit="$SAVE_TOTAL_LIMIT" "${SAVE_ARGS[@]}" \
    trainer.init_from="$INIT_FROM" \
    trainer.checkpoint_dir="$CHECKPOINT_DIR" \
    trainer.resume_from_checkpoint="$RESUME_FROM" \
    trainer.stop_after_epoch="$STOP_AFTER_EPOCH" \
    trainer.overwrite_ok="$OVERWRITE_OK" \
    trainer.save_name="$RUN_NAME" \
    wandb.run_name="$RUN_NAME" wandb.tag="$TAG" \
    eval.data="$EVAL_GRAPHS" eval.num_graphs=-1 eval.epoch_interval="$EVAL_EPOCH_INTERVAL" \
    eval.use_icl=false eval.keep_robot_location="${KEEP_ROBOT_LOCATION:-false}" \
    eval.post_train_graphs="$POST_TRAIN_GRAPHS"

RUN_DIR=$(ls -dt "$CHECKPOINT_DIR/${RUN_NAME}"_???????? | head -1)
test -n "$RUN_DIR" || { echo "no run dir ${RUN_NAME}_<wandb id> under $CHECKPOINT_DIR"; exit 2; }
echo "[$(date --iso-8601=seconds)] run dir: $RUN_DIR"
echo "[$(date --iso-8601=seconds)] $RUN_NAME DONE"
