#!/bin/bash
#SBATCH --job-name=e22-schemes
#SBATCH --output=/vast/projects/aribeiro/alelab/jporras/GREP-PRISM/slurm-%x-%j.out
#SBATCH --time=01:00:00
#SBATCH --partition=genoa-std-mem
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
# no --mem: the cli_filter derives memory from CPUs (5632M each on genoa-std-mem).
#
# e22 corpus geo_v2_schemes = geo_v2_mix with a per-graph region naming scheme
# (scripts/e22_geo_v2_schemes.py). CPU job, never on the login node:
#   1. build     -> $OUT/formatted_all_new__{train,val}.json, schemes_manifest.json, name_maps.json
#   2. validate  -> exit 1 on any failed check (an SFT job with
#                   --dependency=afterok:<this job> never starts on a bad corpus)
# The Mac build of the same source (2026-11-26) printed the md5 sums in the
# e22 runbook; the sums printed here must match them.
#
# Submit:  sbatch scripts/e22_geo_v2_schemes.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

ALELAB=/vast/projects/aribeiro/alelab/jporras
PROJ=$ALELAB/GREP-PRISM
ENV_NAME=${ENV_NAME:-$ALELAB/envs/GREP-PRISM-v3}
SRC=${SRC:-$PROJ/data/n_geo_v2_mix/split}
OUT=${OUT:-$PROJ/data/n_geo_v2_schemes/split}
export PATH="$ENV_NAME/bin:$PATH"

echo "[$(date --iso-8601=seconds)] geo_v2_schemes: $SRC -> $OUT ($(git rev-parse --short HEAD))"
python scripts/e22_geo_v2_schemes.py build --src "$SRC" --out "$OUT"
python scripts/e22_geo_v2_schemes.py validate --src "$SRC" --out "$OUT"
md5sum "$OUT"/formatted_all_new__train.json "$OUT"/formatted_all_new__val.json
echo "[$(date --iso-8601=seconds)] DONE"
