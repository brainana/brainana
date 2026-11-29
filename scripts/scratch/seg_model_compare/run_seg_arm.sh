#!/bin/bash
# Run brainana's segmentation step (run_seg_step.py) inside the Docker image on conformed T1w,
# with the image's shipped T1w models or with candidate checkpoints bind-mounted over them.
#
#   run_seg_arm.sh shipped
#   run_seg_arm.sh v4 <coronal.pkl> <axial.pkl> <sagittal.pkl>
#
# Env overrides: ROOT (holds conform/ and config.yaml; arm output goes to $ROOT/<arm>),
# CONFIG (default $ROOT/config.yaml), VERSION, GPU, SUBJECTS (space-separated participant ids),
# PATCH_FILES (space-separated host_file:container_file pairs bind-mounted read-only over the
# image's files, e.g. a changed nhp_mri_prep module under test; the rest stays the release).
# The container runs as root: in the image, CUDA is not available to a non-root --user (the CNN
# then falls back to the CPU). Outputs are chowned back to the caller at the end.
set -u
arm=$1; shift
ROOT=${ROOT:-/mnt/DataDrive3/xliu/prep_test/brainana_test/preproc/seg_model_compare}
VERSION=${VERSION:-3.3.0}
GPU=${GPU:-1}
CONFIG=${CONFIG:-$ROOT/config.yaml}
HERE=$(cd "$(dirname "$0")" && pwd)
MODEL_DIR=/opt/brainana/src/fastsurfer_nn/pretrained_model
out=$ROOT/$arm
mkdir -p "$out"
VOL=(-v "$ROOT/conform":/conform:ro -v "$CONFIG":/config.yaml:ro -v "$HERE":/scripts:ro -v "$out":/out)
for pf in ${PATCH_FILES:-}; do
  VOL+=(-v "${pf%%:*}":"${pf#*:}":ro)
  echo "patched: $pf $(md5sum < "${pf%%:*}" | cut -c1-32)" >> "$out/patches.txt"
done
if [ "$arm" != shipped ]; then
  [ $# -eq 3 ] || { echo "need coronal axial sagittal checkpoints"; exit 2; }
  : > "$out/models.txt"
  i=0
  for v in coronal axial sagittal; do
    i=$((i+1)); ck=${!i}
    VOL+=(-v "$ck":$MODEL_DIR/T1w_seg-ARM2_${v}.pkl:ro)
    echo "$(md5sum < "$ck" | cut -c1-32)  $v  $ck" >> "$out/models.txt"
  done
fi
cp "$CONFIG" "$out/config_used.yaml"
echo "[$(date)] $arm seg step start (liuxingyu987/brainana:$VERSION, GPU $GPU, config $CONFIG)"
docker run --rm --gpus "\"device=$GPU\"" --cpus 4 --memory 30g \
  -e BRAINANA_DEVICE=cuda "${VOL[@]}" --entrypoint bash liuxingyu987/brainana:$VERSION -c \
  "md5sum $MODEL_DIR/*.pkl > /out/models_in_container.txt; python -c 'import torch; print(\"CUDA available:\", torch.cuda.is_available())'; cd /tmp && python /scripts/run_seg_step.py --conform /conform --config /config.yaml --out /out ${SUBJECTS:+--subjects $SUBJECTS}; rc=\$?; chown -R $(id -u):$(id -g) /out; exit \$rc"
echo "[$(date)] $arm seg step exit $?"
