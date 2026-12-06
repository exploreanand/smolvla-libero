#!/bin/bash
# Pull one job's published evaluation conditions into results/ours_eval/, tagging each with the GPU
# it ran on. Wall-clock times are only comparable within a GPU type, so the tag travels with the
# data rather than living in someone's head.
#
#   aws/pull_conditions.sh smolvla-evalmodel-20261206-XXXXXX A10G
set -euo pipefail
JOB="${1:?usage: pull_conditions.sh <job-name> <gpu-label>}"
GPU="${2:?usage: pull_conditions.sh <job-name> <gpu-label>}"
BUCKET="${SMOLVLA_BUCKET:?set SMOLVLA_BUCKET=smolvla-libero-<your-account-id>}"
DEST="${3:-results/ours_eval}"   # 3rd arg: keep separate runs out of the primary pool
AWSOPTS=(--region us-east-1 --profile "${AWS_PROFILE:-default}")

mkdir -p "$DEST"
# The condition directories this job published (skip the tarball dir).
names=$(aws s3 ls "s3://$BUCKET/output/$JOB/" "${AWSOPTS[@]}" \
        | awk '$1=="PRE"{gsub("/","",$2); print $2}' | grep -vx output || true)
if [ -z "$names" ]; then echo "no published conditions for $JOB"; exit 1; fi

aws s3 sync "s3://$BUCKET/output/$JOB/" "$DEST/" "${AWSOPTS[@]}" --quiet \
  --exclude "*" --include "*/eval_info.json" --include "*/*.walltime.json" \
  --include "*/task_descriptions.json"

for n in $names; do
  if [ -f "$DEST/$n/eval_info.json" ]; then
    echo "$GPU" > "$DEST/$n/gpu.txt"
    printf '  %-28s %s\n' "$n" "$(.venv-aws/bin/python -c "
import json,sys
d=json.load(open('$DEST/$n/eval_info.json'))
o=d.get('overall',{})
print(f\"{o.get('n_success')}/{o.get('n_episodes')} = {o.get('pc_success')}%  [$GPU]\")")"
  fi
done
