#!/bin/sh
# run.sh — Execute any script inside the vLLM Apptainer container.
#
# Usage:
#   ./run.sh run_pipeline.py evaluate --model mistral-7b --questions general.json
#   ./run.sh run_pipeline.py models

set -e

CONTAINER="/export/projects/nlp/containers/vllm_v2.sif"
BIND="/export/projects/nlp:/export/projects/nlp"

exec apptainer exec --nv -B "$BIND" "$CONTAINER" python3 "$@"
