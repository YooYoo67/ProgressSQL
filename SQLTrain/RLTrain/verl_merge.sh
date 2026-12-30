#!/usr/bin/env bash
# Merge an FSDP actor checkpoint into Hugging Face format.
# Usage: bash verl_merge.sh <global_step_dir>/actor <output_hf_dir>
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/verl${PYTHONPATH:+:$PYTHONPATH}"
python3 -m verl.model_merger merge --backend fsdp --local_dir "$1" --target_dir "$2"
