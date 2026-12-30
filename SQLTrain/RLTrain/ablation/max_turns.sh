#!/usr/bin/env bash
# Figure 3b: maximum interaction turns T. Usage: bash max_turns.sh <T>
set -euo pipefail
export MAX_TURNS="${1:?usage: bash max_turns.sh <T>}"; shift
cd "$(dirname "${BASH_SOURCE[0]}")"
EXP_NAME="${EXP_NAME:-max_turns_${MAX_TURNS}}" exec bash ../progress_sql.sh "$@"
