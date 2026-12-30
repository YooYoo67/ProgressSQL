#!/usr/bin/env bash
# Table 3, "gamma = 1": no per-turn decay.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
EXP_NAME="${EXP_NAME:-gamma_1}" exec bash ../progress_sql.sh \
  +custom_reward_function.reward_kwargs.accuracy_turn_decay=1.0 \
  "$@"
