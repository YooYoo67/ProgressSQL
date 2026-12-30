#!/usr/bin/env bash
# Table 3, "w/o Rexec": execution status reward removed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
EXP_NAME="${EXP_NAME:-wo_rexec}" exec bash ../progress_sql.sh \
  +custom_reward_function.reward_kwargs.exec_weight=0.0 \
  +custom_reward_function.reward_kwargs.exec_recovery_reward=0.0 \
  +custom_reward_function.reward_kwargs.r2_exec_fail_penalty=0.0 \
  "$@"
