#!/usr/bin/env bash
# Table 3, "w/o Fstruct": lexical alignment only.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
EXP_NAME="${EXP_NAME:-wo_fstruct}" exec bash ../progress_sql.sh \
  +custom_reward_function.reward_kwargs.struct_align_weight=0.0 \
  +custom_reward_function.reward_kwargs.lex_align_weight=1.0 \
  "$@"
