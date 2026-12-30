# Copyright 2025
# 实现已迁入 verl：``verl.workers.reward_manager.sql_two_turn_naive.SqlTwoTurnNaiveRewardManager``。
# 保留本文件以便旧版 importlib 路径仍可用。
#
# 推荐配置：
#   reward.reward_manager.source=register
#   reward.reward_manager.name=sql_two_turn_naive
# （随 ``verl.experimental.reward_loop.reward_manager`` 加载时自动注册）
#
# 或 importlib：
#   reward.reward_manager.module.path=verl.workers.reward_manager.sql_two_turn_naive
#   reward.reward_manager.name=SqlTwoTurnNaiveRewardManager

from verl.workers.reward_manager.sql_two_turn_naive import SqlTwoTurnNaiveRewardManager

__all__ = ["SqlTwoTurnNaiveRewardManager"]
