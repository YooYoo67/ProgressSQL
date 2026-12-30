# Copyright 2025
# Text2SQL 多轮轨迹：按轮计算子奖励再累加（与 ``turns[]`` + verl ``sql_two_turn_naive`` 配合）。
#
# 与 ``sql_rl_reward_two_turn.py`` 的区别：
# - **执行分**：把整条轨迹**当作两轮**——只取**第一轮 SQL** 与**最后一轮 SQL**，按 ``sql_rl_reward_two_turn``
#   里同一套规则给 ``exec_reward``（整份 ``exec_weight`` 或 ``exec_recovery_reward``，**不是**首末各一半）。
# - **正确性**：仍遍历 ``trajectory_sqls`` 全轮；**仅在第一次 EX match 时加一次分**。
#   第 1 轮命中用 ``accuracy_weight`` 满分；第 ``k\ge 2`` 轮首次命中用
#   ``late_match_accuracy_weight``（缺省同 ``accuracy_weight``）×``accuracy_turn_decay``**(k-1)**，
#   即从第二轮起开始相对首轮按几何衰减。
# - **相似度 hop**：仍遍历全轮；**两路各半**再相加（系数和为 1，再乘 ``similarity_delta_weight``）：
#   - **ROT 通道**：每轮优先 ``turns[i]["rot_similarity"]``，缺失或非法时该轮用 bigram 填位（与仅一路时一致），再算相邻正增量；
#   - **Bigram 通道**：每轮纯 ``_bigram_jaccard_similarity``，再算相邻正增量。
#   单条边上两路正增量各 ≤1，加权后合计 ≤ ``similarity_delta_weight``，故 ``max_score`` 仍为 ``similarity_delta_weight * (n-1)``。
# - **与执行相关的惩罚**：``r2_exec_fail_penalty`` 仅看「首轮可执行且末轮不可执行」一条边；不再按中间轮相邻边累计；
#   从不可执行恢复为可执行的正向分只在 ``exec_reward``（首末两轮）里给 ``exec_recovery_reward``，不再单独 ``recovery_bonus``。
#
# Hydra 接入（示例）：
#   custom_reward_function.name=compute_score
#   custom_reward_function.path='/path/to/SQLTrain/RLTrain/sql_rl_reward_multi_turn_sum.py'
#   custom_reward_function.reward_kwargs.format_weight=0.5
#   custom_reward_function.reward_kwargs.exec_weight=0.5
#   custom_reward_function.reward_kwargs.accuracy_weight=2.0
#   （执行分：首末两轮语义，与 ``sql_rl_reward_two_turn`` 一致。）
#   custom_reward_function.reward_kwargs.late_match_accuracy_weight=1.0
#   custom_reward_function.reward_kwargs.accuracy_turn_decay=0.85
#   custom_reward_function.reward_kwargs.similarity_delta_weight=0.5
#   custom_reward_function.reward_kwargs.r2_exec_fail_penalty=-0.25
#   custom_reward_function.reward_kwargs.rot_error_penalty_per_item=-0.1
#   custom_reward_function.reward_kwargs.exec_recovery_reward=0.25
#   custom_reward_function.reward_kwargs.sql_exec_timeout_sec=10
#
# 调试：与 ``sql_rl_reward_two_turn`` 共用 ``SQL_TWO_TURN_REWARD_DEBUG`` 系列环境变量。

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

_SQLTRAIN_ROOT = Path(__file__).resolve().parent.parent
if str(_SQLTRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SQLTRAIN_ROOT))
_RL_DIR = Path(__file__).resolve().parent
if str(_RL_DIR) not in sys.path:
    sys.path.insert(0, str(_RL_DIR))

from dataselect.exec_match import execution_matches_gold
from sql_rl_reward import _parse_gold_sql, _pred_sql_executes, _resolve_db_path
from sql_rl_reward_two_turn import (
    _as_text,
    _bigram_jaccard_similarity,
    _has_think_sql_format,
    _has_think_sql_format_last_sql,
    _maybe_print_reward_trace,
    _normalize_turns,
    _rot_error_severity,
    _truthy_early_stop,
)


def _rot_similarity_from_turn(turn: dict | None) -> float | None:
    """解析单轮 ROT 结构化相似度；不可用则返回 ``None``（由调用方回退 bigram）。"""
    if not turn:
        return None
    v = turn.get("rot_similarity")
    if v is None:
        return None
    try:
        if hasattr(v, "item"):
            v = v.item()
    except Exception:
        pass
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def _positive_hop_sum(sims: list[float]) -> float:
    if len(sims) < 2:
        return 0.0
        
    total_hop = 0.0
    # 将第一轮的分数设为初始的“历史最高水位线”
    max_sim_so_far = sims[0]
    
    for i in range(1, len(sims)):
        current_sim = sims[i]
        
        # 只有当当前相似度突破了历史最高记录时，才给分
        if current_sim > max_sim_so_far:
            total_hop += (current_sim - max_sim_so_far)
            max_sim_so_far = current_sim  # 抬高水位线
            
    return float(total_hop)


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
    *,
    format_weight: float = 0.5,
    exec_weight: float = 0.5,
    accuracy_weight: float = 2.0,
    sql_exec_timeout_sec: int = 10,
    similarity_delta_weight: float = 1.0,
    struct_align_weight: float = 0.5,
    lex_align_weight: float = 0.5,
    r2_exec_fail_penalty: float = -0.25,
    late_match_accuracy_weight: float | None = None,
    accuracy_turn_decay: float = 0.5,
    similarity_non_improve_penalty: float = -0.25,
    rot_error_penalty_per_item: float = 0,
    exec_recovery_reward: float = 0.25,
    **kwargs,
) -> dict[str, float | str | bool]:
    """多轮 ``turns`` 混合计分：**格式**看整段解码；**执行分与执行类惩罚**均只抽象为「首轮 + 末轮」两轮
    （与 ``sql_rl_reward_two_turn`` 同类）；**正确性**与**相似度 hop** 仍按**整条轨迹每一轮**计算。

    - **格式**：仅一轮 SQL 时检查整段 ``<think>+<sql>``；多轮时只校验**最后一个** ``<sql>`` 块（与 ``sql_rl_reward_two_turn`` 一致）。
    - **执行分（``exec_reward``）**：仅用首轮与末轮的 EX match / 可执行性，复刻 two_turn 的执行分支：
      ``early_stop`` 或首轮已 EX 且可执行 → ``exec_weight``；否则若末轮已 EX 且可执行 → ``exec_weight``；
      否则若首轮不可执行、末轮可执行且末轮未 EX → ``exec_recovery_reward``；否则 0。
    - **执行类惩罚**：仅当**首轮可执行且末轮不可执行**时加 ``r2_exec_fail_penalty``（不再遍历中间相邻边）；
      首轮不可执行时仍可对 ROT 计 ``rot_error_penalty_per_item``（仅看首轮 turn 元数据）。
    - **正确性（``accuracy_reward``）**：**第一次**出现 EX match 时加一次；第 1 轮命中为 ``accuracy_weight``，
      第 ``k>=2`` 轮首次命中为 ``late_match_accuracy_weight * accuracy_turn_decay ** (k - 1)``（第二轮起即乘衰减）。
    - **相似度 hop**：对**每一对相邻轮**算正增量，**两路各乘 0.5 再相加**后整体乘 ``similarity_delta_weight``：
      **ROT 优先通道**（每轮 ROT 分缺失则该轮用 bigram 填位）与 **纯 bigram Jaccard 通道** 分别求 hop 和，等价于两路权重各 0.5、合成为 1。
    - **``recovery_bonus``**：恒为 0（保留键名兼容日志）；「不可执行→可执行」正向分只在 ``exec_reward`` 里体现。
    """
    del data_source, kwargs  # 兼容旧配置中的 normalize_exec_per_turn 等未使用项

    extra_info = extra_info or {}
    t_sql = int(sql_exec_timeout_sec)
    gold_sql = _parse_gold_sql(ground_truth, extra_info)
    db_file = _resolve_db_path(extra_info)
    turns = _normalize_turns(extra_info)
    # 仅兼容 / 格式判断 / 调试：首条与末条 SQL；**所有轮的标量分**见下方 ``for sql in trajectory_sqls``。
    sql_first = (turns[0]["sql"] if turns else _as_text(extra_info.get("sql_1"))).strip()
    sql_last = (turns[-1]["sql"] if len(turns) > 1 else _as_text(extra_info.get("sql_2"))).strip()
    has_multi = len(turns) > 1 and bool(sql_last)
    early_stop = _truthy_early_stop(extra_info)

    trajectory_sqls: list[str] = [(_as_text(t.get("sql")).strip()) for t in turns] if turns else []
    if not trajectory_sqls:
        if sql_first:
            trajectory_sqls.append(sql_first)
        if sql_last:
            trajectory_sqls.append(sql_last)

    n = max(len(trajectory_sqls), 1)
    late_w = float(accuracy_weight) if late_match_accuracy_weight is None else float(late_match_accuracy_weight)
    decay = float(accuracy_turn_decay)

    def _accuracy_weight_for_round(k_1based: int) -> float:
        if k_1based <= 1:
            return float(accuracy_weight)
        # 仅第 1 轮满分；k>=2 为 late_w * decay^(k-1)，第二轮即含一次 decay。
        return late_w * (decay ** (k_1based - 1))

    if early_stop or (not has_multi):
        fmt_ok = _has_think_sql_format(solution_str)
    else:
        fmt_ok = _has_think_sql_format_last_sql(solution_str)
    format_reward = float(format_weight) if fmt_ok else 0.0

    def _ex_match(sql: str) -> bool:
        if not db_file or not gold_sql or not sql:
            return False
        if not _pred_sql_executes(db_file, sql, timeout_sec=t_sql):
            return False
        return execution_matches_gold(db_file, sql, gold_sql, timeout=t_sql)

    def _exec_ok(sql: str) -> bool:
        if not db_file or not sql:
            return False
        return _pred_sql_executes(db_file, sql, timeout_sec=t_sql)

    accuracy_reward = 0.0
    failure_penalty = 0.0
    recovery_bonus = 0.0  # 保留字段；执行向恢复仅通过 exec_reward（首末两轮），不再按边累加

    exec_ok_flags: list[bool] = []
    ex_match_flags: list[bool] = []
    hop_sims: list[float] = []  # hop 用：ROT 优先，否则 bigram
    bigram_sims: list[float] = []  # 纯 bigram，日志对照
    hop_rot_used = 0
    has_matched = False
    # 核心：每一轮 SQL 各算一份，再累加（与 sql_first/sql_last 两条变量无关）。
    for i, sql in enumerate(trajectory_sqls):
        k = i + 1
        ok = _exec_ok(sql)
        match = _ex_match(sql)
        exec_ok_flags.append(ok)
        ex_match_flags.append(match)
        if match and not has_matched:
            accuracy_reward += _accuracy_weight_for_round(k)
            has_matched = True

        bg = _bigram_jaccard_similarity(sql, gold_sql) if gold_sql and sql else 0.0
        bigram_sims.append(bg)
        turn_i = turns[i] if i < len(turns) else None
        rot_sim = _rot_similarity_from_turn(turn_i)
        if rot_sim is not None:
            hop_sims.append(rot_sim)
            hop_rot_used += 1
        else:
            hop_sims.append(bg)

    sdw = float(similarity_delta_weight)
    
    # ---------------- 核心修改：抛弃过程累加，只看首尾差值 ----------------
    hop_pos_rot_pref = 0.0
    hop_pos_bigram = 0.0
    similarity_delta_reward = 0.0
    
    if len(trajectory_sqls) > 1:
        # 只看：最后一次的答案 减去 第一次的答案
        hop_delta = hop_sims[-1] - hop_sims[0]
        bg_delta = bigram_sims[-1] - bigram_sims[0]
        
        # 提取正向进步（退步为0）
        hop_pos_rot_pref = max(0.0, hop_delta)
        hop_pos_bigram = max(0.0, bg_delta)
        
        # 两路通道默认各占 50% 权重（消融时可调），计算出原始的进步分
        raw_similarity_bonus = float(struct_align_weight) * hop_pos_rot_pref + float(lex_align_weight) * hop_pos_bigram
        
        # 安全锁：最高不超过总权重 sdw 的满额提升
        similarity_delta_reward = sdw * min(1.0, raw_similarity_bonus)
        
        # 懒惰惩罚：如果最终都没做对 (EX Match为False)，且相似度一点都没进步
        if (not ex_match_flags[-1]) and raw_similarity_bonus <= 0:
            failure_penalty += float(similarity_non_improve_penalty)
    # ---- 执行分：仅把「首轮 + 末轮」当成两轮，与 sql_rl_reward_two_turn 的 exec 分支一致（不看中间轮）----
    ew = float(exec_weight)
    er = float(exec_recovery_reward)
    ex_ok_r1 = bool(ex_match_flags[0]) if ex_match_flags else False
    ex_ok_r2 = bool(ex_match_flags[-1]) if len(ex_match_flags) > 1 else False
    exec_ok_r1 = bool(exec_ok_flags[0]) if exec_ok_flags else False
    exec_ok_r2 = bool(exec_ok_flags[-1]) if len(exec_ok_flags) > 1 else False
    n_turns = len(exec_ok_flags)

    exec_reward = 0.0
    if early_stop or ex_ok_r1:
        if exec_ok_r1:
            exec_reward = ew
    elif n_turns > 1 and ex_ok_r2:
        if exec_ok_r2:
            exec_reward = ew
    elif n_turns <= 1:
        pass
    elif exec_ok_r1:
        # 与 two_turn 一致：首轮可执行但末轮不可执行、或两轮都可执行但均未 EX match → 执行分 0
        exec_reward = 0.0
    else:
        if exec_ok_r2:
            exec_reward = er
        else:
            exec_reward = 0.0

    first_turn = turns[0] if turns else None
    rot_penalty = float(rot_error_penalty_per_item) * float(_rot_error_severity(first_turn))
    if trajectory_sqls and not exec_ok_flags[0]:
        failure_penalty += rot_penalty

    # 仅「首轮 → 末轮」一条边：首轮可执行且末轮不可执行 → 与 two_turn 的 r1_exec_wrong_r2_nonexec 同类惩罚
    if len(exec_ok_flags) > 1 and exec_ok_flags[0] and (not exec_ok_flags[-1]):
        failure_penalty += float(r2_exec_fail_penalty)

    ex_match_sql_1 = ex_match_flags[0] if ex_match_flags else False
    ex_match_sql_2 = ex_match_flags[-1] if len(ex_match_flags) > 1 else False
    exec_ok_sql_1 = exec_ok_flags[0] if exec_ok_flags else False
    exec_ok_sql_2 = exec_ok_flags[-1] if len(exec_ok_flags) > 1 else False

    bigram_sim_sql_1_to_gold = bigram_sims[0] if bigram_sims else 0.0
    bigram_sim_sql_2_to_gold = bigram_sims[-1] if bigram_sims else 0.0
    bigram_sim_delta = bigram_sim_sql_2_to_gold - bigram_sim_sql_1_to_gold if len(bigram_sims) > 1 else 0.0
    hop_sim_first = hop_sims[0] if hop_sims else 0.0
    hop_sim_last = hop_sims[-1] if hop_sims else 0.0
    hop_sim_delta = hop_sim_last - hop_sim_first if len(hop_sims) > 1 else 0.0

    total = (
        format_reward
        + exec_reward
        + accuracy_reward
        + similarity_delta_reward
        + failure_penalty
        + recovery_bonus
    )

    max_score = (
        float(format_weight)
        + float(exec_weight)
        + float(accuracy_weight)
        + (float(similarity_delta_weight) if n > 1 else 0.0)
    )

    pred_for_log = sql_last if has_multi else sql_first
    first_hit = next((i + 1 for i, m in enumerate(ex_match_flags) if m), 0)

    result: dict[str, float | str | bool | list[float]] = {
        "score": float(total),
        "format_reward": format_reward,
        "exec_reward": float(exec_reward),
        "accuracy_reward": float(accuracy_reward),
        "failure_penalty": float(failure_penalty),
        "similarity_delta_reward": float(similarity_delta_reward),
        "similarity_delta_reward_rot_pref_half": float(float(struct_align_weight) * sdw * hop_pos_rot_pref),
        "similarity_delta_reward_bigram_half": float(float(lex_align_weight) * sdw * hop_pos_bigram),
        "recovery_bonus": float(recovery_bonus),
        "bigram_sim_sql_1_to_gold": bigram_sim_sql_1_to_gold,
        "bigram_sim_sql_2_to_gold": bigram_sim_sql_2_to_gold,
        "bigram_sim_delta": bigram_sim_delta,
        "hop_channel_sim_first_to_gold": hop_sim_first,
        "hop_channel_sim_last_to_gold": hop_sim_last,
        "hop_channel_sim_delta": hop_sim_delta,
        "hop_similarity_rot_turns_used": float(hop_rot_used),
        # verl agent_loop._postprocess 用 np.array 打包本 dict，变长 list 会触发
        # ValueError: inhomogeneous shape —— 故按轮列表只以 JSON 字符串透出。
        "hop_similarity_per_turn_json": json.dumps(hop_sims),
        "bigram_similarity_per_turn_json": json.dumps(bigram_sims),
        "reward_branch": "multi_turn_per_round_sum",
        "max_score": float(max_score),
        "format_ok": fmt_ok,
        "exec_ok_sql_1": exec_ok_sql_1,
        "exec_ok_sql_2": exec_ok_sql_2,
        "ex_match_sql_1": ex_match_sql_1,
        "ex_match_sql_2": ex_match_sql_2,
        "turn_count": len(turns),
        "first_correct_turn": first_hit,
        "trajectory_hop_positive_rot_pref": hop_pos_rot_pref,
        "trajectory_hop_positive_bigram": hop_pos_bigram,
        "trajectory_hop_positive": hop_pos_rot_pref,
        "rot_error_count_turn1": _rot_error_severity(first_turn),
        "pred_sql": pred_for_log[:2000] if pred_for_log else "",
        "sql_rounds_scored": len(trajectory_sqls),
        "exec_reward_two_turn_endpoints": True,
    }
    _maybe_print_reward_trace(
        extra_info=extra_info,
        ground_truth=ground_truth,
        solution_str=solution_str,
        gold_sql=gold_sql or "",
        sql_1=sql_first,
        sql_2=sql_last,
        feedback_text=_as_text(extra_info.get("feedback_text", "")),
        result=result,
    )
    return result
