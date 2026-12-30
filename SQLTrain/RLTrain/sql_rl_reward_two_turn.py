# Copyright 2025
# Text2SQL 两阶段奖励（与 verl ``text2sql_two_turn`` + ``sql_two_turn_naive`` 配合）。
#
# 设计目标：
# - 兼容当前 two-turn 训练，同时支持以后扩展到 ``turns[]`` 轨迹驱动的多轮 rollout。
# - 优先奖励「可执行且执行结果正确」，其次奖励「从不可执行/错误逐步变好」。
# - 将 reward 拆成格式、执行、正确性、失败惩罚、相似度提升几类分项，方便用 Hydra 单独调参。
#
# 输入来源：
# - ``extra_info["turns"]``：推荐的新格式。每一轮可包含：
#   ``sql`` / ``feedback_text`` / ``rot_parse_ok`` / ``rot_errors`` /
#   ``rot_error_count`` / ``rot_hint`` / ``rot_similarity`` / ``rot_tier``。
# - 若 ``turns`` 不存在，则回退到兼容字段：
#   ``sql_1`` / ``sql_2`` / ``feedback_text`` / ``sql_1_ex_match_early_stop``。
#
# 当前奖励分支（默认权重：格式 0.5 + 执行 0.5 + 正确性 2.0 = 满分 3.0）：
# - ``early_sql1_ex_match`` / ``r1_ex_match_full_score``：
#   首轮即可执行且与 gold 执行一致，给满分。
# - ``first_correct_r{k}``（k>=2）：
#   第 k 轮首次执行命中 gold。正确性分为
#   ``late_match_accuracy_weight * accuracy_turn_decay ** (k-2)``；k=1 仍走满分分支。
# - ``r1_exec_wrong_r2_nonexec``：
#   首轮可执行、第二轮反而不可执行。给 ``r2_exec_fail_penalty``。
# - ``r1_exec_wrong_r2_exec_wrong``：
#   两轮都可执行但都不正确。根据
#   多轮时取 ``max(相邻轮 hop 正增量之和, max(0, sim_last-sim_first))`` 乘
#   ``similarity_delta_weight``；若无正增量则 ``similarity_non_improve_penalty`` 等。
# - ``r1_nonexec_r2_exec_wrong``：
#   首轮不可执行、第二轮恢复为可执行但结果仍错。给 ``exec_recovery_reward``，
#   若结构相似度也提升，则再加 ``similarity_delta_reward``。
# - ``r1_nonexec_r2_nonexec`` / ``r1_nonexec_no_r2``：
#   首轮不可执行且最后仍不可执行。优先按
#   ``rot_error_penalty_per_item * rot_error_count_turn1`` 惩罚；
#   若没有 ROT 错误数，则退回 ``r2_exec_fail_penalty``。
#
# 主要 Hydra 参数：
# - ``format_weight``：格式奖励，要求输出满足 ``<think>...</think><sql>...</sql>``。
# - ``exec_weight``：SQL 可执行时的奖励。
# - ``accuracy_weight``：首轮命中或最终命中的正确性奖励基准值。
# - ``late_match_accuracy_weight``：第 2 轮起「首次答对」时的正确性基准；默认等于 ``accuracy_weight``。
# - ``accuracy_turn_decay``：第 3 轮及以后首次答对时，在 ``late_match_accuracy_weight`` 上再乘
#   ``accuracy_turn_decay ** (k-2)``（k 为 1-based 命中轮）；默认 ``1.0`` 与仅两轮的旧语义一致。
# - ``similarity_delta_weight``：错误 SQL 相对首轮的结构/词面相似度提升奖励权重。
# - ``similarity_non_improve_penalty``：可执行但没有变好时的额外惩罚。
# - ``r2_exec_fail_penalty``：后续轮变成不可执行时的惩罚。
# - ``rot_error_penalty_per_item``：首轮不可执行时，每个 ROT 错误项的惩罚系数。
# - ``exec_recovery_reward``：从不可执行恢复到可执行、但结果仍不对时的正奖励。
# - ``sql_exec_timeout_sec``：执行 SQL 和 EX match 的超时秒数。
#
# Hydra 示例：
#   custom_reward_function.reward_kwargs.format_weight=0.5
#   custom_reward_function.reward_kwargs.exec_weight=0.5
#   custom_reward_function.reward_kwargs.accuracy_weight=2.0
#   custom_reward_function.reward_kwargs.late_match_accuracy_weight=1.0
#   custom_reward_function.reward_kwargs.accuracy_turn_decay=0.85
#   custom_reward_function.reward_kwargs.similarity_delta_weight=1.0
#   custom_reward_function.reward_kwargs.similarity_non_improve_penalty=-0.25
#   custom_reward_function.reward_kwargs.r2_exec_fail_penalty=-0.5
#   custom_reward_function.reward_kwargs.rot_error_penalty_per_item=-0.15
#   custom_reward_function.reward_kwargs.exec_recovery_reward=0.5
#   custom_reward_function.reward_kwargs.sql_exec_timeout_sec=10
#
# 调试打印（stdout，需 Ray runtime 转发环境变量，见 verl constants_ppo）：
#   SQL_TWO_TURN_REWARD_DEBUG=1
#   SQL_TWO_TURN_REWARD_DEBUG_MAX=64         # 每个 worker 进程内最多打印条数；0=不限制
#   SQL_TWO_TURN_REWARD_DEBUG_CHARS=12000    # 每段文本上限；0 / full=不截断
#   SQL_TWO_TURN_REWARD_DEBUG_ONLY_INDEX=... # 只打印 extra_info 中该 index 的样本

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

_SQLTRAIN_ROOT = Path(__file__).resolve().parent.parent
if str(_SQLTRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SQLTRAIN_ROOT))
_RL_DIR = Path(__file__).resolve().parent
if str(_RL_DIR) not in sys.path:
    sys.path.insert(0, str(_RL_DIR))

from dataselect.exec_match import execution_matches_gold
from sql_rl_reward import (
    _THINK_CLOSE,
    _THINK_OPEN,
    _has_think_sql_format,
    _parse_gold_sql,
    _pred_sql_executes,
    _resolve_db_path,
)


def _sql_word_tokens(sql: str) -> list[str]:
    if not sql or not sql.strip():
        return []
    s = sql.lower()
    s = re.sub(r"--[^\n]*", "", s)
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.DOTALL)
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return [t for t in s.split() if t]


def _extract_last_sql_tag(text: str) -> str:
    blocks = re.findall(r"<sql>\s*(.*?)\s*</sql>", text, flags=re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else ""


def _has_think_sql_format_last_sql(solution_str: str) -> bool:
    if not solution_str:
        return False
    if not _THINK_OPEN.search(solution_str) or not _THINK_CLOSE.search(solution_str):
        return False
    return bool(_extract_last_sql_tag(solution_str))


def _bigram_jaccard_similarity(sql_a: str, sql_b: str) -> float:
    ta = _sql_word_tokens(sql_a)
    tb = _sql_word_tokens(sql_b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    if len(ta) < 2 or len(tb) < 2:
        sa, sb = set(ta), set(tb)
        u = len(sa | sb)
        return (len(sa & sb) / u) if u else 0.0
    ba = set(zip(ta, ta[1:]))
    bb = set(zip(tb, tb[1:]))
    u = len(ba | bb)
    if u == 0:
        return 0.0
    return len(ba & bb) / u


def _trajectory_hop_positive_sum(sims_to_gold: list[float]) -> float:
    """相邻轮相对 gold 相似度单调上升段之和（中间轮变好可累加）。"""
    if len(sims_to_gold) < 2:
        return 0.0
    return sum(max(0.0, sims_to_gold[i] - sims_to_gold[i - 1]) for i in range(1, len(sims_to_gold)))


def _truthy_early_stop(extra_info: dict) -> bool:
    v = extra_info.get("sql_1_ex_match_early_stop")
    if v is None:
        return False
    try:
        return bool(v.item()) if hasattr(v, "item") else bool(v)
    except Exception:
        return bool(v)


def _safe_int(v, default: int = 0) -> int:
    try:
        if hasattr(v, "item"):
            v = v.item()
    except Exception:
        pass
    try:
        return int(v)
    except Exception:
        return default


def _safe_float(v, default: float = 0.0) -> float:
    try:
        if hasattr(v, "item"):
            v = v.item()
    except Exception:
        pass
    try:
        return float(v)
    except Exception:
        return default


def _normalize_turns(extra_info: dict) -> list[dict]:
    raw_turns = extra_info.get("turns")
    if isinstance(raw_turns, str):
        try:
            raw_turns = json.loads(raw_turns)
        except Exception:
            raw_turns = None

    turns: list[dict] = []
    if isinstance(raw_turns, list):
        for i, item in enumerate(raw_turns):
            if isinstance(item, str):
                try:
                    item = json.loads(item)
                except Exception:
                    item = {"sql": item}
            if not isinstance(item, dict):
                continue
            errors = item.get("rot_errors") or []
            if isinstance(errors, str):
                errors = [errors]
            elif not isinstance(errors, list):
                errors = [str(errors)]
            turns.append(
                {
                    "turn_index": _safe_int(item.get("turn_index"), i + 1),
                    "sql": _as_text(item.get("sql")).strip(),
                    "feedback_text": _as_text(item.get("feedback_text")),
                    "rot_parse_ok": item.get("rot_parse_ok"),
                    "rot_errors": [str(e) for e in errors],
                    "rot_error_count": _safe_int(item.get("rot_error_count"), len(errors)),
                    "rot_hint": _as_text(item.get("rot_hint")),
                    "rot_similarity": item.get("rot_similarity"),
                    "rot_tier": _as_text(item.get("rot_tier")).strip() or None,
                }
            )

    if turns:
        return turns

    sql_1 = _as_text(extra_info.get("sql_1")).strip()
    sql_2 = _as_text(extra_info.get("sql_2")).strip()
    feedback_text = _as_text(extra_info.get("feedback_text"))
    fallback: list[dict] = []
    if sql_1:
        fallback.append(
            {
                "turn_index": 1,
                "sql": sql_1,
                "feedback_text": feedback_text,
                "rot_parse_ok": None,
                "rot_errors": [],
                "rot_error_count": 0,
                "rot_hint": "",
                "rot_similarity": None,
                "rot_tier": None,
            }
        )
    if sql_2:
        fallback.append(
            {
                "turn_index": 2,
                "sql": sql_2,
                "feedback_text": "",
                "rot_parse_ok": None,
                "rot_errors": [],
                "rot_error_count": 0,
                "rot_hint": "",
                "rot_similarity": None,
                "rot_tier": None,
            }
        )
    return fallback


def _rot_error_severity(turn: dict | None) -> int:
    if not turn:
        return 0
    count = _safe_int(turn.get("rot_error_count"), 0)
    errors = turn.get("rot_errors") or []
    if count <= 0 and isinstance(errors, list):
        count = len(errors)
    if count <= 0 and turn.get("rot_parse_ok") is False:
        count = 1
    return max(0, count)


_reward_debug_state: dict[str, int] = {"n": 0}


def _reward_debug_enabled() -> bool:
    return os.environ.get("SQL_TWO_TURN_REWARD_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")


def _reward_debug_field_cap() -> int | None:
    raw = os.environ.get("SQL_TWO_TURN_REWARD_DEBUG_CHARS", "12000").strip().lower()
    if raw in ("0", "full", "none", "-1", ""):
        return None
    try:
        return max(200, int(raw))
    except ValueError:
        return 12000


def _as_text(v) -> str:
    if v is None:
        return ""
    try:
        if hasattr(v, "item"):
            v = v.item()
    except Exception:
        pass
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    return str(v)


def _clip(s: str, cap: int | None) -> str:
    if cap is None or len(s) <= cap:
        return s
    return s[:cap] + f"\n... [{len(s) - cap} chars truncated; set SQL_TWO_TURN_REWARD_DEBUG_CHARS=0 for full]"


def _guess_task_text(extra_info: dict) -> str:
    for key in (
        "question",
        "query",
        "instruction",
        "task",
        "nl_question",
        "utterance",
        "problem",
        "prompt_text",
    ):
        v = extra_info.get(key)
        t = _as_text(v).strip()
        if t:
            return t
    msgs = extra_info.get("raw_prompt") or extra_info.get("messages")
    if isinstance(msgs, list):
        parts = []
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "user":
                parts.append(_as_text(m.get("content", "")).strip())
        if parts:
            return "\n---\n".join(parts)
    return ""


def _maybe_print_reward_trace(
    *,
    extra_info: dict,
    ground_truth: str,
    solution_str: str,
    gold_sql: str,
    sql_1: str,
    sql_2: str,
    feedback_text: str,
    result: dict[str, float | str | bool],
) -> None:
    if not _reward_debug_enabled():
        return
    only_idx = os.environ.get("SQL_TWO_TURN_REWARD_DEBUG_ONLY_INDEX", "").strip()
    if only_idx:
        raw_idx = extra_info.get("index", extra_info.get("idx", extra_info.get("sample_index")))
        if _as_text(raw_idx) != only_idx and str(raw_idx) != only_idx:
            return
    max_n = int(os.environ.get("SQL_TWO_TURN_REWARD_DEBUG_MAX", "64"))
    if max_n > 0 and _reward_debug_state["n"] >= max_n:
        return
    _reward_debug_state["n"] += 1
    cap = _reward_debug_field_cap()
    idx = extra_info.get("index", extra_info.get("idx", extra_info.get("sample_index", "?")))
    task = _clip(_guess_task_text(extra_info), cap)
    sep = "=" * 72
    lines = [
        sep,
        f"[sql_two_turn_reward DEBUG] sample #{_reward_debug_state['n']}  index={idx!r}  "
        f"branch={result.get('reward_branch')!r}  early_stop={_truthy_early_stop(extra_info)}  "
        f"db_id={extra_info.get('db_id')!r}",
        sep,
        "--- 题干 / 任务 (extra_info 或 raw_prompt 用户轮，若无则仅看下方解码) ---",
        task or "(未在 extra_info 中找到题干字段；请看「模型解码」)",
        sep,
        "--- ground_truth (reward 原始) ---",
        _clip(_as_text(ground_truth), cap),
        sep,
        "--- gold_sql (解析后) ---",
        _clip(gold_sql or "", cap),
        sep,
        "--- sql_1 ---",
        _clip(sql_1, cap),
        sep,
        "--- feedback_text ---",
        _clip(feedback_text, cap),
        sep,
        "--- sql_2 ---",
        _clip(sql_2, cap),
        sep,
        "--- 模型解码 solution_str (整段 response，含 think/sql) ---",
        _clip(solution_str or "", cap),
        sep,
        "--- reward 分项 ---",
        f"  format_ok={result.get('format_ok')}  format_reward={result.get('format_reward')}",
        f"  exec_reward={result.get('exec_reward')}  accuracy_reward={result.get('accuracy_reward')}",
        f"  failure_penalty={result.get('failure_penalty')}  similarity_delta_reward={result.get('similarity_delta_reward')}",
        f"  exec_ok_sql_1={result.get('exec_ok_sql_1')}  ex_match_sql_1={result.get('ex_match_sql_1')}",
        f"  exec_ok_sql_2={result.get('exec_ok_sql_2')}  ex_match_sql_2={result.get('ex_match_sql_2')}",
        f"  first_correct_turn={result.get('first_correct_turn')}  trajectory_hop_positive={result.get('trajectory_hop_positive')}",
        f"  bigram_sim_sql_1_to_gold={result.get('bigram_sim_sql_1_to_gold')}  "
        f"bigram_sim_sql_2_to_gold={result.get('bigram_sim_sql_2_to_gold')}  delta={result.get('bigram_sim_delta')}",
        f"  max_score={result.get('max_score')}  **total score={result.get('score')}**",
        sep,
        "",
    ]
    print("\n".join(lines), flush=True)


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
    r2_exec_fail_penalty: float = -0.5,
    late_match_accuracy_weight: float | None = None,
    accuracy_turn_decay: float = 0.5,
    similarity_non_improve_penalty: float = -0.25,
    rot_error_penalty_per_item: float = -0.1,
    exec_recovery_reward: float = 0.5,
    **kwargs,
) -> dict[str, float | str | bool]:
    """Score a multi-turn SQL trajectory (``turns[]`` or legacy ``sql_1``/``sql_2``).

    首次执行命中 gold 的轮次 k（1-based）决定正确性分：第 1 轮用 ``accuracy_weight``，
    第 2 轮起用 ``late_match_accuracy_weight * accuracy_turn_decay ** (k-2)``（默认 decay=1
    时与两轮旧版一致）。全错时多轮轨迹用相邻轮对 gold 相似度的正增量之和刻画中间轮进步。
    """
    del data_source, kwargs

    extra_info = extra_info or {}
    t_sql = int(sql_exec_timeout_sec)
    gold_sql = _parse_gold_sql(ground_truth, extra_info)
    db_file = _resolve_db_path(extra_info)
    turns = _normalize_turns(extra_info)
    # 命名沿用旧版：sql_1=首轮 SQL；sql_2=末轮 SQL（``turns[-1]``），四轮时即第 4 轮，不是「固定第二轮」。
    sql_1 = (turns[0]["sql"] if turns else _as_text(extra_info.get("sql_1"))).strip()
    sql_2 = (turns[-1]["sql"] if len(turns) > 1 else _as_text(extra_info.get("sql_2"))).strip()
    has_sql2 = len(turns) > 1 and bool(sql_2)
    early_stop = _truthy_early_stop(extra_info)

    trajectory_sqls: list[str] = [(_as_text(t.get("sql")).strip()) for t in turns] if turns else []
    if not trajectory_sqls:
        if sql_1:
            trajectory_sqls.append(sql_1)
        if sql_2:
            trajectory_sqls.append(sql_2)

    max_score = float(format_weight) + float(exec_weight) + float(accuracy_weight)
    late_match_accuracy_weight = (
        float(accuracy_weight) if late_match_accuracy_weight is None else float(late_match_accuracy_weight)
    )
    turn_decay = float(accuracy_turn_decay)

    def _accuracy_for_first_hit_turn(k_1based: int) -> float:
        if k_1based <= 1:
            return float(accuracy_weight)
        return float(late_match_accuracy_weight) * (turn_decay ** (k_1based - 2))

    if early_stop or (not has_sql2):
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

    exec_reward = 0.0
    accuracy_reward = 0.0
    failure_penalty = 0.0
    similarity_delta_reward = 0.0
    bigram_sim_sql_1_to_gold = 0.0
    bigram_sim_sql_2_to_gold = 0.0
    bigram_sim_delta = 0.0
    ex_ok_sql_1 = False
    ex_ok_sql_2 = False
    exec_ok_sql_1 = False
    exec_ok_sql_2 = False
    branch = "unknown"
    first_correct_turn = 0
    trajectory_hop_positive = 0.0

    ex_match_per_turn = [_ex_match(s) for s in trajectory_sqls]
    exec_ok_per_turn = [_exec_ok(s) for s in trajectory_sqls]
    first_hit_idx = next((i for i, m in enumerate(ex_match_per_turn) if m), None)

    exec_ok_sql_1 = _exec_ok(sql_1)
    ex_ok_sql_1 = _ex_match(sql_1)
    if has_sql2:
        exec_ok_sql_2 = _exec_ok(sql_2)
        ex_ok_sql_2 = _ex_match(sql_2)

    sims_to_gold: list[float] = []
    if gold_sql:
        for s in trajectory_sqls:
            if s:
                sims_to_gold.append(_bigram_jaccard_similarity(s, gold_sql))
            else:
                sims_to_gold.append(0.0)
        trajectory_hop_positive = _trajectory_hop_positive_sum(sims_to_gold)
        if sql_1:
            bigram_sim_sql_1_to_gold = _bigram_jaccard_similarity(sql_1, gold_sql)
        if sql_2:
            bigram_sim_sql_2_to_gold = _bigram_jaccard_similarity(sql_2, gold_sql)
        elif sql_1:
            bigram_sim_sql_2_to_gold = bigram_sim_sql_1_to_gold
        bigram_sim_delta = bigram_sim_sql_2_to_gold - bigram_sim_sql_1_to_gold

    multi_turn = len(trajectory_sqls) > 1
    path_pos_bonus = (
        max(trajectory_hop_positive, max(0.0, bigram_sim_delta)) if multi_turn and len(sims_to_gold) > 1 else max(0.0, bigram_sim_delta)
    )
    path_pos_bonus = min(1.0, path_pos_bonus)
    first_turn = turns[0] if turns else None
    rot_error_penalty = float(rot_error_penalty_per_item) * float(_rot_error_severity(first_turn))

    if early_stop or ex_ok_sql_1:
        branch = "early_sql1_ex_match" if early_stop else "r1_ex_match_full_score"
        if exec_ok_sql_1:
            exec_reward = float(exec_weight)
        accuracy_reward = float(accuracy_weight)
        first_correct_turn = 1 if ex_ok_sql_1 else 0

    elif first_hit_idx is not None:
        k = first_hit_idx + 1
        first_correct_turn = k
        branch = f"first_correct_r{k}"
        if exec_ok_per_turn[first_hit_idx]:
            exec_reward = float(exec_weight)
        accuracy_reward = _accuracy_for_first_hit_turn(k)

    elif not has_sql2:
        if exec_ok_sql_1:
            branch = "r1_exec_wrong_no_r2"
            failure_penalty = float(r2_exec_fail_penalty)
        else:
            branch = "r1_nonexec_no_r2"
            failure_penalty = rot_error_penalty if rot_error_penalty != 0.0 else float(r2_exec_fail_penalty)

    elif exec_ok_sql_1:
        if not exec_ok_sql_2:
            branch = "r1_exec_wrong_r2_nonexec"
            failure_penalty = float(r2_exec_fail_penalty)
        else:
            branch = "r1_exec_wrong_r2_exec_wrong"
            if path_pos_bonus > 0:
                similarity_delta_reward = float(similarity_delta_weight) * path_pos_bonus
            else:
                failure_penalty = float(similarity_non_improve_penalty) + float(similarity_delta_weight) * bigram_sim_delta

    else:
        if exec_ok_sql_2:
            branch = "r1_nonexec_r2_exec_wrong"
            exec_reward = float(exec_recovery_reward)
            if path_pos_bonus > 0:
                similarity_delta_reward = float(similarity_delta_weight) * path_pos_bonus
        else:
            branch = "r1_nonexec_r2_nonexec"
            failure_penalty = rot_error_penalty if rot_error_penalty != 0.0 else float(r2_exec_fail_penalty)

    total = format_reward + exec_reward + accuracy_reward + failure_penalty + similarity_delta_reward

    pred_for_log = sql_2 if has_sql2 else sql_1

    result: dict[str, float | str | bool] = {
        "score": float(total),
        "format_reward": format_reward,
        "exec_reward": exec_reward,
        "accuracy_reward": accuracy_reward,
        "failure_penalty": failure_penalty,
        "similarity_delta_reward": similarity_delta_reward,
        "bigram_sim_sql_1_to_gold": bigram_sim_sql_1_to_gold,
        "bigram_sim_sql_2_to_gold": bigram_sim_sql_2_to_gold,
        "bigram_sim_delta": bigram_sim_delta,
        "reward_branch": branch,
        "max_score": max_score,
        "format_ok": fmt_ok,
        "exec_ok_sql_1": exec_ok_sql_1,
        "exec_ok_sql_2": exec_ok_sql_2,
        "ex_match_sql_1": ex_ok_sql_1,
        "ex_match_sql_2": ex_ok_sql_2,
        "turn_count": len(turns),
        "first_correct_turn": first_correct_turn,
        "trajectory_hop_positive": trajectory_hop_positive,
        "rot_error_count_turn1": _rot_error_severity(first_turn),
        "pred_sql": pred_for_log[:2000] if pred_for_log else "",
    }
    _maybe_print_reward_trace(
        extra_info=extra_info,
        ground_truth=ground_truth,
        solution_str=solution_str,
        gold_sql=gold_sql or "",
        sql_1=sql_1,
        sql_2=sql_2,
        feedback_text=_as_text(extra_info.get("feedback_text", "")),
        result=result,
    )
    return result
