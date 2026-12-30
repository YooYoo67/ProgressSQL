# Copyright 2025
# verl 自定义奖励：格式分（think + <sql>）+ 可执行分 + 执行结果与 gold 一致分（不含 multi-turn 改进）。
#
# 在训练配置中设置，例如：
#   reward:
#     custom_reward_function:
#       path: /path/to/ProgressSQL/SQLTrain/RLTrain/sql_rl_reward.py
#       name: compute_score
#       reward_kwargs:
#         format_weight: 0.1
#         exec_weight: 0.5
#         accuracy_weight: 1.0
#         sql_exec_timeout_sec: 10
#
# gold SQL：放在 parquet 的 ground_truth 字段（通常为纯 SQL 字符串；若为 JSON 可含 gold_sql 键）。
# extra_info 中需提供库路径，例如：
#   - db_path 或 db_file：SQLite 数据库文件绝对路径
#   或 db_id + db_root：将解析为 {db_root}/{db_id}/{db_id}.sqlite（若存在）

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import threading
from pathlib import Path

# 以便从本文件 import 同仓库 dataselect
_SQLTRAIN_ROOT = Path(__file__).resolve().parent.parent
if str(_SQLTRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SQLTRAIN_ROOT))

from dataselect.exec_match import execution_matches_gold
from dataselect.extract_sql import extract_sql_from_model_text

# 与 prompt 一致：<think>...</think>（尖括号 + think 拼成标签名）
_THINK_OPEN = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)
_SQL_BLOCK = re.compile(r"<sql>\s*(.*?)\s*</sql>", re.DOTALL | re.IGNORECASE)


def _has_think_sql_format(solution_str: str) -> bool:
    """含 think 开闭标签包裹的推理块，且含非空 ``<sql>...</sql>``。"""
    if not solution_str:
        return False
    if not _THINK_OPEN.search(solution_str) or not _THINK_CLOSE.search(solution_str):
        return False
    m = _SQL_BLOCK.search(solution_str)
    return bool(m and m.group(1).strip())


def _parse_gold_sql(ground_truth: str | None, extra_info: dict | None) -> str | None:
    """gold SQL 以数据集的 ``ground_truth`` 为主；仅在其为空时用 ``extra_info['gold_sql']`` 兜底。"""
    if ground_truth is not None:
        gt = ground_truth.strip()
        if gt.startswith("{"):
            try:
                obj = json.loads(ground_truth)
                if isinstance(obj, dict):
                    g = obj.get("gold_sql") or obj.get("query") or obj.get("SQL")
                    if g:
                        return str(g).strip()
            except json.JSONDecodeError:
                pass
        if gt:
            return gt
    if extra_info and extra_info.get("gold_sql"):
        return str(extra_info["gold_sql"]).strip() or None
    return None


def _resolve_db_path(extra_info: dict | None) -> str | None:
    if not extra_info:
        return None
    for k in ("db_path", "db_file", "database_path"):
        v = extra_info.get(k)
        if v and Path(v).is_file():
            return str(v)
    db_id = extra_info.get("db_id")
    root = extra_info.get("db_root") or extra_info.get("database_root")
    if db_id and root:
        root_path = Path(root)
        if not root_path.is_absolute():
            # Released parquet stores db_root relative to SQLDATA_ROOT.
            default_root = _SQLTRAIN_ROOT.parent / "data" / "sqldata"
            root_path = Path(os.environ.get("SQLDATA_ROOT") or default_root) / root_path
        base = root_path / str(db_id)
        for name in (f"{db_id}.sqlite", f"{db_id}.db", "database.sqlite"):
            p = base / name
            if p.is_file():
                return str(p)
    return None


def _pred_sql_executes(db_file: str, pred_sql: str, *, timeout_sec: int = 10) -> bool:
    """预测 SQL 能否在库上执行成功（不因与 gold 不一致而判失败）。

    与 ``exec_match.execution_matches_gold`` 一致：用 ``Timer`` + ``connection.interrupt()``，
    避免模型生成极端慢 SQL 时在 C 层长时间阻塞、拖死整条 reward 流水线。
    """
    if not pred_sql or not pred_sql.strip():
        return False
    if timeout_sec <= 0:
        conn = sqlite3.connect(db_file)
        cur = conn.cursor()
        try:
            conn.execute("BEGIN TRANSACTION;")
            cur.execute(pred_sql)
            cur.fetchall()
            conn.rollback()
            return True
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            return False
        finally:
            try:
                conn.close()
            except Exception:
                pass

    sec = max(1, int(round(timeout_sec)))
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()
    timer: threading.Timer | None = None
    try:
        timer = threading.Timer(float(sec), conn.interrupt)
        timer.daemon = True
        timer.start()
        conn.execute("BEGIN TRANSACTION;")
        cur.execute(pred_sql)
        cur.fetchall()
        conn.rollback()
        return True
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        return False
    finally:
        if timer is not None:
            timer.cancel()
        try:
            conn.close()
        except Exception:
            pass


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
    **kwargs,
) -> dict[str, float | str | bool]:
    """
    verl 约定接口：返回 dict 且含 ``score`` 作为标量奖励。

    - format_reward: 满足 think + <sql> 格式时 ``format_weight``，否则 0
    - exec_reward: 预测 SQL 可执行时 ``exec_weight``，否则 0
    - accuracy_reward: 执行结果与 gold 一致时 ``accuracy_weight``，否则 0

    ``score`` = 三者之和。未配置有效 db 路径时，exec/accuracy 均为 0。

    ``sql_exec_timeout_sec``：单条 pred / gold 在 SQLite 上的执行超时（秒），与 ``exec_match`` 默认一致。
    """
    del data_source, kwargs  # 保留签名兼容 verl

    extra_info = extra_info or {}
    t_sql = int(sql_exec_timeout_sec)
    fmt_ok = _has_think_sql_format(solution_str)
    format_reward = float(format_weight) if fmt_ok else 0.0

    pred_sql = extract_sql_from_model_text(solution_str)
    gold_sql = _parse_gold_sql(ground_truth, extra_info)
    db_file = _resolve_db_path(extra_info)

    exec_reward = 0.0
    accuracy_reward = 0.0
    exec_ok = False
    ex_ok = False

    if db_file and pred_sql:
        exec_ok = _pred_sql_executes(db_file, pred_sql, timeout_sec=t_sql)
        if exec_ok:
            exec_reward = float(exec_weight)
        if exec_ok and gold_sql:
            ex_ok = execution_matches_gold(db_file, pred_sql, gold_sql, timeout=t_sql)
            if ex_ok:
                accuracy_reward = float(accuracy_weight)

    total = format_reward + exec_reward + accuracy_reward

    return {
        "score": float(total),
        "format_reward": format_reward,
        "exec_reward": exec_reward,
        "accuracy_reward": accuracy_reward,
        "format_ok": fmt_ok,
        "exec_ok": exec_ok,
        "ex_match": ex_ok,
        "pred_sql": pred_sql[:2000] if pred_sql else "",
    }
