"""在 SQLite 上比较预测 SQL 与 gold SQL 的执行结果是否一致（与 eval/evaluate_bird.compare_sql 逻辑一致）。

超时：用 ``threading.Timer`` 在到时后调用 ``connection.interrupt()``，可在 SQLite 虚拟机执行中
真正打断长查询。

说明：此前用 ``SIGALRM`` 在 ``cursor.execute()`` 处于 C 扩展内时往往**无法及时打断**（信号要等
C 返回后才进 Python 处理），极端 SQL 会卡数分钟，看起来像「超时失效」。
"""

from __future__ import annotations

import sqlite3
import threading


def _compare_once(conn: sqlite3.Connection, pred_sql: str, gold_sql: str) -> bool:
    cursor = conn.cursor()
    try:
        conn.execute("BEGIN TRANSACTION;")
        cursor.execute(pred_sql)
        predicted_res = cursor.fetchall()
        cursor.execute(gold_sql)
        ground_truth_res = cursor.fetchall()
        ok = set(predicted_res) == set(ground_truth_res)
        conn.rollback()
        return ok
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        return False


def execution_matches_gold(db_file: str, pred_sql: str, gold_sql: str, timeout: int = 10) -> bool:
    if not pred_sql or not pred_sql.strip() or not gold_sql or not gold_sql.strip():
        return False
    if timeout <= 0:
        conn = sqlite3.connect(db_file)
        try:
            return _compare_once(conn, pred_sql, gold_sql)
        finally:
            conn.close()

    sec = max(1, int(round(timeout)))
    conn = sqlite3.connect(db_file)
    timer: threading.Timer | None = None
    try:
        timer = threading.Timer(sec, conn.interrupt)
        timer.daemon = True
        timer.start()
        return _compare_once(conn, pred_sql, gold_sql)
    except Exception:
        return False
    finally:
        if timer is not None:
            timer.cancel()
        try:
            conn.close()
        except Exception:
            pass
