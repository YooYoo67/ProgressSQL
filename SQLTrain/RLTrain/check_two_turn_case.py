#!/usr/bin/env python3
"""
根据 parquet 原数据 + 两轮 SQL，判断「第二轮相对 gold 是否变好」。

与训练日志里 ``index=`` 对齐：RLHFDataset 把 ``row_dict["index"]`` 设为 ``extra_info["index"]``，
不是 parquet 行号。本脚本默认用 ``extra_info.index == 12319``（即日志里 bf71a16e 那条）。

用法：
  # 使用内嵌的该 case 近似 SQL（日志截断处补全，可能与真实 rollout 略有出入）
  python3 check_two_turn_case.py

  # 指定你从日志/调试里拷下来的完整 SQL
  python3 check_two_turn_case.py --sql1 'SELECT ...' --sql2 'SELECT ...'

  # 换 parquet / agent index
  python3 check_two_turn_case.py --parquet /path/to/file.parquet --agent-index 12319
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SQLTRAIN_ROOT = Path(__file__).resolve().parent.parent
_RL_DIR = Path(__file__).resolve().parent
for p in (_SQLTRAIN_ROOT, _RL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pyarrow.parquet as pq

from dataselect.exec_match import execution_matches_gold
from sql_rl_reward import _pred_sql_executes, _resolve_db_path

# 日志 rid=bf71a16e, index=12319：round2 预览为完整一句；round1 在日志里被截断，此处按常见补全（可 --sql1 覆盖）
DEFAULT_SQL1_CASE_12319 = """
SELECT p.project_name, COUNT(b.bug_id) AS bug_count
FROM projects p
JOIN modules m ON p.project_id = m.project_id
JOIN bug_reports b ON m.module_id = b.module_id
GROUP BY p.project_name
""".strip()

DEFAULT_SQL2_CASE_12319 = """
SELECT p.project_name, COUNT(b.bug_id) AS bug_count
FROM projects p
JOIN bug_reports b ON p.project_id = b.project_id
GROUP BY p.project_name
""".strip()


def find_row_by_agent_index(table, agent_index: int) -> int | None:
    """Return parquet row position where extra_info['index'] == agent_index."""
    col = table.column("extra_info")
    for i in range(table.num_rows):
        ei = col[i].as_py()
        if isinstance(ei, dict) and ei.get("index") == agent_index:
            return i
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Check two-turn SQL improvement vs gold on original DB.")
    ap.add_argument(
        "--parquet",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "progresssql_rl_train.parquet",
        help="RL 数据 parquet",
    )
    ap.add_argument("--agent-index", type=int, default=12319, help="与日志里 index= 一致（extra_info.index）")
    ap.add_argument("--sql1", type=str, default=None, help="第一轮 SQL；默认使用内嵌 case 12319 近似值")
    ap.add_argument("--sql2", type=str, default=None, help="第二轮 SQL；默认使用内嵌 case 12319 日志完整句")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--json", action="store_true", help="最后一行打印 JSON 摘要")
    args = ap.parse_args()

    if not args.parquet.is_file():
        print(f"ERROR: parquet not found: {args.parquet}", file=sys.stderr)
        return 1

    t = pq.read_table(args.parquet)
    pos = find_row_by_agent_index(t, args.agent_index)
    if pos is None:
        print(f"ERROR: no row with extra_info.index == {args.agent_index}", file=sys.stderr)
        return 1

    row = {name: t.column(name)[pos].as_py() for name in t.column_names}
    reward_model = row.get("reward_model") or {}
    gold = (reward_model.get("ground_truth") or "").strip()
    extra = dict(row.get("extra_info") or {})
    db_file = _resolve_db_path(extra)

    sql1 = (args.sql1 or DEFAULT_SQL1_CASE_12319).strip()
    sql2 = (args.sql2 or DEFAULT_SQL2_CASE_12319).strip()

    print("=== 元数据 ===")
    print(f"parquet_row_position: {pos}")
    print(f"extra_info.index (agent index): {extra.get('index')}")
    print(f"extra_info.global_index: {extra.get('global_index')}")
    print(f"data_source: {row.get('data_source')}")
    print(f"db_id: {extra.get('db_id')}")
    print(f"db_file: {db_file}")
    print()

    print("=== gold (reward_model.ground_truth) ===")
    print(gold)
    print()

    if not db_file or not Path(db_file).is_file():
        print("ERROR: 无法解析或找不到 sqlite 文件（检查 extra_info.db_root / db_id）", file=sys.stderr)
        return 1

    print("=== sql_1 ===")
    print(sql1)
    print()
    print("=== sql_2 ===")
    print(sql2)
    print()

    def run_one(label: str, sql: str) -> dict:
        ex_ok = _pred_sql_executes(db_file, sql, timeout_sec=args.timeout)
        ex_match = False
        if ex_ok and gold:
            ex_match = execution_matches_gold(db_file, sql, gold, timeout=args.timeout)
        return {"label": label, "exec_ok": ex_ok, "ex_match": ex_match}

    r1 = run_one("sql_1", sql1)
    r2 = run_one("sql_2", sql2)

    print("=== 执行结果 ===")
    print(f"sql_1 能跑通: {r1['exec_ok']}")
    print(f"sql_1 执行结果与 gold 一致 (ex_match): {r1['ex_match']}")
    print(f"sql_2 能跑通: {r2['exec_ok']}")
    print(f"sql_2 执行结果与 gold 一致 (ex_match): {r2['ex_match']}")
    print()

    # 与 compute_score 语义对齐的「是否变好」
    improved = (not r1["ex_match"]) and r2["ex_match"]
    regressed = r1["ex_match"] and (not r2["ex_match"])
    if improved:
        verdict = "变好：第一轮未对齐 gold，第二轮对齐（相对 gold 的执行一致性提升）。"
    elif regressed:
        verdict = "变差：第一轮对齐 gold，第二轮不再对齐。"
    elif r1["ex_match"] and r2["ex_match"]:
        verdict = "两轮都对齐 gold（无「从错到对」的增量，但都正确）。"
    else:
        verdict = "两轮都未与 gold 执行一致；若 sql_1 为内嵌默认，请用 --sql1/--sql2 传入日志里的完整 SQL 再判。"

    print("=== 结论（相对 gold 的执行一致性）===")
    print(verdict)

    if args.json:
        summary = {
            "parquet_row_position": pos,
            "agent_index": args.agent_index,
            "db_file": db_file,
            "sql_1": r1,
            "sql_2": r2,
            "improved_ex_match": improved,
            "regressed_ex_match": regressed,
            "verdict_zh": verdict,
        }
        print(json.dumps(summary, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
