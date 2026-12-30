"""评测用 chat messages。

- 预处理产物：优先 ``system_seq`` + ``user_seq``；仅 ``input_seq`` 时单条 user。
- 官方 JSON 兜底：与 ``preprocess/text2sql_prompt_templates`` 一致（与 process_dataset 同源）。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

_preprocess_dir = Path(__file__).resolve().parents[1] / "preprocess"
if str(_preprocess_dir) not in sys.path:
    sys.path.insert(0, str(_preprocess_dir))

from text2sql_prompt_templates import DEFAULT_DB_ENGINE, SYSTEM_PROMPT_TEMPLATE, USER_PROMPT_TEMPLATE


def chat_messages_for_item(item: dict, eval_target: Optional[str] = None) -> list[dict[str, str]]:
    """构造 ``apply_chat_template`` 所需的 messages 列表。"""
    s = (item.get("system_seq") or "").strip()
    u = (item.get("user_seq") or "").strip()
    if s and u:
        return [{"role": "system", "content": s}, {"role": "user", "content": u}]
    one = (item.get("input_seq") or "").strip()
    if one:
        return [{"role": "user", "content": one}]
    if eval_target is None:
        raise ValueError(
            "样本缺少 system_seq/user_seq 与 input_seq，且未提供 eval_target 无法从官方字段拼装"
        )
    return _messages_from_official_fields(item, eval_target)


def build_sql_prompt(item: dict, eval_target: str) -> list[dict[str, str]]:
    """供 ``benchmark_vllm`` 使用；``eval_target`` 为 ``bird`` 或 ``spider``。"""
    return chat_messages_for_item(item, eval_target=eval_target)


def _messages_from_official_fields(item: dict, eval_target: str) -> list[dict[str, str]]:
    et = eval_target.lower()
    if et not in ("bird", "spider"):
        raise ValueError("eval_target must be 'bird' or 'spider'")

    question = item.get("question", "")
    evidence = item.get("evidence", item.get("hint", ""))
    schema = item.get("schema", item.get("db_info", ""))

    if evidence and et == "bird":
        question_text = f"Question: {question}\nHint: {evidence}"
    else:
        question_text = f"Question: {question}"

    system_seq = SYSTEM_PROMPT_TEMPLATE.format(db_engine=DEFAULT_DB_ENGINE)
    user_seq = USER_PROMPT_TEMPLATE.format(db_details=schema, question=question_text)
    return [
        {"role": "system", "content": system_seq},
        {"role": "user", "content": user_seq},
    ]
