# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Text2SQL multi-round agent loop (registered name ``text2sql_two_turn`` for backward compatibility).

Round 1: NL (from dataset ``raw_prompt``) -> model -> SQL_1.
Later rounds: append assistant(SQL_k) + user(ROT feedback) -> model -> SQL_{k+1}.
Max rounds: ``actor_rollout_ref.rollout.agent.max_sql_rounds`` (config default 2; set to 4 for four SQL rounds).

If ``dataselect`` + ``sql_rl_reward`` are importable (SQLTrain/RLTrain on ``PYTHONPATH``), and SQL_1
executes with the same result as gold, skip ROT and later rounds (sets ``sql_1_ex_match_early_stop``).
If a later round's SQL matches gold, rollout stops early without further ROT/generate.

Feedback is computed from the last SQL vs ground-truth (``extract_sql`` prefers ``<sql>...</sql>``,
then fenced code blocks). Tokens in the feedback segment use response_mask=0.

Debug prints (stdout, flushed) when env ``TEXT2SQL_TWO_TURN_DEBUG`` is ``1``/``true``/``yes``/``on``:

- ``TEXT2SQL_TWO_TURN_DEBUG_MAX``: max debug *lines* per worker (default ``64``); ``0`` = unlimited.
- ``TEXT2SQL_TWO_TURN_DEBUG_VERBOSE=1``: full-length SQL / feedback / decoded text (multi-line blocks).
- ``TEXT2SQL_TWO_TURN_DEBUG_CHARS``: when not verbose, max chars per inline preview (default ``160``).
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.utils.profiler import simple_timer
from verl.workers.rollout.replica import TokenOutput

try:
    import httpx
except ImportError:  # pragma: no cover - optional dependency for ROT service
    httpx = None  # type: ignore[misc, assignment]

try:
    from dataselect.exec_match import execution_matches_gold
    from sql_rl_reward import _parse_gold_sql, _pred_sql_executes, _resolve_db_path

    _EARLY_EX_MATCH_AVAILABLE = True
except ImportError:  # SQLTrain / RLTrain 未在 PYTHONPATH 时不做首轮提前结束
    execution_matches_gold = None  # type: ignore[misc, assignment]
    _EARLY_EX_MATCH_AVAILABLE = False

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_two_turn_debug_state: dict[str, int] = {"n": 0}
_two_turn_debug_announced: dict[str, bool] = {"done": False}


def _two_turn_debug_enabled() -> bool:
    return os.environ.get("TEXT2SQL_TWO_TURN_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")


def _two_turn_debug_verbose() -> bool:
    return os.environ.get("TEXT2SQL_TWO_TURN_DEBUG_VERBOSE", "").strip().lower() in ("1", "true", "yes", "on")


def _two_turn_debug_inline_limit() -> int:
    raw = os.environ.get("TEXT2SQL_TWO_TURN_DEBUG_CHARS", "160").strip().lower()
    if raw in ("0", "full", "-1", "none"):
        return 10**9
    try:
        return max(16, int(raw))
    except ValueError:
        return 160


def _two_turn_debug_print(msg: str) -> None:
    if not _two_turn_debug_enabled():
        return
    max_n = int(os.environ.get("TEXT2SQL_TWO_TURN_DEBUG_MAX", "64"))
    if max_n > 0 and _two_turn_debug_state["n"] >= max_n:
        return
    if not _two_turn_debug_announced["done"]:
        _two_turn_debug_announced["done"] = True
        logger.warning(
            "TEXT2SQL_TWO_TURN_DEBUG is on (env=%r verbose=%s); printing two-turn trace.",
            os.environ.get("TEXT2SQL_TWO_TURN_DEBUG"),
            _two_turn_debug_verbose(),
        )
    _two_turn_debug_state["n"] += 1
    print(msg, flush=True)
    logger.warning("%s", msg)


def _two_turn_debug_block(title: str, body: str) -> None:
    """Multi-line block (verbose test); still counts as one debug line for MAX cap."""
    if not _two_turn_debug_enabled() or not _two_turn_debug_verbose():
        return
    max_n = int(os.environ.get("TEXT2SQL_TWO_TURN_DEBUG_MAX", "64"))
    if max_n > 0 and _two_turn_debug_state["n"] >= max_n:
        return
    if not _two_turn_debug_announced["done"]:
        _two_turn_debug_announced["done"] = True
        logger.warning(
            "TEXT2SQL_TWO_TURN_DEBUG is on (env=%r verbose=%s); printing two-turn trace.",
            os.environ.get("TEXT2SQL_TWO_TURN_DEBUG"),
            True,
        )
    _two_turn_debug_state["n"] += 1
    sep = "=" * 72
    body_stripped = (body or "").rstrip()
    print(f"{sep}\n{title}\n{sep}\n{body_stripped}\n{sep}\n", flush=True)
    logger.warning("%s", f"{title} | {body_stripped[:4000]}")


def _two_turn_preview(s: str, n: int | None = None) -> str:
    if _two_turn_debug_verbose():
        t = (s or "").strip()
        cap_s = os.environ.get("TEXT2SQL_TWO_TURN_DEBUG_VERBOSE_CAP", "0").strip().lower()
        if cap_s in ("", "0", "full", "none", "-1"):
            return t
        try:
            lim = int(cap_s)
            return t if len(t) <= lim else t[:lim] + f"\n... [{len(t) - lim} chars omitted]"
        except ValueError:
            return t
    lim = n if n is not None else _two_turn_debug_inline_limit()
    t = (s or "").replace("\n", " ").strip()
    return t[:lim] + ("..." if len(t) > lim else "")


def extract_sql(text: str) -> str:
    """Extract SQL for ROT / feedback. Prefer ``<sql>...</sql>``; then fenced ```sql```; else stripped text."""
    text = text.strip()
    # Multiple <sql> blocks: keep the last (final answer), same convention as dataselect.extract_sql for ```sql```.
    sql_tags = re.findall(r"<sql>\s*(.*?)\s*</sql>", text, flags=re.DOTALL | re.IGNORECASE)
    if sql_tags:
        return sql_tags[-1].strip()
    block = re.search(r"```(?:sql)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if block:
        return block.group(1).strip()
    return text


def _normalize_gt_rot_cache(extra_info: dict[str, Any]) -> str | None:
    """
    Optional ``gold_rot`` JSON for the Java service (``GoldRotCache``).

    **Default:** omit ``gold_rot`` in the HTTP body; the Java ROT service parses ``gold_sql`` and builds
    the gold structure itself (see ``RotFeedbackService``).

    Set ``extra_info['gt_rot_cache']`` only if you want to pass a precomputed profile (e.g. to avoid
    re-parsing gold on the server). Otherwise leave it unset—no Python/sqlglot extraction.
    """
    raw = extra_info.get("gt_rot_cache")
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw if raw.strip() else None
    if isinstance(raw, dict):
        for key in ("rot", "rot_str", "gold_rot", "text"):
            v = raw.get(key)
            if isinstance(v, str) and v.strip():
                return v
        return json.dumps(raw, ensure_ascii=False)
    return None


def build_feedback(sql_1: str, ground_truth_sql: str, extra_info: dict[str, Any]) -> str:
    """
    Synchronous fallback when ROT HTTP is disabled or ``httpx`` is unavailable.

    Prefer :func:`build_feedback_async` in training.
    """
    _ = extra_info
    same = sql_1.strip().rstrip(";") == ground_truth_sql.strip().rstrip(";")
    if same:
        return (
            "Feedback: your SQL matches the reference structure for this exercise. "
            "Refine formatting if needed and output the final SQL only."
        )
    return (
        "Feedback: the previous SQL does not match the expected solution class for this question. "
        "Check JOIN / WHERE / GROUP BY. Output a corrected SQL only."
    )


def _fallback_feedback_payload(sql_1: str, ground_truth_sql: str, extra_info: dict[str, Any]) -> dict[str, Any]:
    return {
        "feedback": build_feedback(sql_1, ground_truth_sql, extra_info),
        "parse_ok": None,
        "errors": [],
        "hint": "",
        "similarity": None,
        "tier": None,
    }


async def build_feedback_async(
    sql_1: str,
    ground_truth_sql: str,
    extra_info: dict[str, Any],
    *,
    client: "httpx.AsyncClient",
) -> dict[str, Any]:
    """
    Build round-2 user feedback via your Java ROT service (async).

    **extra_info fields (optional)**

    - ``rot_service_url``: base URL, default ``http://127.0.0.1:8080`` or env ``ROT_SERVICE_URL``.
    - ``rot_feedback_path``: HTTP path, default ``/v1/feedback``.
    - ``gt_rot_cache``: optional; if set, sent as ``gold_rot`` JSON. If unset, **Java** parses ``gold_sql``
      and derives the gold profile—no ROT extraction in Python.
    - ``db_id`` / ``schema_id``: forwarded as JSON for schema-aware validation.

    **Server contract (skeleton)**

    POST ``{rot_service_url}{rot_feedback_path}`` with JSON body::

        {
          "pred_sql": "<sql_1>",
          "gold_sql": "<ground_truth_sql>",
          "gold_rot": "<optional; only if gt_rot_cache in extra_info>",
          "db_id": "...",
          "schema_id": "..."
        }

    Expected JSON response::

        { "feedback": "Feedback: ...", "parse_ok": true }

    Or::

        { "errors": ["JOIN_ERROR", ...], "hint": "..." }

    Adapt keys to your Java API; keep **no GT SQL** in ``feedback`` unless intended.
    """
    base = (
        extra_info.get("rot_service_url")
        or os.environ.get("ROT_SERVICE_URL")
        or "http://127.0.0.1:8080"
    ).rstrip("/")
    path = extra_info.get("rot_feedback_path", "/v1/feedback")
    if not path.startswith("/"):
        path = "/" + path
    url = f"{base}{path}"

    gold_rot = _normalize_gt_rot_cache(extra_info)
    payload: dict[str, Any] = {
        "pred_sql": sql_1,
        "gold_sql": ground_truth_sql,
        "gold_rot": gold_rot,
        "db_id": extra_info.get("db_id"),
        "schema_id": extra_info.get("schema_id"),
    }
    # Drop Nones so Java side can omit optional fields
    payload = {k: v for k, v in payload.items() if v is not None}

    resp = await client.post(url, json=payload)
    resp.raise_for_status()
    data = resp.json()

    if isinstance(data, dict):
        feedback = str(data.get("feedback") or "").strip()
        errors = data.get("errors") or []
        if not isinstance(errors, list):
            errors = [str(errors)]
        payload = {
            "feedback": feedback,
            "parse_ok": data.get("parse_ok"),
            "errors": [str(e) for e in errors],
            "hint": str(data.get("hint") or "").strip(),
            "similarity": data.get("similarity"),
            "tier": data.get("tier"),
        }
        if payload["feedback"]:
            return payload

    errors = data.get("errors") if isinstance(data, dict) else None
    hint = (data.get("hint") if isinstance(data, dict) else None) or ""
    if errors:
        return {
            "feedback": (
                f"Feedback: structural issues detected: {', '.join(str(e) for e in errors)}. "
                f"{hint} Output one corrected SQL only."
            ),
            "parse_ok": data.get("parse_ok") if isinstance(data, dict) else None,
            "errors": [str(e) for e in errors],
            "hint": str(hint).strip(),
            "similarity": data.get("similarity") if isinstance(data, dict) else None,
            "tier": data.get("tier") if isinstance(data, dict) else None,
        }
    if hint:
        return {
            "feedback": f"Feedback: {hint} Output one corrected SQL only.",
            "parse_ok": data.get("parse_ok") if isinstance(data, dict) else None,
            "errors": [],
            "hint": str(hint).strip(),
            "similarity": data.get("similarity") if isinstance(data, dict) else None,
            "tier": data.get("tier") if isinstance(data, dict) else None,
        }

    parse_ok = data.get("parse_ok") if isinstance(data, dict) else True
    if parse_ok is False:
        return {
            "feedback": (
                "Feedback: your SQL could not be parsed or validated against the schema. "
                "Fix syntax and identifiers, then output one SQL only."
            ),
            "parse_ok": False,
            "errors": [],
            "hint": str(data.get("hint") or "").strip() if isinstance(data, dict) else "",
            "similarity": data.get("similarity") if isinstance(data, dict) else None,
            "tier": data.get("tier") if isinstance(data, dict) else None,
        }

    return _fallback_feedback_payload(sql_1, ground_truth_sql, extra_info)


async def _resolve_feedback_text(
    sql_1: str,
    ground_truth_sql: str,
    extra_info: dict[str, Any],
) -> dict[str, Any]:
    """Use async ROT service when enabled; otherwise sync heuristic."""
    use_http = extra_info.get("use_rot_service", True)
    if not use_http:
        return _fallback_feedback_payload(sql_1, ground_truth_sql, extra_info)
    if httpx is None:
        logger.warning("httpx not installed; `pip install httpx` for ROT feedback. Falling back to local heuristic.")
        return _fallback_feedback_payload(sql_1, ground_truth_sql, extra_info)

    timeout_s = float(extra_info.get("rot_http_timeout_sec", 30.0))
    timeout = httpx.Timeout(timeout_s)
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=8)
    # Do not use HTTP(S)_PROXY for ROT: Squid would try 127.0.0.1 on the proxy host and fail (ERR_CONNECT_FAIL).
    async with httpx.AsyncClient(timeout=timeout, limits=limits, trust_env=False) as client:
        try:
            return await build_feedback_async(sql_1, str(ground_truth_sql), extra_info, client=client)
        except httpx.HTTPError as e:
            logger.warning("ROT service request failed: %s; using local fallback.", e)
            return _fallback_feedback_payload(sql_1, ground_truth_sql, extra_info)
        except (KeyError, TypeError, ValueError) as e:
            logger.warning("ROT service response malformed: %s; using local fallback.", e)
            return _fallback_feedback_payload(sql_1, ground_truth_sql, extra_info)


@register("text2sql_two_turn")
class Text2SqlTwoTurnLoop(AgentLoopBase):
    """Text2SQL rollout: NL -> SQL rounds with ROT feedback between rounds (see ``agent.max_sql_rounds``)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length

    def _max_sql_rounds(self) -> int:
        raw = getattr(self.rollout_config.agent, "max_sql_rounds", 2)
        try:
            n = int(raw)
        except (TypeError, ValueError):
            n = 2
        return max(1, min(n, 8))

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        messages = list(kwargs["raw_prompt"])
        reward_model = kwargs.get("reward_model") or {}
        ground_truth_sql = reward_model.get("ground_truth", "")
        extra_info = dict(kwargs.get("extra_info") or {})

        multi_modal_data = await self.process_vision_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")

        metrics: dict[str, Any] = {}
        request_id = uuid4().hex
        sample_index = kwargs.get("index", "?")

        if _two_turn_debug_enabled() and _two_turn_debug_verbose():
            try:
                _two_turn_debug_block(
                    "raw_prompt (messages JSON)",
                    json.dumps(messages, ensure_ascii=False, indent=2, default=str),
                )
            except Exception:
                _two_turn_debug_block("raw_prompt (messages repr)", repr(messages))
        if ground_truth_sql and _two_turn_debug_verbose():
            _two_turn_debug_block("reward_model.ground_truth (raw)", str(ground_truth_sql))
        if extra_info and _two_turn_debug_verbose():
            try:
                _two_turn_debug_block(
                    "extra_info (JSON)",
                    json.dumps(extra_info, ensure_ascii=False, indent=2, default=str),
                )
            except Exception:
                _two_turn_debug_block("extra_info (repr)", repr(extra_info))

        max_sql_rounds = self._max_sql_rounds()
        _two_turn_debug_print(
            f"[text2sql_two_turn DEBUG] rid={request_id[:8]} index={sample_index} max_sql_rounds={max_sql_rounds}"
        )

        prompt_ids = await self.apply_chat_template(
            messages,
            images=images,
            videos=videos,
        )
        full_ids: list[int] = list(prompt_ids)
        response_mask: list[int] = []
        response_logprobs: list[float] = []
        budget = self.response_length
        turns: list[dict[str, Any]] = []
        last_token_out: TokenOutput | None = None
        first_feedback_text = ""

        gold_sql_stored = ""
        db_file_stored = ""
        t_exec = int(extra_info.get("sql_exec_timeout_sec", 30))
        if _EARLY_EX_MATCH_AVAILABLE and ground_truth_sql:
            gold_sql_stored = _parse_gold_sql(str(ground_truth_sql), extra_info) or ""
            db_path = _resolve_db_path(extra_info)
            db_file_stored = db_path if db_path else ""
            _two_turn_debug_block("Gold SQL (parsed for ex_match checks)", gold_sql_stored)
            _two_turn_debug_print(
                f"[text2sql_two_turn DEBUG] rid={request_id[:8]} index={sample_index} "
                f"ex_match_check db_file={db_file_stored!r} gold_sql_len={len(gold_sql_stored)} t_exec={t_exec}"
            )

        def _sql_execution_matches_gold(sql: str) -> bool:
            if not _EARLY_EX_MATCH_AVAILABLE or not gold_sql_stored or not sql.strip() or not db_file_stored:
                return False
            try:
                return _pred_sql_executes(db_file_stored, sql, timeout_sec=t_exec) and execution_matches_gold(
                    db_file_stored, sql, gold_sql_stored, timeout=t_exec
                )
            except Exception as e:  # pragma: no cover
                logger.warning("sql ex_match check failed: %s", e)
                return False

        for round_idx in range(max_sql_rounds):
            rem = budget - len(response_mask)
            if rem <= 0:
                logger.warning(
                    "No response budget before SQL round %s/%s; stopping with %s turn(s).",
                    round_idx + 1,
                    max_sql_rounds,
                    len(turns),
                )
                _two_turn_debug_print(
                    f"[text2sql_two_turn DEBUG] rid={request_id[:8]} index={sample_index} "
                    f"STOP reason=no_budget_before_round rem={rem} completed_sql_rounds={len(turns)}"
                )
                if not turns or last_token_out is None:
                    raise RuntimeError(
                        "response_length exhausted before any SQL generation; increase actor_rollout_ref.rollout.response_length."
                    )
                sql_a = turns[0]["sql"]
                sql_b = turns[-1]["sql"]
                return self._pack_output(
                    full_ids,
                    response_mask,
                    response_logprobs,
                    multi_modal_data,
                    metrics,
                    last_token_out,
                    sql_a,
                    sql_b,
                    first_feedback_text,
                    turns,
                    sql_1_ex_match_early_stop=False,
                )

            with simple_timer("generate_sequences", metrics):
                out: TokenOutput = await self.server_manager.generate(
                    request_id=request_id,
                    prompt_ids=full_ids,
                    sampling_params=sampling_params,
                    image_data=images,
                    video_data=videos,
                )
            last_token_out = out
            if metrics.get("num_preempted") is None:
                metrics["num_preempted"] = out.num_preempted if out.num_preempted is not None else -1

            gen = list(out.token_ids)
            if len(gen) > rem:
                gen = gen[:rem]
            full_ids.extend(gen)
            response_mask.extend([1] * len(gen))
            if out.log_probs:
                response_logprobs.extend(out.log_probs[: len(gen)])

            sql_raw_text = await self.loop.run_in_executor(
                None,
                lambda g=gen: self.tokenizer.decode(g, skip_special_tokens=True),
            )
            sql = extract_sql(sql_raw_text)
            turn: dict[str, Any] = {
                "turn_index": round_idx + 1,
                "sql": sql,
                "feedback_text": "",
                "rot_parse_ok": None,
                "rot_errors": [],
                "rot_error_count": 0,
                "rot_hint": "",
                "rot_similarity": None,
                "rot_tier": None,
            }
            turns.append(turn)

            _two_turn_debug_print(
                f"[text2sql_two_turn DEBUG] rid={request_id[:8]} index={sample_index} "
                f"round{round_idx + 1}_done gen_tokens={len(gen)} budget={budget} "
                f"sql_preview={_two_turn_preview(sql)!r}"
            )
            _two_turn_debug_block(f"Round{round_idx + 1} decoded (raw model output)", sql_raw_text)
            _two_turn_debug_block(f"Round{round_idx + 1} extracted SQL (after extract_sql)", sql)

            if _sql_execution_matches_gold(sql):
                early = round_idx == 0
                _two_turn_debug_print(
                    f"[text2sql_two_turn DEBUG] rid={request_id[:8]} index={sample_index} "
                    f"early_exit_ex_match round={round_idx + 1} sql_1_ex_match_early_stop={early}"
                )
                sql_a = turns[0]["sql"]
                sql_b = turns[-1]["sql"]
                return self._pack_output(
                    full_ids,
                    response_mask,
                    response_logprobs,
                    multi_modal_data,
                    metrics,
                    out,
                    sql_a,
                    sql_b,
                    first_feedback_text,
                    turns,
                    sql_1_ex_match_early_stop=early,
                )

            if round_idx >= max_sql_rounds - 1:
                break

            feedback_payload = await _resolve_feedback_text(sql, str(ground_truth_sql), extra_info)
            feedback_text = str(feedback_payload.get("feedback") or "")
            turn["feedback_text"] = feedback_text
            turn["rot_parse_ok"] = feedback_payload.get("parse_ok")
            errs = feedback_payload.get("errors") or []
            turn["rot_errors"] = errs
            turn["rot_error_count"] = len(errs)
            turn["rot_hint"] = feedback_payload.get("hint") or ""
            turn["rot_similarity"] = feedback_payload.get("similarity")
            turn["rot_tier"] = feedback_payload.get("tier")
            if round_idx == 0:
                first_feedback_text = feedback_text

            _two_turn_debug_print(
                f"[text2sql_two_turn DEBUG] rid={request_id[:8]} index={sample_index} "
                f"feedback_after_round{round_idx + 1} chars={len(feedback_text)} preview={_two_turn_preview(feedback_text)!r}"
            )
            _two_turn_debug_block(f"Feedback (user message before round {round_idx + 2})", feedback_text)

            add_messages = [
                {"role": "assistant", "content": sql_raw_text},
                {"role": "user", "content": feedback_text},
            ]
            feedback_ids: list[int] = await self.apply_chat_template(
                add_messages,
                images=None,
                videos=None,
                remove_system_prompt=True,
            )
            rem_fb = budget - len(response_mask)
            if rem_fb <= 0:
                logger.warning(
                    "No budget for feedback after SQL round %s/%s; stopping.", round_idx + 1, max_sql_rounds
                )
                _two_turn_debug_print(
                    f"[text2sql_two_turn DEBUG] rid={request_id[:8]} index={sample_index} "
                    f"SKIP_further_rounds reason=no_budget_after_sql rem_fb={rem_fb}"
                )
                return self._pack_output(
                    full_ids,
                    response_mask,
                    response_logprobs,
                    multi_modal_data,
                    metrics,
                    last_token_out,
                    turns[0]["sql"],
                    turns[-1]["sql"],
                    first_feedback_text,
                    turns,
                    sql_1_ex_match_early_stop=False,
                )

            if len(feedback_ids) > rem_fb:
                feedback_ids = feedback_ids[:rem_fb]
            full_ids.extend(feedback_ids)
            response_mask.extend([0] * len(feedback_ids))
            if response_logprobs:
                response_logprobs.extend([0.0] * len(feedback_ids))

        if last_token_out is None or not turns:
            raise RuntimeError("text2sql_two_turn finished without any generation; check max_sql_rounds and budget.")
        sql_1 = turns[0]["sql"]
        sql_2 = turns[-1]["sql"]
        n1 = sum(1 for x in response_mask if x == 1)
        n0 = sum(1 for x in response_mask if x == 0)
        _two_turn_debug_print(
            f"[text2sql_two_turn DEBUG] rid={request_id[:8]} index={sample_index} "
            f"trajectory_done sql_rounds={len(turns)} response_mask_1s={n1} mask0s={n0}"
        )
        return self._pack_output(
            full_ids,
            response_mask,
            response_logprobs,
            multi_modal_data,
            metrics,
            last_token_out,
            sql_1,
            sql_2,
            first_feedback_text,
            turns,
            sql_1_ex_match_early_stop=False,
        )

    def _pack_output(
        self,
        full_ids: list[int],
        response_mask: list[int],
        response_logprobs: list[float],
        multi_modal_data: dict,
        metrics: dict[str, Any],
        token_out: TokenOutput,
        sql_1: str,
        sql_2: str,
        feedback_text: str,
        turns: list[dict[str, Any]] | None = None,
        *,
        sql_1_ex_match_early_stop: bool = False,
    ) -> AgentLoopOutput:
        """Split [initial prompt | response segment] like ToolAgentLoop."""
        response_ids = full_ids[-len(response_mask) :]
        prompt_ids = full_ids[: len(full_ids) - len(response_mask)]

        extra = dict(token_out.extra_fields) if token_out.extra_fields else {}
        extra.update(
            {
                "sql_1": sql_1,
                "sql_2": sql_2,
                "feedback_text": feedback_text,
                "turns": turns or [],
                # 必须每个样本都带此键，否则 _postprocess 里 all_keys 不含它时整 chunk 不会建列，
                # 与其它 worker / concat 后的 batch 维不一致（如 168 vs 192）。
                "sql_1_ex_match_early_stop": bool(sql_1_ex_match_early_stop),
                "turn_scores": [],
                "tool_rewards": [],
            }
        )

        # MoE routed experts: multiple ``generate`` calls — merge not implemented; ``extra_fields`` from last call.
        turn_list = turns or []
        num_turns = max(2, 2 * len(turn_list))
        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids[: self.response_length],
            response_mask=response_mask[: self.response_length],
            response_logprobs=response_logprobs[: self.response_length] if response_logprobs else None,
            routed_experts=None,
            multi_modal_data=multi_modal_data,
            num_turns=num_turns,
            metrics=metrics,
            extra_fields=extra,
        )
