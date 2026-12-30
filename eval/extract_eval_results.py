#!/usr/bin/env python3
"""
从 eval/results 下各 run 目录汇总 BIRD / Spider 的 greedy 与 8-sample major voting 指标。
用法:
  python3 extract_eval_results.py
  python3 extract_eval_results.py --root /path/to/results --format csv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

# 默认扫描这些目录（相对 --root）；也可用 --dirs 覆盖
DEFAULT_DIR_NAMES = [
    "four_global_step_260_hf_dev_bird",
    "four_global_step_260_hf_dev_spider",
    "four_global_step_260_hf_test_spider",
    "four_global_step_280_hf_dev_bird",
    "four_global_step_280_hf_dev_spider",
    "four_global_step_280_hf_test_spider",
    "four_global_step_300_hf_dev_bird",
    "four_global_step_300_hf_dev_spider",
    "four_global_step_300_hf_test_spider",
    "four_global_step_319_hf_dev_bird",
    "four_global_step_319_hf_dev_spider",
    "four_global_step_319_hf_test_spider",
]

DIR_RE = re.compile(
    r"^(.+_global_step_(\d+)_hf)_(dev_bird|dev_spider|test_spider)$"
)

SPIDER_LEVELS = ("easy", "medium", "hard", "extra", "all")
BIRD_LEVELS = ("simple", "moderate", "challenging", "all")


def load_bird_accuracies(summary_path: Path) -> dict[str, float | None]:
    with summary_path.open(encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)
    out: dict[str, float | None] = {}
    by = data.get("by_difficulty") or {}
    per = by.get("per_level") or {}
    for k in ("simple", "moderate", "challenging"):
        block = per.get(k)
        out[k] = float(block["accuracy"]) if block and "accuracy" in block else None
    all_b = by.get("all") or {}
    out["all"] = float(all_b["accuracy"]) if all_b and "accuracy" in all_b else None
    return out


def parse_spider_exec_line(text: str) -> dict[str, float] | None:
    m = re.search(
        r"^execution\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$",
        text,
        re.MULTILINE,
    )
    if not m:
        return None
    vals = [float(m.group(i)) for i in range(1, 6)]
    return dict(zip(SPIDER_LEVELS, vals, strict=True))


def load_spider_txt(path: Path) -> dict[str, float] | None:
    if not path.is_file():
        return None
    raw = path.read_text(encoding="utf-8", errors="replace")
    return parse_spider_exec_line(raw)


def fmt_dec(x: float | None, digits: int = 6) -> str:
    if x is None:
        return "-"
    return f"{x:.{digits}f}"


TABLE_COLW = 12


def fmt_bird_row(label: str, acc: dict[str, float | None]) -> str:
    parts = [fmt_dec(acc.get(k)) for k in BIRD_LEVELS]
    return f"{label:16} " + "  ".join(f"{p:>{TABLE_COLW}}" for p in parts)


def fmt_spider_row(label: str, acc: dict[str, float] | None) -> str:
    if not acc:
        return f"{label:16} " + "  ".join(f"{'-':>{TABLE_COLW}}" for _ in SPIDER_LEVELS)
    parts = [fmt_dec(acc[k]) for k in SPIDER_LEVELS]
    return f"{label:16} " + "  ".join(f"{p:>{TABLE_COLW}}" for p in parts)


def discover_runs(root: Path, dir_names: list[str] | None) -> list[Path]:
    if dir_names:
        return [root / name for name in dir_names]
    runs = sorted(root.glob("*_global_step_*_hf_*"))
    return [p for p in runs if p.is_dir() and DIR_RE.match(p.name)]


def parse_run_dir(run_dir: Path) -> tuple[str | None, str | None, dict[str, Any]]:
    m = DIR_RE.match(run_dir.name)
    if not m:
        return None, None, {}
    prefix, step, kind = m.group(1), m.group(2), m.group(3)
    out: dict[str, Any] = {"run": run_dir.name, "step": int(step), "kind": kind}
    if kind == "dev_bird":
        g = run_dir / "greedy_search__eval_summary_greedy_search.json"
        v = run_dir / "sampling__eval_summary_major_voting.json"
        out["bird_greedy"] = load_bird_accuracies(g) if g.is_file() else None
        out["bird_vote8"] = load_bird_accuracies(v) if v.is_file() else None
    elif kind == "dev_spider":
        out["spider_exec_greedy"] = load_spider_txt(
            run_dir / "greedy_search__spider_eval_exec_greedy_search.txt"
        )
        out["spider_exec_vote8"] = load_spider_txt(
            run_dir / "sampling__spider_eval_exec_major_voting.txt"
        )
        out["spider_ts_greedy"] = load_spider_txt(
            run_dir / "greedy_search__spider_eval_testsuite_greedy_search.txt"
        )
        out["spider_ts_vote8"] = load_spider_txt(
            run_dir / "sampling__spider_eval_testsuite_major_voting.txt"
        )
    elif kind == "test_spider":
        out["spider_exec_greedy"] = load_spider_txt(
            run_dir / "greedy_search__spider_eval_exec_greedy_search.txt"
        )
        out["spider_exec_vote8"] = load_spider_txt(
            run_dir / "sampling__spider_eval_exec_major_voting.txt"
        )
        out["spider_ts_greedy"] = None
        out["spider_ts_vote8"] = None
    return prefix, step, out


def group_by_step(runs: list[Path]) -> dict[int, dict[str, dict[str, Any]]]:
    grouped: dict[int, dict[str, dict[str, Any]]] = {}
    for rd in runs:
        prefix, step_s, payload = parse_run_dir(rd)
        if step_s is None:
            continue
        step = int(step_s)
        grouped.setdefault(step, {})
        kind = payload.get("kind")
        if isinstance(kind, str):
            grouped[step][kind] = payload
    return grouped


def print_tables(grouped: dict[int, dict[str, dict[str, Any]]]) -> None:
    bird_hdr = (
        f"{'':16} "
        + "  ".join(
            f"{h:>{TABLE_COLW}}"
            for h in ("simple", "moderate", "challenging", "all")
        )
    )
    sp_hdr = (
        f"{'':16} "
        + "  ".join(f"{h:>{TABLE_COLW}}" for h in ("easy", "medium", "hard", "extra", "all"))
    )
    for step in sorted(grouped.keys()):
        g = grouped[step]
        print(f"\n{'=' * 72}\n global_step {step}\n{'=' * 72}")
        if "dev_bird" in g:
            b = g["dev_bird"]
            print("\n[BIRD dev] exec accuracy by difficulty")
            print(bird_hdr)
            bird_g = b.get("bird_greedy")
            bird_v = b.get("bird_vote8")
            if bird_g:
                print(fmt_bird_row("greedy", bird_g))
            if bird_v:
                print(fmt_bird_row("vote@8", bird_v))
        else:
            print("\n[BIRD dev] (目录缺失)")

        if "dev_spider" in g:
            s = g["dev_spider"]
            print("\n[Spider dev] exec accuracy")
            print(sp_hdr)
            print(fmt_spider_row("greedy", s.get("spider_exec_greedy")))
            print(fmt_spider_row("vote@8", s.get("spider_exec_vote8")))
            print("\n[Spider dev] Test-Suite accuracy")
            print(sp_hdr)
            print(fmt_spider_row("greedy", s.get("spider_ts_greedy")))
            print(fmt_spider_row("vote@8", s.get("spider_ts_vote8")))
        else:
            print("\n[Spider dev] (目录缺失)")

        if "test_spider" in g:
            t = g["test_spider"]
            print("\n[Spider test] exec accuracy（官方 test 通常无 TS 文本）")
            print(sp_hdr)
            print(fmt_spider_row("greedy", t.get("spider_exec_greedy")))
            print(fmt_spider_row("vote@8", t.get("spider_exec_vote8")))
        else:
            print("\n[Spider test] (目录缺失)")


def write_csv(
    grouped: dict[int, dict[str, dict[str, Any]]], out_path: Path
) -> None:
    rows: list[dict[str, Any]] = []
    for step in sorted(grouped.keys()):
        g = grouped[step]
        base = {"global_step": step}

        def add_bird(prefix: str, block: dict[str, Any] | None) -> None:
            if not block:
                return
            for lvl in ("simple", "moderate", "challenging", "all"):
                base[f"{prefix}_bird_{lvl}"] = block.get(lvl)

        if "dev_bird" in g:
            add_bird("greedy", g["dev_bird"].get("bird_greedy"))
            add_bird("vote8", g["dev_bird"].get("bird_vote8"))

        def add_spider(
            pfx: str, key_g: str, key_v: str, run_key: str, ts: bool
        ) -> None:
            sub = g.get(run_key)
            if not sub:
                return
            suffix = "ts" if ts else "exec"
            ge, ve = sub.get(key_g), sub.get(key_v)
            if ge:
                for lvl in SPIDER_LEVELS:
                    base[f"{pfx}_greedy_spider_{suffix}_{lvl}"] = ge.get(lvl)
            if ve:
                for lvl in SPIDER_LEVELS:
                    base[f"{pfx}_vote8_spider_{suffix}_{lvl}"] = ve.get(lvl)

        add_spider(
            "dev",
            "spider_exec_greedy",
            "spider_exec_vote8",
            "dev_spider",
            ts=False,
        )
        add_spider(
            "dev",
            "spider_ts_greedy",
            "spider_ts_vote8",
            "dev_spider",
            ts=True,
        )
        add_spider(
            "test",
            "spider_exec_greedy",
            "spider_exec_vote8",
            "test_spider",
            ts=False,
        )
        rows.append(base)

    if not rows:
        return
    fieldnames = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"已写入 CSV: {out_path}", file=sys.stderr)


def write_json(
    grouped: dict[int, dict[str, dict[str, Any]]], out_path: Path
) -> None:
    serializable = {
        str(step): grouped[step] for step in sorted(grouped.keys())
    }
    out_path.write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"已写入 JSON: {out_path}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description="汇总 BIRD / Spider eval 结果")
    ap.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="results 根目录",
    )
    ap.add_argument(
        "--dirs",
        nargs="*",
        default=None,
        help="只处理这些子目录名；默认使用脚本内建列表",
    )
    ap.add_argument(
        "--format",
        choices=("table", "csv", "json", "both"),
        default="table",
    )
    ap.add_argument(
        "--csv-out",
        type=Path,
        default=None,
        help="CSV 输出路径（默认 root/eval_summary_extracted.csv）",
    )
    ap.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="JSON 输出路径（默认 root/eval_summary_extracted.json）",
    )
    args = ap.parse_args()
    root: Path = args.root
    dir_names = args.dirs if args.dirs is not None else DEFAULT_DIR_NAMES
    runs = [root / n for n in dir_names]
    missing = [p for p in runs if not p.is_dir()]
    if missing:
        for p in missing:
            print(f"警告: 目录不存在，跳过: {p}", file=sys.stderr)

    grouped = group_by_step([p for p in runs if p.is_dir()])
    if args.format in ("table", "both"):
        print_tables(grouped)
    if args.format in ("csv", "both"):
        csv_path = args.csv_out or (root / "eval_summary_extracted.csv")
        write_csv(grouped, csv_path)
    if args.format == "json":
        json_path = args.json_out or (root / "eval_summary_extracted.json")
        write_json(grouped, json_path)


if __name__ == "__main__":
    main()
