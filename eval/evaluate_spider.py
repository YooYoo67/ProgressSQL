"""Spider 执行 / test-suite 评测：读 infer 生成的 pred JSON；题干侧 system/user 由 infer/prompt 处理。"""
import json
import argparse
import os
import random
import re
from evaluate_bird import major_voting, mark_invalid_sqls
import tempfile
import subprocess

random.seed(42)

def parse_option():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', type = str, default = "predict_dev.json")
    parser.add_argument('--gold', type = str, default = "./data/spider/dev_gold.sql")
    parser.add_argument('--db_path', type = str, default = "./data/spider/databases")
    parser.add_argument('--ts_db_path', type = str, default = "")
    parser.add_argument('--mode', type = str, default = "greedy_search")

    opt = parser.parse_args()

    return opt

def format_sql(sql):
    sql = sql.strip()
    # remove multi-line comments /* ... */
    sql = re.sub(r'/\*.*?\*/', '', sql, flags=re.DOTALL)
    
    # remove single-line comments --
    sql = re.sub(r'--.*$', '', sql, flags=re.MULTILINE)

    sql = sql.replace("\n", " ").replace("\t", " ")
    sql = sql.strip()
    
    if sql == "":
        sql = "Error SQL"

    return sql


def _parse_exec_accuracy_from_stdout(stdout):
    """
    从 test_suite_sql_eval/evaluation.py 的 stdout 解析 execution accuracy。
    优先取「execution」汇总行的最后一个浮点数（对应 all / joint_all 列）；
    否则取全文最后一个形如 x.xx 的数。
    """
    if not stdout or not stdout.strip():
        return None
    text = stdout.strip()
    for line in text.splitlines():
        s = line.strip()
        if s.lower().startswith("execution"):
            floats = re.findall(r"\d+\.\d+", s)
            if floats:
                return float(floats[-1])
    matches = re.findall(r"\d+\.\d+", text)
    if matches:
        return float(matches[-1])
    return None


def _write_spider_eval_log(gold_file, pred_file, mode, kind, stdout, stderr):
    """将 evaluation.py 的 stdout/stderr 落到 pred 同目录，避免长日志里找不到。kind: exec | testsuite"""
    base, _ = os.path.splitext(pred_file)
    if not base:
        base = pred_file
    path = f"{base}_spider_eval_{kind}_{mode}.txt"
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"gold={gold_file!s}\nmode={mode}\nkind={kind}\n\n")
        if stderr:
            f.write("=== stderr ===\n")
            f.write(stderr)
            f.write("\n\n")
        f.write("=== stdout ===\n")
        f.write(stdout or "")
    print(f"[evaluate_spider] 评测原文已写入: {os.path.abspath(path)}", flush=True)


def run_spider_eval(gold_file, pred_file, db_path, ts_db_path, mode, save_pred_sqls):
    assert mode in ["greedy_search", "major_voting"]
    gold_sqls = [line.split("\t")[0].strip() for line in open(gold_file).readlines()]
    db_ids = [line.split("\t")[1].strip() for line in open(gold_file).readlines()]
    pred = json.load(open(pred_file))
    pred_sql_key = "pred_sqls"
    # pred_sql_key = "responses"

    pred_sqls = []
    if mode == "greedy_search":
        pred_sqls = [pred_data[pred_sql_key][0] for pred_data in pred]
        assert len(pred_sqls) == len(db_ids)
        db_files = [os.path.join(db_path, db_id, db_id + ".sqlite") for db_id in db_ids]
        pred_sqls = mark_invalid_sqls(db_files, pred_sqls)
    elif mode == "major_voting":
        # perform major voting using the BIRD's evaluation script
        sampling_num = len(pred[0][pred_sql_key])
        print("sampling_num:", sampling_num)

        all_db_files = []
        for db_id in db_ids:
            all_db_files.extend([os.path.join(db_path, db_id, db_id + ".sqlite")] * sampling_num)

        all_pred_sqls = []
        for pred_data in pred:
            all_pred_sqls.extend(pred_data[pred_sql_key])
        assert len(all_db_files) == len(all_pred_sqls)

        pred_sqls = major_voting(all_db_files, all_pred_sqls, sampling_num, False)

    pred_sqls = [format_sql(pred_sql) for pred_sql in pred_sqls]
    assert len(pred_sqls) == len(gold_sqls)
    
    if save_pred_sqls:
        with open(pred_file[:-5] + f"_pred_{mode}_sqls.json", "w", encoding="utf-8") as f:
            f.write(json.dumps(pred_sqls, indent=2 ,ensure_ascii=False))

    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt", encoding="utf-8") as temp_file:
        for pred_sql in pred_sqls:
            temp_file.write(pred_sql + "\n")
        temp_file_name = temp_file.name
        print(temp_file_name)
    
    print("Execution accuracy:")
    cmd = f'python3 -u test_suite_sql_eval/evaluation.py --gold {gold_file} --pred {temp_file_name} --db {db_path} --etype exec'
    print(cmd)
    result = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    stdout = result.stdout
    print(result.stderr)
    _write_spider_eval_log(gold_file, pred_file, mode, "exec", stdout, result.stderr)
    ex_acc = _parse_exec_accuracy_from_stdout(stdout)
    if ex_acc is None:
        raise RuntimeError(
            f"无法从 evaluation.py 的 stdout 解析 execution accuracy（returncode={result.returncode}）。"
            f"请查看 pred 同目录下的 *_spider_eval_exec_*.txt 或 stderr。"
        )
    print(stdout)
    print("ex_acc:", ex_acc)

    ts_acc = None
    if ts_db_path != "":
        print("Test suit execution accuracy:")
        cmd = f'python3 -u test_suite_sql_eval/evaluation.py --gold {gold_file} --pred {temp_file_name} --db {ts_db_path} --etype exec'
        result = subprocess.run(cmd, shell=True, text=True, capture_output=True)
        stdout = result.stdout
        print(result.stderr)
        _write_spider_eval_log(gold_file, pred_file, mode, "testsuite", stdout, result.stderr)
        ts_acc = _parse_exec_accuracy_from_stdout(stdout)
        if ts_acc is None:
            raise RuntimeError(
                f"无法从 evaluation.py 的 stdout 解析 test-suite execution accuracy（returncode={result.returncode}）。"
                f"请查看 pred 同目录下的 *_spider_eval_testsuite_*.txt 或 stderr。"
            )
        print(stdout)
        print("ts_acc:", ts_acc)

    os.remove(temp_file_name)

    return ex_acc, ts_acc

if __name__ == "__main__":
    opt = parse_option()
    run_spider_eval(opt.gold, opt.pred, opt.db_path, opt.ts_db_path, opt.mode, False)