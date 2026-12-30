"""BIRD 执行一致率评测：读 infer 生成的 pred JSON（含 pred_sqls）；题干侧 system/user 由 infer/prompt 处理。"""
import sys
import sqlite3
import json
import argparse
import os
from func_timeout import func_timeout, FunctionTimedOut
from tqdm import tqdm
import multiprocessing as mp
import random
from collections import defaultdict

random.seed(42)

# BIRD 官方 dev.json 中的难度取值（顺序用于表格列）
BIRD_DIFFICULTY_ORDER = ("simple", "moderate", "challenging")

execution_results = None
evaluation_results = None

def parse_option():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', type = str, default = "predict_dev.json")
    parser.add_argument('--gold', type = str, default = "./bird/dev/dev.json")
    parser.add_argument('--db_path', type = str, default = "./bird/dev/dev_databases")
    parser.add_argument('--mode', type = str, default = "greedy_search")
    parser.add_argument(
        '--eval_out',
        type=str,
        default='',
        help='评测汇总 JSON 保存路径；不设则默认写在 pred 同目录：{pred}_eval_summary_{mode}.json',
    )

    opt = parser.parse_args()

    return opt

def execute_sql(data_idx, db_file, sql):
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    try:
        conn.execute("BEGIN TRANSACTION;")
        cursor.execute(sql)
        execution_res = cursor.fetchall()
        execution_res = frozenset(execution_res) # make set hashable
        conn.rollback()
        conn.close()
        return data_idx, db_file, sql, execution_res, 1

        # if len(execution_res) > 0:
        #     return data_idx, db_file, sql, execution_res, 1
        # elif len(execution_res) == 0:
        #     return data_idx, db_file, sql, execution_res, 0
    except:
        conn.rollback()
        conn.close()
        return data_idx, db_file, sql, None, 0

def compare_sql(question_id, db_file, question, ground_truth, pred_sql) :
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    correctness = 0

    try:
        conn.execute("BEGIN TRANSACTION;")
        cursor.execute(pred_sql)
        predicted_res = cursor.fetchall()
        cursor.execute(ground_truth)
        ground_truth_res = cursor.fetchall()
        print('Successfully executed')
        if set(predicted_res) == set(ground_truth_res):
            correctness = 1
        conn.rollback()
    except:
        conn.rollback()
    finally:
        conn.close()
    return question_id, db_file, question, ground_truth, pred_sql, correctness

def compare_sql_wrapper(args, timeout):
    '''Wrap execute_sql for timeout'''
    try:
        result = func_timeout(timeout, compare_sql, args=args)
    except KeyboardInterrupt:
        sys.exit(0)
    except FunctionTimedOut:
        result = (*args, 0)
    except Exception as e:
        result = (*args, 0)
    return result

def execute_sql_wrapper(data_idx, db_file, sql, timeout):
    try:
        res = func_timeout(timeout, execute_sql, args=(data_idx, db_file, sql))
    except KeyboardInterrupt:
        sys.exit(0)
    except FunctionTimedOut:
        print(f"Data index:{data_idx}\nSQL:\n{sql}\nTime Out!")
        print("-"*30)
        res = (data_idx, db_file, sql, None, 0)
    except Exception as e:
        res = (data_idx, db_file, sql, None, 0)

    return res

def execute_callback_evaluate_sql(result):
    '''Store the execution result in the collection'''
    question_id, db_file, question, ground_truth, pred_sql, correctness = result
    # evaluation_res = dict()
    # evaluation_res['question_id'] = question_id
    # evaluation_res["db_file"] = db_file
    # evaluation_res["question"] = question
    # evaluation_res["ground_truth"] = ground_truth
    # evaluation_res["pred_sql"] = pred_sql
    # evaluation_res["correctness"] = correctness
    evaluation_results.append(
        {
            "question_id": question_id,
            "db_file": db_file,
            "question": question,
            "ground_truth": ground_truth,
            "pred_sql": pred_sql,
            "correctness": correctness
        }
    )

    print('Done:', question_id, correctness) # Print the progress
    sys.stdout.flush()
    sys.stderr.flush()

def execute_callback_execute_sqls(result):
    data_idx, db_file, sql, query_result, valid = result
    print('Done:', data_idx) # Print the progress

    execution_results.append(
        {
            "data_idx": data_idx,
            "db_file": db_file,
            "sql": sql,
            "query_result": query_result,
            "valid": valid
        }
    )

def evaluate_sqls_parallel(db_files, questions, pred_sqls, ground_truth_sqls, num_cpus=1, timeout=1):
    '''Execute the sqls in parallel'''
    pool = mp.Pool(processes=num_cpus)
    for question_id, db_file, question, pred_sql, ground_truth in zip([x for x in range(len(db_files))], db_files, questions, pred_sqls, ground_truth_sqls):
        pool.apply_async(compare_sql_wrapper, args=((question_id, db_file, question, ground_truth, pred_sql), timeout), callback=execute_callback_evaluate_sql)
    pool.close()
    pool.join()

def execute_sqls_parallel(db_files, sqls, num_cpus=1, timeout=1):
    pool = mp.Pool(processes=num_cpus)
    for data_idx, db_file, sql in zip(list(range(len(sqls))), db_files, sqls):
        pool.apply_async(execute_sql_wrapper, args=(data_idx, db_file, sql, timeout), callback=execute_callback_execute_sqls)
    pool.close()
    pool.join()

def _get_example_difficulty(gold_row):
    """BIRD: JSON 字段 difficulty；其他数据若无该字段则返回 None。"""
    return gold_row.get("difficulty")


def compute_ex_accuracy_by_difficulty(gold, per_example_scores):
    """
    返回可序列化的分层统计；若无有效 difficulty 则返回 None（与原先不打印分层的行为一致）。
    """
    stats = defaultdict(lambda: [0.0, 0])  # sum_score, count
    n = min(len(gold), len(per_example_scores))
    for i in range(n):
        s = per_example_scores[i]
        d = _get_example_difficulty(gold[i])
        key = d if d else "unknown"
        stats[key][0] += float(s)
        stats[key][1] += 1

    if not stats:
        return None

    if set(stats.keys()) <= {"unknown"} and all(_get_example_difficulty(gold[i]) is None for i in range(n)):
        return None

    ordered = [x for x in BIRD_DIFFICULTY_ORDER if x in stats]
    ordered += sorted(k for k in stats if k not in ordered and k != "all")

    tot_s = sum(stats[k][0] for k in ordered)
    tot_n = sum(stats[k][1] for k in ordered)

    per_level = {}
    for k in ordered:
        s, c = stats[k]
        per_level[k] = {
            "count": c,
            "correct": int(round(s)),
            "accuracy": round(s / c, 6) if c else 0.0,
        }

    return {
        "ordered_levels": ordered,
        "per_level": per_level,
        "all": {
            "count": tot_n,
            "correct": int(round(tot_s)),
            "accuracy": round(tot_s / tot_n, 6) if tot_n else 0.0,
        },
    }


def print_ex_accuracy_by_difficulty(gold, per_example_scores, title="EX Accuracy by difficulty"):
    """
    gold: 与 pred 对齐的 gold 列表（与 evaluate_bird.run_eval 中一致）。
    per_example_scores: 每条样本一个标量，greedy/major 为 0/1；pass@k 亦为 0/1（是否命中）。
    """
    summ = compute_ex_accuracy_by_difficulty(gold, per_example_scores)
    if not summ:
        return None

    ordered = summ["ordered_levels"]
    print(f"\n---------- {title} ----------")
    col_w = 22
    labels = ordered + ["all"]
    header = f"{'':<22}" + "".join(f"{name:<{col_w}}" for name in labels)
    print(header.rstrip())
    count_row = f"{'count':<22}" + "".join(
        f"{summ['per_level'][k]['count']:<22}" for k in ordered
    ) + f"{summ['all']['count']:<22}"
    print(count_row)
    acc_row = f"{'execution':<22}" + "".join(
        f"{summ['per_level'][k]['accuracy']:<22.3f}" for k in ordered
    ) + f"{summ['all']['accuracy']:<22.3f}"
    print(acc_row)
    return summ


def _safe_mode_filename(mode: str) -> str:
    return mode.replace("@", "_at_")


def default_eval_summary_path(pred_file: str, mode: str) -> str:
    base, _ = os.path.splitext(pred_file)
    if not base:
        base = pred_file
    return f"{base}_eval_summary_{_safe_mode_filename(mode)}.json"


def write_eval_summary_json(path: str, payload: dict) -> None:
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n[evaluate_bird] 评测汇总已写入: {os.path.abspath(path)}", flush=True)


def build_eval_payload(
    gold_file,
    pred_file,
    db_path,
    mode,
    overall_accuracy,
    gold,
    per_example_scores,
    by_difficulty_summary,
    pass_at_k_num=None,
):
    n = len(per_example_scores)
    per_example = []
    for i in range(n):
        per_example.append(
            {
                "index": i,
                "correctness": int(per_example_scores[i]) if per_example_scores[i] in (0, 1) else per_example_scores[i],
                "difficulty": _get_example_difficulty(gold[i]) if i < len(gold) else None,
            }
        )

    return {
        "gold_file": os.path.abspath(gold_file),
        "pred_file": os.path.abspath(pred_file),
        "db_path": os.path.abspath(db_path),
        "mode": mode,
        "pass_at_k": pass_at_k_num,
        "num_examples": n,
        "overall_execution_accuracy": round(float(overall_accuracy), 6),
        "by_difficulty": by_difficulty_summary,
        "per_example": per_example,
    }


def mark_invalid_sqls(db_files, sqls):
    global execution_results
    execution_results = []
    execute_sqls_parallel(db_files, sqls, num_cpus=20, timeout=10)
    execution_results = sorted(execution_results, key=lambda x:x['data_idx'])
    
    for idx, res in enumerate(execution_results):
        if res["valid"] == 0:
            sqls[idx] = "Error SQL"
    return sqls

def major_voting(db_files, pred_sqls, sampling_num, return_random_one_when_all_errors=True):
    global execution_results
    mj_pred_sqls = []
    execution_results = []
    # execute all sampled SQL queries to obtain their execution results
    execute_sqls_parallel(db_files, pred_sqls, num_cpus=20, timeout=10)
    execution_results = sorted(execution_results, key=lambda x:x['data_idx'])
    print("len(execution_results):", len(execution_results))

    # perform major voting
    for result_idx in range(0, len(execution_results), sampling_num):
        major_voting_counting = dict()
        execution_results_of_one_sample = execution_results[result_idx: result_idx + sampling_num]

        # if no predicted SQLs are valid
        if sum([res["valid"] for res in execution_results_of_one_sample]) == 0:
            if return_random_one_when_all_errors:
                mj_pred_sql = random.choice(execution_results_of_one_sample)["sql"] # select a random one to return
            else:
                mj_pred_sql = "Error SQL"
            mj_pred_sqls.append(mj_pred_sql)
            continue

        for res in execution_results_of_one_sample:
            if res["valid"] == 1: # skip invalid SQLs
                if res["query_result"] in major_voting_counting:
                    major_voting_counting[res["query_result"]]["votes"] += 1
                else:
                    major_voting_counting[res["query_result"]] = {"votes": 1, "sql": res["sql"]}
        
        # find the SQL with the max votes
        major_vote = max(major_voting_counting.values(), key=lambda x: x["votes"])
        mj_pred_sql = major_vote["sql"]
        mj_pred_sqls.append(mj_pred_sql)
    
    return mj_pred_sqls

def run_eval(gold_file, pred_file, db_path, mode, save_pred_sqls, num_cpus=20, timeout=10, eval_result_path=None):
    global evaluation_results
    gold = json.load(open(gold_file))
    pred_results = json.load(open(pred_file))
    out_json = (eval_result_path or "").strip() or default_eval_summary_path(pred_file, mode)
    db_files = [os.path.join(db_path, data["db_id"], data["db_id"] + ".sqlite") for data in gold]
    questions = [data["question"] for data in gold]
    pred_sql_key = "pred_sqls"
    # pred_sql_key = "responses"

    if "bird" in gold_file:
        ground_truth_sqls = [data["SQL"] for data in gold]
    else:
        ground_truth_sqls = [data["query"] for data in gold]

    if mode == "greedy_search":
        pred_sqls = [res[pred_sql_key][0] for res in pred_results]

        # save the (greedy-search) predicted SQL so we can check it out later
        if save_pred_sqls:
            with open(pred_file[:-5] + "_pred_greedy_search_sqls.json", "w", encoding="utf-8") as f:
                f.write(json.dumps(pred_sqls, indent=2 ,ensure_ascii=False))
        
        assert len(pred_results) == len(pred_sqls) == len(db_files) == len(questions) == len(ground_truth_sqls)

        evaluation_results = []
        evaluate_sqls_parallel(db_files, questions, pred_sqls, ground_truth_sqls, num_cpus=num_cpus, timeout=timeout)

        # sort evaluation_results by question_id
        evaluation_results = sorted(evaluation_results, key=lambda x:x['question_id'])
        evaluation_scores = [res["correctness"] for res in evaluation_results]
        by_diff = print_ex_accuracy_by_difficulty(gold, evaluation_scores, title="EX Accuracy by difficulty (greedy)")
        for res in evaluation_results:
            if res["correctness"] == 0:
                print("question:", res["question"])
                print("GT:", res["ground_truth"])
                print("Pred:", res["pred_sql"])
                print("-"*30)
        overall = sum(evaluation_scores) / len(evaluation_scores)
        print("EX Accuracy (greedy search):", overall)
        write_eval_summary_json(
            out_json,
            build_eval_payload(
                gold_file,
                pred_file,
                db_path,
                mode,
                overall,
                gold,
                evaluation_scores,
                by_diff,
                pass_at_k_num=None,
            ),
        )

        return overall, pred_sqls
    elif mode == "major_voting":
        sampling_num = len(pred_results[0][pred_sql_key])
        print("sampling_num:", sampling_num)

        db_files = []
        for gold_data in gold:
            db_files.extend([os.path.join(db_path, gold_data["db_id"], gold_data["db_id"] + ".sqlite")] * sampling_num)

        pred_sqls = []
        for pred_data in pred_results:
            pred_sqls.extend(pred_data[pred_sql_key])
        assert len(pred_sqls) == len(db_files)

        mj_pred_sqls = major_voting(db_files, pred_sqls, sampling_num)

        # save the (major-voting) predicted SQL so we can check it out later
        if save_pred_sqls:
            with open(pred_file[:-5] + "_pred_major_voting_sqls.json", "w", encoding="utf-8") as f:
                f.write(json.dumps(mj_pred_sqls, indent=2 ,ensure_ascii=False))

        # reset db_files
        db_files = []
        for gold_data in gold:
            db_files.append(os.path.join(db_path, gold_data["db_id"], gold_data["db_id"] + ".sqlite"))

        assert len(mj_pred_sqls) == len(db_files) == len(questions) == len(ground_truth_sqls)

        evaluation_results = []
        evaluate_sqls_parallel(db_files, questions, mj_pred_sqls, ground_truth_sqls, num_cpus=num_cpus, timeout=timeout)

        # sort evaluation_results by question_id
        evaluation_results = sorted(evaluation_results, key=lambda x:x['question_id'])
        evaluation_scores = [res["correctness"] for res in evaluation_results]
        by_diff = print_ex_accuracy_by_difficulty(gold, evaluation_scores, title="EX Accuracy by difficulty (major voting)")
        overall = sum(evaluation_scores) / len(evaluation_scores)
        print("EX Accuracy (major voting):", overall)
        write_eval_summary_json(
            out_json,
            build_eval_payload(
                gold_file,
                pred_file,
                db_path,
                mode,
                overall,
                gold,
                evaluation_scores,
                by_diff,
                pass_at_k_num=None,
            ),
        )

        return overall, mj_pred_sqls
    elif mode == "pass@k":
        all_scores = []
        sampling_num = len(pred_results[0][pred_sql_key])

        db_files = []
        for gold_data in gold:
            db_files.append(os.path.join(db_path, gold_data["db_id"], gold_data["db_id"] + ".sqlite"))

        for sample_idx in range(sampling_num):
            pred_sqls_for_specific_sample_idx = [pred_data[pred_sql_key][sample_idx] for pred_data in pred_results]
            evaluation_results = []
            evaluate_sqls_parallel(db_files, questions, pred_sqls_for_specific_sample_idx, ground_truth_sqls, num_cpus=num_cpus, timeout=timeout)
            evaluation_results = sorted(evaluation_results, key=lambda x:x['question_id'])
            evaluation_scores = [res["correctness"] for res in evaluation_results]
            all_scores.append(evaluation_scores)
        pass_at_k_scores = [1 if any(column) else 0 for column in zip(*all_scores)]
        by_diff = print_ex_accuracy_by_difficulty(
            gold, pass_at_k_scores, title=f"EX Accuracy by difficulty (pass@{sampling_num})"
        )
        overall = sum(pass_at_k_scores) / len(pass_at_k_scores)
        print(f"EX Accuracy (pass@{sampling_num}):", overall)
        write_eval_summary_json(
            out_json,
            build_eval_payload(
                gold_file,
                pred_file,
                db_path,
                mode,
                overall,
                gold,
                pass_at_k_scores,
                by_diff,
                pass_at_k_num=sampling_num,
            ),
        )
        return overall, None
    else:
        raise ValueError("mode should be in [greedy_search, major_voting, pass@k]")

'''
python evaluate_bird.py --pred ./results/spider_dev_greedy_search_ckpt-5306.json --gold ../data/spider/dev.json --db_path ../data/spider/database/
python evaluate_bird.py --pred ./results/bird_dev_greedy_search_ckpt-5306.json --gold ../data/bird/dev_20240627/dev.json --db_path ../data/bird/dev_20240627/dev_databases/ 
'''

if __name__ == "__main__":
    opt = parse_option()
    run_eval(
        opt.gold,
        opt.pred,
        opt.db_path,
        opt.mode,
        False,
        eval_result_path=opt.eval_out or None,
    )