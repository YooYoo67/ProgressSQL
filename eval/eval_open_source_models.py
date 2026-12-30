"""Run BIRD dev, Spider dev and Spider test evaluation. Run from the eval/ directory."""
import argparse
import os
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--models", nargs="+", required=True, help="Hugging Face model names or local checkpoint paths")
parser.add_argument(
    "--data_root",
    default=os.environ.get("SQLDATA_ROOT") or str(Path(__file__).resolve().parents[1] / "data" / "sqldata"),
)
parser.add_argument("--ts_db_path", default="./test_suite_sql_eval/test_suite_database")
parser.add_argument("--visible_devices", default="0,1")
parser.add_argument("--n", type=int, default=8, help="samples per question for major voting")
args = parser.parse_args()

BASE_DATA_PATH = args.data_root
models = args.models
visible_devices = args.visible_devices
tensor_parallel_size = len(visible_devices.split(","))

for model in models:
    model_name = model.rstrip("/").split("/")[-1].strip()

    # 1. BIRD (dev)
    dev_bird_eval_name = f"{model_name}_dev_bird"
    dev_bird_evaluation_cmd = (
        f"python3 auto_evaluation.py --output_ckpt_dir {model} --source bird "
        f"--visible_devices {visible_devices} "
        f"--input_file {BASE_DATA_PATH}/dev_bird.json "
        f"--eval_name {dev_bird_eval_name} --tensor_parallel_size {tensor_parallel_size} --n {args.n} "
        f"--gold_file {BASE_DATA_PATH}/bird/dev_20240627/dev.json "
        f"--db_path {BASE_DATA_PATH}/bird/dev_20240627/dev_databases"
    )
    print(f"Running: {dev_bird_eval_name}")
    os.system(dev_bird_evaluation_cmd)

    # # 2. Spider (dev)
    dev_spider_eval_name = f"{model_name}_dev_spider"
    dev_spider_evaluation_cmd = (
        f"python3 auto_evaluation.py --output_ckpt_dir {model} --source spider "
        f"--visible_devices {visible_devices} "
        f"--input_file {BASE_DATA_PATH}/dev_spider.json "
        f"--eval_name {dev_spider_eval_name} --tensor_parallel_size {tensor_parallel_size} --n {args.n} "
        f"--gold_file {BASE_DATA_PATH}/spider/dev_gold.sql "
        f"--db_path {BASE_DATA_PATH}/spider/database "
        f"--ts_db_path {args.ts_db_path}"
    )
    print(f"Running: {dev_spider_eval_name}")
    os.system(dev_spider_evaluation_cmd)

    # # 3. Spider (test)
    test_spider_eval_name = f"{model_name}_test_spider"
    # EX: --db_path 用原始 test_database；TS: 需 test_suite 目录与 test_gold.sql 中每行 db_id 对齐（官方套件需含 test 拆分）
    test_spider_evaluation_cmd = (
        f"python3 auto_evaluation.py --output_ckpt_dir {model} --source spider "
        f"--visible_devices {visible_devices} "
        f"--input_file {BASE_DATA_PATH}/test_spider.json "
        f"--eval_name {test_spider_eval_name} --tensor_parallel_size {tensor_parallel_size} --n {args.n} "
        f"--gold_file {BASE_DATA_PATH}/spider/test_gold.sql "
        f"--db_path {BASE_DATA_PATH}/spider/test_database "
    )
    print(f"Running: {test_spider_eval_name}")
    os.system(test_spider_evaluation_cmd)
