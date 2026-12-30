#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export SQLDATA_ROOT="${SQLDATA_ROOT:-$(cd .. && pwd)/data/sqldata}"

python3 process_dataset.py --source bird --mode dev --value_limit_num 2 \
  --input_data_file "$SQLDATA_ROOT/bird/dev_20240627/dev.json" \
  --output_data_file "$SQLDATA_ROOT/dev_bird.json" \
  --db_path "$SQLDATA_ROOT/bird/dev_20240627/dev_databases" \
  --tables "$SQLDATA_ROOT/bird/dev_20240627/dev_tables.json" \
  --db_content_index_path "$SQLDATA_ROOT/bird/dev_20240627/db_contents_index"

python3 process_dataset.py --source spider --mode dev --value_limit_num 2 \
  --input_data_file "$SQLDATA_ROOT/spider/dev.json" \
  --output_data_file "$SQLDATA_ROOT/dev_spider.json" \
  --db_path "$SQLDATA_ROOT/spider/database" \
  --tables "$SQLDATA_ROOT/spider/tables.json" \
  --db_content_index_path "$SQLDATA_ROOT/spider/db_contents_index"

python3 process_dataset.py --source spider --mode test --value_limit_num 2 \
  --input_data_file "$SQLDATA_ROOT/spider/test.json" \
  --output_data_file "$SQLDATA_ROOT/test_spider.json" \
  --db_path "$SQLDATA_ROOT/spider/test_database" \
  --tables "$SQLDATA_ROOT/spider/test_tables.json" \
  --db_content_index_path "$SQLDATA_ROOT/spider/db_contents_index"

