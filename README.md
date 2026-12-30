# ProgressSQL

Code for [Progress-SQL: Improving Reinforcement Learning for Text-to-SQL via Progressive Rewards](https://aclanthology.org/2026.findings-emnlp.834.pdf) (Findings of EMNLP 2026).

Multi-turn reinforcement learning for Text-to-SQL. The model writes a SQL query, receives structural feedback from a feedback service, and revises the query over several rounds.

This repository contains the RL training data, the training code and the evaluation code.

## Layout

| Path | Content |
|---|---|
| `data/` | RL training data (Parquet) |
| `SQLTrain/RLTrain/` | Training scripts and reward functions |
| `SQLTrain/dataselect/` | SQL extraction and execution matching used by the rewards |
| `rot-feedback-service/` | Java service that compares predicted and gold SQL structure |
| `verl/` | Modified copy of verl 0.8.0.dev |
| `preprocess/` | Prompt construction for evaluation data |
| `eval/` | Inference and evaluation on BIRD and Spider |

## 1. Data

`data/progresssql_rl_train.parquet` has 20,461 questions: 18,598 from SynSQL, 1,087 from BIRD train and 776 from Spider train.

| Field | Meaning |
|---|---|
| `prompt` | System and user messages (schema and question) |
| `reward_model.ground_truth` | Gold SQL |
| `extra_info.db_id`, `extra_info.db_root` | Database; `db_root` is relative to `SQLDATA_ROOT` |

The SQLite databases are not included. Download [SynSQL-2.5M](https://huggingface.co/datasets/seeklhy/SynSQL-2.5M), [BIRD](https://bird-bench.github.io/) and [Spider](https://yale-lily.github.io/spider), then arrange them like this:

```text
$SQLDATA_ROOT/                    # default: data/sqldata
├── SynSQL/databases/             # training
├── bird/train/train_databases/   # training
├── bird/dev_20240627/            # evaluation: dev.json, dev_tables.json, dev_databases/
└── spider/                       # database/ is used for training and evaluation
    ├── database/, tables.json, dev.json, dev_gold.sql
    └── test_database/, test_tables.json, test.json, test_gold.sql
```

```bash
export SQLDATA_ROOT=/path/to/sqldata
```

## 2. Training

Our runs used Python 3.12, torch 2.10.0, vllm 0.17.0, transformers 4.57.6, ray 2.54.0, flash_attn 2.8.3, tensordict 0.10.0 and numpy 1.26.4.

```bash
pip install -r verl/requirements.txt
pip install vllm==0.17.0 httpx sqlparse func_timeout
```

Start the feedback service (Java 17 and Maven). Every script except `single_turn.sh` needs it.

```bash
cd rot-feedback-service && mvn spring-boot:run   # port 8080
```

In another terminal, run from the repository root:

```bash
export MODEL_PATH=Qwen/Qwen2.5-Coder-7B-Instruct
bash SQLTrain/RLTrain/progress_sql.sh
```

The algorithm, rollouts per question (8) and maximum turns (4) follow Table 4 of the paper. Override them with `ALGO`, `ROLLOUT_N` and `MAX_TURNS`. Set a new `EXP_NAME` for each variant: a run resumes from existing checkpoints with the same name. Extra arguments are passed to verl. The scripts are set up for 4 GPUs.

### Experiments in the paper

All paths are under `SQLTrain/RLTrain/`.

| Paper | Command | Change from the full method |
|---|---|---|
| Table 1, Progress-SQL-7B | `progress_sql.sh` | None |
| Table 1, Progress-SQL-14B | `EXP_NAME=progress_sql_14b MODEL_PATH=Qwen/Qwen2.5-Coder-14B-Instruct bash progress_sql.sh` | Base model |
| Table 3, Single-turn RL | `ablation/single_turn.sh` | One turn, one-shot reward |
| Table 3, w/o F_struct | `ablation/wo_fstruct.sh` | Lexical alignment only |
| Table 3, w/o F_lex | `ablation/wo_flex.sh` | Structural alignment only |
| Table 3, w/o R_exec | `ablation/wo_rexec.sh` | No execution status reward |
| Table 3, γ = 1 | `ablation/gamma_1.sh` | No per-turn decay |
| Figure 3b, T | `ablation/max_turns.sh <T>` | Maximum turns |
| Table 14, GSPO | `EXP_NAME=progress_sql_gspo ALGO=gspo bash progress_sql.sh` | GSPO instead of GRPO |
| Table 15, Qwen3-8B | `EXP_NAME=progress_sql_qwen3 MODEL_PATH=Qwen/Qwen3-8B bash progress_sql.sh` | Base model |

In the code, ODT is implemented by `rot-feedback-service`, and the progressive reward by `sql_rl_reward_multi_turn_sum.py`.

Checkpoints go to `checkpoints/`; set `CKPT_ROOT` to change this. Set `ROT_SERVICE_URL` if the service runs on another host. Logging uses Weights & Biases, so run `wandb login` first.

Convert a checkpoint to Hugging Face format before evaluation:

```bash
bash SQLTrain/RLTrain/verl_merge.sh \
  checkpoints/SQL/progress_sql/global_step_300/actor checkpoints/progresssql-7b
```

## 3. Evaluation

Evaluation generates SQL in a single turn, without the feedback service.

**Step 1. Build the prompts.** This needs Java for Pyserini.

```bash
pip install pyserini nltk ijson func_timeout
python preprocess/nltk_downloader.py
python -c "import nltk; nltk.download('punkt_tab')"
cd preprocess
python build_contents_index.py   # indexes the Spider and BIRD dev databases
bash process_eval_data.sh        # writes dev_bird.json, dev_spider.json, test_spider.json
cd ..
```

**Step 2. Get the test-suite databases.** Follow `eval/test_suite_sql_eval/README.md` and put them in `eval/test_suite_sql_eval/test_suite_database/`. They are used for the Spider dev TS metric.

**Step 3. Run inference and scoring.**

```bash
pip install vllm func_timeout pandas matplotlib sqlparse nltk
cd eval
python eval_open_source_models.py --models ../checkpoints/progresssql-7b --visible_devices 0,1
```

This reports greedy accuracy and 8-sample majority voting. BIRD also gets pass@k. Scores are written to `eval/evaluation_results/` and predictions to `eval/results/`.

To score an existing prediction file:

```bash
python evaluate_bird.py --pred results/<run>/greedy_search_.json \
  --gold $SQLDATA_ROOT/bird/dev_20240627/dev.json \
  --db_path $SQLDATA_ROOT/bird/dev_20240627/dev_databases --mode greedy_search
```

## Acknowledgements and license

- `verl/` is a modified copy of [verl](https://github.com/volcengine/verl). The multi-turn rollout is in `verl/verl/experimental/agent_loop/text2sql_two_turn_loop.py` and the reward manager is in `verl/verl/workers/reward_manager/sql_two_turn_naive.py`.
- `eval/` and `preprocess/` are adapted from [OmniSQL](https://github.com/RUCKBReasoning/OmniSQL).
- `eval/test_suite_sql_eval/` comes from [test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval).

Code is released under the Apache License 2.0. The training data is derived from SynSQL, BIRD and Spider and remains subject to their licenses.
