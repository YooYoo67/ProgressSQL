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

import json
import os

from ray._private.runtime_env.constants import RAY_JOB_CONFIG_JSON_ENV_VAR

PPO_RAY_RUNTIME_ENV = {
    "env_vars": {
        "TOKENIZERS_PARALLELISM": "true",
        "NCCL_DEBUG": "WARN",
        "VLLM_LOGGING_LEVEL": "WARN",
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        # TODO: disable compile cache due to cache corruption issue
        # https://github.com/vllm-project/vllm/issues/31199
        "VLLM_DISABLE_COMPILE_CACHE": "1",
        # Needed for multi-processes colocated on same NPU device
        # https://www.hiascend.com/document/detail/zh/canncommercial/83RC1/maintenref/envvar/envref_07_0143.html
        "HCCL_HOST_SOCKET_PORT_RANGE": "auto",
        "HCCL_NPU_SOCKET_PORT_RANGE": "auto",
    },
}


def get_ppo_ray_runtime_env():
    """
    A filter function to return the PPO Ray runtime environment.
    To avoid repeat of some environment variables that are already set.
    """
    working_dir = (
        json.loads(os.environ.get(RAY_JOB_CONFIG_JSON_ENV_VAR, "{}")).get("runtime_env", {}).get("working_dir", None)
    )

    runtime_env = {
        "env_vars": PPO_RAY_RUNTIME_ENV["env_vars"].copy(),
        **({"working_dir": None} if working_dir is None else {}),
    }
    for key in list(runtime_env["env_vars"].keys()):
        if os.environ.get(key) is not None:
            runtime_env["env_vars"].pop(key, None)
    # Forward Text2SQL two-turn debug flags from the training shell into Ray workers (AgentLoopWorker).
    for _k in (
        "TEXT2SQL_TWO_TURN_DEBUG",
        "TEXT2SQL_TWO_TURN_DEBUG_MAX",
        "TEXT2SQL_TWO_TURN_DEBUG_VERBOSE",
        "TEXT2SQL_TWO_TURN_DEBUG_VERBOSE_CAP",
        "TEXT2SQL_TWO_TURN_DEBUG_CHARS",
        # Reward 侧：每条样本打印 sql1/feedback/sql2 与分项分（sql_rl_reward_two_turn）
        "SQL_TWO_TURN_REWARD_DEBUG",
        "SQL_TWO_TURN_REWARD_DEBUG_MAX",
        "SQL_TWO_TURN_REWARD_DEBUG_CHARS",
        "SQL_TWO_TURN_REWARD_DEBUG_ONLY_INDEX",
    ):
        if os.environ.get(_k) is not None:
            runtime_env["env_vars"][_k] = os.environ[_k]
    if os.environ.get("PYTHONPATH"):
        runtime_env["env_vars"]["PYTHONPATH"] = os.environ["PYTHONPATH"]
    return runtime_env
