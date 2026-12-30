"""从模型回复中抽取 SQL；优先 <sql>...</sql>，其次 ```sql 代码块（与官方 infer 兼容）。"""

import re


def extract_sql_from_model_text(text: str) -> str:
    if not text:
        return ""
    # 用户约定：<sql> ... </sql>
    m = re.search(r"<sql>\s*(.*?)\s*</sql>", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # 兼容 ```sql ... ```
    blocks = re.findall(r"```sql\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return ""
