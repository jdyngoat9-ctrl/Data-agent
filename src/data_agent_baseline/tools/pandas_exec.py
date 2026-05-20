from __future__ import annotations

from pathlib import Path
from typing import Any

from data_agent_baseline.tools.python_exec import execute_python_code


def execute_pandas_code(
    *,
    context_root: Path,
    code: str,
    timeout_seconds: int,
) -> dict[str, Any]:
    prelude = (
        "import pandas as pd\n"
        "import numpy as np\n"
        "from pathlib import Path\n"
        "context_root = Path.cwd()\n"
    )
    return execute_python_code(
        context_root=context_root,
        code=prelude + "\n" + code,
        timeout_seconds=timeout_seconds,
    )
