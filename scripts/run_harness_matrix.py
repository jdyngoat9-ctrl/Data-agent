from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


PROFILES = [
    "baseline",
    "workflow",
    "tool_use",
    "verification",
    "observability",
    "full",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the six-profile harness benchmark matrix.")
    parser.add_argument("--config", required=True, help="Config YAML path.")
    parser.add_argument("--limit", type=int, default=None, help="Optional task limit.")
    parser.add_argument("--run-id-prefix", default=None, help="Optional run id prefix.")
    parser.add_argument(
        "--profiles",
        nargs="*",
        default=PROFILES,
        help="Subset of profiles to run.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    python_exe = repo_root / ".venv" / "bin" / "dabench"
    if not python_exe.exists():
        raise FileNotFoundError(f"Missing CLI executable: {python_exe}")

    env = os.environ.copy()
    for profile in args.profiles:
        cmd = [
            str(python_exe),
            "run-benchmark-profile",
            "--config",
            args.config,
            "--harness-profile",
            profile,
        ]
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
        if args.run_id_prefix:
            cmd.extend(["--run-id-prefix", args.run_id_prefix])
        print(f"[matrix] running profile={profile}", flush=True)
        subprocess.run(cmd, cwd=repo_root, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
