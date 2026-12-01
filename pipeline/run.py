"""Launch an existing method without prescribing its implementation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CODE_ROOTS = [ROOT / p for p in (
    "inputs/code", "power/code", "wind/code",
    "pipeline/single_farm/code", "pipeline/source_transfer/code")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--module")
    target.add_argument("--script")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    rest = args.args[1:] if args.args[:1] == ["--"] else args.args
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(p) for p in CODE_ROOTS] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    if args.module:
        command = [sys.executable, "-m", args.module, *rest]
    else:
        script = Path(args.script).resolve()
        if not script.is_file():
            parser.error(f"script does not exist: {script}")
        command = [sys.executable, str(script), *rest]
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
