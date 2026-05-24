from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd):
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--iterations", type=int, default=1000)
    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    out = Path(args.out)
    run([sys.executable, str(script_dir / "01_primary_statistics.py"), "--input", args.input, "--out", str(out)])
    run([sys.executable, str(script_dir / "02_model_audit.py"), "--input", args.input, "--out", str(out)])
    run([sys.executable, str(script_dir / "03_synthetic_robustness.py"), "--input", args.input, "--out", str(out), "--iterations", str(args.iterations)])
    run([sys.executable, str(script_dir / "04_make_figures.py"), "--out", str(out)])


if __name__ == "__main__":
    main()
