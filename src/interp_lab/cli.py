"""CLI for Mechanistic Interpretability Lab."""

from __future__ import annotations

import argparse
import json

from .experiment import run_interpretability_study


def main() -> None:
    parser = argparse.ArgumentParser(description="Mechanistic Interpretability Lab CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run-study", help="Execute instrumentation, probing, patching, steering, and SAE suite")
    p_run.add_argument("--model", default="sshleifer/tiny-gpt2")
    p_run.add_argument("--out-dir", default="reports")
    p_run.add_argument("--experiments-dir", default="experiments")
    args = parser.parse_args()
    if args.command == "run-study":
        res = run_interpretability_study(
            model_name_or_path=args.model,
            out_dir=args.out_dir,
            experiments_dir=args.experiments_dir,
        )
        print(json.dumps({"status": "ok", "layers": res["architecture"]["num_layers"]}, indent=2))


if __name__ == "__main__":
    main()
