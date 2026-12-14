"""Command-line entry point: python -m cervical_cancer_ml.cli <command>."""

from __future__ import annotations

import argparse
import json
import sys

from .config import load_config
from .data import download_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cervical_cancer_ml", description=__doc__)
    parser.add_argument("--root", default=".", help="project root holding configs/")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch the dataset and verify its checksum")
    commands.add_parser("validate", help="validate and audit the dataset")
    train = commands.add_parser("train", help="tune, train and evaluate every model")
    train.add_argument("--config", default="configs/models.yaml")
    train.add_argument("--trials", type=int, help="override the number of Optuna trials")
    explain = commands.add_parser("explain", help="SHAP analysis")
    explain.add_argument("--model", default="stacking")
    commands.add_parser("figures", help="regenerate figures 1-10 and 17")
    return parser


def run(args) -> None:
    cfg = load_config(args.root, getattr(args, "config", "configs/models.yaml"))
    if args.command == "download":
        spec = cfg.project["dataset"]
        path = download_dataset(spec["download_url"], cfg.data_path, spec["sha256"])
        print(f"saved {path}")
        return
    from . import experiment  # heavy imports only when needed

    if args.command == "validate":
        _, summary = experiment.audit(cfg)
        keys = ("sha256", "rows", "paper_rows", "feature_count", "duplicate_rows", "class_counts")
        print(json.dumps({k: summary[k] for k in keys}, indent=2))
    elif args.command == "train":
        experiment.train(cfg, args.trials)
    elif args.command == "explain":
        from .explain_run import run_explanations

        run_explanations(cfg, args.model)
    elif args.command == "figures":
        from .data import load_dataset
        from .plots import make_figures

        make_figures(cfg, load_dataset(cfg.data_path))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
