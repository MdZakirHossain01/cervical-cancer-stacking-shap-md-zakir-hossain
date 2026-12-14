"""Score a CSV with a trained model. Research demonstration only, not for clinical use."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cervical_cancer_ml.config import load_config  # noqa: E402
from cervical_cancer_ml.data import TARGET, normalize_name, read_table  # noqa: E402
from cervical_cancer_ml.models import MODEL_NAMES  # noqa: E402
from cervical_cancer_ml.plots import load_model  # noqa: E402

DISCLAIMER = (
    "Research output only. Not clinically validated. Do not use to diagnose cancer, "
    "decide screening eligibility, or guide treatment."
)


def score(cfg, input_path: Path, model_name: str):
    """Return a new table with one probability per input row."""
    frame = read_table(input_path)
    frame = frame.set_axis([normalize_name(c) for c in frame.columns], axis=1)
    model = load_model(cfg, model_name)
    required = list(model.named_steps["preprocess"].feature_names_in_)
    missing = sorted(set(required) - set(frame.columns) - {TARGET})
    if missing:
        raise ValueError(f"Input is missing columns: {missing}")
    probability = model.predict_proba(frame[required])[:, 1]
    return frame[[]].assign(model_probability_biopsy_positive=probability)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV/XLSX with the dataset's columns")
    parser.add_argument("--model", choices=MODEL_NAMES, default="stacking")
    parser.add_argument("--output", type=Path, help="write predictions to this CSV")
    args = parser.parse_args(argv)
    print(DISCLAIMER, file=sys.stderr)
    try:
        result = score(load_config(ROOT), args.input, args.model)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.output:
        result.to_csv(args.output, index_label="row")
    else:
        print(result.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
