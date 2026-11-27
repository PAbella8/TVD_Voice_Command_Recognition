"""Package training results for download.

    python -m src.package --output-dir /kaggle/working/outputs --dest /kaggle/working

Writes two archives into ``--dest``:

- ``results.zip``: metrics, histories, predictions and figures of every experiment
  (plus ``assets/`` if it exists), without model weights.
- ``best_model.zip``: the experiment with the highest test accuracy, weights included.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

WEIGHT_SUFFIXES = {".keras", ".pt", ".h5"}


def _add_tree(zf: zipfile.ZipFile, folder: Path, base: Path, with_weights: bool) -> None:
    for path in sorted(folder.rglob("*")):
        if path.is_file() and (with_weights or path.suffix not in WEIGHT_SUFFIXES):
            zf.write(path, path.relative_to(base))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--assets-dir", type=Path, default=None)
    parser.add_argument("--dest", type=Path, default=Path("."))
    args = parser.parse_args(argv)

    metrics = [json.loads(p.read_text()) for p in sorted(args.output_dir.glob("*/metrics.json"))]
    if not metrics:
        raise SystemExit(f"No finished experiments in {args.output_dir}")
    print(f"{len(metrics)} finished experiments:")
    for m in sorted(metrics, key=lambda m: -m["test_accuracy"]):
        print(f"  {m['experiment']:<22} {100 * m['test_accuracy']:.2f}%")

    base = args.output_dir.parent
    args.dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.dest / "results.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        _add_tree(zf, args.output_dir, base, with_weights=False)
        if args.assets_dir and args.assets_dir.exists():
            _add_tree(zf, args.assets_dir, args.assets_dir.parent, with_weights=False)

    best = max(metrics, key=lambda m: m["test_accuracy"])["experiment"]
    with zipfile.ZipFile(args.dest / "best_model.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        _add_tree(zf, args.output_dir / best, base, with_weights=True)

    for name in ("results.zip", "best_model.zip"):
        size = (args.dest / name).stat().st_size / 1e6
        print(f"{name}: {size:.1f} MB")
    print("Best experiment:", best)


if __name__ == "__main__":
    main()
