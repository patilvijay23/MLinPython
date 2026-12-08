"""Validate the local MovieLens data and write a chronological cohort audit."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from src.data import build_audit, build_evaluation_windows, load_movielens
from src.data_archive import DEFAULT_CONFIG, archive_spec, configured_path, load_config


def main() -> int:
    """Run the dataset audit and atomically publish its JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        spec = archive_spec(config)
        archive = configured_path(args.config, config, "raw") / f"{spec.name}.zip"
        data = load_movielens(archive, spec)
        settings = config["evaluation"]
        windows = build_evaluation_windows(data, settings)
        report = build_audit(data, spec, settings, windows)
        output = configured_path(args.config, config, "processed") / "dataset_audit.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".audit-", dir=output.parent) as directory:
            pending = Path(directory) / output.name
            pending.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            pending.replace(output)
    except (KeyError, OSError, ValueError) as error:
        print(f"MovieLens audit failed: {error}", file=sys.stderr)
        return 1

    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
