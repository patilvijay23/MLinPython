"""Verify and cache the configured MovieLens ZIP archive."""

import argparse
from pathlib import Path
import sys

from src.data_archive import DEFAULT_CONFIG, archive_spec, configured_path, load_config, prepare_archive


def main() -> int:
    """Run the downloader or import a previously downloaded archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--from-file", type=Path, help="Import a local ZIP using the same checks")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        path, digest, reused = prepare_archive(
            configured_path(args.config, config, "raw"), archive_spec(config), args.from_file
        )
    except (KeyError, OSError, ValueError) as error:
        print(f"MovieLens archive check failed: {error}", file=sys.stderr)
        return 1

    print(f"{'Reused' if reused else 'Saved'} verified archive {path}")
    print(f"SHA-256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
