from __future__ import annotations

import argparse
from pathlib import Path


def existing_path_or_placeholder(value: str) -> str:
    return str(Path(value))

def main() -> None:
    parser = argparse.ArgumentParser(description="Train VMSA on a prepared CRISM benchmark.")
    parser.add_argument("--config", default="configs/crism_vmsa_example.yaml", help="Path to a YAML config.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for training outputs.")
    parser.add_argument("--dry-run", action="store_true", help="Validate arguments without starting training.")
    args = parser.parse_args()
    if args.dry_run:
        print(f"config={existing_path_or_placeholder(args.config)}")
        print(f"output_dir={existing_path_or_placeholder(args.output_dir)}")
        print("Dry run complete. No training was started.")
        return
    raise SystemExit(
        "Full training requires prepared CRISM data. Use --dry-run to validate the entry point, "
        "then adapt this wrapper to your local data manifest and training protocol."
    )


if __name__ == "__main__":
    main()
