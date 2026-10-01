#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:?usage: decoys_setup.sh path/to/lab_config.json}"
LOG_DIR="${2:-/var/lib/adm/decoy_logs}"

mkdir -p "$LOG_DIR"
exec python3 -m src.decoys --config "$CONFIG" --log "$LOG_DIR/decoys.jsonl"
