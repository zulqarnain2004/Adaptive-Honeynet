#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:?usage: gateway_setup.sh path/to/lab_config.json [--apply]}"
MODE="${2:-}"

python3 -m src.enforcement print --config "$CONFIG"

if [ "$MODE" = "--apply" ]; then
  sysctl -w net.ipv4.ip_forward=1
  python3 -m src.enforcement install --config "$CONFIG" --apply
  nft list ruleset
fi
