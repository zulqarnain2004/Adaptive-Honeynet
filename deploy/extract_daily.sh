#!/usr/bin/env bash
set -euo pipefail

PCAP_DIR="${PCAP_DIR:-/var/lib/adm/pcap}"
FLOW_DIR="${FLOW_DIR:-/var/lib/adm/flows}"
ANON_KEY_FILE="${ANON_KEY_FILE:-}"
DAY="${1:-$(date -u -d yesterday +%Y%m%d)}"

mkdir -p "$FLOW_DIR"
files=("$PCAP_DIR"/cap_"$DAY"_*.pcap)
if [ ! -e "${files[0]}" ]; then
  echo "no captures for $DAY" >&2
  exit 1
fi

args=(--out "$FLOW_DIR/flows_$DAY.parquet")
if [ -n "$ANON_KEY_FILE" ]; then
  args+=(--anonymize-key "$(cat "$ANON_KEY_FILE")")
fi

python3 -m src.flow_extractor "${files[@]}" "${args[@]}"
