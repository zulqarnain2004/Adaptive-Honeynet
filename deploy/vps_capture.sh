#!/usr/bin/env bash
set -euo pipefail

IFACE="${IFACE:-eth0}"
OUT_DIR="${OUT_DIR:-/var/lib/adm/pcap}"
ADMIN_PORT="${ADMIN_PORT:-22}"
SNAPLEN="${SNAPLEN:-128}"
ROTATE_SECONDS="${ROTATE_SECONDS:-3600}"
RUN_USER="${RUN_USER:-nobody}"

mkdir -p "$OUT_DIR"
chown "$RUN_USER" "$OUT_DIR"

exec tcpdump -i "$IFACE" -n -s "$SNAPLEN" -G "$ROTATE_SECONDS" -Z "$RUN_USER" \
  -w "$OUT_DIR/cap_%Y%m%d_%H%M%S.pcap" "not port $ADMIN_PORT"
