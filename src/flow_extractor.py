import argparse
import hashlib
import hmac
import ipaddress
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.behavior_features import BEHAVIOR_FEATURE_NAMES, add_behavior_features
from src.common_features import COMMON_FEATURE_MAP

PCAP_MAGICS = {
    b"\xd4\xc3\xb2\xa1": ("<", 1e-6),
    b"\xa1\xb2\xc3\xd4": (">", 1e-6),
    b"\x4d\x3c\xb2\xa1": ("<", 1e-9),
    b"\xa1\xb2\x3c\x4d": (">", 1e-9),
}
PCAPNG_MAGIC = b"\x0a\x0d\x0d\x0a"

LINKTYPE_ETHERNET = 1
LINKTYPE_RAW_BSD = 12
LINKTYPE_RAW = 101
LINKTYPE_LINUX_SLL = 113
LINKTYPE_LINUX_SLL2 = 276

PROTO_ICMP = 1
PROTO_TCP = 6
PROTO_UDP = 17

TCP_FIN = 0x01
TCP_SYN = 0x02
TCP_RST = 0x04
TCP_ACK = 0x10
SEQ_MASK = 0xFFFFFFFF

FLOW_METADATA_COLUMNS = ["src_ip", "dst_ip", "src_port", "dst_port", "start_ts", "end_ts", "handshake_completed"]
COMMON_COLUMNS = list(COMMON_FEATURE_MAP.keys())


class PcapError(ValueError):
    pass


@dataclass
class Packet:
    ts: float
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    proto: int
    payload_len: int
    ip_len: int
    tcp_flags: int = 0
    seq: int = 0
    ack: int = 0


@dataclass
class FlowState:
    fwd_ip: str
    fwd_port: int
    bwd_ip: str
    bwd_port: int
    proto: int
    start_ts: float
    last_ts: float
    fwd_packets: int = 0
    bwd_packets: int = 0
    fwd_payload: int = 0
    bwd_payload: int = 0
    fwd_ip_bytes: int = 0
    bwd_ip_bytes: int = 0
    last_fwd_ts: float = None
    last_bwd_ts: float = None
    fwd_iat_sum: float = 0.0
    bwd_iat_sum: float = 0.0
    fwd_iat_n: int = 0
    bwd_iat_n: int = 0
    fin_fwd: bool = False
    fin_bwd: bool = False
    syn_seq: int = None
    synack_seq: int = None
    handshake_ok: bool = False
    closed: bool = field(default=False)


def _read_exact(handle, n: int) -> bytes:
    data = handle.read(n)
    return data if len(data) == n else b""


def read_pcap(path):
    with open(path, "rb") as handle:
        magic = handle.read(4)
        if magic == PCAPNG_MAGIC:
            raise PcapError("pcapng is not supported; capture with tcpdump -w (classic pcap) or convert with editcap -F pcap")
        if magic not in PCAP_MAGICS:
            raise PcapError(f"not a pcap file: unknown magic {magic!r}")
        endian, resolution = PCAP_MAGICS[magic]
        rest = _read_exact(handle, 20)
        if not rest:
            raise PcapError("truncated pcap global header")
        _, _, _, _, _, linktype = struct.unpack(endian + "HHiIII", rest)
        header_struct = struct.Struct(endian + "IIII")

        while True:
            raw = handle.read(16)
            if len(raw) < 16:
                return
            ts_sec, ts_frac, incl_len, orig_len = header_struct.unpack(raw)
            data = handle.read(incl_len)
            if len(data) < incl_len:
                return
            yield ts_sec + ts_frac * resolution, linktype, data


def _l3_offset(linktype: int, data: bytes):
    if linktype == LINKTYPE_ETHERNET:
        if len(data) < 14:
            return None
        ethertype = struct.unpack(">H", data[12:14])[0]
        offset = 14
        while ethertype in (0x8100, 0x88A8) and len(data) >= offset + 4:
            ethertype = struct.unpack(">H", data[offset + 2:offset + 4])[0]
            offset += 4
        if ethertype in (0x0800, 0x86DD):
            return offset
        return None
    if linktype == LINKTYPE_LINUX_SLL:
        if len(data) < 16:
            return None
        proto = struct.unpack(">H", data[14:16])[0]
        return 16 if proto in (0x0800, 0x86DD) else None
    if linktype == LINKTYPE_LINUX_SLL2:
        if len(data) < 20:
            return None
        proto = struct.unpack(">H", data[0:2])[0]
        return 20 if proto in (0x0800, 0x86DD) else None
    if linktype in (LINKTYPE_RAW, LINKTYPE_RAW_BSD):
        return 0
    return None


def _parse_transport(proto: int, data: bytes, offset: int, ip_payload_len: int):
    src_port = dst_port = 0
    payload_len = ip_payload_len
    flags = 0
    seq = ack = 0
    if proto == PROTO_TCP:
        if len(data) < offset + 14:
            return None
        src_port, dst_port = struct.unpack(">HH", data[offset:offset + 4])
        seq, ack = struct.unpack(">II", data[offset + 4:offset + 12])
        header_len = (data[offset + 12] >> 4) * 4
        flags = data[offset + 13]
        payload_len = max(0, ip_payload_len - header_len)
    elif proto == PROTO_UDP:
        if len(data) < offset + 8:
            return None
        src_port, dst_port = struct.unpack(">HH", data[offset:offset + 4])
        payload_len = max(0, ip_payload_len - 8)
    elif proto == PROTO_ICMP:
        payload_len = max(0, ip_payload_len - 8)
    return src_port, dst_port, payload_len, flags, seq, ack


def parse_packet(ts: float, linktype: int, data: bytes):
    offset = _l3_offset(linktype, data)
    if offset is None or len(data) <= offset:
        return None
    version = data[offset] >> 4

    if version == 4:
        if len(data) < offset + 20:
            return None
        ihl = (data[offset] & 0x0F) * 4
        if ihl < 20:
            return None
        total_len = struct.unpack(">H", data[offset + 2:offset + 4])[0]
        frag = struct.unpack(">H", data[offset + 6:offset + 8])[0]
        if frag & 0x1FFF:
            return None
        proto = data[offset + 9]
        src_ip = str(ipaddress.IPv4Address(data[offset + 12:offset + 16]))
        dst_ip = str(ipaddress.IPv4Address(data[offset + 16:offset + 20]))
        ip_payload_len = max(0, total_len - ihl)
        transport_offset = offset + ihl
    elif version == 6:
        if len(data) < offset + 40:
            return None
        payload_len_field = struct.unpack(">H", data[offset + 4:offset + 6])[0]
        proto = data[offset + 6]
        src_ip = str(ipaddress.IPv6Address(data[offset + 8:offset + 24]))
        dst_ip = str(ipaddress.IPv6Address(data[offset + 24:offset + 40]))
        transport_offset = offset + 40
        ip_payload_len = payload_len_field
        total_len = payload_len_field + 40
        while proto in (0, 43, 60):
            if len(data) < transport_offset + 2:
                return None
            next_proto = data[transport_offset]
            ext_len = (data[transport_offset + 1] + 1) * 8
            proto = next_proto
            transport_offset += ext_len
            ip_payload_len = max(0, ip_payload_len - ext_len)
        if proto == 44:
            return None
    else:
        return None

    parsed = _parse_transport(proto, data, transport_offset, ip_payload_len)
    if parsed is None:
        return None
    src_port, dst_port, payload_len, flags, seq, ack = parsed
    return Packet(ts, src_ip, dst_ip, src_port, dst_port, proto, payload_len, total_len, flags, seq, ack)


def _flow_key(pkt: Packet):
    a = (pkt.src_ip, pkt.src_port)
    b = (pkt.dst_ip, pkt.dst_port)
    return (pkt.proto,) + (a + b if a <= b else b + a)


class FlowTable:
    def __init__(self, flow_timeout: float = 120.0, idle_timeout: float = 120.0,
                 byte_mode: str = "payload", max_flows: int = 500_000, sweep_every: int = 50_000):
        if byte_mode not in ("payload", "ip"):
            raise ValueError("byte_mode must be payload or ip")
        self.flow_timeout = flow_timeout
        self.idle_timeout = idle_timeout
        self.byte_mode = byte_mode
        self.max_flows = max_flows
        self.sweep_every = sweep_every
        self.active = {}
        self.finished = []
        self._seen = 0

    def _expired(self, flow: FlowState, ts: float) -> bool:
        return (ts - flow.start_ts > self.flow_timeout) or (ts - flow.last_ts > self.idle_timeout)

    def _finish(self, key):
        self.finished.append(self.active.pop(key))

    def add(self, pkt: Packet):
        key = _flow_key(pkt)
        flow = self.active.get(key)
        if flow is not None and self._expired(flow, pkt.ts):
            self._finish(key)
            flow = None

        if flow is None:
            flow = FlowState(
                fwd_ip=pkt.src_ip, fwd_port=pkt.src_port, bwd_ip=pkt.dst_ip, bwd_port=pkt.dst_port,
                proto=pkt.proto, start_ts=pkt.ts, last_ts=pkt.ts,
            )
            self.active[key] = flow

        is_fwd = (pkt.src_ip == flow.fwd_ip and pkt.src_port == flow.fwd_port)
        if is_fwd:
            if flow.last_fwd_ts is not None:
                flow.fwd_iat_sum += pkt.ts - flow.last_fwd_ts
                flow.fwd_iat_n += 1
            flow.last_fwd_ts = pkt.ts
            flow.fwd_packets += 1
            flow.fwd_payload += pkt.payload_len
            flow.fwd_ip_bytes += pkt.ip_len
            if pkt.tcp_flags & TCP_FIN:
                flow.fin_fwd = True
            if pkt.proto == PROTO_TCP:
                self._track_handshake_fwd(flow, pkt)
        else:
            if flow.last_bwd_ts is not None:
                flow.bwd_iat_sum += pkt.ts - flow.last_bwd_ts
                flow.bwd_iat_n += 1
            flow.last_bwd_ts = pkt.ts
            flow.bwd_packets += 1
            flow.bwd_payload += pkt.payload_len
            flow.bwd_ip_bytes += pkt.ip_len
            if pkt.tcp_flags & TCP_FIN:
                flow.fin_bwd = True
            if pkt.proto == PROTO_TCP:
                self._track_handshake_bwd(flow, pkt)

        flow.last_ts = max(flow.last_ts, pkt.ts)

        if pkt.proto == PROTO_TCP and ((pkt.tcp_flags & TCP_RST) or (flow.fin_fwd and flow.fin_bwd)):
            self._finish(key)

        self._seen += 1
        if len(self.active) > self.max_flows:
            self._evict_oldest()
        if self._seen % self.sweep_every == 0:
            self.expire(pkt.ts)

    @staticmethod
    def _track_handshake_fwd(flow: FlowState, pkt: Packet):
        flags = pkt.tcp_flags
        if flags & TCP_SYN and not flags & TCP_ACK:
            if flow.syn_seq is None or flow.synack_seq is None:
                flow.syn_seq = pkt.seq
        elif flags & TCP_ACK and not flags & (TCP_SYN | TCP_RST):
            if flow.synack_seq is not None and pkt.ack == (flow.synack_seq + 1) & SEQ_MASK:
                flow.handshake_ok = True

    @staticmethod
    def _track_handshake_bwd(flow: FlowState, pkt: Packet):
        flags = pkt.tcp_flags
        if flags & TCP_SYN and flags & TCP_ACK and flow.syn_seq is not None:
            if pkt.ack == (flow.syn_seq + 1) & SEQ_MASK:
                flow.synack_seq = pkt.seq

    def _evict_oldest(self):
        oldest = min(self.active, key=lambda k: self.active[k].last_ts)
        self._finish(oldest)

    def expire(self, now: float):
        for key in [k for k, f in self.active.items() if self._expired(f, now)]:
            self._finish(key)

    def flush(self):
        for key in list(self.active):
            self._finish(key)

    def drain(self) -> list:
        done, self.finished = self.finished, []
        return done


def _protocol_name(proto: int) -> str:
    return {PROTO_TCP: "tcp", PROTO_UDP: "udp", PROTO_ICMP: "icmp"}.get(proto, "other")


def flow_to_row(flow: FlowState, byte_mode: str = "payload") -> dict:
    if byte_mode == "payload":
        fwd_bytes, bwd_bytes = flow.fwd_payload, flow.bwd_payload
    else:
        fwd_bytes, bwd_bytes = flow.fwd_ip_bytes, flow.bwd_ip_bytes
    return {
        "protocol": _protocol_name(flow.proto),
        "duration_sec": float(flow.last_ts - flow.start_ts),
        "total_fwd_packets": flow.fwd_packets,
        "total_bwd_packets": flow.bwd_packets,
        "total_fwd_bytes": float(fwd_bytes),
        "total_bwd_bytes": float(bwd_bytes),
        "fwd_mean_pkt_size": float(fwd_bytes / flow.fwd_packets) if flow.fwd_packets else 0.0,
        "bwd_mean_pkt_size": float(bwd_bytes / flow.bwd_packets) if flow.bwd_packets else 0.0,
        "fwd_iat_mean_ms": float(flow.fwd_iat_sum / flow.fwd_iat_n * 1000.0) if flow.fwd_iat_n else 0.0,
        "bwd_iat_mean_ms": float(flow.bwd_iat_sum / flow.bwd_iat_n * 1000.0) if flow.bwd_iat_n else 0.0,
        "src_ip": flow.fwd_ip,
        "dst_ip": flow.bwd_ip,
        "src_port": flow.fwd_port,
        "dst_port": flow.bwd_port,
        "start_ts": flow.start_ts,
        "end_ts": flow.last_ts,
        "handshake_completed": bool(flow.proto == PROTO_TCP and flow.handshake_ok),
    }


def extract_flows(pcap_paths, flow_timeout: float = 120.0, idle_timeout: float = 120.0,
                  byte_mode: str = "payload", max_flows: int = 500_000) -> pd.DataFrame:
    if isinstance(pcap_paths, (str, Path)):
        pcap_paths = [pcap_paths]

    table = FlowTable(flow_timeout=flow_timeout, idle_timeout=idle_timeout,
                      byte_mode=byte_mode, max_flows=max_flows)
    rows = []
    for path in sorted(pcap_paths, key=lambda p: str(p)):
        for ts, linktype, data in read_pcap(path):
            pkt = parse_packet(ts, linktype, data)
            if pkt is not None:
                table.add(pkt)
        rows.extend(flow_to_row(f, byte_mode) for f in table.drain())
    table.flush()
    rows.extend(flow_to_row(f, byte_mode) for f in table.drain())

    columns = COMMON_COLUMNS + FLOW_METADATA_COLUMNS
    if not rows:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(rows, columns=columns)
    return df.sort_values("start_ts", kind="stable").reset_index(drop=True)


def anonymize_ips(df: pd.DataFrame, key: bytes, columns=("src_ip", "dst_ip")) -> pd.DataFrame:
    out = df.copy()
    cache = {}

    def mask(value: str) -> str:
        if value not in cache:
            cache[value] = hmac.new(key, value.encode(), hashlib.sha256).hexdigest()[:16]
        return cache[value]

    for column in columns:
        if column in out.columns:
            out[column] = out[column].map(mask)
    return out


def flows_to_model_matrix(flows: pd.DataFrame, feature_names: list, fill_values: dict = None):
    if len(flows) == 0:
        return np.zeros((0, len(feature_names)), dtype="float32")
    enriched = add_behavior_features(flows[COMMON_COLUMNS], fill_values=fill_values)
    available = set(enriched.columns)
    missing = [name for name in feature_names if name not in available]
    if missing:
        raise ValueError(
            f"features not producible from extracted flows: {missing}. "
            f"Producible: {sorted(available - {'protocol'})}"
        )
    return enriched[feature_names].astype("float32").values


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert classic pcap files into flow feature tables")
    parser.add_argument("pcaps", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--byte-mode", choices=["payload", "ip"], default="payload")
    parser.add_argument("--flow-timeout", type=float, default=120.0)
    parser.add_argument("--idle-timeout", type=float, default=120.0)
    parser.add_argument("--anonymize-key", default=None)
    args = parser.parse_args(argv)

    flows = extract_flows(args.pcaps, flow_timeout=args.flow_timeout, idle_timeout=args.idle_timeout,
                          byte_mode=args.byte_mode)
    if args.anonymize_key:
        flows = anonymize_ips(flows, args.anonymize_key.encode())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".csv":
        flows.to_csv(out, index=False)
    else:
        flows.to_parquet(out, index=False)
    print(f"wrote {len(flows)} flows to {out}")


if __name__ == "__main__":
    main()
