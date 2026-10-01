import hashlib
import hmac

import numpy as np
import pandas as pd
import pytest

from src.behavior_features import BEHAVIOR_FEATURE_NAMES, behavior_fill_values
from src.common_features import COMMON_FEATURE_MAP
from src.flow_extractor import (
    COMMON_COLUMNS, PcapError, anonymize_ips, extract_flows, flows_to_model_matrix, main, parse_packet, read_pcap,
)
from src.retrain_with_improvements import to_numeric_matrix
from tests.pcap_builder import (
    ethernet_frame, icmp_message, ipv4_packet, ipv6_packet, sll_frame, tcp_flow_packets, tcp_segment,
    udp_datagram, write_pcap,
)

C, S = "10.0.0.5", "10.0.0.9"


def test_single_tcp_flow_counts_bytes_and_iat(tmp_path):
    pkts = tcp_flow_packets(C, S, 40000, 80, 100.0, [100, 200, 300], [500, 600], gap=0.1, close=False)
    write_pcap(tmp_path / "a.pcap", pkts)
    flows = extract_flows(tmp_path / "a.pcap")

    assert len(flows) == 1
    row = flows.iloc[0]
    assert row["protocol"] == "tcp"
    assert (row["src_ip"], row["dst_ip"], row["src_port"], row["dst_port"]) == (C, S, 40000, 80)
    assert row["total_fwd_packets"] == 3 and row["total_bwd_packets"] == 2
    assert row["total_fwd_bytes"] == 600 and row["total_bwd_bytes"] == 1100
    assert row["fwd_mean_pkt_size"] == pytest.approx(200.0)
    assert row["bwd_mean_pkt_size"] == pytest.approx(550.0)
    assert row["fwd_iat_mean_ms"] == pytest.approx(200.0, abs=0.01)
    assert row["bwd_iat_mean_ms"] == pytest.approx(200.0, abs=0.01)
    assert row["duration_sec"] == pytest.approx(0.4, abs=1e-5)


def test_forward_direction_is_first_packet_sender_even_from_server_side(tmp_path):
    pkts = tcp_flow_packets(S, C, 80, 40000, 5.0, [10], [20], close=False)
    write_pcap(tmp_path / "a.pcap", pkts)
    row = extract_flows(tmp_path / "a.pcap").iloc[0]
    assert row["src_ip"] == S and row["total_fwd_bytes"] == 10 and row["total_bwd_bytes"] == 20


def test_two_different_flows_are_separated(tmp_path):
    pkts = tcp_flow_packets(C, S, 40000, 80, 1.0, [10], [10], close=False)
    pkts += tcp_flow_packets(C, S, 40001, 80, 1.05, [20], [20], close=False)
    write_pcap(tmp_path / "a.pcap", sorted(pkts, key=lambda p: p[0]))
    assert len(extract_flows(tmp_path / "a.pcap")) == 2


def test_fin_from_both_sides_closes_flow_and_port_reuse_makes_new_flow(tmp_path):
    first = tcp_flow_packets(C, S, 40000, 80, 1.0, [10], [10], close=True)
    second = tcp_flow_packets(C, S, 40000, 80, 3.0, [70], [80], close=False)
    write_pcap(tmp_path / "a.pcap", first + second)
    flows = extract_flows(tmp_path / "a.pcap")
    assert len(flows) == 2
    assert flows.iloc[0]["total_fwd_packets"] == 2
    assert flows.iloc[1]["total_fwd_bytes"] == 70


def test_rst_closes_flow(tmp_path):
    pkts = [
        (1.0, ethernet_frame(ipv4_packet(C, S, 6, tcp_segment(40000, 80, 0, flags=0x02)))),
        (1.1, ethernet_frame(ipv4_packet(S, C, 6, tcp_segment(80, 40000, 0, flags=0x14)))),
        (1.2, ethernet_frame(ipv4_packet(C, S, 6, tcp_segment(40000, 80, 0, flags=0x02)))),
    ]
    write_pcap(tmp_path / "a.pcap", pkts)
    flows = extract_flows(tmp_path / "a.pcap")
    assert len(flows) == 2
    assert flows.iloc[0]["total_bwd_packets"] == 1


def test_one_way_scan_flow_has_zero_backward_side(tmp_path):
    pkts = [(1.0 + i * 0.001, ethernet_frame(ipv4_packet(C, S, 6, tcp_segment(50000, 1000 + i, 0, flags=0x02)))) for i in range(3)]
    write_pcap(tmp_path / "a.pcap", pkts)
    flows = extract_flows(tmp_path / "a.pcap")
    assert len(flows) == 3
    assert (flows["total_bwd_packets"] == 0).all()
    assert (flows["bwd_mean_pkt_size"] == 0).all() and (flows["bwd_iat_mean_ms"] == 0).all()


def test_flow_timeout_splits_long_flow(tmp_path):
    pkts = tcp_flow_packets(C, S, 40000, 80, 0.0, [10] * 5, [], gap=50.0, close=False)
    write_pcap(tmp_path / "a.pcap", pkts)
    flows = extract_flows(tmp_path / "a.pcap", flow_timeout=120.0, idle_timeout=1000.0)
    assert len(flows) == 2
    assert flows["total_fwd_packets"].sum() == 5


def test_idle_timeout_splits_flow(tmp_path):
    pkts = tcp_flow_packets(C, S, 40000, 80, 0.0, [10, 10], [], gap=500.0, close=False)
    write_pcap(tmp_path / "a.pcap", pkts)
    assert len(extract_flows(tmp_path / "a.pcap", idle_timeout=120.0, flow_timeout=10000.0)) == 2


def test_udp_and_icmp_and_protocol_names(tmp_path):
    pkts = [
        (1.0, ethernet_frame(ipv4_packet(C, S, 17, udp_datagram(5000, 53, 40)))),
        (1.1, ethernet_frame(ipv4_packet(S, C, 17, udp_datagram(53, 5000, 100)))),
        (2.0, ethernet_frame(ipv4_packet(C, S, 1, icmp_message(56)))),
        (3.0, ethernet_frame(ipv4_packet(C, S, 47, b"\x00" * 30))),
    ]
    write_pcap(tmp_path / "a.pcap", pkts)
    flows = extract_flows(tmp_path / "a.pcap").set_index("protocol")
    assert flows.loc["udp", "total_fwd_bytes"] == 40 and flows.loc["udp", "total_bwd_bytes"] == 100
    assert flows.loc["icmp", "total_fwd_bytes"] == 56
    assert "other" in flows.index


def test_ipv6_tcp_with_vlan_tag(tmp_path):
    seg = tcp_segment(1234, 443, 77)
    ip = ipv6_packet("2001:db8::1", "2001:db8::2", 6, seg)
    pkts = [(1.0, ethernet_frame(ip, ethertype=0x86DD, vlan=5))]
    write_pcap(tmp_path / "a.pcap", pkts)
    row = extract_flows(tmp_path / "a.pcap").iloc[0]
    assert row["src_ip"] == "2001:db8::1" and row["total_fwd_bytes"] == 77 and row["protocol"] == "tcp"


def test_ethernet_padding_does_not_inflate_bytes(tmp_path):
    ip = ipv4_packet(C, S, 6, tcp_segment(1, 2, 0, flags=0x02))
    pkts = [(1.0, ethernet_frame(ip, pad_to=60))]
    write_pcap(tmp_path / "a.pcap", pkts)
    assert extract_flows(tmp_path / "a.pcap").iloc[0]["total_fwd_bytes"] == 0


def test_tcp_options_are_excluded_from_payload(tmp_path):
    seg = tcp_segment(1, 2, 100, header_len=32)
    write_pcap(tmp_path / "a.pcap", [(1.0, ethernet_frame(ipv4_packet(C, S, 6, seg)))])
    assert extract_flows(tmp_path / "a.pcap").iloc[0]["total_fwd_bytes"] == 100


def test_ip_byte_mode_counts_ip_length(tmp_path):
    seg = tcp_segment(1, 2, 100)
    write_pcap(tmp_path / "a.pcap", [(1.0, ethernet_frame(ipv4_packet(C, S, 6, seg)))])
    assert extract_flows(tmp_path / "a.pcap", byte_mode="ip").iloc[0]["total_fwd_bytes"] == 140


def test_truncated_capture_still_counts_full_payload(tmp_path):
    seg = tcp_segment(1, 2, 1000)
    pkt = ethernet_frame(ipv4_packet(C, S, 6, seg))
    write_pcap(tmp_path / "a.pcap", [(1.0, pkt)], truncate=96, snaplen=96)
    assert extract_flows(tmp_path / "a.pcap").iloc[0]["total_fwd_bytes"] == 1000


def test_non_first_ip_fragments_are_ignored(tmp_path):
    seg = tcp_segment(1, 2, 100)
    pkts = [
        (1.0, ethernet_frame(ipv4_packet(C, S, 6, seg))),
        (1.1, ethernet_frame(ipv4_packet(C, S, 6, b"\x00" * 50, frag=10))),
    ]
    write_pcap(tmp_path / "a.pcap", pkts)
    assert extract_flows(tmp_path / "a.pcap").iloc[0]["total_fwd_packets"] == 1


@pytest.mark.parametrize("endian,nano", [("<", False), (">", False), ("<", True), (">", True)])
def test_all_pcap_magics_and_timestamp_resolution(tmp_path, endian, nano):
    pkts = tcp_flow_packets(C, S, 1, 2, 1000.5, [10, 10], [], gap=0.25, close=False)
    write_pcap(tmp_path / "a.pcap", pkts, endian=endian, nanosecond=nano)
    row = extract_flows(tmp_path / "a.pcap").iloc[0]
    assert row["start_ts"] == pytest.approx(1000.5)
    assert row["fwd_iat_mean_ms"] == pytest.approx(250.0, abs=0.01)


def test_linux_cooked_and_raw_ip_linktypes(tmp_path):
    ip = ipv4_packet(C, S, 6, tcp_segment(1, 2, 33))
    write_pcap(tmp_path / "sll.pcap", [(1.0, sll_frame(ip))], linktype=113)
    write_pcap(tmp_path / "raw.pcap", [(1.0, ip)], linktype=101)
    assert extract_flows(tmp_path / "sll.pcap").iloc[0]["total_fwd_bytes"] == 33
    assert extract_flows(tmp_path / "raw.pcap").iloc[0]["total_fwd_bytes"] == 33


def test_flow_state_carries_across_rotated_files(tmp_path):
    pkts = tcp_flow_packets(C, S, 1, 2, 10.0, [10, 10, 10, 10], [], gap=1.0, close=False)
    write_pcap(tmp_path / "cap_001.pcap", pkts[:2])
    write_pcap(tmp_path / "cap_002.pcap", pkts[2:])
    flows = extract_flows([tmp_path / "cap_002.pcap", tmp_path / "cap_001.pcap"])
    assert len(flows) == 1 and flows.iloc[0]["total_fwd_packets"] == 4


def test_pcapng_and_garbage_are_rejected_clearly(tmp_path):
    (tmp_path / "x.pcapng").write_bytes(b"\x0a\x0d\x0d\x0a" + b"\x00" * 40)
    (tmp_path / "y.pcap").write_bytes(b"NOPE" + b"\x00" * 40)
    with pytest.raises(PcapError, match="pcapng"):
        list(read_pcap(tmp_path / "x.pcapng"))
    with pytest.raises(PcapError, match="not a pcap"):
        list(read_pcap(tmp_path / "y.pcap"))


def test_truncated_final_packet_is_tolerated(tmp_path):
    pkts = tcp_flow_packets(C, S, 1, 2, 1.0, [10, 10], [], close=False)
    write_pcap(tmp_path / "a.pcap", pkts)
    raw = (tmp_path / "a.pcap").read_bytes()
    (tmp_path / "b.pcap").write_bytes(raw[:-5])
    assert extract_flows(tmp_path / "b.pcap").iloc[0]["total_fwd_packets"] == 1


def test_malformed_packets_are_skipped_not_fatal(tmp_path):
    pkts = [(1.0, b"\x00\x01"), (1.1, ethernet_frame(b"\x45\x00")), (1.2, ethernet_frame(ipv4_packet(C, S, 6, tcp_segment(1, 2, 5))))]
    write_pcap(tmp_path / "a.pcap", pkts)
    assert len(extract_flows(tmp_path / "a.pcap")) == 1


def test_empty_capture_returns_empty_frame_with_schema(tmp_path):
    write_pcap(tmp_path / "a.pcap", [])
    flows = extract_flows(tmp_path / "a.pcap")
    assert len(flows) == 0 and set(COMMON_COLUMNS) <= set(flows.columns)


def test_schema_matches_common_feature_map(tmp_path):
    write_pcap(tmp_path / "a.pcap", tcp_flow_packets(C, S, 1, 2, 1.0, [10], [10]))
    flows = extract_flows(tmp_path / "a.pcap")
    assert set(COMMON_FEATURE_MAP) <= set(flows.columns)


def test_model_matrix_matches_retrain_feature_pipeline(tmp_path):
    pkts = tcp_flow_packets(C, S, 1, 2, 1.0, [10, 20], [30], close=False)
    pkts += [(9.0, ethernet_frame(ipv4_packet(C, S, 6, tcp_segment(7, 8, 0, flags=0x02))))]
    write_pcap(tmp_path / "a.pcap", pkts)
    flows = extract_flows(tmp_path / "a.pcap")
    common = flows[COMMON_COLUMNS].copy()
    common["Label"] = 0
    from src.behavior_features import add_behavior_features
    _, _, feature_names = to_numeric_matrix(add_behavior_features(common))

    X = flows_to_model_matrix(flows, feature_names)
    assert X.shape == (len(flows), len(feature_names))
    assert np.isfinite(X).all()
    assert set(BEHAVIOR_FEATURE_NAMES) <= set(feature_names)


def test_model_matrix_uses_fixed_fill_values_so_single_rows_match_batch(tmp_path):
    pkts = tcp_flow_packets(C, S, 1, 2, 1.0, [10, 20], [30], close=False)
    pkts += [(9.0, ethernet_frame(ipv4_packet(C, S, 6, tcp_segment(7, 8, 0, flags=0x02))))]
    write_pcap(tmp_path / "a.pcap", pkts)
    flows = extract_flows(tmp_path / "a.pcap")
    fills = behavior_fill_values(flows[COMMON_COLUMNS])
    names = COMMON_COLUMNS[1:] + BEHAVIOR_FEATURE_NAMES
    batch = flows_to_model_matrix(flows, names, fill_values=fills)
    single = np.vstack([flows_to_model_matrix(flows.iloc[[i]], names, fill_values=fills) for i in range(len(flows))])
    assert np.allclose(batch, single)


def test_unknown_feature_name_raises_clear_error(tmp_path):
    write_pcap(tmp_path / "a.pcap", tcp_flow_packets(C, S, 1, 2, 1.0, [10], [10]))
    flows = extract_flows(tmp_path / "a.pcap")
    with pytest.raises(ValueError, match="not producible"):
        flows_to_model_matrix(flows, ["sttl"])


def test_anonymize_ips_is_keyed_consistent_and_hides_addresses(tmp_path):
    write_pcap(tmp_path / "a.pcap", tcp_flow_packets(C, S, 1, 2, 1.0, [10], [10]))
    flows = extract_flows(tmp_path / "a.pcap")
    anon = anonymize_ips(flows, b"secret")
    assert C not in set(anon["src_ip"]) and S not in set(anon["dst_ip"])
    assert anon["src_ip"].iloc[0] == hmac.new(b"secret", C.encode(), hashlib.sha256).hexdigest()[:16]
    assert anonymize_ips(flows, b"other")["src_ip"].iloc[0] != anon["src_ip"].iloc[0]
    assert (anon["total_fwd_bytes"] == flows["total_fwd_bytes"]).all()


def test_cli_writes_csv(tmp_path):
    write_pcap(tmp_path / "a.pcap", tcp_flow_packets(C, S, 1, 2, 1.0, [10], [10]))
    out = tmp_path / "flows.csv"
    main([str(tmp_path / "a.pcap"), "--out", str(out), "--anonymize-key", "k"])
    df = pd.read_csv(out)
    assert len(df) == 1 and C not in df["src_ip"].tolist()


def test_parse_packet_returns_none_for_non_ip_ethertype():
    assert parse_packet(1.0, 1, ethernet_frame(b"\x00" * 30, ethertype=0x0806)) is None


def test_memory_cap_evicts_oldest_flows(tmp_path):
    pkts = []
    for i in range(20):
        pkts.append((1.0 + i * 0.001, ethernet_frame(ipv4_packet(C, S, 6, tcp_segment(1000 + i, 80, 5)))))
    write_pcap(tmp_path / "a.pcap", pkts)
    flows = extract_flows(tmp_path / "a.pcap", max_flows=5)
    assert len(flows) == 20


from tests.pcap_builder import tcp_handshake_flow


def _hs(tmp_path, packets, **kw):
    write_pcap(tmp_path / "h.pcap", sorted(packets, key=lambda p: p[0]))
    return extract_flows(tmp_path / "h.pcap", **kw)


def test_completed_handshake_marks_source_as_verified(tmp_path):
    flows = _hs(tmp_path, tcp_handshake_flow(C, S, 40000, 80, 1.0, [100], [200]))
    assert len(flows) == 1 and bool(flows.iloc[0]["handshake_completed"]) is True


def test_syn_only_scan_is_not_verified(tmp_path):
    flows = _hs(tmp_path, [(1.0, ethernet_frame(ipv4_packet(C, S, 6, tcp_segment(50000, 80, 0, flags=0x02, seq=777))))])
    assert bool(flows.iloc[0]["handshake_completed"]) is False


def test_synack_seen_but_no_final_ack_is_not_verified(tmp_path):
    flows = _hs(tmp_path, tcp_handshake_flow(C, S, 40000, 80, 1.0, third_ack=False))
    assert flows.iloc[0]["total_bwd_packets"] == 1 and bool(flows.iloc[0]["handshake_completed"]) is False


def test_blind_ack_with_wrong_acknowledgement_number_is_not_verified(tmp_path):
    flows = _hs(tmp_path, tcp_handshake_flow(C, S, 40000, 80, 1.0, third_ack_value=123456))
    assert bool(flows.iloc[0]["handshake_completed"]) is False


def test_synack_that_does_not_acknowledge_the_syn_is_ignored(tmp_path):
    flows = _hs(tmp_path, tcp_handshake_flow(C, S, 40000, 80, 1.0, synack_ack_value=42))
    assert bool(flows.iloc[0]["handshake_completed"]) is False


def test_midstream_flow_without_handshake_is_not_verified(tmp_path):
    flows = _hs(tmp_path, tcp_flow_packets(C, S, 40000, 80, 1.0, [100, 100], [200, 200], close=False))
    assert bool(flows.iloc[0]["handshake_completed"]) is False


def test_udp_and_icmp_are_never_verified(tmp_path):
    pkts = [
        (1.0, ethernet_frame(ipv4_packet(C, S, 17, udp_datagram(5000, 53, 40)))),
        (1.1, ethernet_frame(ipv4_packet(S, C, 17, udp_datagram(53, 5000, 100)))),
        (2.0, ethernet_frame(ipv4_packet(C, S, 1, icmp_message(56)))),
        (2.1, ethernet_frame(ipv4_packet(S, C, 1, icmp_message(56)))),
    ]
    flows = _hs(tmp_path, pkts)
    assert not flows["handshake_completed"].any()


def test_sequence_number_wraparound_still_verifies(tmp_path):
    flows = _hs(tmp_path, tcp_handshake_flow(C, S, 40000, 80, 1.0, client_isn=0xFFFFFFFF, server_isn=0xFFFFFFFE))
    assert bool(flows.iloc[0]["handshake_completed"]) is True


def test_syn_retransmission_does_not_break_verification(tmp_path):
    base = tcp_handshake_flow(C, S, 40000, 80, 1.0)
    retrans = (1.01, ethernet_frame(ipv4_packet(C, S, 6, tcp_segment(40000, 80, 0, flags=0x02, seq=1000, ack=0))))
    assert bool(_hs(tmp_path, base + [retrans]).iloc[0]["handshake_completed"]) is True


def test_flow_that_starts_with_server_side_packet_is_not_verified(tmp_path):
    flows = _hs(tmp_path, tcp_handshake_flow(S, C, 80, 40000, 1.0)[1:])
    assert bool(flows.iloc[0]["handshake_completed"]) is False


def test_port_reuse_after_close_needs_its_own_handshake(tmp_path):
    first = tcp_handshake_flow(C, S, 40000, 80, 1.0, [10], [10], close=True)
    second = tcp_handshake_flow(C, S, 40000, 80, 3.0, third_ack=False)
    flows = _hs(tmp_path, first + second)
    assert len(flows) == 2 and [bool(v) for v in flows["handshake_completed"]] == [True, False]


def test_handshake_state_carries_across_rotated_files(tmp_path):
    pkts = tcp_handshake_flow(C, S, 40000, 80, 1.0, [10, 10])
    write_pcap(tmp_path / "cap_001.pcap", pkts[:2])
    write_pcap(tmp_path / "cap_002.pcap", pkts[2:])
    flows = extract_flows([tmp_path / "cap_001.pcap", tmp_path / "cap_002.pcap"])
    assert len(flows) == 1 and bool(flows.iloc[0]["handshake_completed"]) is True


def test_handshake_column_is_metadata_not_a_model_feature(tmp_path):
    flows = _hs(tmp_path, tcp_handshake_flow(C, S, 40000, 80, 1.0, [10], [10]))
    assert "handshake_completed" in flows.columns and "handshake_completed" not in COMMON_COLUMNS
    X = flows_to_model_matrix(flows, ["total_fwd_packets", "fwd_bwd_packet_ratio"])
    assert X.shape == (1, 2)


def test_seq_and_ack_parsing_matches_scapy(tmp_path):
    scapy = pytest.importorskip("scapy.all")
    pkts = tcp_handshake_flow(C, S, 40000, 80, 1.0, [50], [60], client_isn=123456, server_isn=987654)
    write_pcap(tmp_path / "s.pcap", pkts)
    mine = [parse_packet(ts, lt, data) for ts, lt, data in read_pcap(tmp_path / "s.pcap")]
    theirs = scapy.rdpcap(str(tmp_path / "s.pcap"))
    for m, t in zip(mine, theirs):
        assert m.seq == t[scapy.TCP].seq and m.ack == t[scapy.TCP].ack
