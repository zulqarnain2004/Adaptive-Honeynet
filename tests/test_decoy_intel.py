import json
import os

import pandas as pd
import pytest

from src.decoy_intel import (
    DecoyEventCollector, DecoyEventTailer, DecoyIntel, decoy_flow_indices, hostile_source_flow_indices,
)
from src.decoys import DecoyEvent, DecoyServer, JsonlSink, PERSONAS
from src.threat_intel import HoneypotObservations


def _event(src="93.184.216.34", event="connect", service="ssh", port=22, ts=1000.0, zone=0, **data):
    return DecoyEvent(ts, zone, "decoy-zone0", "ubuntu_lamp", service, port, src, 40000, "s1", event, data)


def test_single_touch_is_level_one_and_credentials_make_it_hostile():
    intel = DecoyIntel(clock=lambda: 1000.0)
    intel.ingest(_event(event="connect"))
    assert intel.lookup("93.184.216.34")["level"] == 1
    intel.ingest(_event(event="credential_attempt", username="root", password="x"))
    info = intel.lookup("93.184.216.34")
    assert info["level"] == 2 and info["credential_attempts"] == 1 and info["usernames"] == ["root"]


def test_multiple_services_or_many_requests_make_a_source_hostile():
    intel = DecoyIntel(clock=lambda: 1000.0)
    intel.ingest(_event(src="1.1.1.1", service="ssh"))
    intel.ingest(_event(src="1.1.1.1", service="http", port=80))
    assert intel.lookup("1.1.1.1")["level"] == 2 and intel.lookup("1.1.1.1")["ports"] == [22, 80]
    for _ in range(9):
        intel.ingest(_event(src="2.2.2.2", event="request", service="http", port=80, user_agent="curl/8"))
    assert intel.lookup("2.2.2.2")["level"] == 1
    intel.ingest(_event(src="2.2.2.2", event="request", service="http", port=80, user_agent="nikto"))
    assert intel.lookup("2.2.2.2")["level"] == 2


def test_session_end_and_disconnect_are_not_counted_as_touches():
    intel = DecoyIntel(clock=lambda: 1000.0)
    assert intel.ingest(_event(event="session_end")) is False and intel.ingest(_event(event="disconnect")) is False
    assert intel.lookup("93.184.216.34") is None and intel.ignored["not_a_touch"] == 2


def test_allowlisted_scanners_and_invalid_sources_are_ignored():
    intel = DecoyIntel(allowlist=["10.99.0.0/24"], clock=lambda: 1000.0)
    assert intel.ingest(_event(src="10.99.0.7", event="credential_attempt")) is False
    assert intel.ingest(_event(src="not-an-ip")) is False and intel.ingest(_event(src="2001:db8::1")) is False
    assert intel.ignored == {"allowlisted": 1, "invalid_source": 2, "not_a_touch": 0} and len(intel) == 0


def test_records_expire_after_ttl_and_lookup_handles_none():
    clock = {"t": 1000.0}
    intel = DecoyIntel(ttl_seconds=100, clock=lambda: clock["t"])
    intel.ingest(_event(ts=1000.0, event="credential_attempt"))
    assert intel.lookup("93.184.216.34", now=1050) is not None
    assert intel.hostile_sources(now=1050) == ["93.184.216.34"]
    assert intel.lookup("93.184.216.34", now=1200) is None and len(intel) == 0
    assert intel.lookup(None) is None and intel.lookup("9.9.9.9") is None


def test_capacity_evicts_least_recently_seen_sources():
    intel = DecoyIntel(max_sources=3, clock=lambda: 1000.0)
    for i in range(4):
        intel.ingest(_event(src=f"8.8.8.{i}", ts=1000.0 + i))
    assert len(intel) == 3 and intel.lookup("8.8.8.0") is None and intel.lookup("8.8.8.3")


def test_zones_and_first_last_seen_are_tracked():
    intel = DecoyIntel(clock=lambda: 2000.0)
    intel.ingest(_event(ts=1000.0, zone=0))
    intel.ingest(_event(ts=1500.0, zone=2, event="command"))
    info = intel.lookup("93.184.216.34")
    assert info["zones"] == [0, 2] and info["first_seen"] == 1000.0 and info["last_seen"] == 1500.0 and info["events"] == 2


def _write(path, events, mode="a"):
    with open(path, mode) as f:
        for e in events:
            f.write(e.to_json() + "\n")


def test_tailer_reads_incrementally_and_handles_partial_lines_and_garbage(tmp_path):
    path = tmp_path / "d.jsonl"
    seen = []
    tailer = DecoyEventTailer(path, seen.append)
    assert tailer.poll() == 0
    _write(path, [_event(src="1.1.1.1"), _event(src="2.2.2.2")])
    assert tailer.poll() == 2 and [e.src_ip for e in seen] == ["1.1.1.1", "2.2.2.2"]
    assert tailer.poll() == 0
    line = _event(src="3.3.3.3").to_json()
    with open(path, "a") as f:
        f.write(line[:30])
    assert tailer.poll() == 0
    with open(path, "a") as f:
        f.write(line[30:] + "\nnot json\n{\"ts\": 1}\n\n")
    assert tailer.poll() == 1 and seen[-1].src_ip == "3.3.3.3" and tailer.stats["malformed"] == 2


def test_tailer_survives_rotation_and_truncation(tmp_path):
    path = tmp_path / "d.jsonl"
    seen = []
    tailer = DecoyEventTailer(path, seen.append)
    _write(path, [_event(src="1.1.1.1"), _event(src="1.1.1.2")])
    tailer.poll()
    os.replace(path, tmp_path / "d.jsonl.1")
    _write(path, [_event(src="9.9.9.9")], mode="w")
    assert tailer.poll() == 1 and seen[-1].src_ip == "9.9.9.9" and tailer.stats["rotations"] == 1
    _write(path, [_event(src="7.7.7.7")], mode="w")
    assert tailer.poll() == 1 and seen[-1].src_ip == "7.7.7.7" and tailer.stats["rotations"] == 2


def test_tailer_can_start_at_the_end_of_an_existing_file(tmp_path):
    path = tmp_path / "d.jsonl"
    _write(path, [_event(src="1.1.1.1")])
    seen = []
    tailer = DecoyEventTailer(path, seen.append, from_start=False)
    assert tailer.poll() == 0
    _write(path, [_event(src="2.2.2.2")])
    assert tailer.poll() == 1 and seen[0].src_ip == "2.2.2.2"


def test_collector_feeds_intel_observations_and_feedback():
    intel = DecoyIntel(clock=lambda: 1000.0)
    observations = HoneypotObservations(clock=lambda: 1000.0)
    feedback = []
    collector = DecoyEventCollector(intel, observations, feedback.append)
    for i in range(3):
        collector.handle(_event(src="93.184.216.34", event="credential_attempt", ts=1000.0 + i))
    collector.handle(_event(src="93.184.216.34", event="session_end"))
    assert collector.handled == 4 and len(feedback) == 4
    assert [o["ip"] for o in observations.observations(min_events=3)] == ["93.184.216.34"]
    assert intel.lookup("93.184.216.34")["level"] == 2


def test_flow_label_helpers_select_only_decoy_bound_and_hostile_source_flows():
    flows = pd.DataFrame({
        "src_ip": ["1.1.1.1", "1.1.1.1", "5.5.5.5", "6.6.6.6"],
        "dst_ip": ["10.20.0.10", "10.10.0.5", "10.20.0.11", "10.10.0.5"],
    })
    assert decoy_flow_indices(flows, ["10.20.0.10", "10.20.0.11"]) == [0, 2]
    intel = DecoyIntel(clock=lambda: 1000.0)
    intel.ingest(_event(src="1.1.1.1", event="credential_attempt"))
    intel.ingest(_event(src="6.6.6.6", event="connect"))
    assert hostile_source_flow_indices(flows, intel, now=1000.0) == [0, 1]


def test_real_decoy_traffic_flows_through_file_tailer_into_intel(tmp_path):
    import socket

    sink = JsonlSink(tmp_path / "zone0.jsonl")
    server = DecoyServer(0, "decoy-zone0", PERSONAS["ubuntu_lamp"], sink, "127.0.0.1", {"ftp": 0})
    ports = server.start()
    intel = DecoyIntel(clock=lambda: __import__("time").time())
    tailer = DecoyEventTailer(tmp_path / "zone0.jsonl", DecoyEventCollector(intel).handle)
    try:
        sock = socket.create_connection(("127.0.0.1", ports["ftp"]), timeout=3)
        sock.recv(100)
        sock.sendall(b"USER admin\r\nPASS letmein\r\nQUIT\r\n")
        sock.recv(300)
        sock.close()
        import time

        end = time.time() + 5
        info = None
        while time.time() < end:
            tailer.poll()
            info = intel.lookup("127.0.0.1", now=time.time())
            if info is not None and info["level"] == 2:
                break
            time.sleep(0.05)
        assert info is not None and info["level"] == 2 and info["usernames"] == ["admin"] and info["services"] == ["ftp"]
    finally:
        server.stop()
        sink.close()
