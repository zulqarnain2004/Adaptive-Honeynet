import csv
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from lab.attack_runner import PRESETS, build_command, main as attack_main, run_attack
from lab.benign_traffic import generate
from lab.ledger import LEDGER_COLUMNS, LabSafetyError, LedgerEntry, LedgerWriter, read_ledger, require_lab_address


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"hello"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def http_server():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address[1]
    server.shutdown()


@pytest.mark.parametrize("ip", ["10.0.0.5", "192.168.1.9", "172.16.4.4", "127.0.0.1"])
def test_private_and_loopback_addresses_allowed(ip):
    assert require_lab_address(ip) == ip


@pytest.mark.parametrize("ip", ["8.8.8.8", "93.184.216.34", "1.1.1.1", "not-an-ip", "224.0.0.1", "0.0.0.0", ""])
def test_public_or_invalid_addresses_rejected(ip):
    with pytest.raises(LabSafetyError):
        require_lab_address(ip)


def test_public_allowed_only_with_explicit_flag():
    assert require_lab_address("8.8.8.8", allow_public=True) == "8.8.8.8"


def test_ledger_roundtrip_and_header_written_once(tmp_path):
    path = tmp_path / "ledger.csv"
    with LedgerWriter(path) as w:
        w.write(LedgerEntry(1.0, 2.0, "10.0.0.5", "10.0.0.9", 80, "syn_scan", 1, "nmap"))
    with LedgerWriter(path) as w:
        w.write(LedgerEntry(3.0, 4.0, "10.0.0.6", "10.0.0.9", 22, "benign_tcp", 0, "benign_traffic"))
    rows = list(csv.reader(open(path)))
    assert rows[0] == LEDGER_COLUMNS and len(rows) == 3
    entries = read_ledger(path)
    assert [e.label for e in entries] == [1, 0] and entries[0].start_ts == 1.0


def test_ledger_rejects_bad_label_and_missing_columns(tmp_path):
    with LedgerWriter(tmp_path / "l.csv") as w:
        with pytest.raises(ValueError):
            w.write(LedgerEntry(1, 2, "a", "b", 0, "x", 2, "t"))
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="missing columns"):
        read_ledger(tmp_path / "bad.csv")


def test_benign_generator_hits_local_server_and_records_ground_truth(tmp_path, http_server):
    ledger = tmp_path / "benign.csv"
    stats = generate("127.0.0.1", http_port=http_server, tcp_ports=(), duration=30, mean_gap=0, seed=1,
                     ledger_path=ledger, src_ip="127.0.0.1", max_requests=5)
    assert stats == {"requests": 5, "errors": 0}
    entries = read_ledger(ledger)
    assert len(entries) == 5 and all(e.label == 0 and e.dst_port == http_server for e in entries)
    assert all(e.end_ts >= e.start_ts for e in entries)


def test_benign_generator_counts_errors_when_target_down(tmp_path):
    stats = generate("127.0.0.1", http_port=1, tcp_ports=(), duration=30, mean_gap=0, seed=1, max_requests=3, timeout=0.5)
    assert stats["requests"] == 3 and stats["errors"] == 3


def test_benign_generator_refuses_public_targets(tmp_path):
    with pytest.raises(LabSafetyError):
        generate("8.8.8.8", duration=1)


def test_benign_generator_is_deterministic_for_a_seed(tmp_path, http_server):
    def run(path):
        generate("127.0.0.1", http_port=http_server, tcp_ports=(), duration=30, mean_gap=0, seed=7,
                 ledger_path=path, src_ip="127.0.0.1", max_requests=6)
        return [e.name for e in read_ledger(path)]

    assert run(tmp_path / "a.csv") == run(tmp_path / "b.csv")


def test_attack_runner_records_window_and_label(tmp_path):
    ledger = tmp_path / "attacks.csv"
    calls = []

    def fake_runner(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    ticks = iter([100.0, 105.5])
    result = run_attack("syn_scan", "10.10.0.5", "10.30.0.5", ["nmap", "-sS", "10.10.0.5"], ledger,
                        runner=fake_runner, clock=lambda: next(ticks))
    assert result["returncode"] == 0 and calls == [["nmap", "-sS", "10.10.0.5"]]
    entry = read_ledger(ledger)[0]
    assert (entry.start_ts, entry.end_ts, entry.label, entry.tool) == (100.0, 105.5, 1, "nmap")
    assert entry.src_ip == "10.30.0.5" and entry.dst_ip == "10.10.0.5"


def test_attack_runner_records_timeout_and_still_writes_ledger(tmp_path):
    def slow(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 1)

    result = run_attack("scan", "10.10.0.5", "10.30.0.5", ["nmap", "10.10.0.5"], tmp_path / "l.csv", runner=slow)
    assert result["timed_out"] is True and len(read_ledger(tmp_path / "l.csv")) == 1


def test_attack_runner_blocks_public_targets_and_mismatched_commands(tmp_path):
    ledger = tmp_path / "l.csv"
    with pytest.raises(LabSafetyError):
        run_attack("scan", "8.8.8.8", "10.30.0.5", ["nmap", "8.8.8.8"], ledger, runner=lambda *a, **k: None)
    with pytest.raises(LabSafetyError, match="does not reference"):
        run_attack("scan", "10.10.0.5", "10.30.0.5", ["nmap", "8.8.8.8"], ledger, runner=lambda *a, **k: None)
    with pytest.raises(LabSafetyError):
        run_attack("scan", "10.10.0.5", "10.30.0.5", [], ledger, runner=lambda *a, **k: None)
    assert not ledger.exists()


def test_presets_expand_with_target_and_reject_unknown():
    for name in PRESETS:
        command = build_command(name, "10.10.0.5")
        assert "10.10.0.5" in " ".join(command) and "{" not in " ".join(command)
    with pytest.raises(LabSafetyError):
        build_command("nuke", "10.10.0.5")


def test_attack_cli_runs_real_subprocess_and_writes_ledger(tmp_path):
    ledger = tmp_path / "cli.csv"
    code = attack_main(["--name", "echo_test", "--target", "127.0.0.1", "--src-ip", "127.0.0.1",
                        "--ledger", str(ledger), "--", sys.executable, "-c", "pass", "127.0.0.1"])
    assert code == 0 and read_ledger(ledger)[0].name == "echo_test"
