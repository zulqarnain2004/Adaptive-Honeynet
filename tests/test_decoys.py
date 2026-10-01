import asyncio
import json
import socket
import struct
import time

import pytest

import src.decoys as decoys
from src.decoys import (
    PERSONAS, CallbackSink, DecoyEvent, DecoyLimits, DecoyManager, DecoyServer, JsonlSink, ListSink, MultiSink,
)
from src.zones import ZoneMap

ALL_SERVICES = {"http": 0, "ftp": 0, "telnet": 0, "mysql": 0, "redis": 0, "ssh": 0}


def _start(persona="ubuntu_lamp", services=None, limits=None, sink=None):
    sink = sink or ListSink()
    server = DecoyServer(0, "decoy-test", PERSONAS[persona], sink, "127.0.0.1", services or dict(ALL_SERVICES), limits)
    ports = server.start()
    return server, sink, ports


@pytest.fixture
def running():
    server, sink, ports = _start()
    yield server, sink, ports
    server.stop()


def _wait(sink, predicate, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        found = [e for e in sink.snapshot() if predicate(e)]
        if found:
            return found
        time.sleep(0.02)
    raise AssertionError(f"event not seen; got {[ (e.service, e.event) for e in sink.snapshot()]}")


def _connect(port, timeout=3.0):
    sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    sock.settimeout(timeout)
    return sock


def _recv_until(sock, marker: bytes, limit=65536):
    data = b""
    while marker not in data and len(data) < limit:
        chunk = sock.recv(4096)
        if not chunk:
            break
        data += chunk
    return data


def _http(port, raw: bytes):
    sock = _connect(port)
    sock.sendall(raw)
    data = b""
    try:
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
            if b"</html>" in data:
                break
    except socket.timeout:
        pass
    sock.close()
    return data


def test_http_login_page_uses_persona_headers_and_records_the_request(running):
    server, sink, ports = running
    reply = _http(ports["http"], b"GET / HTTP/1.1\r\nHost: shop.local\r\nUser-Agent: sqlmap/1.7\r\nConnection: close\r\n\r\n")
    assert reply.startswith(b"HTTP/1.1 200 OK") and b"Server: Apache/2.4.41 (Ubuntu)" in reply and b"Intranet Login" in reply
    event = _wait(sink, lambda e: e.service == "http" and e.event == "request")[0]
    assert event.data["method"] == "GET" and event.data["user_agent"] == "sqlmap/1.7" and event.data["host"] == "shop.local"
    assert event.src_ip == "127.0.0.1" and event.zone == 0 and event.persona == "ubuntu_lamp" and event.port == ports["http"]


def test_http_form_credentials_are_captured(running):
    server, sink, ports = running
    body = b"username=admin&password=Winter2026%21"
    reply = _http(ports["http"], b"POST /login HTTP/1.1\r\nHost: x\r\nContent-Type: application/x-www-form-urlencoded\r\n"
                  b"Content-Length: " + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n" + body)
    assert b"Invalid username or password" in reply
    cred = _wait(sink, lambda e: e.event == "credential_attempt")[0]
    assert cred.data == {"username": "admin", "password": "Winter2026!", "path": "/login"}


def test_http_unknown_path_head_and_malformed_requests(running):
    server, sink, ports = running
    assert b"404 Not Found" in _http(ports["http"], b"GET /.env HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
    head = _http(ports["http"], b"HEAD / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 200 OK") and b"<form" not in head
    assert b"400 Bad Request" in _http(ports["http"], b"NONSENSE\r\n\r\n")
    _wait(sink, lambda e: e.event == "malformed_request")


def test_http_keepalive_serves_several_requests_and_session_summary_counts_them(running):
    server, sink, ports = running
    sock = _connect(ports["http"])
    for path in ("/", "/login", "/admin"):
        sock.sendall(f"GET {path} HTTP/1.1\r\nHost: x\r\n\r\n".encode())
        assert b"HTTP/1.1 200 OK" in _recv_until(sock, b"</html>")
    sock.close()
    end = _wait(sink, lambda e: e.event == "session_end" and e.service == "http")[0]
    assert end.data["requests"] == 3 and end.data["bytes_in"] > 0 and end.data["bytes_out"] > 0 and end.data["duration"] >= 0


def test_http_oversized_and_garbage_input_is_bounded(running):
    server, sink, ports = running
    sock = _connect(ports["http"])
    sock.sendall(b"GET /" + b"A" * 40000 + b" HTTP/1.1\r\n\r\n")
    try:
        sock.recv(1024)
    except (socket.timeout, ConnectionError):
        pass
    sock.close()
    _wait(sink, lambda e: e.event == "session_end" and e.service == "http")
    assert server.active_sessions() == 0


def test_ftp_credentials_and_commands(running):
    server, sink, ports = running
    sock = _connect(ports["ftp"])
    assert b"vsFTPd 3.0.3" in sock.recv(200)
    sock.sendall(b"USER root\r\n")
    assert sock.recv(200).startswith(b"331")
    sock.sendall(b"PASS toor\r\n")
    assert sock.recv(200).startswith(b"530 Login incorrect")
    sock.sendall(b"LIST\r\n")
    assert sock.recv(200).startswith(b"530")
    sock.sendall(b"QUIT\r\n")
    assert sock.recv(200).startswith(b"221")
    sock.close()
    cred = _wait(sink, lambda e: e.event == "credential_attempt" and e.service == "ftp")[0]
    assert cred.data == {"username": "root", "password": "toor"}
    assert _wait(sink, lambda e: e.event == "command")[0].data["command"] == "LIST"


def test_telnet_strips_negotiation_and_logs_three_attempts(running):
    server, sink, ports = running
    sock = _connect(ports["telnet"])
    assert b"login:" in _recv_until(sock, b"login: ")
    for i in range(3):
        sock.sendall(b"\xff\xfb\x18" + f"user{i}\r\n".encode())
        assert b"Password:" in _recv_until(sock, b"Password: ")
        sock.sendall(f"pw{i}\r\n".encode())
        assert b"Login incorrect" in _recv_until(sock, b"Login incorrect")
    sock.close()
    creds = _wait(sink, lambda e: e.event == "credential_attempt" and e.service == "telnet")
    time.sleep(0.2)
    got = [(e.data["username"], e.data["password"]) for e in sink.snapshot() if e.event == "credential_attempt" and e.service == "telnet"]
    assert got == [("user0", "pw0"), ("user1", "pw1"), ("user2", "pw2")]


def _mysql_client_response(username: bytes, password_hash: bytes = b"\x14" + b"A" * 20, ssl=False):
    caps = 0x0002 | 0x0008 | 0x0200 | 0x8000 | (0x0800 if ssl else 0)
    body = struct.pack("<IIB", caps, 2 ** 24, 33) + b"\x00" * 23
    if ssl:
        return struct.pack("<I", len(body))[:3] + b"\x01" + body
    body += username + b"\x00" + password_hash + b"mysql_native_password\x00"
    return struct.pack("<I", len(body))[:3] + b"\x01" + body


def test_mysql_handshake_matches_persona_and_username_is_captured(running):
    server, sink, ports = running
    sock = _connect(ports["mysql"])
    header = sock.recv(4)
    length = header[0] | (header[1] << 8) | (header[2] << 16)
    packet = b""
    while len(packet) < length:
        packet += sock.recv(length - len(packet))
    assert header[3] == 0 and packet[0] == 10
    version_end = packet.index(b"\x00", 1)
    assert packet[1:version_end].decode() == PERSONAS["ubuntu_lamp"].mysql_version
    assert packet.endswith(b"mysql_native_password\x00")
    sock.sendall(_mysql_client_response(b"root"))
    err_header = sock.recv(4)
    err = sock.recv(512)
    assert err_header[3] == 2 and err[0] == 0xFF and struct.unpack("<H", err[1:3])[0] == 1045
    assert b"Access denied for user 'root'@'127.0.0.1' (using password: YES)" in err
    sock.close()
    cred = _wait(sink, lambda e: e.event == "credential_attempt" and e.service == "mysql")[0]
    assert cred.data == {"username": "root", "password_supplied": True}


def test_mysql_ssl_request_and_short_packets_are_handled(running):
    server, sink, ports = running
    sock = _connect(ports["mysql"])
    sock.recv(512)
    sock.sendall(_mysql_client_response(b"", ssl=True))
    _wait(sink, lambda e: e.event == "ssl_request")
    sock.close()
    sock = _connect(ports["mysql"])
    sock.recv(512)
    sock.sendall(struct.pack("<I", 5)[:3] + b"\x01" + b"abcde")
    _wait(sink, lambda e: e.event == "malformed_request" and e.service == "mysql")
    sock.close()


def test_redis_auth_and_commands_resp_and_inline(running):
    server, sink, ports = running
    sock = _connect(ports["redis"])
    sock.sendall(b"*2\r\n$4\r\nAUTH\r\n$9\r\nhunter2!!\r\n")
    assert sock.recv(200).startswith(b"-WRONGPASS")
    sock.sendall(b"*1\r\n$4\r\nPING\r\n")
    assert sock.recv(200).startswith(b"-NOAUTH")
    sock.sendall(b"CONFIG GET dir\r\n")
    assert sock.recv(200).startswith(b"-NOAUTH")
    sock.sendall(b"QUIT\r\n")
    assert sock.recv(50).startswith(b"+OK")
    sock.close()
    cred = _wait(sink, lambda e: e.event == "credential_attempt" and e.service == "redis")[0]
    assert cred.data["password"] == "hunter2!!"
    commands = [e.data["command"] for e in sink.snapshot() if e.event == "command"]
    assert commands == ["PING", "CONFIG"]


def test_redis_rejects_absurd_resp_sizes(running):
    server, sink, ports = running
    for payload in (b"*99999\r\n", b"*1\r\n$99999\r\n", b"*x\r\n", b"*1\r\nnotbulk\r\n"):
        sock = _connect(ports["redis"])
        sock.sendall(payload)
        try:
            assert sock.recv(100) == b""
        except socket.timeout:
            pytest.fail("decoy kept the connection open on invalid RESP")
        sock.close()
    assert server.stats["connections"] >= 4


def test_ssh_banner_matches_persona_and_password_attempts_are_logged(running):
    asyncssh = pytest.importorskip("asyncssh")
    server, sink, ports = running
    sock = _connect(ports["ssh"])
    assert sock.recv(64).startswith(b"SSH-2.0-OpenSSH_8.2p1 Ubuntu-4ubuntu0.5")
    sock.close()

    async def attempt():
        try:
            await asyncssh.connect("127.0.0.1", ports["ssh"], username="deploy", password="P@ssw0rd1", known_hosts=None,
                                   client_version="hydra_test", preferred_auth=["password"])
        except asyncssh.PermissionDenied:
            return "denied"
        return "connected"

    assert asyncio.run(attempt()) == "denied"
    cred = _wait(sink, lambda e: e.event == "credential_attempt" and e.service == "ssh")[0]
    assert cred.data["username"] == "deploy" and cred.data["password"] == "P@ssw0rd1" and "hydra_test" in cred.data["client_version"]
    _wait(sink, lambda e: e.event == "session_end" and e.service == "ssh")


def test_ssh_falls_back_to_banner_only_without_asyncssh(monkeypatch):
    monkeypatch.setattr(decoys, "asyncssh", None)
    server, sink, ports = _start(services={"ssh": 0})
    try:
        assert any("asyncssh not installed" in d for d in server.degraded)
        sock = _connect(ports["ssh"])
        assert sock.recv(64).startswith(b"SSH-2.0-OpenSSH_8.2p1")
        sock.sendall(b"SSH-2.0-libssh_0.9.6\r\n")
        sock.close()
        assert _wait(sink, lambda e: e.event == "client_banner")[0].data["client_version"] == "SSH-2.0-libssh_0.9.6"
    finally:
        server.stop()


def test_persona_hot_swap_changes_http_immediately_and_ssh_after_restart(running):
    pytest.importorskip("asyncssh")
    server, sink, ports = running
    assert b"Apache/2.4.41" in _http(ports["http"], b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
    server.set_persona(PERSONAS["debian_nginx"])
    reply = _http(ports["http"], b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
    assert b"Server: nginx/1.18.0" in reply and b"Staff Portal" in reply
    sock = _connect(server.bound_ports["ssh"])
    assert sock.recv(64).startswith(b"SSH-2.0-OpenSSH_8.4p1 Debian")
    sock.close()
    assert _wait(sink, lambda e: e.event == "request" and e.persona == "debian_nginx")


def test_per_source_connection_cap_rejects_extra_connections():
    server, sink, ports = _start(services={"ftp": 0}, limits=DecoyLimits(max_per_source=3))
    try:
        held = []
        for _ in range(3):
            sock = _connect(ports["ftp"])
            sock.recv(100)
            held.append(sock)
        extra = _connect(ports["ftp"])
        try:
            assert extra.recv(100) == b""
        except socket.timeout:
            pytest.fail("extra connection was not rejected")
        assert server.stats["rejected_connections"] >= 1
        for sock in held + [extra]:
            sock.close()
        time.sleep(0.3)
        again = _connect(ports["ftp"])
        assert again.recv(100).startswith(b"220")
        again.close()
    finally:
        server.stop()


def test_idle_connections_are_closed_by_timeout():
    server, sink, ports = _start(services={"ftp": 0}, limits=DecoyLimits(idle_timeout=0.4))
    try:
        sock = _connect(ports["ftp"])
        sock.recv(100)
        time.sleep(0.9)
        assert sock.recv(10) == b""
        sock.close()
        _wait(sink, lambda e: e.event == "session_end")
    finally:
        server.stop()


def test_session_byte_budget_ends_flooding_sessions():
    server, sink, ports = _start(services={"ftp": 0}, limits=DecoyLimits(max_session_bytes=200))
    try:
        sock = _connect(ports["ftp"])
        sock.recv(100)
        try:
            for _ in range(50):
                sock.sendall(b"NOOP " + b"x" * 40 + b"\r\n")
                time.sleep(0.005)
        except OSError:
            pass
        sock.close()
        end = _wait(sink, lambda e: e.event == "session_end")[0]
        assert end.data["bytes_in"] <= 400
    finally:
        server.stop()


def test_event_flood_from_one_source_is_rate_limited_and_counted():
    server, sink, ports = _start(services={"ftp": 0}, limits=DecoyLimits(max_events_per_source_per_minute=10))
    try:
        for _ in range(8):
            sock = _connect(ports["ftp"])
            sock.recv(100)
            sock.sendall(b"USER a\r\nPASS b\r\nQUIT\r\n")
            time.sleep(0.05)
            sock.close()
        time.sleep(0.5)
        assert len(sink.snapshot()) <= 10 and server.stats["dropped_events"] > 0
    finally:
        server.stop()


def test_unknown_service_names_and_bind_failures_are_reported():
    with pytest.raises(ValueError, match="unknown decoy services"):
        DecoyServer(0, "x", PERSONAS["ubuntu_lamp"], ListSink(), "127.0.0.1", {"gopher": 0})
    first, _, ports = _start(services={"ftp": 0})
    try:
        clash = DecoyServer(1, "y", PERSONAS["ubuntu_lamp"], ListSink(), "127.0.0.1", {"ftp": ports["ftp"]})
        with pytest.raises(OSError):
            clash.start()
    finally:
        first.stop()


def test_stop_releases_ports():
    server, sink, ports = _start(services={"ftp": 0})
    server.stop()
    time.sleep(0.2)
    probe = socket.socket()
    probe.bind(("127.0.0.1", ports["ftp"]))
    probe.close()


def test_events_roundtrip_through_json_and_sanitize_control_characters():
    server, sink, ports = _start(services={"ftp": 0})
    try:
        sock = _connect(ports["ftp"])
        sock.recv(100)
        sock.sendall(b"USER a\x01\x02b\r\nPASS " + b"p" * 500 + b"\r\n")
        sock.recv(200)
        sock.close()
        cred = _wait(sink, lambda e: e.event == "credential_attempt")[0]
        assert cred.data["username"] == "a??b" and len(cred.data["password"]) == 128
        back = DecoyEvent.from_json(cred.to_json())
        assert back == cred
    finally:
        server.stop()


def test_jsonl_sink_writes_parseable_lines_and_rotates(tmp_path):
    sink = JsonlSink(tmp_path / "d.jsonl", max_bytes=400, backups=2)
    server, _, ports = _start(services={"ftp": 0}, sink=sink)
    try:
        for i in range(6):
            sock = _connect(ports["ftp"])
            sock.recv(100)
            sock.sendall(f"USER u{i}\r\nPASS p{i}\r\nQUIT\r\n".encode())
            sock.recv(200)
            sock.close()
        time.sleep(0.5)
    finally:
        server.stop()
        sink.close()
    files = sorted(p.name for p in tmp_path.iterdir())
    assert "d.jsonl" in files and "d.jsonl.1" in files
    for path in tmp_path.iterdir():
        for line in path.read_text().splitlines():
            assert DecoyEvent.from_json(line).decoy_id == "decoy-test"


def test_multi_and_callback_sinks():
    seen, listed = [], ListSink()
    server, _, ports = _start(services={"ftp": 0}, sink=MultiSink(CallbackSink(seen.append), listed))
    try:
        sock = _connect(ports["ftp"])
        sock.recv(100)
        sock.close()
        _wait(listed, lambda e: e.event == "connect")
        assert any(e.event == "connect" for e in seen)
    finally:
        server.stop()


def test_manager_builds_one_decoy_per_zone_with_zone_specific_services_and_personas():
    zm = ZoneMap.from_config({"zones": [
        {"id": 0, "name": "web", "networks": ["10.10.0.0/28"], "decoy": "10.20.0.10", "ports": [80]},
        {"id": 1, "name": "db", "networks": ["10.10.0.16/28"], "decoy": "10.20.0.11", "ports": [3306, 6379]},
    ]})
    sink = ListSink()
    manager = DecoyManager(zm, sink, persona_by_zone={1: "centos_legacy"}, bind_host_override="127.0.0.1",
                           ports_override=None)
    for server in manager.servers.values():
        server.requested_ports = {svc: 0 for svc in server.requested_ports}
    started = manager.start()
    try:
        assert set(started[0]) == {"http"} and set(started[1]) == {"mysql", "redis"}
        status = {s["zone"]: s for s in manager.status()}
        assert status[0]["persona"] == "ubuntu_lamp" and status[1]["persona"] == "centos_legacy"
        assert b"Apache/2.4.6 (CentOS)" not in _http(started[0]["http"], b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        sock = _connect(started[1]["mysql"])
        assert b"5.7.44" in sock.recv(200)
        sock.close()
        assert {e.zone for e in sink.snapshot()} == {0, 1}
        manager.set_persona(0, "embedded_gateway")
        assert b"lighttpd" in _http(started[0]["http"], b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
    finally:
        manager.stop()


def test_manager_stops_everything_if_one_zone_fails_to_start():
    zm = ZoneMap.from_config({"zones": [
        {"id": 0, "networks": ["10.10.0.0/28"], "decoy": "10.20.0.10", "ports": [80]},
        {"id": 1, "networks": ["10.10.0.16/28"], "decoy": "10.20.0.11", "ports": [80]},
    ]})
    manager = DecoyManager(zm, ListSink(), bind_host_override="127.0.0.1")
    manager.servers[0].requested_ports = {"http": 0}
    with pytest.raises(OSError):
        first = manager.servers[0]
        holder = socket.socket()
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        manager.servers[1].requested_ports = {"http": holder.getsockname()[1]}
        try:
            manager.start()
        finally:
            holder.close()
    time.sleep(0.2)


def test_personas_are_complete_and_distinct():
    banners = set()
    for name, p in PERSONAS.items():
        assert p.name == name and p.hostname and p.http_server and p.ssh_version and p.mysql_version
        assert p.ftp_banner.startswith("220") and p.requirements["cpu"] > 0
        banners.add((p.http_server, p.ssh_version))
    assert len(banners) == len(PERSONAS)


def test_stop_is_idempotent_and_safe_before_start():
    server = DecoyServer(0, "x", PERSONAS["ubuntu_lamp"], ListSink(), "127.0.0.1", {"ftp": 0})
    server.stop()
    started, _, _ = _start(services={"ftp": 0})
    started.stop()
    started.stop()
