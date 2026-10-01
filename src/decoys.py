import asyncio
import json
import os
import secrets
import struct
import threading
import time
from dataclasses import asdict, dataclass, field
from urllib.parse import parse_qs

try:
    import asyncssh
except ImportError:
    asyncssh = None

SERVICE_DEFAULT_PORTS = {"ssh": 22, "http": 80, "ftp": 21, "telnet": 23, "mysql": 3306, "redis": 6379}
PORT_TO_SERVICE = {22: "ssh", 80: "http", 8080: "http", 21: "ftp", 23: "telnet", 3306: "mysql", 6379: "redis"}
USER_FIELDS = ("username", "user", "login", "log", "email", "uname")
PASS_FIELDS = ("password", "pass", "pwd", "passwd")
LOGIN_PATHS = ("/", "/login", "/admin", "/admin/login", "/wp-login.php", "/user/login", "/phpmyadmin/index.php")
MAX_FIELD = 128


@dataclass
class Persona:
    name: str
    hostname: str
    http_server: str
    http_title: str
    ssh_version: str
    ftp_banner: str
    telnet_banner: str
    mysql_version: str
    redis_version: str
    requirements: dict = field(default_factory=lambda: {"cpu": 0.1, "ram_gb": 0.1})


PERSONAS = {
    "ubuntu_lamp": Persona(
        "ubuntu_lamp", "srv-app-01", "Apache/2.4.41 (Ubuntu)", "Intranet Login",
        "OpenSSH_8.2p1 Ubuntu-4ubuntu0.5", "220 (vsFTPd 3.0.3)", "Ubuntu 20.04.6 LTS",
        "8.0.36-0ubuntu0.20.04.1", "6.0.16",
    ),
    "debian_nginx": Persona(
        "debian_nginx", "web-02", "nginx/1.18.0", "Staff Portal",
        "OpenSSH_8.4p1 Debian-5+deb11u3", "220 ProFTPD 1.3.6 Server ready.", "Debian GNU/Linux 11",
        "10.5.23-MariaDB-0+deb11u1", "6.0.16",
    ),
    "centos_legacy": Persona(
        "centos_legacy", "db-legacy-03", "Apache/2.4.6 (CentOS)", "Management Console",
        "OpenSSH_7.4", "220 (vsFTPd 2.2.2)", "CentOS Linux 7 (Core)", "5.7.44", "5.0.14",
    ),
    "embedded_gateway": Persona(
        "embedded_gateway", "gw-branch-01", "lighttpd/1.4.55", "Gateway Configuration",
        "dropbear_2019.78", "220 FTP server ready.", "BusyBox v1.31.1", "5.5.62", "4.0.14",
        {"cpu": 0.05, "ram_gb": 0.05},
    ),
}


def _clip(value, limit: int = MAX_FIELD) -> str:
    text = value if isinstance(value, str) else repr(value)
    text = "".join(ch if ch.isprintable() else "?" for ch in text)
    return text[:limit]


@dataclass
class DecoyEvent:
    ts: float
    zone: int
    decoy_id: str
    persona: str
    service: str
    port: int
    src_ip: str
    src_port: int
    session_id: str
    event: str
    data: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, line: str) -> "DecoyEvent":
        raw = json.loads(line)
        return cls(**{k: raw[k] for k in ("ts", "zone", "decoy_id", "persona", "service", "port", "src_ip", "src_port",
                                          "session_id", "event")}, data=raw.get("data", {}))


class ListSink:
    def __init__(self):
        self.events = []
        self._lock = threading.Lock()

    def write(self, event: DecoyEvent):
        with self._lock:
            self.events.append(event)

    def snapshot(self) -> list:
        with self._lock:
            return list(self.events)


class JsonlSink:
    def __init__(self, path, max_bytes: int = 50_000_000, backups: int = 3):
        self.path = str(path)
        self.max_bytes = max_bytes
        self.backups = backups
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._lock = threading.Lock()
        self._handle = open(self.path, "a", buffering=1)

    def _rotate(self):
        self._handle.close()
        for i in range(self.backups - 1, 0, -1):
            src, dst = f"{self.path}.{i}", f"{self.path}.{i + 1}"
            if os.path.exists(src):
                os.replace(src, dst)
        os.replace(self.path, f"{self.path}.1")
        self._handle = open(self.path, "a", buffering=1)

    def write(self, event: DecoyEvent):
        with self._lock:
            if self._handle.tell() > self.max_bytes:
                self._rotate()
            self._handle.write(event.to_json() + "\n")

    def close(self):
        with self._lock:
            self._handle.close()


class MultiSink:
    def __init__(self, *sinks):
        self.sinks = sinks

    def write(self, event: DecoyEvent):
        for sink in self.sinks:
            sink.write(event)


class CallbackSink:
    def __init__(self, callback):
        self.callback = callback

    def write(self, event: DecoyEvent):
        self.callback(event)


@dataclass
class DecoyLimits:
    max_connections: int = 500
    max_per_source: int = 20
    idle_timeout: float = 20.0
    session_timeout: float = 120.0
    max_session_bytes: int = 65536
    max_events_per_source_per_minute: int = 600


class _Session:
    def __init__(self, decoy, service: str, port: int, src_ip: str, src_port: int):
        self.decoy = decoy
        self.service = service
        self.port = port
        self.src_ip = src_ip
        self.src_port = src_port
        self.id = secrets.token_hex(6)
        self.started = time.time()
        self.bytes_in = 0
        self.bytes_out = 0
        self.credentials = 0
        self.requests = 0
        self.ended = False

    def emit(self, event: str, **data):
        self.decoy.emit(self, event, data)

    def end(self):
        if self.ended:
            return
        self.ended = True
        self.emit("session_end", duration=round(time.time() - self.started, 3), credential_attempts=self.credentials,
                  requests=self.requests, bytes_in=self.bytes_in, bytes_out=self.bytes_out)


class DecoyServer:
    def __init__(self, zone: int, decoy_id: str, persona: Persona, sink, bind_host: str = "127.0.0.1",
                 ports: dict = None, limits: DecoyLimits = None, ssh_host_key=None):
        self.zone = zone
        self.decoy_id = decoy_id
        self.persona = persona
        self.sink = sink
        self.bind_host = bind_host
        self.requested_ports = dict(ports if ports is not None else SERVICE_DEFAULT_PORTS)
        unknown = set(self.requested_ports) - set(SERVICE_DEFAULT_PORTS)
        if unknown:
            raise ValueError(f"unknown decoy services: {sorted(unknown)}")
        self.limits = limits or DecoyLimits()
        self.bound_ports = {}
        self.degraded = []
        self._servers = {}
        self._loop = None
        self._thread = None
        self._started = threading.Event()
        self._start_error = None
        self._stopped = False
        self._conn_sem = None
        self._per_source = {}
        self._event_counts = {}
        self._ssh_key = ssh_host_key
        self.stats = {"connections": 0, "rejected_connections": 0, "dropped_events": 0, "events": 0}
        self._stats_lock = threading.Lock()

    def emit(self, session: _Session, event: str, data: dict):
        minute = int(time.time() // 60)
        key = (session.src_ip, minute)
        with self._stats_lock:
            self._event_counts = {k: v for k, v in self._event_counts.items() if k[1] == minute}
            count = self._event_counts.get(key, 0)
            if count >= self.limits.max_events_per_source_per_minute:
                self.stats["dropped_events"] += 1
                return
            self._event_counts[key] = count + 1
            self.stats["events"] += 1
        clean = {k: (_clip(v) if isinstance(v, str) else v) for k, v in data.items()}
        self.sink.write(DecoyEvent(
            ts=time.time(), zone=self.zone, decoy_id=self.decoy_id, persona=self.persona.name, service=session.service,
            port=session.port, src_ip=session.src_ip, src_port=session.src_port, session_id=session.id,
            event=event, data=clean,
        ))

    def start(self, timeout: float = 15.0) -> dict:
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"decoy-{self.decoy_id}")
        self._thread.start()
        if not self._started.wait(timeout):
            raise RuntimeError("decoy did not start in time")
        if self._start_error is not None:
            raise self._start_error
        return dict(self.bound_ports)

    def stop(self, timeout: float = 10.0):
        if self._loop is None or self._stopped or self._loop.is_closed() or not self._loop.is_running():
            return
        self._stopped = True
        future = asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop)
        try:
            future.result(timeout)
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout)

    def set_persona(self, persona: Persona):
        old_ssh = self.persona.ssh_version
        self.persona = persona
        if "ssh" in self.bound_ports and persona.ssh_version != old_ssh and self._loop is not None and asyncssh is not None:
            asyncio.run_coroutine_threadsafe(self._restart_ssh(), self._loop).result(10)

    def active_sessions(self) -> int:
        return sum(self._per_source.values())

    def _run(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._start_listeners())
        except Exception as exc:
            self._start_error = exc
            self._stopped = True
            for server in self._servers.values():
                server.close()
            self._loop.close()
            self._started.set()
            return
        self._started.set()
        self._loop.run_forever()
        pending = asyncio.all_tasks(self._loop)
        for task in pending:
            task.cancel()
        self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        self._loop.close()

    async def _start_listeners(self):
        self._conn_sem = asyncio.Semaphore(self.limits.max_connections)
        handlers = {"http": self._http, "ftp": self._ftp, "telnet": self._telnet, "mysql": self._mysql, "redis": self._redis}
        for service, port in self.requested_ports.items():
            if service == "ssh":
                await self._start_ssh(port)
                continue
            handler = handlers[service]

            async def client_cb(reader, writer, handler=handler, service=service):
                await self._serve(reader, writer, service, handler)

            server = await asyncio.start_server(client_cb, self.bind_host, port, limit=16384)
            self._servers[service] = server
            self.bound_ports[service] = server.sockets[0].getsockname()[1]

    async def _shutdown(self):
        for server in list(self._servers.values()):
            server.close()
        self._servers.clear()

    async def _start_ssh(self, port: int):
        if asyncssh is None:
            server = await asyncio.start_server(
                lambda r, w: self._serve(r, w, "ssh", self._ssh_banner_only), self.bind_host, port, limit=16384)
            self._servers["ssh"] = server
            self.bound_ports["ssh"] = server.sockets[0].getsockname()[1]
            self.degraded.append("ssh: asyncssh not installed, banner only")
            return
        if self._ssh_key is None:
            self._ssh_key = asyncssh.generate_private_key("ssh-ed25519")
        decoy = self

        class Handler(asyncssh.SSHServer):
            def connection_made(self, conn):
                peer = conn.get_extra_info("peername") or ("0.0.0.0", 0)
                self.session = _Session(decoy, "ssh", decoy.bound_ports.get("ssh", port), peer[0], peer[1])
                self.conn = conn
                self.accepted = decoy._register(self.session.src_ip)
                if not self.accepted:
                    with decoy._stats_lock:
                        decoy.stats["rejected_connections"] += 1
                    conn.abort()
                    return
                self.session.emit("connect")

            def connection_lost(self, exc):
                if not self.accepted:
                    return
                self.session.emit("disconnect")
                self.session.end()
                decoy._unregister(self.session.src_ip)

            def begin_auth(self, username):
                self.username = username
                return True

            def password_auth_supported(self):
                return True

            def public_key_auth_supported(self):
                return False

            def validate_password(self, username, password):
                self.session.credentials += 1
                client = self.conn.get_extra_info("client_version") or ""
                self.session.emit("credential_attempt", username=username, password=password, client_version=client)
                return False

        acceptor = await asyncssh.listen(
            self.bind_host, port, server_factory=Handler, server_host_keys=[self._ssh_key],
            server_version=self.persona.ssh_version, login_timeout=self.limits.idle_timeout,
        )
        self._servers["ssh"] = acceptor
        self.bound_ports["ssh"] = acceptor.get_port()

    async def _restart_ssh(self):
        old = self._servers.pop("ssh", None)
        if old is not None:
            old.close()
        await self._start_ssh(self.requested_ports["ssh"] if self.requested_ports["ssh"] else 0)

    def _register(self, src_ip: str) -> bool:
        with self._stats_lock:
            if self._per_source.get(src_ip, 0) >= self.limits.max_per_source:
                return False
            self._per_source[src_ip] = self._per_source.get(src_ip, 0) + 1
            self.stats["connections"] += 1
            return True

    def _unregister(self, src_ip: str):
        with self._stats_lock:
            left = self._per_source.get(src_ip, 0) - 1
            if left <= 0:
                self._per_source.pop(src_ip, None)
            else:
                self._per_source[src_ip] = left

    async def _serve(self, reader, writer, service: str, handler):
        peer = writer.get_extra_info("peername") or ("0.0.0.0", 0)
        sockname = writer.get_extra_info("sockname") or ("", 0)
        session = _Session(self, service, sockname[1], peer[0], peer[1])
        if self._conn_sem.locked() or not self._register(session.src_ip):
            with self._stats_lock:
                self.stats["rejected_connections"] += 1
            writer.close()
            return
        try:
            async with self._conn_sem:
                session.emit("connect")
                await asyncio.wait_for(handler(reader, writer, session), self.limits.session_timeout)
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError, OSError):
            pass
        except asyncio.CancelledError:
            raise
        finally:
            session.emit("disconnect")
            session.end()
            self._unregister(session.src_ip)
            try:
                writer.close()
            except Exception:
                pass

    async def _read_line(self, reader, session: _Session, limit: int = 1024) -> bytes:
        data = await asyncio.wait_for(reader.readline(), self.limits.idle_timeout)
        session.bytes_in += len(data)
        if session.bytes_in > self.limits.max_session_bytes or len(data) > limit:
            raise ConnectionError("input limit exceeded")
        return data

    async def _send(self, writer, session: _Session, data: bytes):
        writer.write(data)
        session.bytes_out += len(data)
        await writer.drain()

    async def _http(self, reader, writer, s: _Session):
        for _ in range(5):
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), self.limits.idle_timeout)
            s.bytes_in += len(head)
            lines = head.decode("latin-1").split("\r\n")
            parts = lines[0].split(" ", 2)
            if len(parts) != 3:
                s.emit("malformed_request", first_line=lines[0])
                await self._send(writer, s, b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
                return
            method, path, version = parts
            headers = {}
            for line in lines[1:]:
                if ":" in line:
                    key, _, value = line.partition(":")
                    headers[key.strip().lower()] = value.strip()
            try:
                length = max(0, min(int(headers.get("content-length", "0") or 0), 8192))
            except ValueError:
                length = 0
            body = b""
            if length:
                body = await asyncio.wait_for(reader.readexactly(length), self.limits.idle_timeout)
                s.bytes_in += len(body)
            s.requests += 1
            base_path = path.split("?", 1)[0]
            s.emit("request", method=method, path=path, user_agent=headers.get("user-agent", ""), host=headers.get("host", ""))
            page = self._http_page(self.persona)
            status = "200 OK"
            if method == "POST" and base_path in LOGIN_PATHS:
                fields = parse_qs(body.decode("latin-1"), keep_blank_values=True)
                user = next((fields[k][0] for k in USER_FIELDS if k in fields), None)
                password = next((fields[k][0] for k in PASS_FIELDS if k in fields), None)
                if user is not None or password is not None:
                    s.credentials += 1
                    s.emit("credential_attempt", username=user or "", password=password or "", path=base_path)
                page = self._http_page(self.persona, error=True)
            elif method in ("GET", "HEAD") and base_path in LOGIN_PATHS:
                pass
            else:
                status = "404 Not Found"
                page = b"<html><head><title>404 Not Found</title></head><body><h1>Not Found</h1></body></html>"
            close = headers.get("connection", "").lower() == "close" or version == "HTTP/1.0"
            response = (
                f"HTTP/1.1 {status}\r\nServer: {self.persona.http_server}\r\nContent-Type: text/html; charset=UTF-8\r\n"
                f"Content-Length: {len(page)}\r\nConnection: {'close' if close else 'keep-alive'}\r\n\r\n"
            ).encode() + (b"" if method == "HEAD" else page)
            await self._send(writer, s, response)
            if close:
                return

    @staticmethod
    def _http_page(persona: Persona, error: bool = False) -> bytes:
        message = "<p style='color:#b00'>Invalid username or password.</p>" if error else ""
        return (
            f"<html><head><title>{persona.http_title}</title></head><body><h2>{persona.http_title}</h2>{message}"
            f"<form method='post' action='/login'><input name='username'><input type='password' name='password'>"
            f"<input type='submit' value='Sign in'></form></body></html>"
        ).encode()

    async def _ftp(self, reader, writer, s: _Session):
        await self._send(writer, s, self.persona.ftp_banner.encode() + b"\r\n")
        user = ""
        for _ in range(20):
            line = (await self._read_line(reader, s)).decode("latin-1").strip()
            if not line:
                return
            verb, _, arg = line.partition(" ")
            verb = verb.upper()
            s.requests += 1
            if verb == "USER":
                user = arg
                await self._send(writer, s, b"331 Please specify the password.\r\n")
            elif verb == "PASS":
                s.credentials += 1
                s.emit("credential_attempt", username=user, password=arg)
                await self._send(writer, s, b"530 Login incorrect.\r\n")
            elif verb == "QUIT":
                await self._send(writer, s, b"221 Goodbye.\r\n")
                return
            elif verb == "SYST":
                await self._send(writer, s, b"215 UNIX Type: L8\r\n")
            else:
                s.emit("command", command=verb)
                await self._send(writer, s, b"530 Please login with USER and PASS.\r\n")

    @staticmethod
    def _strip_telnet(data: bytes) -> str:
        out, i = bytearray(), 0
        while i < len(data):
            if data[i] == 0xFF and i + 2 < len(data):
                i += 3
                continue
            out.append(data[i])
            i += 1
        return out.decode("latin-1").strip()

    async def _telnet(self, reader, writer, s: _Session):
        await self._send(writer, s, f"\r\n{self.persona.telnet_banner}\r\n{self.persona.hostname} login: ".encode())
        for _ in range(3):
            user = self._strip_telnet(await self._read_line(reader, s))
            await self._send(writer, s, b"Password: ")
            password = self._strip_telnet(await self._read_line(reader, s))
            s.credentials += 1
            s.emit("credential_attempt", username=user, password=password)
            await self._send(writer, s, f"\r\nLogin incorrect\r\n{self.persona.hostname} login: ".encode())

    async def _mysql(self, reader, writer, s: _Session):
        salt1, salt2 = secrets.token_bytes(8), secrets.token_bytes(12)
        version = self.persona.mysql_version.encode() + b"\x00"
        payload = (
            b"\x0a" + version + struct.pack("<I", secrets.randbelow(2 ** 31)) + salt1.replace(b"\x00", b"\x01") + b"\x00"
            + struct.pack("<H", 0xF7FF) + b"\x21" + struct.pack("<H", 0x0002) + struct.pack("<H", 0x81FF) + b"\x15"
            + b"\x00" * 10 + salt2.replace(b"\x00", b"\x01") + b"\x00" + b"mysql_native_password\x00"
        )
        await self._send(writer, s, struct.pack("<I", len(payload))[:3] + b"\x00" + payload)
        header = await asyncio.wait_for(reader.readexactly(4), self.limits.idle_timeout)
        length = header[0] | (header[1] << 8) | (header[2] << 16)
        if length > 4096:
            return
        body = await asyncio.wait_for(reader.readexactly(length), self.limits.idle_timeout)
        s.bytes_in += 4 + length
        if len(body) < 4:
            s.emit("malformed_request")
            return
        capabilities = struct.unpack("<I", body[:4])[0]
        if capabilities & 0x0800 and length == 32:
            s.emit("ssl_request")
            return
        if len(body) < 33:
            s.emit("malformed_request")
            return
        end = body.find(b"\x00", 32)
        username = body[32:end if end != -1 else len(body)].decode("latin-1")
        rest = body[end + 1:] if end != -1 else b""
        has_password = len(rest) > 1 and rest[0] > 0
        s.credentials += 1
        s.emit("credential_attempt", username=username, password_supplied=has_password)
        message = f"Access denied for user '{username}'@'{s.src_ip}' (using password: {'YES' if has_password else 'NO'})"
        err = b"\xff" + struct.pack("<H", 1045) + b"#28000" + message.encode("latin-1", "replace")
        await self._send(writer, s, struct.pack("<I", len(err))[:3] + b"\x02" + err)

    async def _redis(self, reader, writer, s: _Session):
        for _ in range(30):
            first = await self._read_line(reader, s)
            if not first:
                return
            text = first.decode("latin-1").strip()
            args = []
            if text.startswith("*"):
                try:
                    count = int(text[1:])
                except ValueError:
                    return
                if not 0 < count <= 32:
                    return
                for _ in range(count):
                    size_line = (await self._read_line(reader, s)).decode("latin-1").strip()
                    if not size_line.startswith("$"):
                        return
                    try:
                        size = int(size_line[1:])
                    except ValueError:
                        return
                    if not 0 <= size <= 4096:
                        return
                    value = await asyncio.wait_for(reader.readexactly(size + 2), self.limits.idle_timeout)
                    s.bytes_in += size + 2
                    args.append(value[:-2].decode("latin-1"))
            else:
                args = text.split()
            if not args:
                continue
            command = args[0].upper()
            s.requests += 1
            if command == "AUTH":
                s.credentials += 1
                s.emit("credential_attempt", username=args[1] if len(args) > 2 else "default", password=args[-1] if len(args) > 1 else "")
                await self._send(writer, s, b"-WRONGPASS invalid username-password pair or user is disabled.\r\n")
            elif command == "QUIT":
                await self._send(writer, s, b"+OK\r\n")
                return
            else:
                s.emit("command", command=command)
                await self._send(writer, s, b"-NOAUTH Authentication required.\r\n")

    async def _ssh_banner_only(self, reader, writer, s: _Session):
        await self._send(writer, s, f"SSH-2.0-{self.persona.ssh_version}\r\n".encode())
        client = (await self._read_line(reader, s, 255)).decode("latin-1").strip()
        s.emit("client_banner", client_version=client)
        await asyncio.sleep(0.2)


class DecoyManager:
    def __init__(self, zone_map, sink, persona_by_zone: dict = None, bind_host_override: str = None,
                 ports_override: dict = None, limits: DecoyLimits = None, default_persona: str = "ubuntu_lamp"):
        self.zone_map = zone_map
        self.sink = sink
        self.servers = {}
        for zone in zone_map.zones.values():
            persona = PERSONAS[(persona_by_zone or {}).get(zone.zone_id, default_persona)]
            services = sorted({PORT_TO_SERVICE[p] for p in zone.ports if p in PORT_TO_SERVICE}) or ["http", "ssh"]
            ports = dict(ports_override) if ports_override is not None else {
                svc: next((p for p in zone.ports if PORT_TO_SERVICE.get(p) == svc), SERVICE_DEFAULT_PORTS[svc]) for svc in services
            }
            self.servers[zone.zone_id] = DecoyServer(
                zone.zone_id, f"decoy-zone{zone.zone_id}", persona, sink,
                bind_host=bind_host_override or zone.decoy_ip, ports=ports, limits=limits,
            )

    def start(self) -> dict:
        started = {}
        try:
            for zid, server in self.servers.items():
                started[zid] = server.start()
        except Exception:
            self.stop()
            raise
        return started

    def stop(self):
        for server in self.servers.values():
            server.stop()

    def set_persona(self, zone_id: int, persona_name: str):
        self.servers[int(zone_id)].set_persona(PERSONAS[persona_name])

    def status(self) -> list:
        return [
            {"zone": zid, "persona": s.persona.name, "ports": dict(s.bound_ports), "sessions": s.active_sessions(),
             "degraded": list(s.degraded), **s.stats}
            for zid, s in self.servers.items()
        ]


def main(argv=None):
    import argparse

    from src.zones import ZoneMap

    parser = argparse.ArgumentParser(description="Run the low interaction decoy services for one or all zones")
    parser.add_argument("--config", required=True)
    parser.add_argument("--zone", type=int, default=None)
    parser.add_argument("--log", required=True)
    parser.add_argument("--persona", default="ubuntu_lamp", choices=sorted(PERSONAS))
    parser.add_argument("--bind", default=None)
    args = parser.parse_args(argv)

    zone_map = ZoneMap.from_file(args.config)
    sink = JsonlSink(args.log)
    manager = DecoyManager(zone_map, sink, default_persona=args.persona, bind_host_override=args.bind)
    if args.zone is not None:
        manager.servers = {args.zone: manager.servers[args.zone]}
    started = manager.start()
    print(json.dumps({"started": {str(k): v for k, v in started.items()}}))
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        manager.stop()


if __name__ == "__main__":
    main()
