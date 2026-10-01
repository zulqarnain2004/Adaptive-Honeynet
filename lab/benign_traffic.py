import argparse
import http.client
import random
import socket
import time

from lab.ledger import LedgerEntry, LedgerWriter, require_lab_address


def _http_get(host: str, port: int, path: str, timeout: float) -> int:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"User-Agent": "lab-client/1.0"})
        response = conn.getresponse()
        response.read()
        return response.status
    finally:
        conn.close()


def _tcp_touch(host: str, port: int, timeout: float, payload: bytes = b"") -> None:
    with socket.create_connection((host, port), timeout=timeout) as sock:
        if payload:
            sock.sendall(payload)
        sock.settimeout(timeout)
        try:
            sock.recv(1024)
        except socket.timeout:
            pass


def generate(target: str, http_port: int = 80, tcp_ports=(22,), duration: float = 60.0, mean_gap: float = 1.0,
             seed: int = 0, ledger_path=None, src_ip: str = "0.0.0.0", paths=("/", "/index.html", "/about", "/login"),
             timeout: float = 3.0, max_requests: int = None, allow_public: bool = False,
             sleep=time.sleep, clock=time.time) -> dict:
    target = require_lab_address(target, allow_public=allow_public)
    rng = random.Random(seed)
    writer = LedgerWriter(ledger_path) if ledger_path else None
    stats = {"requests": 0, "errors": 0}
    end_time = clock() + duration

    try:
        while clock() < end_time and (max_requests is None or stats["requests"] < max_requests):
            kind = "http" if (not tcp_ports or rng.random() < 0.8) else "tcp"
            port = http_port if kind == "http" else rng.choice(list(tcp_ports))
            start = clock()
            try:
                if kind == "http":
                    _http_get(target, http_port, rng.choice(list(paths)), timeout)
                else:
                    _tcp_touch(target, port, timeout)
            except (OSError, http.client.HTTPException):
                stats["errors"] += 1
            stats["requests"] += 1
            if writer:
                writer.write(LedgerEntry(start, clock(), src_ip, target, port, f"benign_{kind}", 0, "benign_traffic"))
            sleep(rng.expovariate(1.0 / mean_gap) if mean_gap > 0 else 0)
    finally:
        if writer:
            writer.close()
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate benign traffic against a lab host and record ground truth")
    parser.add_argument("--target", required=True)
    parser.add_argument("--http-port", type=int, default=80)
    parser.add_argument("--tcp-ports", type=int, nargs="*", default=[22])
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--mean-gap", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--src-ip", required=True)
    parser.add_argument("--ledger", required=True)
    args = parser.parse_args(argv)
    stats = generate(args.target, args.http_port, tuple(args.tcp_ports), args.duration, args.mean_gap,
                     args.seed, args.ledger, args.src_ip)
    print(stats)


if __name__ == "__main__":
    main()
