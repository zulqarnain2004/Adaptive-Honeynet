import argparse
import shlex
import subprocess
import sys
import time

from lab.ledger import LedgerEntry, LedgerWriter, LabSafetyError, require_lab_address

PRESETS = {
    "syn_scan": ["nmap", "-sS", "-T3", "-p", "1-1024", "{target}"],
    "connect_scan": ["nmap", "-sT", "-T3", "-p", "1-1024", "{target}"],
    "service_scan": ["nmap", "-sV", "-p", "22,80,443", "{target}"],
    "ssh_bruteforce": ["hydra", "-l", "{user}", "-P", "{wordlist}", "-t", "4", "ssh://{target}"],
}


def build_command(preset: str, target: str, **params) -> list:
    if preset not in PRESETS:
        raise LabSafetyError(f"unknown preset {preset!r}; available: {sorted(PRESETS)}")
    values = {"target": target, "user": "labuser", "wordlist": "wordlist.txt"}
    values.update(params)
    return [part.format(**values) for part in PRESETS[preset]]


def run_attack(name: str, target: str, src_ip: str, command: list, ledger_path, dst_port: int = 0,
               timeout: float = 600.0, allow_public: bool = False, runner=subprocess.run, clock=time.time) -> dict:
    target = require_lab_address(target, allow_public=allow_public)
    src_ip = require_lab_address(src_ip, allow_public=True)
    if not command:
        raise LabSafetyError("empty command")
    if target not in command and not any(target in part for part in command):
        raise LabSafetyError(f"command does not reference the declared target {target}")

    start = clock()
    try:
        proc = runner(command, capture_output=True, text=True, timeout=timeout)
        returncode = proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired:
        returncode = None
        timed_out = True
    end = clock()

    with LedgerWriter(ledger_path) as writer:
        writer.write(LedgerEntry(start, end, src_ip, target, dst_port, name, 1, command[0]))
    return {"start_ts": start, "end_ts": end, "returncode": returncode, "timed_out": timed_out}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a lab attack tool and record ground truth in the ledger")
    parser.add_argument("--name", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--src-ip", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--preset", choices=sorted(PRESETS))
    parser.add_argument("--dst-port", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("command", nargs="*")
    args = parser.parse_args(argv)

    command = build_command(args.preset, args.target) if args.preset else args.command
    result = run_attack(args.name, args.target, args.src_ip, command, args.ledger, args.dst_port, args.timeout)
    print(result)
    return 0 if result["returncode"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
