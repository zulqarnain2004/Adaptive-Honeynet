import csv
import ipaddress
import os
from dataclasses import dataclass, asdict, fields

LEDGER_COLUMNS = ["start_ts", "end_ts", "src_ip", "dst_ip", "dst_port", "name", "label", "tool"]


class LabSafetyError(ValueError):
    pass


def require_lab_address(value: str, allow_public: bool = False) -> str:
    try:
        addr = ipaddress.ip_address(str(value).strip())
    except ValueError as exc:
        raise LabSafetyError(f"not an IP address: {value!r}") from exc
    if not allow_public and not (addr.is_private or addr.is_loopback):
        raise LabSafetyError(f"{addr} is not a private or loopback address; lab tools only target lab networks")
    if addr.is_multicast or addr.is_unspecified:
        raise LabSafetyError(f"{addr} is not a valid unicast target")
    return str(addr)


@dataclass
class LedgerEntry:
    start_ts: float
    end_ts: float
    src_ip: str
    dst_ip: str
    dst_port: int
    name: str
    label: int
    tool: str


class LedgerWriter:
    def __init__(self, path):
        self.path = str(path)
        exists = os.path.exists(self.path) and os.path.getsize(self.path) > 0
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._handle = open(self.path, "a", newline="")
        self._writer = csv.DictWriter(self._handle, fieldnames=LEDGER_COLUMNS)
        if not exists:
            self._writer.writeheader()
            self._handle.flush()

    def write(self, entry: LedgerEntry):
        if entry.label not in (0, 1):
            raise ValueError("label must be 0 or 1")
        self._writer.writerow(asdict(entry))
        self._handle.flush()

    def close(self):
        self._handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_ledger(path) -> list:
    entries = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = set(LEDGER_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"ledger is missing columns: {sorted(missing)}")
        for row in reader:
            entries.append(LedgerEntry(
                start_ts=float(row["start_ts"]), end_ts=float(row["end_ts"]), src_ip=row["src_ip"],
                dst_ip=row["dst_ip"], dst_port=int(row["dst_port"] or 0), name=row["name"],
                label=int(row["label"]), tool=row["tool"],
            ))
    return entries
