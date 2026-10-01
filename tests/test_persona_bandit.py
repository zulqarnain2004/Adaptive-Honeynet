import random

import pytest

from src.decoys import PERSONAS, DecoyEvent
from src.persona_bandit import PersonaBandit, is_probe_and_leave, session_reward
from src.zones import ZoneMap

NAMES = ["ubuntu_lamp", "debian_nginx", "centos_legacy"]
SUBSET = {n: PERSONAS[n] for n in NAMES}


def _end(zone, persona, **data):
    base = {"duration": 0.0, "credential_attempts": 0, "requests": 0, "bytes_in": 0, "bytes_out": 0}
    base.update(data)
    return DecoyEvent(1.0, zone, f"decoy-zone{zone}", persona, "ssh", 22, "9.9.9.9", 1, "s", "session_end", base)


def test_reward_shape():
    assert session_reward({"duration": 0.2}) == 0.0
    assert session_reward({"duration": 0.2, "credential_attempts": 1}) == pytest.approx(0.05 + 0.0008, abs=0.002)
    assert session_reward({"duration": 120, "credential_attempts": 5, "requests": 5}) == 1.0
    assert session_reward({"duration": 600, "credential_attempts": 50}) == 1.0
    assert 0.0 < session_reward({"duration": 30, "requests": 2}) < 0.5
    assert is_probe_and_leave({"duration": 0.3}) and not is_probe_and_leave({"duration": 0.3, "requests": 1})


def test_observe_only_counts_session_end_for_known_zones_and_personas():
    b = PersonaBandit([0], SUBSET, clock=lambda: 0.0)
    assert b.observe(_end(0, "ubuntu_lamp", duration=10, requests=2)) is True
    connect = DecoyEvent(1.0, 0, "d", "ubuntu_lamp", "ssh", 22, "9.9.9.9", 1, "s", "connect", {})
    assert b.observe(connect) is False and b.observe(_end(5, "ubuntu_lamp")) is False and b.observe(_end(0, "nonexistent")) is False
    assert b.arms[0]["ubuntu_lamp"].sessions == 1


def test_holds_current_persona_until_hold_time_and_enough_sessions():
    clock = {"t": 0.0}
    b = PersonaBandit([0], SUBSET, min_hold_seconds=100, min_sessions_per_persona=3, clock=lambda: clock["t"])
    for _ in range(3):
        b.observe(_end(0, "centos_legacy" if False else b.current[0], duration=5, requests=1))
    assert b.recommend(0, now=50)["reason"] == "holding"
    assert b.recommend(0, now=200)["switch"] is True
    fresh = PersonaBandit([0], SUBSET, min_hold_seconds=100, min_sessions_per_persona=3, clock=lambda: 0.0)
    assert fresh.recommend(0, now=1000)["reason"] == "holding"


def test_unseen_personas_are_explored_first_then_the_best_is_preferred():
    b = PersonaBandit([0], SUBSET, min_hold_seconds=0, min_sessions_per_persona=1, clock=lambda: 0.0, exploration=0.3)
    quality = {"ubuntu_lamp": 0.0, "debian_nginx": 12.0, "centos_legacy": 3.0}
    rng = random.Random(0)
    for step in range(400):
        persona = b.current[0]

        class _M:
            def set_persona(self, zone, name):
                pass

        b.observe(_end(0, persona, duration=quality[persona] * rng.uniform(0.5, 1.5), requests=int(quality[persona] > 5) * 4))
        b.apply(_M(), now=float(step))
    assert b.current[0] == "debian_nginx"
    assert b.mean_reward(0, "debian_nginx") > b.mean_reward(0, "ubuntu_lamp")
    assert b.switches[0] >= 2


def test_discounting_lets_the_policy_follow_a_change_in_attacker_preference():
    from collections import Counter

    b = PersonaBandit([0], SUBSET, discount=0.9, exploration=0.3, min_hold_seconds=0, min_sessions_per_persona=1,
                      clock=lambda: 0.0)

    class _M:
        def set_persona(self, zone, name):
            pass

    def run(steps, best):
        played = Counter()
        for step in range(steps):
            persona = b.current[0]
            good = persona == best
            b.observe(_end(0, persona, duration=60 if good else 0.2, requests=8 if good else 0))
            b.apply(_M(), now=float(step))
            if step >= steps - 100:
                played[persona] += 1
        return played

    first = run(300, "ubuntu_lamp")
    assert first.most_common(1)[0][0] == "ubuntu_lamp"
    second = run(300, "centos_legacy")
    assert second.most_common(1)[0][0] == "centos_legacy" and second["centos_legacy"] > 50


def test_fingerprinting_signal_forces_a_switch_even_during_hold():
    b = PersonaBandit([0], SUBSET, min_hold_seconds=10 ** 9, min_sessions_per_persona=10 ** 6, clock=lambda: 0.0)
    for _ in range(10):
        b.observe(_end(0, b.current[0], duration=0.2))
    rec = b.recommend(0, now=1.0)
    assert rec["switch"] is True and rec["reason"] == "fingerprinting suspected" and rec["persona"] != b.current[0]


def test_engaged_sessions_do_not_trigger_the_fingerprinting_switch():
    b = PersonaBandit([0], SUBSET, min_hold_seconds=10 ** 9, min_sessions_per_persona=10 ** 6, clock=lambda: 0.0)
    for i in range(10):
        b.observe(_end(0, b.current[0], duration=0.2 if i % 3 == 0 else 20, requests=3))
    assert b.recommend(0, now=1.0)["switch"] is False


def test_apply_calls_manager_and_resets_bookkeeping():
    calls = []

    class Manager:
        def set_persona(self, zone, name):
            calls.append((zone, name))

    b = PersonaBandit([0, 1], SUBSET, min_hold_seconds=0, min_sessions_per_persona=0, clock=lambda: 0.0)
    for _ in range(10):
        b.observe(_end(0, b.current[0], duration=0.1))
    changes = b.apply(Manager(), now=5.0)
    assert any(c["zone"] == 0 for c in changes) and calls and calls[0][0] in (0, 1)
    zone0 = [c for c in changes if c["zone"] == 0][0]
    assert b.current[0] == zone0["to"] and b.since[0] == 5.0 and b.recent_probes[0] == [] and b.switches[0] == 1


def test_capacity_filters_infeasible_personas():
    zm = ZoneMap.from_config({"zones": [
        {"id": 0, "networks": ["10.10.0.0/28"], "decoy": "10.20.0.10", "capacity": {"cpu": 0.06, "ram_gb": 0.06}},
        {"id": 1, "networks": ["10.10.0.16/28"], "decoy": "10.20.0.11"},
    ]})
    personas = {"ubuntu_lamp": PERSONAS["ubuntu_lamp"], "embedded_gateway": PERSONAS["embedded_gateway"]}
    b = PersonaBandit([0, 1], personas, zone_map=zm, initial={0: "ubuntu_lamp"}, clock=lambda: 0.0)
    assert b.feasible(0, "embedded_gateway") and not b.feasible(0, "ubuntu_lamp") and b.feasible(1, "ubuntu_lamp")
    rec = b.recommend(0, now=0.0)
    assert rec == {"persona": "embedded_gateway", "switch": True, "reason": "current persona no longer feasible"}


def test_no_feasible_persona_keeps_current():
    zm = ZoneMap.from_config({"zones": [{"id": 0, "networks": ["10.10.0.0/28"], "decoy": "10.20.0.10", "capacity": {"cpu": 0.0}}]})
    b = PersonaBandit([0], {"ubuntu_lamp": PERSONAS["ubuntu_lamp"]}, zone_map=zm, clock=lambda: 0.0)
    assert b.recommend(0, now=0.0)["reason"] == "no feasible persona"


def test_state_export_and_validation():
    b = PersonaBandit([0], SUBSET, clock=lambda: 0.0)
    b.observe(_end(0, "ubuntu_lamp", duration=60, requests=5))
    state = b.state()[0]
    assert state["persona"] == b.current[0] and set(state["estimates"]) == set(NAMES) and state["sessions"]["ubuntu_lamp"] == 1
    with pytest.raises(ValueError):
        PersonaBandit([0], SUBSET, discount=0.0)
    with pytest.raises(ValueError):
        PersonaBandit([0], {})


def test_bandit_drives_a_real_decoy_persona_switch():
    import socket
    import time

    from src.decoys import DecoyServer, ListSink

    sink = ListSink()
    server = DecoyServer(0, "decoy-zone0", PERSONAS["ubuntu_lamp"], sink, "127.0.0.1", {"http": 0})
    ports = server.start()

    class Manager:
        def set_persona(self, zone, name):
            server.set_persona(PERSONAS[name])

    bandit = PersonaBandit([0], SUBSET, initial={0: "ubuntu_lamp"}, min_hold_seconds=10 ** 9, clock=lambda: 0.0)
    try:
        for _ in range(12):
            sock = socket.create_connection(("127.0.0.1", ports["http"]), timeout=3)
            sock.close()
        end = time.time() + 5
        while time.time() < end and len([e for e in sink.snapshot() if e.event == "session_end"]) < 12:
            time.sleep(0.05)
        for event in sink.snapshot():
            bandit.observe(event)
        changes = bandit.apply(Manager(), now=1.0)
        assert changes and changes[0]["reason"] == "fingerprinting suspected"
        sock = socket.create_connection(("127.0.0.1", ports["http"]), timeout=3)
        sock.sendall(b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        reply = b""
        while b"</html>" not in reply:
            chunk = sock.recv(4096)
            if not chunk:
                break
            reply += chunk
        sock.close()
        assert PERSONAS[changes[0]["to"]].http_server.encode() in reply
    finally:
        server.stop()
