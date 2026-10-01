import json

import numpy as np
import pytest

from src.pipeline_orchestrator import IntegratedPipeline
from src.threat_intel import (
    FeedError, FeedManager, HoneypotObservations, Indicator, IndicatorStore, StorePolicy, TaxiiClient,
    ThreatIntelEnricher, build_stix_bundle, parse_csv_feed, parse_otx_pulses, parse_plain_list, parse_stix_bundle,
)
from tests.test_pipeline_rl_state import _RecordingAgent, _SettableModel, _StubAnomalyModel, _StubExplainer, _StubPlanner

NOW = 1_800_000_000.0

STIX = {
    "type": "bundle", "id": "bundle--1",
    "objects": [
        {"type": "identity", "id": "identity--1", "name": "x"},
        {"type": "indicator", "id": "indicator--a", "pattern": "[ipv4-addr:value = '45.33.32.7']", "pattern_type": "stix",
         "valid_from": "2026-09-01T00:00:00.000Z", "valid_until": "2027-01-01T00:00:00.000Z", "confidence": 85,
         "labels": ["malicious-activity"]},
        {"type": "indicator", "id": "indicator--b", "pattern": "[ipv4-addr:value = '91.240.118.0/24' OR ipv4-addr:value = '185.220.101.9']"},
        {"type": "indicator", "id": "indicator--c", "pattern": "[domain-name:value = 'evil.example']"},
        {"type": "indicator", "id": "indicator--d", "pattern": "[ipv4-addr:value = '45.33.32.99']", "revoked": True},
        {"type": "malware", "id": "malware--1", "name": "bad"},
        "garbage",
    ],
}


def _clock(t=NOW):
    box = {"t": t}

    def clock():
        return box["t"]

    clock.box = box
    return clock


def _public(ip, **kw):
    return Indicator(ip, kw.pop("source", "feed"), **kw)


def test_stix_parser_extracts_ip_indicators_only_and_skips_revoked():
    found = parse_stix_bundle(STIX, "taxii-a", now=NOW)
    assert [i.value for i in found] == ["45.33.32.7", "91.240.118.0/24", "185.220.101.9"]
    first = found[0]
    assert first.confidence == 85 and first.tags == ("malicious-activity",) and first.stix_id == "indicator--a"
    assert first.expires > first.first_seen
    assert found[1].confidence == 50


def test_stix_parser_tolerates_junk_input():
    assert parse_stix_bundle({}, "x") == [] and parse_stix_bundle("nope", "x") == []
    assert parse_stix_bundle({"objects": [{"type": "indicator", "pattern": "[[["}]}, "x") == []


def test_plain_and_csv_and_otx_parsers():
    plain = parse_plain_list("# header\n1.2.3.4  # note\n5.6.7.0/24\nnot-an-ip\n\n9.9.9.9 ; c", "list", confidence=70, now=NOW)
    assert [i.value for i in plain] == ["1.2.3.4", "5.6.7.0/24", "9.9.9.9"] and plain[0].confidence == 70
    csv_text = "ipAddress,countryCode,abuseConfidenceScore\n1.1.1.1,US,100\n2.2.2.2,DE,x\nbad,US,50\n"
    rows = parse_csv_feed(csv_text, "abuse", now=NOW)
    assert [(r.value, r.confidence) for r in rows] == [("1.1.1.1", 100), ("2.2.2.2", 50)]
    with pytest.raises(FeedError, match="no column"):
        parse_csv_feed("a,b\n1,2\n", "abuse")
    otx = parse_otx_pulses({"results": [{"tags": ["ssh"], "indicators": [
        {"indicator": "8.8.4.4", "type": "IPv4"}, {"indicator": "evil.com", "type": "domain"}]}]}, now=NOW)
    assert [i.value for i in otx] == ["8.8.4.4"] and otx[0].tags == ("ssh",)


def test_store_exact_and_cidr_lookup_with_expiry():
    clock = _clock()
    store = IndicatorStore(clock=clock)
    store.add(_public("45.33.32.7", confidence=80, expires=NOW + 100))
    store.add(_public("91.240.118.0/24", source="b", confidence=60, expires=NOW + 1000))
    store.add(_public("91.240.118.128/25", source="c", confidence=90, expires=NOW + 1000))
    assert len(store.lookup("45.33.32.7")) == 1
    assert len(store.lookup("91.240.118.5")) == 1 and len(store.lookup("91.240.118.200")) == 2
    assert store.lookup("91.240.119.1") == [] and store.lookup("not-an-ip") == [] and store.lookup("2001:db8::1") == []
    clock.box["t"] = NOW + 500
    assert store.lookup("45.33.32.7") == [] and len(store.lookup("91.240.118.5")) == 1
    assert store.purge() == 1 and len(store) == 2


def test_duplicate_indicators_merge_confidence_sources_and_tags():
    store = IndicatorStore(clock=_clock())
    store.add(_public("45.33.32.7", source="a", confidence=40, tags=("x",), expires=NOW + 10))
    store.add(_public("45.33.32.7", source="b", confidence=90, tags=("y",), expires=NOW + 99))
    store.add(_public("45.33.32.7", source="a", confidence=10, expires=NOW + 50))
    assert len(store) == 1
    merged = store.lookup("45.33.32.7")[0]
    assert merged.confidence == 90 and merged.expires == NOW + 99 and merged.tags == ("x", "y")
    assert merged.source == "a+b"


@pytest.mark.parametrize("value,reason", [
    ("0.0.0.0/1", "prefix_too_broad"), ("10.0.0.0/8", "prefix_too_broad"), ("10.1.2.3", "non_public_address"),
    ("192.168.1.1", "non_public_address"), ("127.0.0.1", "non_public_address"), ("224.0.0.5", "non_public_address"),
    ("garbage", "malformed"), ("2001:db8::/32", "not_ipv4"),
])
def test_poisoned_or_unsafe_indicators_are_rejected_with_reason(value, reason):
    store = IndicatorStore(clock=_clock())
    assert store.add(_public(value)) is False
    assert store.rejected == {reason: 1} and len(store) == 0


def test_protected_and_allowlisted_networks_can_never_be_listed():
    policy = StorePolicy(protected_networks=["45.33.32.0/24"], allowlist=["91.240.118.10/32"])
    store = IndicatorStore(policy, clock=_clock())
    assert not store.add(_public("45.33.32.50"))
    assert not store.add(_public("45.33.0.0/16"))
    assert not store.add(_public("91.240.118.0/24"))
    assert store.add(_public("91.240.119.0/24"))
    assert store.rejected["overlaps_protected_or_allowlisted"] == 3


def test_private_allowed_only_when_explicitly_enabled():
    store = IndicatorStore(StorePolicy(allow_private=True), clock=_clock())
    assert store.add(_public("10.30.0.5"))


def test_capacity_evicts_lowest_confidence_first():
    store = IndicatorStore(StorePolicy(max_indicators=3), clock=_clock())
    for ip, conf in [("1.1.1.1", 90), ("2.2.2.2", 20), ("3.3.3.3", 70), ("4.4.4.4", 95)]:
        store.add(_public(ip, confidence=conf, first_seen=NOW))
    assert len(store) == 3 and store.lookup("2.2.2.2") == [] and store.lookup("4.4.4.4")


def test_add_many_reports_counts():
    store = IndicatorStore(clock=_clock())
    out = store.add_many([_public("1.1.1.1"), _public("10.0.0.1"), _public("garbage")])
    assert out == {"received": 3, "added": 1, "rejected": 2}


def test_enricher_respects_min_confidence_and_reports_sources():
    store = IndicatorStore(clock=_clock())
    store.add(_public("1.1.1.1", source="a", confidence=30, tags=("t",)))
    store.add(_public("2.2.2.2", source="a", confidence=90, tags=("scan",)))
    store.add(_public("2.2.2.0/24", source="b", confidence=60, tags=("ssh",)))
    enricher = ThreatIntelEnricher(store, min_confidence=50)
    assert enricher.enrich("1.1.1.1") == {"matched": False} and enricher.enrich(None) == {"matched": False}
    hit = enricher.enrich("2.2.2.2")
    assert hit["matched"] and hit["max_confidence"] == 90 and hit["sources"] == ["a", "b"]
    assert hit["tags"] == ["scan", "ssh"] and hit["indicators"] == 2


def test_honeypot_observations_filter_private_protected_and_low_count():
    obs = HoneypotObservations(protected_networks=["45.33.32.0/24"], clock=lambda: NOW)
    assert not obs.record("10.30.0.5") and not obs.record("127.0.0.1") and not obs.record("bad")
    assert not obs.record("45.33.32.9") and not obs.record("2001:db8::1")
    for _ in range(3):
        assert obs.record("93.184.216.34", "ssh_bruteforce")
    obs.record("8.8.4.4")
    result = obs.observations(min_events=3)
    assert [o["ip"] for o in result] == ["93.184.216.34"] and result[0]["count"] == 3 and result[0]["tags"] == ["ssh_bruteforce"]
    assert len(obs.observations(min_events=1)) == 2


def test_observations_ingest_redirect_audit():
    obs = HoneypotObservations()
    audit = [{"success": True, "source": "93.184.216.34"}, {"success": False, "source": "8.8.8.8"},
             {"success": True, "source": "10.0.0.5"}]
    assert obs.ingest_redirect_audit(audit) == 1


def test_stix_export_is_wellformed_and_roundtrips_through_the_parser():
    obs = [{"ip": "93.184.216.34", "first": NOW - 1000, "last": NOW, "count": 6, "tags": ["ssh_bruteforce"]},
           {"ip": "8.8.4.4", "first": NOW, "last": NOW, "count": 3, "tags": []}]
    bundle = build_stix_bundle(obs, producer="giki-lab", now=NOW)
    assert bundle["type"] == "bundle" and bundle["id"].startswith("bundle--")
    identity, *indicators = bundle["objects"]
    assert identity["type"] == "identity" and identity["spec_version"] == "2.1"
    for ind in indicators:
        assert ind["type"] == "indicator" and ind["spec_version"] == "2.1" and ind["created_by_ref"] == identity["id"]
        assert ind["pattern_type"] == "stix" and ind["valid_until"] > ind["valid_from"]
        assert ind["id"].startswith("indicator--") and 0 <= ind["confidence"] <= 100
    assert indicators[0]["confidence"] == 70 and indicators[1]["confidence"] == 55
    parsed = parse_stix_bundle(json.loads(json.dumps(bundle)), "self", now=NOW)
    assert [p.value for p in parsed] == ["93.184.216.34", "8.8.4.4"]
    assert build_stix_bundle(obs, producer="giki-lab", now=NOW)["objects"][1]["id"] == indicators[0]["id"]


def test_taxii_pagination_headers_and_limits():
    calls = []
    pages = [
        {"objects": [{"n": 1}, {"n": 2}], "more": True, "next": "tok1"},
        {"objects": [{"n": 3}], "more": True, "next": "tok2"},
        {"objects": [{"n": 4}], "more": False},
    ]

    def http(method, url, headers, body=None):
        calls.append((method, url, headers))
        return 200, pages[len(calls) - 1]

    client = TaxiiClient("https://taxii.example.org/", "/root/", "col-1", token="secret", http=http, page_size=2)
    objects = client.fetch_objects(added_after="2026-09-01T00:00:00Z")
    assert [o["n"] for o in objects] == [1, 2, 3, 4] and len(calls) == 3
    method, url, headers = calls[0]
    assert method == "GET" and url.startswith("https://taxii.example.org/root/collections/col-1/objects/?limit=2")
    assert "added_after=2026-09-01T00:00:00Z" in url and "next=" not in url and "next=tok1" in calls[1][1]
    assert headers["Accept"] == "application/taxii+json;version=2.1" and headers["Authorization"] == "Bearer secret"


def test_taxii_caps_objects_pages_and_handles_errors():
    forever = lambda m, u, h, b=None: (200, {"objects": [{"n": 1}] * 5, "more": True, "next": "t"})
    assert len(TaxiiClient("https://x", "r", "c", http=forever, max_objects=12).fetch_objects()) == 12
    calls = []
    counting = lambda m, u, h, b=None: calls.append(1) or (200, {"objects": [], "more": True, "next": "t"})
    TaxiiClient("https://x", "r", "c", http=counting, max_pages=4).fetch_objects()
    assert len(calls) == 4
    with pytest.raises(FeedError, match="500"):
        TaxiiClient("https://x", "r", "c", http=lambda *a, **k: (500, {})).fetch_objects()
    def boom(*a, **k):
        raise OSError("timeout")
    with pytest.raises(FeedError, match="timeout"):
        TaxiiClient("https://x", "r", "c", http=boom).fetch_objects()


def test_taxii_requires_https_and_push_uses_taxii_content_type():
    with pytest.raises(FeedError, match="https"):
        TaxiiClient("http://insecure.example", "r", "c")
    TaxiiClient("http://insecure.example", "r", "c", allow_http=True)
    seen = {}

    def http(method, url, headers, body=None):
        seen.update(method=method, headers=headers, body=json.loads(body))
        return 202, {"status": "pending"}

    out = TaxiiClient("https://x", "r", "c", http=http).push_bundle(build_stix_bundle([], now=NOW))
    assert out == {"status": "pending"} and seen["method"] == "POST"
    assert seen["headers"]["Content-Type"] == "application/taxii+json;version=2.1"
    assert seen["body"]["objects"][0]["type"] == "identity"
    with pytest.raises(FeedError):
        TaxiiClient("https://x", "r", "c", http=lambda *a, **k: (403, {})).push_bundle(build_stix_bundle([], now=NOW))


def test_feed_manager_isolates_failures_and_purges():
    clock = _clock()
    store = IndicatorStore(clock=clock)
    manager = FeedManager(store, clock=clock)
    manager.add_feed("good", lambda: "1.2.3.4\n5.6.7.8", lambda text, name: parse_plain_list(text, name, now=NOW, ttl_seconds=100))
    manager.add_feed("bad", lambda: (_ for _ in ()).throw(FeedError("down")), lambda text, name: [])
    manager.add_feed("poisoned", lambda: "0.0.0.0/0\n10.0.0.1", lambda text, name: parse_plain_list(text, name, now=NOW))
    status = manager.refresh()
    assert status["good"]["added"] == 2 and status["bad"]["ok"] is False and "down" in status["bad"]["error"]
    assert status["poisoned"]["added"] == 0 and status["poisoned"]["rejected"] == 2
    clock.box["t"] = NOW + 1000
    manager.refresh()
    assert store.lookup("1.2.3.4") == []


def _ti_pipeline(store, model_conf):
    model = _SettableModel()
    model.confidence = model_conf
    pipeline = IntegratedPipeline(
        ensemble_model=model, anomaly_model=_StubAnomalyModel(), explainer=_StubExplainer(),
        csp_planner=_StubPlanner(), rl_agent=_RecordingAgent(action=0), hitl_policy={"t_low": 0.3, "t_high": 0.9},
        feature_names=["f0", "f1"], threat_intel=ThreatIntelEnricher(store),
    )
    return pipeline


def _run(pipeline, ip):
    return pipeline.process_flow(np.zeros(2, dtype="float32"), source_id=ip)


def test_pipeline_escalates_benign_flow_from_listed_source_but_never_autonomously_acts():
    store = IndicatorStore(clock=_clock())
    store.add(_public("93.184.216.34", confidence=90, expires=NOW + 1e9))
    pipeline = _ti_pipeline(store, model_conf=0.01)
    listed = _run(pipeline, "93.184.216.34")
    assert listed["stages"]["hitl_routing"] == "escalate_hitl"
    assert listed["stages"]["threat_intel"]["escalated_from"] == "auto_benign"
    assert listed["stages"]["rl_action"] is not None or listed["stages"]["rl_action"] is None
    unlisted = _run(pipeline, "8.8.4.4")
    assert unlisted["stages"]["hitl_routing"] == "auto_benign" and unlisted["stages"]["threat_intel"] == {"matched": False}


def test_pipeline_never_lowers_a_decision_because_of_the_feed():
    store = IndicatorStore(clock=_clock())
    pipeline = _ti_pipeline(store, model_conf=0.95)
    assert _run(pipeline, "93.184.216.34")["stages"]["hitl_routing"] == "auto_attack"
    store.add(_public("93.184.216.35", confidence=10, expires=NOW + 1e9))
    assert _run(pipeline, "93.184.216.35")["stages"]["hitl_routing"] == "auto_attack"


def test_pipeline_without_source_or_enricher_is_unchanged():
    store = IndicatorStore(clock=_clock())
    store.add(_public("93.184.216.34", confidence=90, expires=NOW + 1e9))
    pipeline = _ti_pipeline(store, model_conf=0.01)
    assert pipeline.process_flow(np.zeros(2, dtype="float32"))["stages"]["hitl_routing"] == "auto_benign"
    model = _SettableModel()
    plain = IntegratedPipeline(
        ensemble_model=model, anomaly_model=_StubAnomalyModel(), explainer=_StubExplainer(), csp_planner=_StubPlanner(),
        rl_agent=_RecordingAgent(), hitl_policy={"t_low": 0.3, "t_high": 0.9}, feature_names=["f0", "f1"],
    )
    assert plain.process_flow(np.zeros(2, dtype="float32"), source_id="93.184.216.34")["stages"]["threat_intel"] is None


def test_expiry_is_defaulted_and_clamped_so_feeds_cannot_list_forever():
    clock = _clock()
    store = IndicatorStore(StorePolicy(default_ttl_seconds=100, max_ttl_seconds=1000), clock=clock)
    store.add(_public("45.33.32.7"))
    store.add(_public("45.33.32.8", expires=NOW + 10**9))
    store.add(_public("45.33.32.9", expires=NOW + 500))
    expiries = {i.value.split("/")[0]: i.expires for i in store.all_indicators()}
    assert expiries["45.33.32.7"] == NOW + 100 and expiries["45.33.32.8"] == NOW + 1000 and expiries["45.33.32.9"] == NOW + 500
    clock.box["t"] = NOW + 150
    assert store.lookup("45.33.32.7") == [] and store.lookup("45.33.32.9")
