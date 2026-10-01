import json

import pytest

from src.zones import Zone, ZoneConfigError, ZoneMap

CONFIG = {
    "zones": [
        {"id": 0, "name": "web", "networks": ["10.10.0.0/28"], "decoy": "10.20.0.10", "ports": [80, 443]},
        {"id": 1, "name": "database", "networks": ["10.10.0.16/28", "10.10.1.0/24"], "decoy": "10.20.0.11", "ports": [3306]},
        {"id": 2, "name": "admin", "networks": ["10.10.2.0/24"], "decoy": "10.20.0.12"},
    ]
}


def test_zone_lookup_by_address_including_multiple_networks():
    zm = ZoneMap.from_config(CONFIG)
    assert zm.zone_of("10.10.0.5") == 0 and zm.zone_of("10.10.0.20") == 1 and zm.zone_of("10.10.1.200") == 1
    assert zm.zone_of("10.10.2.9") == 2
    assert zm.zone_of("10.10.0.40") is None and zm.zone_of("8.8.8.8") is None
    assert zm.zone_of("garbage") is None and zm.zone_of("2001:db8::1") is None and zm.zone_of(None) is None


def test_decoy_lookup_and_listings():
    zm = ZoneMap.from_config(CONFIG)
    assert zm.decoy_for(1) == "10.20.0.11" and zm.zone_of_decoy("10.20.0.12") == 2 and zm.zone_of_decoy("1.1.1.1") is None
    assert zm.decoy_ips() == ["10.20.0.10", "10.20.0.11", "10.20.0.12"] and len(zm) == 3
    assert [str(n) for n in zm.zone_networks(1)] == ["10.10.0.16/28", "10.10.1.0/24"]
    assert len(zm.real_networks()) == 4 and zm.describe()[0]["ports"] == [80, 443]


def test_more_specific_network_wins_when_zone_networks_are_nested_is_rejected():
    bad = {"zones": [
        {"id": 0, "networks": ["10.10.0.0/24"], "decoy": "10.20.0.10"},
        {"id": 1, "networks": ["10.10.0.128/25"], "decoy": "10.20.0.11"},
    ]}
    with pytest.raises(ZoneConfigError, match="overlaps"):
        ZoneMap.from_config(bad)


@pytest.mark.parametrize("mutate,message", [
    (lambda c: c["zones"][1].update(decoy="10.20.0.10"), "already used"),
    (lambda c: c["zones"][1].update(decoy="10.10.0.5"), "inside real network"),
    (lambda c: c["zones"][0].update(decoy="not-an-ip"), "not an IP"),
    (lambda c: c["zones"][0].update(decoy="2001:db8::5"), "IPv4"),
    (lambda c: c["zones"][0].update(ports=[70000]), "invalid port"),
    (lambda c: c["zones"][0].update(networks=["10.10.0.0/33"]), "zone 0"),
    (lambda c: c["zones"][0].update(networks=["2001:db8::/64"]), "IPv4"),
    (lambda c: c["zones"][2].update(id=5), "consecutive"),
    (lambda c: c["zones"][2].update(id=1), "unique"),
])
def test_invalid_configurations_are_rejected_with_clear_messages(mutate, message):
    config = json.loads(json.dumps(CONFIG))
    mutate(config)
    with pytest.raises(ZoneConfigError, match=message):
        ZoneMap.from_config(config)


def test_empty_configs_rejected():
    with pytest.raises(ZoneConfigError):
        ZoneMap.from_config({})
    with pytest.raises(ZoneConfigError):
        ZoneMap([])


def test_legacy_zone_honeypots_config_still_loads():
    zm = ZoneMap.from_config({"zone_honeypots": {"0": "10.20.0.10", "1": "10.20.0.11"}})
    assert len(zm) == 2 and zm.decoy_for(1) == "10.20.0.11" and zm.zone_of("10.10.0.5") is None


def test_from_file_and_example_config_is_valid(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(CONFIG))
    assert len(ZoneMap.from_file(path)) == 3
    ZoneMap.from_file("deploy/lab_config.example.json")


def test_zone_dataclass_contains():
    import ipaddress

    zone = Zone(0, "z", [ipaddress.ip_network("10.0.0.0/24")], "10.9.9.9")
    assert zone.contains(ipaddress.ip_address("10.0.0.7")) and not zone.contains(ipaddress.ip_address("10.0.1.7"))
