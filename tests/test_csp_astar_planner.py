"""Unit tests for src.csp_astar_planner"""

import numpy as np
import pytest
from src.csp_astar_planner import NetworkTopology, CSPPlacementValidator, CSPAStarPlanner, astar_path


@pytest.fixture
def topology():
    return NetworkTopology(n_zones=6, seed=42)


def test_topology_capacities_positive(topology):
    for resource in topology.capacity:
        assert (topology.capacity[resource] > 0).all()


def test_edge_cost_symmetric(topology):
    np.testing.assert_allclose(topology.edge_cost, topology.edge_cost.T)


def test_edge_cost_zero_diagonal(topology):
    np.testing.assert_allclose(np.diag(topology.edge_cost), 0.0)


def test_csp_valid_zone_accepted(topology):
    csp = CSPPlacementValidator(topology)
    tiny_requirements = {"cpu": 0.1, "ram_gb": 0.1, "bandwidth_mbps": 1.0}
    valid = csp.find_valid_zones(tiny_requirements, min_stealth=0.0)
    assert len(valid) == topology.n_zones, "Tiny requirements with no stealth bar should pass everywhere"


def test_csp_rejects_impossible_request(topology):
    csp = CSPPlacementValidator(topology)
    huge_requirements = {"cpu": 1000.0, "ram_gb": 1000.0, "bandwidth_mbps": 1000.0}
    valid = csp.find_valid_zones(huge_requirements, min_stealth=0.0)
    assert valid == []


def test_csp_stealth_threshold_filters_zones(topology):
    csp = CSPPlacementValidator(topology)
    tiny_requirements = {"cpu": 0.1, "ram_gb": 0.1, "bandwidth_mbps": 1.0}
    lenient = csp.find_valid_zones(tiny_requirements, min_stealth=0.0)
    strict = csp.find_valid_zones(tiny_requirements, min_stealth=0.99)
    assert len(strict) <= len(lenient)


def test_csp_allocation_reduces_remaining_capacity(topology):
    csp = CSPPlacementValidator(topology)
    requirements = {"cpu": 1.0, "ram_gb": 1.0, "bandwidth_mbps": 10.0}
    before = topology.remaining_capacity(0, "cpu")
    topology.allocate(0, requirements)
    after = topology.remaining_capacity(0, "cpu")
    assert after == pytest.approx(before - 1.0)


def test_csp_deallocation_restores_capacity(topology):
    requirements = {"cpu": 1.0, "ram_gb": 1.0, "bandwidth_mbps": 10.0}
    before = topology.remaining_capacity(0, "cpu")
    topology.allocate(0, requirements)
    topology.deallocate(0, requirements)
    after = topology.remaining_capacity(0, "cpu")
    assert after == pytest.approx(before)


def test_astar_finds_direct_path_to_self(topology):
    path, cost = astar_path(topology, start=0, goal=0)
    assert path == [0]
    assert cost == 0.0


def test_astar_finds_a_path_on_full_graph(topology):
    path, cost = astar_path(topology, start=0, goal=3)
    assert path is not None
    assert path[0] == 0
    assert path[-1] == 3
    assert cost < float("inf")


def test_astar_respects_valid_zone_restriction(topology):
    # Restrict to only zones 0 and 1 — goal 3 should be unreachable
    path, cost = astar_path(topology, start=0, goal=3, valid_zones={0, 1})
    assert path is None
    assert cost == float("inf")


def test_planner_rejects_target_outside_csp(topology):
    planner = CSPAStarPlanner(topology)
    huge_requirements = {"cpu": 1000.0, "ram_gb": 1000.0, "bandwidth_mbps": 1000.0}
    result = planner.plan_move(current_zone=0, target_zone=1, requirements=huge_requirements)
    assert result["success"] is False
    assert result["path"] is None


def test_planner_succeeds_for_valid_target(topology):
    planner = CSPAStarPlanner(topology)
    tiny_requirements = {"cpu": 0.1, "ram_gb": 0.1, "bandwidth_mbps": 1.0}
    valid_zones = planner.csp.find_valid_zones(tiny_requirements, min_stealth=0.0)
    assert len(valid_zones) > 1, "test assumes multiple valid zones exist"

    target = next(z for z in valid_zones if z != 0)
    result = planner.plan_move(current_zone=0, target_zone=target, requirements=tiny_requirements)
    assert result["success"] is True
    assert result["path"][0] == 0
    assert result["path"][-1] == target
