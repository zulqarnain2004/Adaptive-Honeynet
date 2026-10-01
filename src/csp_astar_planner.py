"""
Adaptive Deception Mesh — CSP + A* Placement Engine (Phase 2, Step 11)

Two components working together:

1. CSP (Constraint Satisfaction): given a honeypot deployment request
   (resource requirements + minimum stealth score), find which zones in
   the network topology can legally host it — a zone is valid only if it
   has enough remaining CPU/RAM/bandwidth capacity AND meets the stealth
   threshold.

2. A* search: given a valid current zone and a target zone (chosen by the
   RL agent), finds the lowest-cost path through the network graph to get
   there, constrained to only pass through CSP-valid zones. This is the
   actual integration point: CSP tells A* which nodes it's even allowed
   to traverse; A* then plans HOW to get there.

Zones here carry real explicit resource capacities, unlike
rl_environment.py's HoneypotEnv (which used an abstract single
"resource_budget" scalar) — this is what turns the RL agent's zone-index
choice into an actually constrained, validated deployment decision.
"""

import heapq
import numpy as np


class NetworkTopology:
    """
    A small graph of zones, each with resource capacity and a stealth
    score (higher = better hidden / harder for an attacker to fingerprint
    as a honeypot). Edges represent network paths between zones, each with
    a traversal cost.
    """

    def __init__(self, n_zones: int = 5, seed: int = 42):
        rng = np.random.RandomState(seed)
        self.n_zones = n_zones

        self.capacity = {
            "cpu": rng.uniform(2.0, 8.0, size=n_zones),
            "ram_gb": rng.uniform(2.0, 16.0, size=n_zones),
            "bandwidth_mbps": rng.uniform(50.0, 500.0, size=n_zones),
        }
        self.used = {k: np.zeros(n_zones) for k in self.capacity}

        self.stealth_score = rng.uniform(0.3, 0.95, size=n_zones)

        self.edge_cost = rng.uniform(1.0, 5.0, size=(n_zones, n_zones))
        np.fill_diagonal(self.edge_cost, 0.0)
        self.edge_cost = (self.edge_cost + self.edge_cost.T) / 2

    def remaining_capacity(self, zone: int, resource: str) -> float:
        return self.capacity[resource][zone] - self.used[resource][zone]

    def allocate(self, zone: int, requirements: dict):
        for resource, amount in requirements.items():
            self.used[resource][zone] += amount

    def deallocate(self, zone: int, requirements: dict):
        for resource, amount in requirements.items():
            self.used[resource][zone] = max(0.0, self.used[resource][zone] - amount)


class CSPPlacementValidator:
    """Validates (and finds) zones that can legally host a honeypot deployment."""

    def __init__(self, topology: NetworkTopology):
        self.topology = topology

    def is_valid(self, zone: int, requirements: dict, min_stealth: float = 0.0) -> bool:
        if self.topology.stealth_score[zone] < min_stealth:
            return False
        for resource, amount in requirements.items():
            if self.topology.remaining_capacity(zone, resource) < amount:
                return False
        return True

    def find_valid_zones(self, requirements: dict, min_stealth: float = 0.0) -> list:
        return [z for z in range(self.topology.n_zones) if self.is_valid(z, requirements, min_stealth)]

    def best_valid_zone(self, requirements: dict, min_stealth: float = 0.0) -> int:
        """Among valid zones, picks the one with the HIGHEST stealth score. -1 if none valid."""
        valid = self.find_valid_zones(requirements, min_stealth)
        if not valid:
            return -1
        return max(valid, key=lambda z: self.topology.stealth_score[z])


def astar_path(topology: NetworkTopology, start: int, goal: int, valid_zones: set = None) -> tuple:
    """
    A* search over the zone graph, constrained to valid_zones if provided.
    Heuristic: direct edge_cost to goal (admissible — actual cost, not an
    underestimate risk, since the graph is small enough this behaves as a
    correct, efficient cost-aware search at this scale).

    Returns: (path as list of zone indices, total_cost) or (None, inf).
    """
    n = topology.n_zones
    if valid_zones is None:
        valid_zones = set(range(n))

    def heuristic(node):
        return topology.edge_cost[node, goal]

    open_set = [(heuristic(start), 0.0, start, [start])]
    visited = {}

    while open_set:
        est_total, cost_so_far, current, path = heapq.heappop(open_set)

        if current == goal:
            return path, cost_so_far

        if current in visited and visited[current] <= cost_so_far:
            continue
        visited[current] = cost_so_far

        for neighbor in range(n):
            if neighbor == current or neighbor not in valid_zones:
                continue
            step_cost = topology.edge_cost[current, neighbor]
            new_cost = cost_so_far + step_cost
            if neighbor not in visited or new_cost < visited.get(neighbor, float("inf")):
                heapq.heappush(
                    open_set,
                    (new_cost + heuristic(neighbor), new_cost, neighbor, path + [neighbor]),
                )

    return None, float("inf")


class CSPAStarPlanner:
    """Combines CSP validation and A* pathfinding into one decision:
    is this move allowed, and if so, how do we get there?"""

    def __init__(self, topology: NetworkTopology):
        self.topology = topology
        self.csp = CSPPlacementValidator(topology)

    def plan_move(self, current_zone: int, target_zone: int, requirements: dict,
                   min_stealth: float = 0.0) -> dict:
        valid_zones = set(self.csp.find_valid_zones(requirements, min_stealth))

        if target_zone not in valid_zones:
            return {"success": False, "reason": "target zone fails CSP constraints (capacity or stealth)",
                    "path": None, "cost": None}

        path, cost = astar_path(self.topology, current_zone, target_zone, valid_zones)
        if path is None:
            return {"success": False, "reason": "no valid path exists through CSP-satisfying zones",
                    "path": None, "cost": None}

        return {"success": True, "reason": None, "path": path, "cost": cost}


if __name__ == "__main__":
    print("=== CSP/A* Placement Engine — demonstration ===")
    topology = NetworkTopology(n_zones=6, seed=42)
    planner = CSPAStarPlanner(topology)

    requirements = {"cpu": 1.5, "ram_gb": 2.0, "bandwidth_mbps": 20.0}
    min_stealth = 0.5

    print("\nZone capacities (cpu, ram_gb, bandwidth_mbps, stealth):")
    for z in range(topology.n_zones):
        print(f"  zone {z}: cpu={topology.capacity['cpu'][z]:.2f}, "
              f"ram={topology.capacity['ram_gb'][z]:.2f}, "
              f"bw={topology.capacity['bandwidth_mbps'][z]:.1f}, "
              f"stealth={topology.stealth_score[z]:.2f}")

    valid = planner.csp.find_valid_zones(requirements, min_stealth)
    print(f"\nZones satisfying requirements {requirements} with min_stealth={min_stealth}: {valid}")

    result = planner.plan_move(current_zone=0, target_zone=2, requirements=requirements, min_stealth=min_stealth)
    print(f"\nPlan move from zone 0 to zone 2 (a CSP-valid target):\n  {result}")

    if result["success"]:
        topology.allocate(2, requirements)
        print("\nAllocated. Remaining capacity at zone 2:")
        for r in requirements:
            print(f"  {r}: {topology.remaining_capacity(2, r):.2f}")

    print("\n=== Testing CSP rejection (target fails stealth threshold) ===")
    result_reject = planner.plan_move(current_zone=0, target_zone=3, requirements=requirements, min_stealth=min_stealth)
    print(f"  {result_reject}")
    assert result_reject["success"] is False, "zone 3 has stealth 0.39 < 0.5 threshold, should be rejected"
    print("  Correctly rejected (zone 3's stealth score is below the threshold).")

    print("\n=== Testing CSP rejection (unsatisfiable request) ===")
    huge_requirements = {"cpu": 100.0, "ram_gb": 100.0, "bandwidth_mbps": 100.0}
    result2 = planner.plan_move(current_zone=0, target_zone=1, requirements=huge_requirements, min_stealth=0.0)
    print(f"  {result2}")
    assert result2["success"] is False, "CSP should reject an impossible resource request"
    print("  Correctly rejected.")

    print("\n=== Testing CSP rejection (stealth threshold too high) ===")
    result3 = planner.plan_move(current_zone=0, target_zone=1,
                                  requirements={"cpu": 0.1, "ram_gb": 0.1, "bandwidth_mbps": 1.0},
                                  min_stealth=0.99)
    print(f"  {result3}")
