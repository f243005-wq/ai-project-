"""
Module 3.5: CSP Scheduler.
Assigns conflict-free time slots and campus rooms across project/service groups
(G1..G6) using Backtracking Search with:
- MRV (Minimum Remaining Values)
- DH (Degree Heuristic)
- LCV (Least Constraining Value)
- Forward Checking (FC)
Enforces all constraints from CSP Rules diagram (!=, examiner clash, supervisor clash, < precedence).
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple
from src.exceptions import CSPSolverError


class CSPScheduler:
    """
    Constraint Satisfaction Problem solver for campus slot and room allocation.
    """

    def __init__(self, csp_config_path: str = os.path.join("data", "csp_config.json")):
        """
        Load CSP variables, time slot domains, rooms, and binary/precedence constraints.
        """
        with open(csp_config_path, "r", encoding="utf-8") as file:
            config = json.load(file)

        self.variables: List[str] = config["variables"]
        self.time_slots: List[str] = config["time_slots"]
        self.slot_order: Dict[str, int] = config["slot_order"]
        self.rooms_by_service: Dict[str, str] = config["rooms_by_service"]
        self.constraints: List[Dict[str, str]] = config["constraints"]

        # Build adjacency map for Degree Heuristic (DH)
        self.neighbors: Dict[str, set] = {var: set() for var in self.variables}
        for c in self.constraints:
            v1, v2 = c["var1"], c["var2"]
            self.neighbors[v1].add(v2)
            self.neighbors[v2].add(v1)

        self.backtrack_count = 0
        self.pruned_count = 0

    def _check_constraint(self, var1: str, val1: str, var2: str, val2: str, op: str) -> bool:
        """
        Evaluate whether two assigned time slots satisfy the given binary constraint operator.
        """
        if op == "!=":
            return val1 != val2
        if op == "<":
            return self.slot_order[val1] < self.slot_order[val2]
        raise CSPSolverError(f"Unsupported CSP constraint operator: '{op}'.")

    def _is_consistent(self, var: str, val: str, assignment: Dict[str, str]) -> bool:
        """
        Check if assigning val to var is consistent with all currently assigned variables.
        """
        for c in self.constraints:
            v1, v2, op = c["var1"], c["var2"], c["op"]
            if v1 == var and v2 in assignment:
                if not self._check_constraint(var, val, v2, assignment[v2], op):
                    return False
            elif v2 == var and v1 in assignment:
                if not self._check_constraint(v1, assignment[v1], var, val, op):
                    return False
        return True

    def _select_unassigned_variable(
        self, assignment: Dict[str, str], domains: Dict[str, List[str]]
    ) -> str:
        """
        Select the next unassigned variable using MRV (Minimum Remaining Values)
        with Degree Heuristic (DH) as tie-breaker.
        """
        unassigned = [v for v in self.variables if v not in assignment]
        return min(
            unassigned,
            key=lambda var: (
                len(domains[var]),  # MRV: smallest remaining domain first
                -sum(1 for nbr in self.neighbors[var] if nbr not in assignment),  # DH: highest degree
            ),
        )

    def _order_domain_values(
        self, var: str, assignment: Dict[str, str], domains: Dict[str, List[str]]
    ) -> List[str]:
        """
        Order candidate slot values for var using LCV (Least Constraining Value),
        preferring values that eliminate the fewest options from neighbors' domains.
        """
        def count_ruled_out(candidate_val: str) -> int:
            eliminated = 0
            for c in self.constraints:
                v1, v2, op = c["var1"], c["var2"], c["op"]
                if v1 == var and v2 not in assignment:
                    for nbr_val in domains[v2]:
                        if not self._check_constraint(var, candidate_val, v2, nbr_val, op):
                            eliminated += 1
                elif v2 == var and v1 not in assignment:
                    for nbr_val in domains[v1]:
                        if not self._check_constraint(v1, nbr_val, var, candidate_val, op):
                            eliminated += 1
            return eliminated

        return sorted(domains[var], key=count_ruled_out)

    def _forward_check(
        self, var: str, val: str, assignment: Dict[str, str], domains: Dict[str, List[str]]
    ) -> Optional[Dict[str, List[str]]]:
        """
        Prune inconsistent values from unassigned neighbors' domains after assigning var = val.
        Returns updated domains copy, or None if any domain becomes empty (domain wipeout).
        """
        updated_domains = {v: list(d) for v, d in domains.items()}
        updated_domains[var] = [val]

        for c in self.constraints:
            v1, v2, op = c["var1"], c["var2"], c["op"]
            if v1 == var and v2 not in assignment:
                filtered = [
                    nbr_val for nbr_val in updated_domains[v2]
                    if self._check_constraint(var, val, v2, nbr_val, op)
                ]
                self.pruned_count += len(updated_domains[v2]) - len(filtered)
                if not filtered:
                    return None
                updated_domains[v2] = filtered
            elif v2 == var and v1 not in assignment:
                filtered = [
                    nbr_val for nbr_val in updated_domains[v1]
                    if self._check_constraint(v1, nbr_val, var, val, op)
                ]
                self.pruned_count += len(updated_domains[v1]) - len(filtered)
                if not filtered:
                    return None
                updated_domains[v1] = filtered

        return updated_domains

    def _backtrack(
        self, assignment: Dict[str, str], domains: Dict[str, List[str]]
    ) -> Optional[Dict[str, str]]:
        """
        Recursive backtracking search with MRV, DH, LCV, and Forward Checking.
        """
        if len(assignment) == len(self.variables):
            return assignment

        var = self._select_unassigned_variable(assignment, domains)
        for val in self._order_domain_values(var, assignment, domains):
            if self._is_consistent(var, val, assignment):
                assignment[var] = val
                next_domains = self._forward_check(var, val, assignment, domains)
                if next_domains is not None:
                    result = self._backtrack(assignment, next_domains)
                    if result is not None:
                        return result
                del assignment[var]
                self.backtrack_count += 1

        return None

    def schedule_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compute a conflict-free schedule for all groups G1..G6 and allocate the requested
        target group's time slot and campus room destination.
        """
        self.backtrack_count = 0
        self.pruned_count = 0

        target_group = request.get("target_group", "G1")
        if target_group not in self.variables:
            target_group = "G1"

        preferred_slot = request.get("preferred_slot")
        initial_domains: Dict[str, List[str]] = {v: list(self.time_slots) for v in self.variables}

        if preferred_slot and preferred_slot in self.time_slots:
            initial_domains[target_group] = [preferred_slot]

        solution = self._backtrack({}, initial_domains)
        if solution is None:
            # Relax preferred slot if it caused a conflict and re-solve
            initial_domains = {v: list(self.time_slots) for v in self.variables}
            solution = self._backtrack({}, initial_domains)

        if solution is None:
            return {
                "scheduled": False,
                "reason": "No conflict-free CSP assignment satisfies all group and precedence constraints.",
            }

        service_category = request.get("service_category", "AI_Lab")
        assigned_room = self.rooms_by_service.get(service_category, "AI_Lab")
        assigned_slot = solution[target_group]

        return {
            "scheduled": True,
            "target_group": target_group,
            "assigned_slot": assigned_slot,
            "assigned_room": assigned_room,
            "full_schedule": {grp: solution[grp] for grp in self.variables},
            "heuristics_used": "MRV + Degree Heuristic + LCV + Forward Checking",
            "backtracks": self.backtrack_count,
            "values_pruned": self.pruned_count,
        }