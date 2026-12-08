"""
Module 3.6: Search & Navigation Module.
Implements campus route planning on both the 13-node Unweighted Graph and the
13-node Weighted Graph with (x, y) coordinates.
- Operational Policy:
  * BFS for unweighted route problems
  * A* for weighted route problems when a heuristic is available
  * UCS (Uniform Cost Search) fallback for weighted problems without heuristic
- Demo / Comparison Algorithms:
  * DFS, DLS (Depth-Limited Search), IDS (Iterative Deepening Search),
    Bidirectional Search, Greedy Best-First Search, and RBFS.
"""

from collections import deque
import heapq
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple
from src.exceptions import InvalidLocationError, NavigationError


class CampusNavigator:
    """
    Graph search engine for smart campus pathfinding and algorithm benchmarking.
    """

    def __init__(self, graph_data_path: str = os.path.join("data", "campus_graphs.json")):
        """
        Load campus locations, (x, y) coordinates, unweighted edges, and weighted edges.
        """
        with open(graph_data_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        self.locations: List[str] = data["locations"]
        self.coordinates: Dict[str, List[float]] = data["coordinates"]

        self.unweighted_adj: Dict[str, List[str]] = {loc: [] for loc in self.locations}
        for u, v in data["unweighted_edges"]:
            self.unweighted_adj[u].append(v)
            self.unweighted_adj[v].append(u)

        self.weighted_adj: Dict[str, List[Tuple[str, float]]] = {loc: [] for loc in self.locations}
        for u, v, w in data["weighted_edges"]:
            self.weighted_adj[u].append((v, float(w)))
            self.weighted_adj[v].append((u, float(w)))

        # Sort adjacency lists for deterministic tie-breaking
        for loc in self.locations:
            self.unweighted_adj[loc].sort()
            self.weighted_adj[loc].sort(key=lambda item: item[0])

    def _validate_endpoints(self, source: str, destination: str) -> None:
        """
        Ensure both source and destination exist in the campus graph.
        """
        if source not in self.unweighted_adj:
            raise InvalidLocationError(f"Invalid source location: '{source}'.")
        if destination not in self.unweighted_adj:
            raise InvalidLocationError(f"Invalid destination location: '{destination}'.")

    def heuristic(self, node: str, goal: str) -> float:
        """
        Compute Euclidean straight-line distance heuristic h(n) from node (x, y) coordinates.
        """
        x1, y1 = self.coordinates[node]
        x2, y2 = self.coordinates[goal]
        return round(math.hypot(x2 - x1, y2 - y1), 4)

    def bfs(self, source: str, destination: str) -> Dict[str, Any]:
        """
        Breadth-First Search (BFS) for shortest hop-count path on the unweighted campus graph.
        """
        self._validate_endpoints(source, destination)
        queue = deque([(source, [source])])
        visited = {source}
        expanded = 0

        while queue:
            current, path = queue.popleft()
            expanded += 1
            if current == destination:
                return {
                    "algorithm": "BFS (Unweighted)",
                    "found": True,
                    "path": path,
                    "hops": len(path) - 1,
                    "total_cost": len(path) - 1,
                    "nodes_expanded": expanded,
                }
            for neighbor in self.unweighted_adj[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))

        return {"algorithm": "BFS (Unweighted)", "found": False, "path": [], "nodes_expanded": expanded}

    def ucs(self, source: str, destination: str) -> Dict[str, Any]:
        """
        Uniform Cost Search (UCS) for minimum-cost weighted route without heuristic.
        """
        self._validate_endpoints(source, destination)
        pq: List[Tuple[float, str, List[str]]] = [(0.0, source, [source])]
        best_cost: Dict[str, float] = {source: 0.0}
        expanded = 0

        while pq:
            cost, current, path = heapq.heappop(pq)
            if cost > best_cost.get(current, float("inf")):
                continue
            expanded += 1
            if current == destination:
                return {
                    "algorithm": "UCS (Weighted Fallback)",
                    "found": True,
                    "path": path,
                    "hops": len(path) - 1,
                    "total_cost": round(cost, 2),
                    "nodes_expanded": expanded,
                }
            for neighbor, weight in self.weighted_adj[current]:
                new_cost = cost + weight
                if new_cost < best_cost.get(neighbor, float("inf")):
                    best_cost[neighbor] = new_cost
                    heapq.heappush(pq, (new_cost, neighbor, path + [neighbor]))

        return {"algorithm": "UCS (Weighted Fallback)", "found": False, "path": [], "nodes_expanded": expanded}

    def a_star(self, source: str, destination: str) -> Dict[str, Any]:
        """
        A* Search on the weighted campus graph using Euclidean heuristic f(n) = g(n) + h(n).
        """
        self._validate_endpoints(source, destination)
        start_h = self.heuristic(source, destination)
        pq: List[Tuple[float, float, str, List[str]]] = [(start_h, 0.0, source, [source])]
        best_g: Dict[str, float] = {source: 0.0}
        expanded = 0

        while pq:
            f_val, g_val, current, path = heapq.heappop(pq)
            if g_val > best_g.get(current, float("inf")):
                continue
            expanded += 1
            if current == destination:
                return {
                    "algorithm": "A* (Weighted + Euclidean Heuristic)",
                    "found": True,
                    "path": path,
                    "hops": len(path) - 1,
                    "total_cost": round(g_val, 2),
                    "nodes_expanded": expanded,
                }
            for neighbor, weight in self.weighted_adj[current]:
                tentative_g = g_val + weight
                if tentative_g < best_g.get(neighbor, float("inf")):
                    best_g[neighbor] = tentative_g
                    f_neighbor = tentative_g + self.heuristic(neighbor, destination)
                    heapq.heappush(pq, (f_neighbor, tentative_g, neighbor, path + [neighbor]))

        return {
            "algorithm": "A* (Weighted + Euclidean Heuristic)",
            "found": False,
            "path": [],
            "nodes_expanded": expanded,
        }

    def dfs(self, source: str, destination: str) -> Dict[str, Any]:
        """
        Depth-First Search (DFS) on the unweighted graph for algorithm comparison.
        """
        self._validate_endpoints(source, destination)
        stack: List[Tuple[str, List[str]]] = [(source, [source])]
        visited = set()
        expanded = 0

        while stack:
            current, path = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            expanded += 1
            if current == destination:
                return {
                    "algorithm": "DFS (Demo)",
                    "found": True,
                    "path": path,
                    "hops": len(path) - 1,
                    "total_cost": len(path) - 1,
                    "nodes_expanded": expanded,
                }
            for neighbor in reversed(self.unweighted_adj[current]):
                if neighbor not in visited:
                    stack.append((neighbor, path + [neighbor]))

        return {"algorithm": "DFS (Demo)", "found": False, "path": [], "nodes_expanded": expanded}

    def dls(self, source: str, destination: str, limit: int = 5) -> Dict[str, Any]:
        """
        Depth-Limited Search (DLS) up to a maximum depth limit.
        """
        self._validate_endpoints(source, destination)
        expanded = 0

        def recursive_dls(node: str, path: List[str], depth: int) -> Optional[List[str]]:
            nonlocal expanded
            expanded += 1
            if node == destination:
                return path
            if depth <= 0:
                return None
            for neighbor in self.unweighted_adj[node]:
                if neighbor not in path:
                    res = recursive_dls(neighbor, path + [neighbor], depth - 1)
                    if res is not None:
                        return res
            return None

        found_path = recursive_dls(source, [source], limit)
        return {
            "algorithm": f"DLS (limit={limit})",
            "found": found_path is not None,
            "path": found_path or [],
            "hops": (len(found_path) - 1) if found_path else 0,
            "total_cost": (len(found_path) - 1) if found_path else 0,
            "nodes_expanded": expanded,
        }

    def ids(self, source: str, destination: str, max_depth: int = 12) -> Dict[str, Any]:
        """
        Iterative Deepening Search (IDS) progressively increasing depth limit from 0 to max_depth.
        """
        self._validate_endpoints(source, destination)
        total_expanded = 0
        for depth in range(max_depth + 1):
            result = self.dls(source, destination, limit=depth)
            total_expanded += result["nodes_expanded"]
            if result["found"]:
                result["algorithm"] = "IDS (Iterative Deepening)"
                result["nodes_expanded"] = total_expanded
                return result
        return {
            "algorithm": "IDS (Iterative Deepening)",
            "found": False,
            "path": [],
            "nodes_expanded": total_expanded,
        }

    def bidirectional_search(self, source: str, destination: str) -> Dict[str, Any]:
        """
        Bidirectional BFS searching simultaneously from source and destination.
        """
        self._validate_endpoints(source, destination)
        if source == destination:
            return {
                "algorithm": "Bidirectional BFS",
                "found": True,
                "path": [source],
                "hops": 0,
                "total_cost": 0,
                "nodes_expanded": 1,
            }

        front_visited: Dict[str, List[str]] = {source: [source]}
        back_visited: Dict[str, List[str]] = {destination: [destination]}
        front_q = deque([source])
        back_q = deque([destination])
        expanded = 0

        while front_q and back_q:
            curr_f = front_q.popleft()
            expanded += 1
            for nbr in self.unweighted_adj[curr_f]:
                if nbr not in front_visited:
                    front_visited[nbr] = front_visited[curr_f] + [nbr]
                    front_q.append(nbr)
                if nbr in back_visited:
                    full_path = front_visited[nbr] + list(reversed(back_visited[nbr][:-1]))
                    return {
                        "algorithm": "Bidirectional BFS",
                        "found": True,
                        "path": full_path,
                        "hops": len(full_path) - 1,
                        "total_cost": len(full_path) - 1,
                        "nodes_expanded": expanded,
                    }

            curr_b = back_q.popleft()
            expanded += 1
            for nbr in self.unweighted_adj[curr_b]:
                if nbr not in back_visited:
                    back_visited[nbr] = back_visited[curr_b] + [nbr]
                    back_q.append(nbr)
                if nbr in front_visited:
                    full_path = front_visited[nbr] + list(reversed(back_visited[nbr][:-1]))
                    return {
                        "algorithm": "Bidirectional BFS",
                        "found": True,
                        "path": full_path,
                        "hops": len(full_path) - 1,
                        "total_cost": len(full_path) - 1,
                        "nodes_expanded": expanded,
                    }

        return {"algorithm": "Bidirectional BFS", "found": False, "path": [], "nodes_expanded": expanded}

    def greedy_best_first(self, source: str, destination: str) -> Dict[str, Any]:
        """
        Greedy Best-First Search expanding nodes solely by lowest heuristic h(n).
        """
        self._validate_endpoints(source, destination)
        pq: List[Tuple[float, float, str, List[str]]] = [
            (self.heuristic(source, destination), 0.0, source, [source])
        ]
        visited = set()
        expanded = 0

        while pq:
            _, g_cost, current, path = heapq.heappop(pq)
            if current in visited:
                continue
            visited.add(current)
            expanded += 1
            if current == destination:
                return {
                    "algorithm": "Greedy Best-First (Demo)",
                    "found": True,
                    "path": path,
                    "hops": len(path) - 1,
                    "total_cost": round(g_cost, 2),
                    "nodes_expanded": expanded,
                }
            for neighbor, weight in self.weighted_adj[current]:
                if neighbor not in visited:
                    heapq.heappush(
                        pq,
                        (self.heuristic(neighbor, destination), g_cost + weight, neighbor, path + [neighbor]),
                    )

        return {"algorithm": "Greedy Best-First (Demo)", "found": False, "path": [], "nodes_expanded": expanded}

    def rbfs(self, source: str, destination: str) -> Dict[str, Any]:
        """
        Recursive Best-First Search (RBFS) with linear memory f-limit backtracking.
        """
        self._validate_endpoints(source, destination)
        expanded = 0

        def rbfs_helper(
            node: str, g_val: float, f_val: float, f_limit: float, path: List[str]
        ) -> Tuple[Optional[Tuple[List[str], float]], float]:
            nonlocal expanded
            expanded += 1
            if node == destination:
                return (path, g_val), f_val

            successors = []
            for nbr, weight in self.weighted_adj[node]:
                if nbr not in path:
                    nbr_g = g_val + weight
                    nbr_f = max(nbr_g + self.heuristic(nbr, destination), f_val)
                    successors.append([nbr_f, nbr_g, nbr])

            if not successors:
                return None, float("inf")

            while True:
                successors.sort(key=lambda item: item[0])
                best = successors[0]
                if best[0] > f_limit:
                    return None, best[0]
                alternative = successors[1][0] if len(successors) > 1 else float("inf")
                result, best[0] = rbfs_helper(
                    best[2], best[1], best[0], min(f_limit, alternative), path + [best[2]]
                )
                if result is not None:
                    return result, best[0]

        sol, _ = rbfs_helper(
            source, 0.0, self.heuristic(source, destination), float("inf"), [source]
        )
        if sol is not None:
            found_path, total_g = sol
            return {
                "algorithm": "RBFS (Demo)",
                "found": True,
                "path": found_path,
                "hops": len(found_path) - 1,
                "total_cost": round(total_g, 2),
                "nodes_expanded": expanded,
            }
        return {"algorithm": "RBFS (Demo)", "found": False, "path": [], "nodes_expanded": expanded}

    def find_operational_route(
        self, source: str, destination: str, weighted: bool = True, use_heuristic: bool = True
    ) -> Dict[str, Any]:
        """
        Execute the official project navigation policy:
        - BFS if unweighted
        - A* if weighted and heuristic available
        - UCS fallback if weighted without heuristic
        """
        if not source or not destination:
            raise NavigationError("Both 'source' and 'destination' are required for route planning.")
        if not weighted:
            return self.bfs(source, destination)
        if use_heuristic:
            return self.a_star(source, destination)
        return self.ucs(source, destination)

    def compare_all_algorithms(self, source: str, destination: str) -> List[Dict[str, Any]]:
        """
        Run all operational and comparison search algorithms between source and destination.
        """
        return [
            self.bfs(source, destination),
            self.a_star(source, destination),
            self.ucs(source, destination),
            self.dfs(source, destination),
            self.dls(source, destination, limit=5),
            self.ids(source, destination),
            self.bidirectional_search(source, destination),
            self.greedy_best_first(source, destination),
            self.rbfs(source, destination),
        ]