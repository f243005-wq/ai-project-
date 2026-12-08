"""
Zero-Dependency Python HTTP Server & REST API Bridge for the Smart Campus AI
Decision Support and Automation System.
Serves the Web UI (web/index.html) and routes all UI requests directly through
the Python backend modules in src/ (InputPreprocessor, RequestRouter,
ANNPriorityModule, KnowledgeBaseEngine, CSPScheduler, CampusNavigator,
and FinalResponseBuilder).
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from typing import Any, Dict
from src.exceptions import CampusAIError
from src.logic_kb import KnowledgeBaseEngine
from src.router import RequestRouter

HOST = "127.0.0.1"
PORT = 8000
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Initialize the unified Python Smart Campus AI Router once at startup
campus_router = RequestRouter()


def serialize_kb_state() -> Dict[str, Any]:
    """
    Serialize the current Python KnowledgeBaseEngine state (rules, entailed facts,
    and structured derivation log) for the Web UI.
    """
    structured_log = []
    for entry in campus_router.kb_module.derivation_log:
        if entry.startswith("FACT: "):
            fact_text = entry.replace("FACT: ", "", 1)
            structured_log.append({
                "type": "FACT",
                "ruleId": "BASE",
                "text": fact_text,
            })
        elif entry.startswith("RULE "):
            header, body = entry.split(": ", 1)
            rule_id = header.replace("RULE ", "", 1).strip()
            structured_log.append({
                "type": "DERIVED",
                "ruleId": rule_id,
                "text": body.replace(" => ", "  ⇒  "),
            })

    return {
        "rules": campus_router.kb_module.rules,
        "entailed_facts": sorted(list(campus_router.kb_module.entailed_facts)),
        "derivation_log": structured_log,
    }


def build_bootstrap_payload() -> Dict[str, Any]:
    """
    Dynamically export all UI schema metadata, graph topology, KB rules/facts,
    CSP variables/slots/constraints, ANN feature definitions, and sample presets
    directly from the Python backend modules and data files.
    """
    nav = campus_router.navigator
    csp = campus_router.csp_module

    # Reconstruct deduplicated unweighted and weighted edge lists from navigator adjacency maps
    seen_unweighted = set()
    unweighted_edges = []
    for u, neighbors in getattr(nav, "unweighted_adj", {}).items():
        for v in neighbors:
            edge_key = tuple(sorted((u, v)))
            if edge_key not in seen_unweighted:
                seen_unweighted.add(edge_key)
                unweighted_edges.append([edge_key[0], edge_key[1]])

    seen_weighted = set()
    weighted_edges = []
    for u, neighbors in getattr(nav, "weighted_adj", {}).items():
        for item in neighbors:
            v = item["node"] if isinstance(item, dict) else item[0]
            w = item["weight"] if isinstance(item, dict) else item[1]
            edge_key = tuple(sorted((u, v)))
            if edge_key not in seen_weighted:
                seen_weighted.add(edge_key)
                weighted_edges.append([edge_key[0], edge_key[1], w])

    # Load canonical sample requests from data/sample_requests.json if present
    sample_path = os.path.join(BASE_DIR, "data", "sample_requests.json")
    if os.path.isfile(sample_path):
        with open(sample_path, "r", encoding="utf-8") as f:
            raw_samples = json.load(f)
            sample_requests = raw_samples.get("requests", raw_samples) if isinstance(raw_samples, dict) else raw_samples
    else:
        sample_requests = [
            {
                "request_id": "REQ-101",
                "badge": "Navigation (A*)",
                "user_id": "Ali",
                "role": "Student",
                "request_type": "Navigation_Only",
                "source": "Bus_Stop",
                "destination": "AI_Lab",
                "weighted": True,
                "use_heuristic": True,
            },
            {
                "request_id": "REQ-102",
                "badge": "Eligibility (Pass)",
                "user_id": "Ali",
                "role": "Student",
                "request_type": "Eligibility_Check",
                "query": "Eligible(Ali, AI)",
            },
            {
                "request_id": "REQ-103",
                "badge": "Eligibility (Block)",
                "user_id": "Sara",
                "role": "Student",
                "request_type": "Eligibility_Check",
                "query": "Eligible(Sara, AI)",
            },
            {
                "request_id": "REQ-104",
                "badge": "Booking + CSP + Route",
                "user_id": "DrKhan",
                "role": "Instructor",
                "request_type": "Booking_or_Scheduling",
                "query": "UsesLab(DrKhan, Lab1)",
                "target_group": "G3",
                "service_category": "AI_Lab",
                "route_needed": True,
                "source": "Admin_Block",
                "weighted": True,
                "use_heuristic": True,
            },
            {
                "request_id": "REQ-105",
                "badge": "Urgent (Gatekeeper)",
                "user_id": "Sara",
                "role": "Student",
                "request_type": "Urgent_Service_Request",
                "query": "UsesLab(Sara, Lab1)",
                "target_group": "G1",
                "service_category": "AI_Lab",
                "source": "Hostel",
                "severity": 0.95,
                "time_sensitivity": 0.95,
                "crowd_level": 0.85,
                "route_needed": True,
                "weighted": True,
                "use_heuristic": True,
            },
            {
                "request_id": "REQ-106",
                "badge": "Full Service (All AI)",
                "user_id": "Ali",
                "role": "Student",
                "request_type": "Full_Service_Request",
                "query": "UsesLab(Ali, Lab1)",
                "target_group": "G4",
                "service_category": "AI_Lab",
                "source": "Main_Gate",
                "severity": 0.85,
                "time_sensitivity": 0.90,
                "crowd_level": 0.75,
                "route_needed": True,
                "weighted": True,
                "use_heuristic": True,
            },
            {
                "request_id": "REQ-107",
                "badge": "Navigation (BFS)",
                "user_id": "MrAhmed",
                "role": "Staff",
                "request_type": "Navigation_Only",
                "source": "Main_Gate",
                "destination": "Seminar_Room",
                "weighted": False,
                "use_heuristic": False,
            },
        ]

    return {
        "ok": True,
        "meta": {
            "title": "CampusOne · Smart University Service Portal",
            "subtitle": "Everyday Campus Navigation, Lab Access, Room Booking & Priority Helpdesk",
            "perceptron_accuracy": campus_router.ann_module.perceptron_accuracy,
            "mlp_accuracy": campus_router.ann_module.mlp_accuracy,
        },
        "known_profiles": [
            {"user_id": "Ali", "display_name": "Ali", "role": "Student", "tag": "CS Student · AI Enrolled"},
            {"user_id": "Sara", "display_name": "Sara", "role": "Student", "tag": "Student · Missing Prereq"},
            {"user_id": "DrKhan", "display_name": "Dr. Khan", "role": "Instructor", "tag": "AI Course Faculty"},
            {"user_id": "MrAhmed", "display_name": "Mr. Ahmed", "role": "Staff", "tag": "Campus Admin Staff"},
        ],
        "friendly_services": [
            {
                "request_type": "Full_Service_Request",
                "icon": "✨",
                "title": "All-in-One Campus Pass",
                "subtitle": "Priority check + Lab booking + Walking route",
            },
            {
                "request_type": "Navigation_Only",
                "icon": "🧭",
                "title": "Find Directions",
                "subtitle": "Fastest walking path between buildings",
            },
            {
                "request_type": "Eligibility_Check",
                "icon": "🎓",
                "title": "Check Course / Lab Access",
                "subtitle": "Verify prerequisites & lab permissions",
            },
            {
                "request_type": "Booking_or_Scheduling",
                "icon": "📅",
                "title": "Book a Lab or Room",
                "subtitle": "Reserve a conflict-free group time slot",
            },
            {
                "request_type": "Urgent_Service_Request",
                "icon": "🚨",
                "title": "Urgent Help / Priority",
                "subtitle": "Fast-track urgent support or lab access",
            },
        ],
        "goal_templates": [
            {"id": "use_ai_lab", "label": "Access & Use AI Lab (Lab 1)", "template": "UsesLab({user}, Lab1)"},
            {"id": "eligible_ai", "label": "Check AI Course Eligibility", "template": "Eligible({user}, AI)"},
            {"id": "schedule_ai", "label": "Book AI Group Session", "template": "CanSchedule({user}, AI_Session)"},
            {"id": "schedule_facility", "label": "Reserve General Campus Facility", "template": "CanSchedule({user}, Campus_Facility)"},
        ],
        "roles": ["Student", "Instructor", "Staff"],
        "request_types": [
            "Full_Service_Request",
            "Navigation_Only",
            "Eligibility_Check",
            "Booking_or_Scheduling",
            "Urgent_Service_Request",
        ],
        "search_algorithms": [
            {"value": "A*", "label": "A* Search (Weighted + Euclidean Heuristic)"},
            {"value": "BFS", "label": "BFS (Unweighted Shortest Hops)"},
            {"value": "UCS", "label": "UCS (Weighted Uniform Cost Fallback)"},
            {"value": "DFS", "label": "DFS (Depth-First Search Demo)"},
            {"value": "DLS", "label": "DLS (Depth-Limited Search, limit=5)"},
            {"value": "IDS", "label": "IDS (Iterative Deepening Search)"},
            {"value": "Bidirectional", "label": "Bidirectional BFS"},
            {"value": "Greedy", "label": "Greedy Best-First Search"},
            {"value": "RBFS", "label": "RBFS (Recursive Best-First Search)"},
        ],
        "campus": {
            "locations": list(getattr(nav, "locations", [])),
            "coordinates": dict(getattr(nav, "coordinates", {})),
            "unweighted_edges": unweighted_edges,
            "weighted_edges": weighted_edges,
        },
        "csp": {
            "variables": list(getattr(csp, "variables", [])),
            "time_slots": list(getattr(csp, "time_slots", [])),
            "slot_order": dict(getattr(csp, "slot_order", {})),
            "rooms_by_service": dict(getattr(csp, "rooms_by_service", {})),
            "constraints": list(getattr(csp, "constraints", [])),
        },
        "ann_features": [
            {"id": "x1", "label": "x1: Role (0.35 Student, 0.75 Inst, 1.0 Staff)", "default": 0.75},
            {"id": "x2", "label": "x2: RequestType (0.10 Nav → 1.00 Urgent)", "default": 0.80},
            {"id": "x3", "label": "x3: Severity", "default": 0.85},
            {"id": "x4", "label": "x4: TimeSensitivity", "default": 0.90},
            {"id": "x5", "label": "x5: CrowdLevel", "default": 0.75},
            {"id": "x6", "label": "x6: Normalized Distance", "default": 0.65},
            {"id": "x7", "label": "x7: Eligibility Hint (0 or 1)", "default": 1.00},
        ],
        "kb": serialize_kb_state(),
        "default_kb_query": "Eligible(Sara, AI)",
        "default_preset_id": "REQ-106",
        "sample_requests": sample_requests,
    }


class SmartCampusHTTPHandler(BaseHTTPRequestHandler):
    """
    HTTP Request Handler serving the frontend HTML and JSON API endpoints
    backed by the Python AI modules.
    """

    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
        """
        Serialize a Python dictionary as UTF-8 JSON and send the HTTP response.
        """
        raw_bytes = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw_bytes)))
        self.end_headers()
        self.wfile.write(raw_bytes)

    def _read_json_body(self) -> Dict[str, Any]:
        """
        Read and parse a JSON request body from an incoming POST request.
        """
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            return {}
        raw_body = self.rfile.read(content_length).decode("utf-8")
        return json.loads(raw_body)

    def _serve_index_html(self) -> None:
        """
        Serve web/index.html (or root index.html fallback) to the browser.
        """
        candidate_paths = [
            os.path.join(BASE_DIR, "web", "index.html"),
            os.path.join(BASE_DIR, "index.html"),
        ]
        html_path = next((p for p in candidate_paths if os.path.isfile(p)), None)
        if not html_path:
            self._send_json(404, {"error": "UI file 'web/index.html' not found."})
            return

        with open(html_path, "rb") as file:
            html_bytes = file.read()

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html_bytes)))
        self.end_headers()
        self.wfile.write(html_bytes)

    def do_GET(self) -> None:
        """
        Handle GET requests for the Web UI, backend health check, and KB state.
        """
        if self.path in {"/", "/index.html"}:
            self._serve_index_html()
        elif self.path == "/api/health":
            self._send_json(200, {
                "status": "ok",
                "backend": "Python RequestRouter (src/*)",
                "perceptron_accuracy": campus_router.ann_module.perceptron_accuracy,
                "mlp_accuracy": campus_router.ann_module.mlp_accuracy,
            })
        elif self.path == "/api/bootstrap":
            self._send_json(200, build_bootstrap_payload())
        elif self.path == "/api/kb/state":
            self._send_json(200, serialize_kb_state())
        else:
            self._send_json(404, {"error": f"Unknown GET endpoint: {self.path}"})

    def do_POST(self) -> None:
        """
        Handle POST API requests and delegate execution to the Python AI modules.
        """
        try:
            body = self._read_json_body()

            if self.path == "/api/process":
                # Execute full end-to-end RequestRouter pipeline in Python
                py_result = campus_router.process_request(body)
                self._send_json(200, {"ok": True, "result": py_result})

            elif self.path == "/api/search":
                # Execute operational/comparison search algorithms in Python
                source = body.get("source", "Main_Gate")
                destination = body.get("destination", "AI_Lab")
                algo = body.get("algorithm", "A*")

                algo_dispatch = {
                    "A*": lambda: campus_router.navigator.a_star(source, destination),
                    "BFS": lambda: campus_router.navigator.bfs(source, destination),
                    "UCS": lambda: campus_router.navigator.ucs(source, destination),
                    "DFS": lambda: campus_router.navigator.dfs(source, destination),
                    "DLS": lambda: campus_router.navigator.dls(source, destination, limit=5),
                    "IDS": lambda: campus_router.navigator.ids(source, destination),
                    "Bidirectional": lambda: campus_router.navigator.bidirectional_search(source, destination),
                    "Greedy": lambda: campus_router.navigator.greedy_best_first(source, destination),
                    "RBFS": lambda: campus_router.navigator.rbfs(source, destination),
                }
                selected = algo_dispatch.get(algo, algo_dispatch["A*"])()
                comparisons = campus_router.navigator.compare_all_algorithms(source, destination)
                self._send_json(200, {
                    "ok": True,
                    "selected": selected,
                    "comparisons": comparisons,
                })

            elif self.path == "/api/kb/add":
                # Assert a new ground fact into Python KnowledgeBaseEngine
                fact_str = str(body.get("fact", "")).strip()
                campus_router.kb_module.add_fact(fact_str)
                self._send_json(200, {"ok": True, "kb": serialize_kb_state()})

            elif self.path == "/api/kb/query":
                # Evaluate direct FOL entailment query against Python KnowledgeBaseEngine
                raw_query = str(body.get("query", "")).strip()
                norm_query = campus_router.kb_module.normalize_atom(raw_query)
                entailed = norm_query in campus_router.kb_module.entailed_facts
                self._send_json(200, {
                    "ok": True,
                    "query": norm_query,
                    "entailed": entailed,
                })

            elif self.path == "/api/kb/reset":
                # Reset Python KnowledgeBaseEngine to initial facts
                campus_router.kb_module = KnowledgeBaseEngine()
                self._send_json(200, {"ok": True, "kb": serialize_kb_state()})

            elif self.path == "/api/csp/solve":
                # Solve CSP schedule in Python CSPScheduler
                csp_res = campus_router.csp_module.schedule_request(body)
                self._send_json(200, {"ok": True, "csp": csp_res})

            elif self.path == "/api/ann/predict":
                # Run Binary Perceptron & 7-4-3-4 MLP in Python ANNPriorityModule
                features = [float(x) for x in body.get("features", [])]
                ann_res = campus_router.ann_module.evaluate_priority(features)
                self._send_json(200, {"ok": True, "ann": ann_res})

            else:
                self._send_json(404, {"ok": False, "error": f"Unknown POST endpoint: {self.path}"})

        except CampusAIError as ai_err:
            self._send_json(400, {"ok": False, "error": ai_err.message})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": str(exc)})

    def log_message(self, format_str: str, *args: Any) -> None:
        """
        Format concise server access logs in the terminal.
        """
        print(f"[WEB-API] {self.address_string()} - {format_str % args}")


def run_server() -> None:
    """
    Start the Smart Campus AI Web Application server on http://127.0.0.1:8000.
    """
    server = ThreadingHTTPServer((HOST, PORT), SmartCampusHTTPHandler)
    print("=" * 72)
    print(" SMART CAMPUS AI DECISION SUPPORT SYSTEM - FULL-STACK WEB SERVER")
    print("=" * 72)
    print(f" * Python Backend Modules : Loaded (src/router.py, ANN, KB, CSP, Search)")
    print(f" * Web UI Dashboard URL   : http://{HOST}:{PORT}")
    print(" * Press Ctrl+C to stop the server.")
    print("=" * 72)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Smart Campus AI Web Server...")
        server.server_close()


if __name__ == "__main__":
    run_server()