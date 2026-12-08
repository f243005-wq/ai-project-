"""
Main Interactive CLI Entry Point for the Smart Campus AI Decision Support
and Automation System (AL2002 - Artificial Intelligence Lab).
Provides interactive request submission, built-in scenario execution,
campus search algorithm comparisons, and AI module inspection.
"""

import json
import os
from typing import Any, Dict
from src.exceptions import CampusAIError
from src.router import RequestRouter


def load_sample_requests(filepath: str = os.path.join("data", "sample_requests.json")) -> list:
    """
    Load the predefined sample campus requests from JSON.
    """
    with open(filepath, "r", encoding="utf-8") as file:
        return json.load(file)


def run_builtin_scenarios(router: RequestRouter) -> None:
    """
    Execute all 7 canonical sample requests and display their formatted decision reports.
    """
    samples = load_sample_requests()
    print(f"\nRunning {len(samples)} Canonical Campus Scenarios...\n")
    for req in samples:
        try:
            response = router.process_request(req)
            print(router.response_builder.format_cli_report(response))
            print()
        except CampusAIError as err:
            print(f"[ERROR] Request {req.get('request_id')}: {err.message}\n")


def submit_custom_request(router: RequestRouter) -> None:
    """
    Interactively prompt the user to build and submit a custom campus request
    with full input validation and error recovery.
    """
    print("\n--- Submit Custom Campus Service Request ---")
    print("Valid Roles         : Student, Instructor, Staff")
    print("Known Sample Users  : Ali, Sara, DrKhan, MrAhmed")
    print("Valid Request Types : Navigation_Only, Eligibility_Check, Booking_or_Scheduling,")
    print("                      Urgent_Service_Request, Full_Service_Request")
    print(f"Campus Locations    : {', '.join(router.navigator.locations)}\n")

    try:
        user_id = input("Enter User ID (e.g., Ali): ").strip()
        role = input("Enter Role (Student/Instructor/Staff): ").strip()
        req_type = input("Enter Request Type: ").strip()

        raw_request: Dict[str, Any] = {
            "request_id": "REQ-USER-01",
            "user_id": user_id,
            "role": role,
            "request_type": req_type,
        }

        if req_type.lower() == "navigation_only":
            raw_request["source"] = input("Enter Source Location: ").strip()
            raw_request["destination"] = input("Enter Destination Location: ").strip()
            w_choice = input("Use Weighted Graph? (y/n, default y): ").strip().lower()
            raw_request["weighted"] = w_choice != "n"
            if raw_request["weighted"]:
                h_choice = input("Use A* Heuristic? (y=A*, n=UCS fallback, default y): ").strip().lower()
                raw_request["use_heuristic"] = h_choice != "n"

        elif req_type.lower() == "eligibility_check":
            default_q = f"Eligible({user_id}, AI)"
            q = input(f"Enter FOL Query (default '{default_q}'): ").strip()
            raw_request["query"] = q if q else default_q

        else:
            default_q = f"UsesLab({user_id}, Lab1)"
            q = input(f"Enter Authorization Query (default '{default_q}'): ").strip()
            raw_request["query"] = q if q else default_q
            grp = input("Enter Target Project Group (G1..G6, default G1): ").strip()
            raw_request["target_group"] = grp if grp else "G1"

            if req_type.lower() in {"urgent_service_request", "full_service_request"}:
                raw_request["severity"] = float(input("Enter Severity [0.0 - 1.0] (e.g., 0.85): ").strip() or "0.8")
                raw_request["time_sensitivity"] = float(
                    input("Enter Time Sensitivity [0.0 - 1.0] (e.g., 0.90): ").strip() or "0.8"
                )
                raw_request["crowd_level"] = float(
                    input("Enter Crowd Level [0.0 - 1.0] (e.g., 0.70): ").strip() or "0.6"
                )

            route_ans = input("Need Route Guidance after assignment? (y/n, default y): ").strip().lower()
            raw_request["route_needed"] = route_ans != "n"
            if raw_request["route_needed"]:
                raw_request["source"] = input("Enter Current Campus Location (e.g., Main_Gate): ").strip()

        response = router.process_request(raw_request)
        print("\n" + router.response_builder.format_cli_report(response))

    except ValueError:
        print("\n[INPUT ERROR] Numeric urgency features must be valid floating-point numbers.\n")
    except CampusAIError as err:
        print(f"\n[VALIDATION / SYSTEM ERROR] {err.message}\n")


def run_search_comparison(router: RequestRouter) -> None:
    """
    Compare all operational and demo campus search algorithms (BFS, A*, UCS, DFS,
    DLS, IDS, Bidirectional, Greedy, RBFS) between two campus locations.
    """
    print(f"\nAvailable Campus Locations:\n  {', '.join(router.navigator.locations)}\n")
    try:
        source = input("Enter Source Location (default Main_Gate): ").strip() or "Main_Gate"
        destination = input("Enter Destination Location (default AI_Lab): ").strip() or "AI_Lab"
        results = router.navigator.compare_all_algorithms(source, destination)

        print("\n" + "=" * 92)
        print(f" CAMPUS SEARCH ALGORITHM COMPARISON: {source} -> {destination}")
        print("=" * 92)
        print(f" {'Algorithm':<36} | {'Cost':<6} | {'Hops':<5} | {'Expanded':<8} | {'Path'}")
        print("-" * 92)
        for res in results:
            path_str = " -> ".join(res["path"]) if res["found"] else "Not Found"
            print(
                f" {res['algorithm']:<36} | {str(res.get('total_cost', '-')):<6} | "
                f"{str(res.get('hops', '-')):<5} | {str(res['nodes_expanded']):<8} | {path_str}"
            )
        print("=" * 92 + "\n")
    except CampusAIError as err:
        print(f"\n[NAVIGATION ERROR] {err.message}\n")


def inspect_module_internals(router: RequestRouter) -> None:
    """
    Display trained ANN metrics, entailed FOL Knowledge Base facts, and the full CSP schedule.
    """
    print("\n" + "=" * 78)
    print(" AI MODULE INTERNALS & KNOWLEDGE STATE")
    print("=" * 78)
    print(" 1. ANN Priority Models:")
    print(f"    * Binary Perceptron (7 -> 1) Training Accuracy : {router.ann_module.perceptron_accuracy*100:.1f}%")
    print(f"    * Multiclass MLP (7 -> 4 -> 3 -> 4) Accuracy   : {router.ann_module.mlp_accuracy*100:.1f}%")
    print("-" * 78)
    print(" 2. Logic / Knowledge Base Forward-Chaining Entailments:")
    for step in router.kb_module.derivation_log:
        print(f"    * {step}")
    print("-" * 78)
    print(" 3. CSP Conflict-Free Group Schedule (G1..G6):")
    csp_res = router.csp_module.schedule_request({"target_group": "G1"})
    for grp, slot in csp_res["full_schedule"].items():
        print(f"    * {grp} -> {slot}")
    print("=" * 78 + "\n")


def main() -> None:
    """
    Main application loop displaying the Smart Campus AI Service Desk menu.
    """
    print("Initializing Smart Campus AI Decision Support and Automation System...")
    router = RequestRouter()
    print("System Ready! All modules (Input, Router, ANN, Logic/KB, CSP, Search, Response) loaded.\n")

    while True:
        print("============================================================")
        print("   SMART CAMPUS AI DECISION SUPPORT & AUTOMATION SYSTEM")
        print("============================================================")
        print(" [1] Run All 7 Built-in Canonical Campus Scenarios")
        print(" [2] Submit a Custom Interactive Service Request")
        print(" [3] Compare Campus Search Algorithms (BFS, A*, UCS, etc.)")
        print(" [4] Inspect AI Module Internals (ANN, FOL KB, CSP Schedule)")
        print(" [0] Exit")
        print("============================================================")

        choice = input("Select an option [0-4]: ").strip()
        if choice == "1":
            run_builtin_scenarios(router)
        elif choice == "2":
            submit_custom_request(router)
        elif choice == "3":
            run_search_comparison(router)
        elif choice == "4":
            inspect_module_internals(router)
        elif choice == "0":
            print("Exiting Smart Campus AI System. Goodbye!")
            break
        else:
            print("\n[INVALID OPTION] Please enter a valid menu number between 0 and 4.\n")


if __name__ == "__main__":
    main()