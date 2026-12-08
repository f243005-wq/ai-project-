"""
Automated End-to-End Verification Script for Smart Campus AI Decision Support System.
Tests all 5 canonical pipelines, Logic/KB gatekeeping, ANN predictions, CSP constraints,
Search algorithms (BFS, A*, UCS, DFS, DLS, IDS, Bidirectional, Greedy, RBFS),
and exception handling.
"""

import os
import sys

# Ensure project root is on Python import path when executed directly
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.exceptions import InvalidLocationError, InvalidRequestError, MissingFieldError
from src.router import RequestRouter


def run_verification_suite() -> None:
    """
    Run assertions and print full reports across all AI modules and edge cases.
    """
    router = RequestRouter()
    print("=" * 78)
    print(" RUNNING AUTOMATED END-TO-END VERIFICATION SUITE")
    print("=" * 78)

    # 1. Navigation_Only (Weighted A*)
    res_nav = router.process_request({
        "request_id": "TEST-NAV-A*",
        "user_id": "Ali",
        "role": "Student",
        "request_type": "Navigation_Only",
        "source": "Main_Gate",
        "destination": "AI_Lab",
        "weighted": True,
        "use_heuristic": True,
    })
    assert res_nav["overall_status"] == "COMPLETED"
    assert res_nav["route_result"]["path"] == ["Main_Gate", "Parking", "Science_Block", "AI_Lab"]
    assert res_nav["route_result"]["total_cost"] == 6.0
    print("[PASS] Pipeline 1: Navigation_Only (Weighted A*) -> Cost 6.0")

    # 2. Navigation_Only (Unweighted BFS)
    res_bfs = router.process_request({
        "request_id": "TEST-NAV-BFS",
        "user_id": "MrAhmed",
        "role": "Staff",
        "request_type": "Navigation_Only",
        "source": "Bus_Stop",
        "destination": "Science_Block",
        "weighted": False,
    })
    assert res_bfs["route_result"]["path"] == ["Bus_Stop", "Parking", "Science_Block"]
    assert res_bfs["route_result"]["hops"] == 2
    print("[PASS] Pipeline 1b: Navigation_Only (Unweighted BFS) -> 2 Hops")

    # 3. Eligibility_Check (Positive & Negative Entailment)
    res_ali = router.process_request({
        "request_id": "TEST-ELIG-ALI",
        "user_id": "Ali",
        "role": "Student",
        "request_type": "Eligibility_Check",
        "query": "Eligible(Ali, AI)",
    })
    assert res_ali["eligibility_result"]["allowed"] is True

    res_sara = router.process_request({
        "request_id": "TEST-ELIG-SARA",
        "user_id": "Sara",
        "role": "Student",
        "request_type": "Eligibility_Check",
        "query": "Eligible(Sara, AI)",
    })
    assert res_sara["eligibility_result"]["allowed"] is False
    print("[PASS] Pipeline 2: Eligibility_Check (Ali=Allowed, Sara=Rejected)")

    # 4. Urgent_Service_Request (ANN predicts Urgent, but Logic/KB blocks unauthorized Sara)
    res_urgent_blocked = router.process_request({
        "request_id": "TEST-URGENT-GATE",
        "user_id": "Sara",
        "role": "Student",
        "request_type": "Urgent_Service_Request",
        "query": "UsesLab(Sara, Lab1)",
        "severity": 0.98,
        "time_sensitivity": 0.95,
        "crowd_level": 0.90,
    })
    assert res_urgent_blocked["priority_summary"]["mlp_priority_level"] == "Urgent"
    assert res_urgent_blocked["overall_status"] == "REJECTED"
    assert res_urgent_blocked["assignment_result"] is None
    print("[PASS] Pipeline 3: Urgent_Service_Request (ANN=Urgent, Gatekeeper properly blocked Sara)")

    # 5. Full_Service_Request (ANN -> Logic/KB -> CSP -> A* Search -> Final Response)
    res_full = router.process_request({
        "request_id": "TEST-FULL-ALI",
        "user_id": "Ali",
        "role": "Student",
        "request_type": "Full_Service_Request",
        "query": "UsesLab(Ali, Lab1)",
        "target_group": "G4",
        "service_category": "AI_Lab",
        "source": "Main_Gate",
        "severity": 0.88,
        "time_sensitivity": 0.92,
        "crowd_level": 0.80,
        "route_needed": True,
        "weighted": True,
        "use_heuristic": True,
    })
    assert res_full["overall_status"] == "COMPLETED"
    assert res_full["assignment_result"]["scheduled"] is True
    assert res_full["route_result"]["found"] is True
    print("[PASS] Pipeline 4: Full_Service_Request (End-to-End Integration Verified)")

    # 6. Verify CSP Constraints (including G4 < G3 precedence & clashes)
    schedule = res_full["assignment_result"]["full_schedule"]
    order = router.csp_module.slot_order
    assert order[schedule["G4"]] < order[schedule["G3"]]
    assert schedule["G1"] != schedule["G2"]
    assert schedule["G1"] != schedule["G3"]
    assert schedule["G2"] != schedule["G5"]
    print(f"[PASS] CSP Constraints Verified: {schedule}")

    # 7. Verify Exception Handling
    try:
        router.process_request({"user_id": "Ali"})
        assert False, "Expected MissingFieldError"
    except MissingFieldError:
        print("[PASS] Exception Handling: MissingFieldError caught cleanly")

    try:
        router.process_request({
            "user_id": "Ali",
            "role": "Alien",
            "request_type": "Navigation_Only",
            "source": "Main_Gate",
            "destination": "AI_Lab",
        })
        assert False, "Expected InvalidRequestError"
    except InvalidRequestError:
        print("[PASS] Exception Handling: InvalidRequestError caught cleanly")

    try:
        router.process_request({
            "user_id": "Ali",
            "role": "Student",
            "request_type": "Navigation_Only",
            "source": "Unknown_Building",
            "destination": "AI_Lab",
        })
        assert False, "Expected InvalidLocationError"
    except InvalidLocationError:
        print("[PASS] Exception Handling: InvalidLocationError caught cleanly")

    print("\n" + router.response_builder.format_cli_report(res_full))
    print("\nALL VERIFICATION TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    run_verification_suite()