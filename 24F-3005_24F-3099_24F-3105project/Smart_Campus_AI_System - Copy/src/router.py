"""
Module 3.2: Request Router.
Acts as the control-flow brain of the Smart Campus AI platform. Inspects the
preprocessed request's 'request_type' and orchestrates the exact pipeline
specified in the Master AI Diagram.
"""

from typing import Any, Dict, List
from src.ann_priority import ANNPriorityModule
from src.csp_scheduler import CSPScheduler
from src.logic_kb import KnowledgeBaseEngine
from src.preprocessing import InputPreprocessor
from src.response_layer import FinalResponseBuilder
from src.search_navigation import CampusNavigator


class RequestRouter:
    """
    Orchestrates end-to-end request routing across Input, ANN, Logic/KB, CSP, Search, and Response modules.
    """

    def __init__(self):
        """
        Initialize all sub-modules of the Smart Campus AI Decision Support Platform.
        """
        self.preprocessor = InputPreprocessor()
        self.ann_module = ANNPriorityModule(seed=42)
        self.kb_module = KnowledgeBaseEngine()
        self.csp_module = CSPScheduler()
        self.navigator = CampusNavigator()
        self.response_builder = FinalResponseBuilder()

    def process_request(self, raw_request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the full lifecycle for a user request:
        1. Input & Preprocessing
        2. Request Router Pipeline Selection
        3. Execution of relevant AI modules (ANN, Logic/KB, CSP, Search)
        4. Final Response Aggregation
        """
        # Step 1: Input & Preprocessing
        request = self.preprocessor.preprocess(raw_request)
        req_type = request["request_type"]

        pipeline_steps: List[str] = ["Input & Preprocessing", "Request Router"]
        ann_output = None
        logic_output = None
        csp_output = None
        search_output = None

        # Step 2 & 3: Route according to canonical request type
        if req_type == "Navigation_Only":
            pipeline_steps.append("Search & Navigation")
            search_output = self.navigator.find_operational_route(
                source=request["source"],
                destination=request["destination"],
                weighted=request["weighted"],
                use_heuristic=request["use_heuristic"],
            )

        elif req_type == "Eligibility_Check":
            pipeline_steps.append("Logic / KB")
            logic_output = self.kb_module.verify_request(request)

        elif req_type == "Booking_or_Scheduling":
            pipeline_steps.append("Logic / KB")
            logic_output = self.kb_module.verify_request(request)

            if logic_output["allowed"]:
                pipeline_steps.append("CSP Scheduler")
                csp_output = self.csp_module.schedule_request(request)

                if csp_output.get("scheduled") and request.get("route_needed") and request.get("source"):
                    pipeline_steps.append("Search & Navigation")
                    dest = request.get("destination") or csp_output["assigned_room"]
                    search_output = self.navigator.find_operational_route(
                        source=request["source"],
                        destination=dest,
                        weighted=request["weighted"],
                        use_heuristic=request["use_heuristic"],
                    )
            else:
                pipeline_steps.append("Rejected / Explain")

        elif req_type in {"Urgent_Service_Request", "Full_Service_Request"}:
            # ANN Priority runs first to estimate urgency, followed by Logic/KB gatekeeping
            pipeline_steps.append("ANN Priority")
            ann_output = self.ann_module.evaluate_priority(request["ann_features"])

            pipeline_steps.append("Logic / KB")
            logic_output = self.kb_module.verify_request(request)

            if logic_output["allowed"]:
                pipeline_steps.append("CSP Scheduler")
                csp_output = self.csp_module.schedule_request(request)

                if csp_output.get("scheduled") and request.get("route_needed") and request.get("source"):
                    pipeline_steps.append("Search & Navigation")
                    dest = request.get("destination") or csp_output["assigned_room"]
                    search_output = self.navigator.find_operational_route(
                        source=request["source"],
                        destination=dest,
                        weighted=request["weighted"],
                        use_heuristic=request["use_heuristic"],
                    )
            else:
                pipeline_steps.append("Rejected / Explain")

        # Step 4: Aggregate into unified Final Response
        pipeline_steps.append("Final Response")
        return self.response_builder.build_response(
            request=request,
            pipeline_steps=pipeline_steps,
            ann_output=ann_output,
            logic_output=logic_output,
            csp_output=csp_output,
            search_output=search_output,
        )