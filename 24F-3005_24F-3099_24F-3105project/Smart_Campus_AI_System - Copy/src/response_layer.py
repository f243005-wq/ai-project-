"""
Module 3.7: Final Response & Integration Layer.
Collects outputs from all modules invoked during a request lifecycle and
formats them into a cohesive, explainable response for the user.
"""

from typing import Any, Dict, List


class FinalResponseBuilder:
    """
    Aggregates modular outputs into a structured dictionary and formatted CLI report.
    """

    def build_response(
        self,
        request: Dict[str, Any],
        pipeline_steps: List[str],
        ann_output: Dict[str, Any] = None,
        logic_output: Dict[str, Any] = None,
        csp_output: Dict[str, Any] = None,
        search_output: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """
        Assemble the unified final decision response across all executed AI modules.
        """
        # Determine overall outcome status
        if logic_output is not None and not logic_output.get("allowed", False):
            overall_status = "REJECTED"
            explanation = (
                f"Request denied by Logic/KB Gatekeeper: {logic_output.get('reason', 'Unauthorized.')}"
            )
        else:
            overall_status = "COMPLETED"
            summary_parts = [f"Request '{request['request_id']}' ({request['request_type']}) processed successfully."]
            if ann_output:
                summary_parts.append(
                    f"Priority assessed as {ann_output['mlp_priority_level']} "
                    f"(Perceptron={ann_output['perceptron_label']})."
                )
            if logic_output:
                summary_parts.append(f"Authorization verified for '{logic_output['query']}'.")
            if csp_output and csp_output.get("scheduled"):
                summary_parts.append(
                    f"Assigned {csp_output['assigned_slot']} in {csp_output['assigned_room']} "
                    f"for group {csp_output['target_group']}."
                )
            if search_output and search_output.get("found"):
                route_str = " -> ".join(search_output["path"])
                summary_parts.append(
                    f"Route via {search_output['algorithm']}: {route_str} "
                    f"(Cost: {search_output['total_cost']})."
                )
            explanation = " ".join(summary_parts)

        return {
            "request_id": request["request_id"],
            "user_id": request["user_id"],
            "role": request["role"],
            "request_type": request["request_type"],
            "overall_status": overall_status,
            "pipeline_executed": pipeline_steps,
            "priority_summary": ann_output,
            "eligibility_result": logic_output,
            "assignment_result": csp_output,
            "route_result": search_output,
            "explanation": explanation,
        }

    def format_cli_report(self, response: Dict[str, Any]) -> str:
        """
        Render the unified final response dictionary as a clean, readable terminal card.
        """
        border = "=" * 78
        sub_border = "-" * 78
        lines = [
            border,
            f" SMART CAMPUS AI DECISION REPORT | ID: {response['request_id']} | STATUS: {response['overall_status']}",
            border,
            f" User           : {response['user_id']} ({response['role']})",
            f" Request Type   : {response['request_type']}",
            f" Pipeline Path  : {' -> '.join(response['pipeline_executed'])}",
            sub_border,
        ]

        if response["priority_summary"]:
            ann = response["priority_summary"]
            lines.extend([
                " [ANN Priority Module]",
                f"   * Binary Perceptron : {ann['perceptron_label']} (net z = {ann['perceptron_net_score']})",
                f"   * Multiclass MLP    : {ann['mlp_priority_level']} (confidence = {ann['mlp_confidence']*100:.1f}%)",
                f"   * Class Probs       : {ann['mlp_probabilities']}",
                sub_border,
            ])

        if response["eligibility_result"]:
            kb = response["eligibility_result"]
            lines.extend([
                " [Logic / Knowledge Base Module]",
                f"   * Query Evaluated   : {kb['query']}",
                f"   * Decision          : {kb['status']}",
                f"   * Reason            : {kb['reason']}",
            ])
            if kb.get("proof_trace"):
                lines.append(f"   * Proof / Facts     : {kb['proof_trace'][-1]}")
            lines.append(sub_border)

        if response["assignment_result"]:
            csp = response["assignment_result"]
            lines.append(" [CSP Scheduler Module]")
            if csp.get("scheduled"):
                lines.extend([
                    f"   * Target Group      : {csp['target_group']}",
                    f"   * Assigned Slot     : {csp['assigned_slot']}",
                    f"   * Assigned Room     : {csp['assigned_room']}",
                    f"   * Heuristics        : {csp['heuristics_used']} (Backtracks: {csp['backtracks']})",
                ])
            else:
                lines.append(f"   * Scheduling Failed : {csp.get('reason')}")
            lines.append(sub_border)

        if response["route_result"]:
            nav = response["route_result"]
            lines.append(" [Search & Navigation Module]")
            if nav.get("found"):
                lines.extend([
                    f"   * Algorithm         : {nav['algorithm']}",
                    f"   * Optimal Path      : {' -> '.join(nav['path'])}",
                    f"   * Total Cost / Hops : {nav['total_cost']} ({nav['hops']} hops, {nav['nodes_expanded']} nodes expanded)",
                ])
            else:
                lines.append("   * Route Result      : No path found between specified nodes.")
            lines.append(sub_border)

        lines.extend([
            f" FINAL EXPLANATION:\n   {response['explanation']}",
            border,
        ])
        return "\n".join(lines)