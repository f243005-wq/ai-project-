"""
Module 3.1: Input & Preprocessing.
Validates incoming structured user requests, normalizes field values,
constructs the standardized RequestObject, and prepares the fixed-order
7-feature input vector [x1..x7] required by the ANN Priority Module.
"""

import json
import math
import os
from typing import Any, Dict, List
from src.exceptions import InvalidLocationError, InvalidRequestError, MissingFieldError


VALID_ROLES = {"Student", "Instructor", "Staff"}

CANONICAL_REQUEST_TYPES = {
    "Navigation_Only",
    "Eligibility_Check",
    "Booking_or_Scheduling",
    "Urgent_Service_Request",
    "Full_Service_Request",
}

ROLE_ENCODING = {
    "Student": 0.35,
    "Instructor": 0.75,
    "Staff": 1.00,
}

REQUEST_TYPE_ENCODING = {
    "Navigation_Only": 0.10,
    "Eligibility_Check": 0.25,
    "Booking_or_Scheduling": 0.55,
    "Full_Service_Request": 0.80,
    "Urgent_Service_Request": 1.00,
}


class InputPreprocessor:
    """
    Cleans, validates, and standardizes user requests before routing.
    """

    def __init__(self, graph_data_path: str = os.path.join("data", "campus_graphs.json")):
        """
        Load valid campus locations and node coordinates for distance normalization.
        """
        with open(graph_data_path, "r", encoding="utf-8") as file:
            graph_data = json.load(file)
        self.valid_locations = set(graph_data["locations"])
        self.coordinates: Dict[str, List[float]] = graph_data["coordinates"]
        self.max_campus_distance = 12.0  # Normalization ceiling across campus grid

    def _normalize_location(self, raw_location: Any, field_name: str) -> str:
        """
        Normalize and verify that a location string matches a valid campus node.
        """
        if not isinstance(raw_location, str) or not raw_location.strip():
            raise MissingFieldError(f"Field '{field_name}' must be a non-empty location string.")

        cleaned = raw_location.strip().replace(" ", "_")
        for loc in self.valid_locations:
            if loc.lower() == cleaned.lower():
                return loc

        raise InvalidLocationError(
            f"Unknown campus location '{raw_location}' in '{field_name}'. "
            f"Valid locations: {sorted(self.valid_locations)}"
        )

    def _normalize_unit_float(self, value: Any, field_name: str, default: float = 0.5) -> float:
        """
        Validate and clamp a numeric feature into the normalized range [0.0, 1.0].
        """
        if value is None:
            return default
        try:
            num = float(value)
        except (TypeError, ValueError) as exc:
            raise InvalidRequestError(
                f"Field '{field_name}' must be numeric in [0.0, 1.0], got '{value}'."
            ) from exc

        if math.isnan(num) or math.isinf(num):
            raise InvalidRequestError(f"Field '{field_name}' cannot be NaN or Inf.")
        return max(0.0, min(1.0, num))

    def _compute_normalized_distance(self, source: str, destination: str) -> float:
        """
        Compute normalized Euclidean distance in [0.0, 1.0] between two campus nodes.
        """
        if source in self.coordinates and destination in self.coordinates:
            x1, y1 = self.coordinates[source]
            x2, y2 = self.coordinates[destination]
            dist = math.hypot(x2 - x1, y2 - y1)
            return min(1.0, round(dist / self.max_campus_distance, 4))
        return 0.5

    def preprocess(self, raw_request: Dict[str, Any], initial_eligibility_hint: float = 1.0) -> Dict[str, Any]:
        """
        Validate all required fields, normalize values, and build the standardized
        RequestObject along with the fixed-order 7-element ANN feature vector:
        [x1: Role, x2: RequestType, x3: Severity, x4: TimeSensitivity,
         x5: CrowdLevel, x6: Distance, x7: Eligibility].
        """
        if not isinstance(raw_request, dict):
            raise InvalidRequestError("Request payload must be a JSON/dictionary object.")

        # 1. Validate User ID
        user_id = str(raw_request.get("user_id", "")).strip()
        if not user_id:
            raise MissingFieldError("Missing required field: 'user_id'.")

        # 2. Validate and normalize Role
        raw_role = str(raw_request.get("role", "")).strip()
        if not raw_role:
            raise MissingFieldError("Missing required field: 'role'.")
        matched_role = next((r for r in VALID_ROLES if r.lower() == raw_role.lower()), None)
        if not matched_role:
            raise InvalidRequestError(
                f"Invalid role '{raw_role}'. Allowed roles: {sorted(VALID_ROLES)}."
            )

        # 3. Validate and normalize Request Type
        raw_type = str(raw_request.get("request_type", "")).strip()
        if not raw_type:
            raise MissingFieldError("Missing required field: 'request_type'.")
        matched_type = next(
            (t for t in CANONICAL_REQUEST_TYPES if t.lower() == raw_type.lower()),
            None,
        )
        if not matched_type:
            raise InvalidRequestError(
                f"Invalid request_type '{raw_type}'. Canonical types: {sorted(CANONICAL_REQUEST_TYPES)}."
            )

        # 4. Pipeline-specific field validation
        source = None
        destination = None
        if matched_type == "Navigation_Only":
            source = self._normalize_location(raw_request.get("source"), "source")
            destination = self._normalize_location(raw_request.get("destination"), "destination")
        else:
            if raw_request.get("source"):
                source = self._normalize_location(raw_request.get("source"), "source")
            if raw_request.get("destination"):
                destination = self._normalize_location(raw_request.get("destination"), "destination")

        query = str(raw_request.get("query", "")).strip()
        if matched_type in {"Eligibility_Check", "Booking_or_Scheduling", "Urgent_Service_Request", "Full_Service_Request"}:
            if not query:
                # Construct a sensible default FOL query from role/service if omitted
                service_cat = str(raw_request.get("service_category", "AI_Lab")).strip()
                if service_cat in {"AI_Lab", "Lab1"}:
                    query = f"UsesLab({user_id}, Lab1)"
                elif matched_type == "Eligibility_Check":
                    query = f"Eligible({user_id}, AI)"
                else:
                    query = f"CanSchedule({user_id}, Campus_Facility)"

        # 5. Normalize ANN urgency features
        severity = self._normalize_unit_float(raw_request.get("severity"), "severity", default=0.4)
        time_sensitivity = self._normalize_unit_float(
            raw_request.get("time_sensitivity"), "time_sensitivity", default=0.4
        )
        crowd_level = self._normalize_unit_float(
            raw_request.get("crowd_level"), "crowd_level", default=0.4
        )

        # Compute normalized distance if source & destination exist, else use provided or default
        if source and destination:
            norm_distance = self._compute_normalized_distance(source, destination)
        elif raw_request.get("distance") is not None:
            norm_distance = self._normalize_unit_float(raw_request.get("distance"), "distance", default=0.5)
        else:
            norm_distance = 0.5

        eligibility_feature = self._normalize_unit_float(
            raw_request.get("eligibility_hint", initial_eligibility_hint),
            "eligibility_hint",
            default=1.0,
        )

        # Fixed Input Layer Order (matching Binary Classifier & MTP Classifier diagrams):
        # x1: Role, x2: RequestType, x3: Severity, x4: TimeSensitivity,
        # x5: CrowdLevel, x6: Distance, x7: Eligibility
        ann_features = [
            ROLE_ENCODING[matched_role],
            REQUEST_TYPE_ENCODING[matched_type],
            severity,
            time_sensitivity,
            crowd_level,
            norm_distance,
            eligibility_feature,
        ]

        standardized_request = {
            "request_id": str(raw_request.get("request_id", "REQ-CUSTOM")).strip(),
            "user_id": user_id,
            "role": matched_role,
            "request_type": matched_type,
            "source": source,
            "destination": destination,
            "query": query,
            "target_group": str(raw_request.get("target_group", "G1")).strip().upper(),
            "preferred_slot": raw_request.get("preferred_slot"),
            "service_category": str(raw_request.get("service_category", "AI_Lab")).strip(),
            "route_needed": bool(raw_request.get("route_needed", matched_type in {"Navigation_Only", "Full_Service_Request"})),
            "weighted": bool(raw_request.get("weighted", True)),
            "use_heuristic": bool(raw_request.get("use_heuristic", True)),
            "description": str(raw_request.get("description", "")).strip(),
            "ann_feature_names": [
                "x1_Role",
                "x2_RequestType",
                "x3_Severity",
                "x4_TimeSensitivity",
                "x5_CrowdLevel",
                "x6_Distance",
                "x7_Eligibility",
            ],
            "ann_features": ann_features,
        }
        return standardized_request