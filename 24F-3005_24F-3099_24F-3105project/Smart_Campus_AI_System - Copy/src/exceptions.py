"""
Custom exception classes for the Smart Campus AI Decision Support System.
Ensures invalid inputs, missing fields, unknown campus nodes, or solver
failures are handled gracefully with clear diagnostic messages.
"""


class CampusAIError(Exception):
    """
    Base exception class for all errors raised within the Smart Campus AI platform.
    """

    def __init__(self, message: str):
        """
        Initialize the base CampusAIError with a descriptive message.
        """
        super().__init__(message)
        self.message = message


class InvalidRequestError(CampusAIError):
    """
    Raised when a user request contains invalid roles, request types, or out-of-range values.
    """


class MissingFieldError(InvalidRequestError):
    """
    Raised when a structured request is missing one or more required fields.
    """


class InvalidLocationError(CampusAIError):
    """
    Raised when a specified source or destination node does not exist on the campus map.
    """


class KnowledgeBaseError(CampusAIError):
    """
    Raised when a First-Order Logic query or rule is malformed or cannot be parsed.
    """


class CSPSolverError(CampusAIError):
    """
    Raised when the CSP scheduler encounters invalid constraints or configuration errors.
    """


class NavigationError(CampusAIError):
    """
    Raised when pathfinding cannot be executed due to invalid graph or algorithm parameters.
    """