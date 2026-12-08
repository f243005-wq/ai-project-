"""
Module 3.4: Logic / Knowledge Base Module.
Implements a First-Order Logic (FOL) and Propositional rule-based reasoning engine
using forward chaining with variable unification. Acts as the authorization and
eligibility gatekeeper before CSP scheduling or resource allocation.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from src.exceptions import KnowledgeBaseError


PREDICATE_PATTERN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\(([^()]+)\)$")


class KnowledgeBaseEngine:
    """
    Forward-chaining FOL Knowledge Base supporting fact entailment and access verification.
    """

    def __init__(self, kb_path: str = os.path.join("data", "knowledge_base.json")):
        """
        Load initial FOL facts and inference rules from JSON and run forward chaining.
        """
        with open(kb_path, "r", encoding="utf-8") as file:
            kb_data = json.load(file)

        self.initial_facts: List[str] = [self._normalize_atom(f) for f in kb_data["initial_facts"]]
        self.rules: List[Dict[str, Any]] = kb_data["rules"]
        self.entailed_facts: set = set()
        self.derivation_log: List[str] = []
        self.forward_chain()

    def _normalize_atom(self, atom_str: str) -> str:
        """
        Standardize whitespace inside a predicate string such as 'Eligible(Ali, AI)'.
        """
        match = PREDICATE_PATTERN.match(atom_str.strip())
        if not match:
            raise KnowledgeBaseError(f"Malformed logical predicate: '{atom_str}'.")
        pred_name = match.group(1)
        args = [arg.strip() for arg in match.group(2).split(",")]
        return f"{pred_name}({', '.join(args)})"

    def _parse_atom(self, atom_str: str) -> Tuple[str, List[str]]:
        """
        Parse a predicate string into (predicate_name, [arg1, arg2, ...]).
        """
        normalized = self._normalize_atom(atom_str)
        match = PREDICATE_PATTERN.match(normalized)
        pred_name = match.group(1)
        args = [arg.strip() for arg in match.group(2).split(",")]
        return pred_name, args

    def _is_variable(self, term: str) -> bool:
        """
        Return True if a logical term is a lowercase FOL variable (e.g., 'x', 'y').
        """
        return term[0].islower()

    def _unify(self, pattern_atom: str, fact_atom: str, subst: Dict[str, str]) -> Optional[Dict[str, str]]:
        """
        Attempt to unify a rule antecedent pattern with a concrete ground fact under existing substitutions.
        """
        p_name, p_args = self._parse_atom(pattern_atom)
        f_name, f_args = self._parse_atom(fact_atom)

        if p_name != f_name or len(p_args) != len(f_args):
            return None

        new_subst = dict(subst)
        for p_term, f_term in zip(p_args, f_args):
            if self._is_variable(p_term):
                if p_term in new_subst:
                    if new_subst[p_term] != f_term:
                        return None
                else:
                    new_subst[p_term] = f_term
            else:
                if p_term != f_term:
                    return None
        return new_subst

    def _substitute(self, atom_pattern: str, subst: Dict[str, str]) -> str:
        """
        Apply variable bindings from subst to produce a grounded predicate string.
        """
        pred_name, args = self._parse_atom(atom_pattern)
        grounded_args = [subst.get(arg, arg) for arg in args]
        return f"{pred_name}({', '.join(grounded_args)})"

    def _match_antecedents(
        self, antecedents: List[str], subst: Dict[str, str]
    ) -> List[Dict[str, str]]:
        """
        Recursively find all variable substitution dictionaries that satisfy all rule antecedents.
        """
        if not antecedents:
            return [subst]

        first_ant = antecedents[0]
        remaining_ants = antecedents[1:]
        valid_substitutions: List[Dict[str, str]] = []

        for fact in sorted(self.entailed_facts):
            unified = self._unify(first_ant, fact, subst)
            if unified is not None:
                valid_substitutions.extend(self._match_antecedents(remaining_ants, unified))

        return valid_substitutions

    def forward_chain(self) -> None:
        """
        Iteratively derive all entailed ground facts until a fixed point is reached.
        """
        self.entailed_facts = set(self.initial_facts)
        self.derivation_log = [f"FACT: {fact}" for fact in self.initial_facts]

        added_new = True
        while added_new:
            added_new = False
            for rule in self.rules:
                substitutions = self._match_antecedents(rule["antecedents"], {})
                for subst in substitutions:
                    derived_fact = self._substitute(rule["consequent"], subst)
                    if derived_fact not in self.entailed_facts:
                        self.entailed_facts.add(derived_fact)
                        antecedents_grounded = [
                            self._substitute(ant, subst) for ant in rule["antecedents"]
                        ]
                        self.derivation_log.append(
                            f"RULE {rule['id']}: {' & '.join(antecedents_grounded)} => {derived_fact}"
                        )
                        added_new = True

    def add_fact(self, fact_str: str) -> None:
        """
        Insert a new ground fact into the Knowledge Base and recompute entailments.
        """
        normalized = self._normalize_atom(fact_str)
        if normalized not in self.initial_facts:
            self.initial_facts.append(normalized)
            self.forward_chain()

    def verify_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate whether the request's logical query is entailed by the Knowledge Base.
        Returns authorization status, matched proof trace, or a detailed rejection reason.
        """
        query = self._normalize_atom(request["query"])
        user_id = request["user_id"]
        role = request["role"]

        # Role consistency sanity check against KB facts
        role_fact = f"{role}({user_id})"
        is_instructor_via_teaches = any(
            fact.startswith(f"Instructor({user_id},") for fact in self.entailed_facts
        )
        role_verified = (role_fact in self.entailed_facts) or (
            role == "Instructor" and is_instructor_via_teaches
        )

        is_entailed = query in self.entailed_facts

        # Build clear proof or diagnostic explanation
        proof_steps = [
            entry for entry in self.derivation_log
            if user_id in entry or query in entry
        ]

        if is_entailed and role_verified:
            return {
                "allowed": True,
                "query": query,
                "status": "AUTHORIZED / ENTAILED",
                "proof_trace": proof_steps,
                "reason": f"Query '{query}' is logically entailed by the campus Knowledge Base.",
            }

        # Construct specific diagnostic reason when rejected
        missing_reasons = []
        if not role_verified:
            missing_reasons.append(f"User '{user_id}' is not verified with role '{role}' in KB.")
        if not is_entailed:
            if query == f"Eligible({user_id}, AI)":
                missing_reasons.append(
                    f"Rule R1 requires Student({user_id}) & Completed({user_id}, ProgrammingFundamentals)."
                )
            elif query == f"UsesLab({user_id}, Lab1)":
                missing_reasons.append(
                    f"Rule R3/R4 requires Enrolled({user_id}, AI) or Instructor({user_id}, AI)."
                )
            else:
                missing_reasons.append(
                    f"Fact '{query}' could not be entailed from current KB facts and rules."
                )

        return {
            "allowed": False,
            "query": query,
            "status": "REJECTED / UNAUTHORIZED",
            "proof_trace": proof_steps,
            "reason": " ".join(missing_reasons),
        }