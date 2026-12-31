from __future__ import annotations

from .operators.drop_boolean_conjunct import DropBooleanConjunctOperator
from .operators.invert_local_predicate import InvertLocalPredicateOperator
from .operators.replace_call_argument import ReplaceCallArgumentOperator
from .operators.swap_boundary_operator import SwapBoundaryOperator


class OperatorRegistry:
    def __init__(self) -> None:
        self._operators = {
            operator.operator_name: operator
            for operator in [
                DropBooleanConjunctOperator(),
                InvertLocalPredicateOperator(),
                ReplaceCallArgumentOperator(),
                SwapBoundaryOperator(),
            ]
        }

    def get(self, operator_name: str):
        return self._operators.get(str(operator_name or ""))

    def available(self) -> list[str]:
        return sorted(self._operators)
