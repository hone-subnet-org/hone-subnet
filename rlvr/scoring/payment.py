"""Convert verified correctness outcomes into chain payments.

Only responses that pass the complete hidden test suite are paid: a pass pays
1 and anything else 0, whatever the latency.

TODO(V2): Revisit duplication-resistant scoring only with a signal that cannot
be cheaply gamed. Simple AST fingerprints encourage irrelevant structural
changes in otherwise valid solutions, so V1 deliberately does not use them for
scoring or difficulty classification.
"""

from __future__ import annotations

from typing import Iterable

from ..types import MinerOutcome


def compute_payments(outcomes: Iterable[MinerOutcome]) -> dict[int, float]:
    """Map one problem's outcomes to {uid: payment} for the EvalEngine.

    A failing or partial result stays in the mapping as zero so it enters the
    recent score history.
    """
    return {o.uid: float(o.verification.all_passed) for o in outcomes}
