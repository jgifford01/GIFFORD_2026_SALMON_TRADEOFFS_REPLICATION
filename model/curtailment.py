"""Fixed-share and June-start curtailment schedules.

See Appendix A.2 (Eq. A17).
"""

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from model.ag_opportunity_cost import ACTIVE_AG_NODES

MODES = ("weekly_after", "fixed_share")


@dataclass(frozen=True)
class CurtailmentTiming:
    """Hold pre-start diversions at Ag-max, then allow weekly or fixed-share cuts."""

    mode: str
    start_week: int
    agmax_diversions: dict

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")

    def constraints(self, diversion, diversion_nodes, weeks, decision_weeks, flow_scale):
        column = {week: i for i, week in enumerate(weeks)}
        before = [column[week] for week in decision_weeks if week < self.start_week]
        after = [column[week] for week in decision_weeks if week >= self.start_week]
        constraints = []
        for node in ACTIVE_AG_NODES:
            row = diversion_nodes.index(node)
            baseline = np.array([self.agmax_diversions[week].get(node, 0.0) for week in weeks]) / flow_scale
            if before:
                constraints.append(diversion[row, before] == baseline[before])
            if self.mode == "fixed_share" and after:
                share = cp.Variable(nonneg=True, name=f"fixed_share_{node}")
                constraints.extend([share <= 1, diversion[row, after] == (1 - share) * baseline[after]])
        return constraints

    def restrict_minimum_diversions(self, minimum_path, decision_weeks, diversion_nodes):
        """Apply the restrictions to the minimum-diversion path used for high flow."""
        after = [week for week in decision_weeks if week >= self.start_week]
        for node in ACTIVE_AG_NODES:
            if node not in diversion_nodes:
                continue
            if self.mode == "fixed_share":
                # The common share must be feasible in every week from the start week.
                feasible_shares = (
                    1.0 - minimum_path[week][node] / self.agmax_diversions[week][node]
                    for week in after
                    if self.agmax_diversions[week].get(node, 0.0) > 0
                )
                max_share = max(0.0, min(feasible_shares, default=0.0))
            for week in decision_weeks:
                baseline = float(self.agmax_diversions[week].get(node, 0.0))
                if week < self.start_week:
                    minimum_path[week][node] = baseline
                elif self.mode == "fixed_share":
                    minimum_path[week][node] = (1.0 - max_share) * baseline
