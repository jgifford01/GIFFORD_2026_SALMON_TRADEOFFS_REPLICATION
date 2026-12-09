"""River network, flow balance and diversion bounds.

See Section 2.1 (Eqs. 1-4) and Section 3.1.
"""

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from model.ag_opportunity_cost import diversion_bound_lookup, week_mean
from model.benefit_functions import HabitatValuationModel_1000ft


@dataclass(frozen=True)
class NetworkFlowSpec:
    """Deterministic matrix representation of the river network."""

    nodes: Tuple[str, ...]
    edges: Tuple[Tuple[str, str], ...]
    reaches: Tuple[str, ...]
    edge_reaches: Tuple[Optional[str], ...]
    diversion_nodes: Tuple[str, ...]
    outlet_nodes: Tuple[str, ...]
    node_index: Mapping[str, int]
    edge_index: Mapping[Tuple[str, str], int]
    edge_to_reach: Mapping[Tuple[str, str], Optional[str]]
    reach_to_edge: Mapping[str, Tuple[str, str]]
    diversion_index: Mapping[str, int]
    incidence: np.ndarray
    diversion_selector: np.ndarray
    outlet_selector: np.ndarray
    balance_matrix: np.ndarray

    def node_vector(self, values=None) -> np.ndarray:
        """Return a dense node-ordered vector from a sparse node mapping."""
        vector = np.zeros(len(self.nodes), dtype=float)
        if values is None:
            return vector
        for node, value in values.items():
            if node not in self.node_index:
                raise KeyError(f"Unknown river-network node: {node!r}")
            vector[self.node_index[node]] += float(value)
        return vector

    def weekly_balance_vectors(
        self, inflows, extra_inflows=None, fixed_withdrawals=None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return the exogenous supply and fixed-withdrawal node vectors."""
        supply = self.node_vector(inflows)
        supply += self.node_vector(extra_inflows)
        fixed = self.node_vector(fixed_withdrawals)
        if np.any(fixed < 0.0):
            raise ValueError("Fixed withdrawals must be nonnegative")
        # Non-consumptive withdrawals re-enter the river downstream.
        for source, target in FIXED_WITHDRAWAL_RETURNS.items():
            if source in self.node_index and target in self.node_index:
                supply[self.node_index[target]] += fixed[self.node_index[source]]
        return supply, fixed


def _readonly(array: np.ndarray) -> np.ndarray:
    """Make shared topology arrays safe to cache and reuse."""
    array.setflags(write=False)
    return array


from paths import INPUTS  # noqa: E402

_MIFR = pd.read_csv(INPUTS / "mifr.csv", encoding="utf-8-sig")
_MIFR["DATE"] = pd.to_datetime(_MIFR["DATE"], format="%d-%b")
_MIFR["DOY"] = _MIFR["DATE"].dt.dayofyear
_MIFR = _MIFR.sort_values("DOY").reset_index(drop=True)

# Weekly fixed (non-curtailable) withdrawals and Ag-max caps by hydrograph, built by
# data_prep/s3_4_fixed_withdrawals.py from recorded district diversions and hatchery operations.
FIXED_WITHDRAWALS_PATH = INPUTS / "fixed_withdrawals_by_hydrograph.csv"
_FIXED = pd.read_csv(FIXED_WITHDRAWALS_PATH)
FIXED_WITHDRAWAL_NODES = ("DI1", "DI2", "DP", "HI")
AG_CAP_NODES = ("DI1", "DP")


def mifr_lookup(doy):
    """MIFR in force each day of the week starting on ``doy``, averaged over the week (cfs)."""
    row = week_mean(_MIFR, doy, ("DI", "DP", "DH"))
    return {"DI1": float(row["DI"]), "DC": 0.0, "DM": 0.0, "DP": float(row["DP"]), "DH": float(row["DH"])}


SURVIVAL_BY_HYDROGRAPH_PATH = INPUTS / "survival_by_hydrograph.csv"  # built by data_prep/s3_3_temperature.py
TEMPERATURE_STAGES = ("Spawning", "Egg_to_Fry")


def hydrograph_survival(hydrograph):
    """Temperature-dependent stage survival for one hydrograph scenario."""
    table = pd.read_csv(SURVIVAL_BY_HYDROGRAPH_PATH)
    rows = table.loc[table["hydrograph"] == str(hydrograph).lower()]
    if len(rows) != 1:
        raise ValueError(
            f"{SURVIVAL_BY_HYDROGRAPH_PATH.name} has no unique row for hydrograph {hydrograph!r}; "
            "run data_prep/s3_3_temperature.py."
        )
    return {stage: float(rows.iloc[0][stage]) for stage in TEMPERATURE_STAGES}


def _fixed_row(hydrograph, week):
    rows = _FIXED.loc[(_FIXED["hydrograph"] == str(hydrograph).lower()) & (_FIXED["week"] == int(week))]
    if len(rows) != 1:
        raise ValueError(
            f"{FIXED_WITHDRAWALS_PATH.name} has no unique row for hydrograph={hydrograph!r}, "
            f"week={week}; run data_prep/s3_4_fixed_withdrawals.py --write."
        )
    return rows.iloc[0]


def fixed_withdrawal_lookup(hydrograph, week):
    """Requested fixed withdrawals (cfs) by node for one hydrograph and calendar week."""
    row = _fixed_row(hydrograph, week)
    return {node: float(row[node]) for node in FIXED_WITHDRAWAL_NODES}


def agmax_crop_caps(hydrograph, week):
    """Recorded-diversion caps on Ag-max crop diversion by node (only where recorded); q^{D,cap} in Eq. 2."""
    row = _fixed_row(hydrograph, week)
    return {node: float(row[f"{node}_ag_cap"]) for node in AG_CAP_NODES if pd.notna(row[f"{node}_ag_cap"])}


def agmax_total_withdrawal(hydrograph, week, node):
    """A district's total Ag-max withdrawal (fixed + capped crop duty), cfs."""
    return float(_fixed_row(hydrograph, week)[f"{node}_agmax_total"])


# Leavenworth National Fish Hatchery. It shares the RM 4.5 intake with the
# Cascade Orchard Irrigation Company (DI2, a consumptive fixed withdrawal) and
# discharges at outfall 001, RM 2.8 (EPA NPDES fact sheet WA0001902, 2016).
# Its monthly surface withdrawal (node HI) is set in data_prep/s3_4_fixed_withdrawals.py.
HATCHERY_NODE = "HI"
# Non-consumptive fixed withdrawals: water withdrawn at the key node re-enters
# the river at the value node.
FIXED_WITHDRAWAL_RETURNS = {HATCHERY_NODE: "RH"}
# Fixed withdrawals junior to irrigation: they take what reaches them under
# full-duty Ag-max diversions, up to their request (see
# model.inflows.build_non_ag_withdrawal_path).
JUNIOR_FIXED_WITHDRAWAL_NODES = (HATCHERY_NODE,)
HATCHERY_RETURN_RM = 2.8
STRUCTURE2_RM = 3.8  # head of the Icicle Creek historical channel
FEET_PER_MILE = 5280.0


class RiverNetwork:
    def __init__(self, *, hydrograph=None):
        """``hydrograph`` ("medoid" or "drought") sets temperature-dependent
        survival from data/model_inputs/survival_by_hydrograph.csv; None keeps the
        valuation model's default survival."""
        self.hydrograph = hydrograph
        self.G = nx.DiGraph()
        self._build_graph()
        stage_survival = hydrograph_survival(hydrograph) if hydrograph is not None else None
        self.valuation_model = HabitatValuationModel_1000ft(stage_survival=stage_survival)
        self.topo_nodes = list(nx.topological_sort(self.G))
        self.diversion_zones = ["DI1", "DC", "DM", "DP", "DH"]
        self.non_ag_withdrawal_nodes = sorted(FIXED_WITHDRAWAL_NODES)
        self.reach_lengths = {}
        for _, _, data in self.G.edges(data=True):
            reach = data.get("reach")
            distance = data.get("distance", 0.0) or 0.0
            if reach is not None:
                self.reach_lengths[reach] = float(distance)
        self.flow_spec = self._build_flow_spec()

    def _build_graph(self):
        edges = [
            ("XW", "JW1", None, None),
            ("XI", "DI1", "Icicle_In", None),
            # Snow Creek (river mile 5.7) enters just below the IPID diversion (RM ~5.8).
            # The hatchery water plan puts the confluence about 600 ft below IPID.
            ("DI1", "JS", "RI1-1", 0.6),
            ("XS", "JS", "Snow_In", None),
            ("JS", "DI2", "RI1-2", 5.6),
            # Shared COIC/hatchery intake at DI2 (RM ~4.5). Below it the creek runs to
            # Structure 2 (RM 3.8, node S2; RI1-3), then down the historical channel to the
            # hatchery outfall 001 at RM 2.8 (node RH; RHC). The parallel hatchery channel
            # (a canal) is not habitat; at low flows nearly all flow takes the historical
            # channel. RI1-4 runs from the outfall to the mouth.
            ("DI2", HATCHERY_NODE, None, None),
            (HATCHERY_NODE, "S2", "RI1-3", 24.157 - STRUCTURE2_RM * FEET_PER_MILE / 1000.0),
            ("S2", "RH", "RHC", (STRUCTURE2_RM - HATCHERY_RETURN_RM) * FEET_PER_MILE / 1000.0),
            ("RH", "JW1", "RI1-4", HATCHERY_RETURN_RM * FEET_PER_MILE / 1000.0),
            ("JW1", "JW2-1", "RW1", 6.776),
            ("JW2-1", "JW2-2", "RW2-1", 4.635),
            ("XC", "DC", "Chumstick_In", None),
            ("DC", "JW2-2", "Chumstick_Out", None),
            ("JW2-2", "JW3-1", "RW2-2", 30.488),
            ("XP", "DP", "Peshastin_In", None),
            ("DP", "JW3-1", "RP", 13.123),
            ("JW3-1", "DH", "RW3-1", 1.298),
            ("DH", "JW3-2", "RW3-2", 38.045),
            ("XM", "DM", "Mission_In", None),
            ("DM", "JW3-2", "Mission_Out", None),
            ("JW3-2", "OUT", "RW3-3", 52.408),
        ]
        for u, v, reach, distance in edges:
            self.G.add_edge(u, v, reach=reach, distance=distance)

    def _build_flow_spec(self) -> NetworkFlowSpec:
        """Build the CVXPY-ready topology once for this network instance."""
        nodes = tuple(self.topo_nodes)
        edges = tuple((tail, head) for tail in nodes for head in self.G.successors(tail))
        edge_reaches = tuple(self.G[tail][head].get("reach") for tail, head in edges)
        reaches = tuple(reach for reach in edge_reaches if reach is not None)
        diversion_nodes = tuple(self.diversion_zones)
        outlet_nodes = tuple(node for node in nodes if self.G.out_degree(node) == 0)

        node_index = {node: idx for idx, node in enumerate(nodes)}
        edge_index = {edge: idx for idx, edge in enumerate(edges)}
        edge_to_reach = {edge: reach for edge, reach in zip(edges, edge_reaches)}
        reach_to_edge = {reach: edge for edge, reach in zip(edges, edge_reaches) if reach is not None}
        diversion_index = {node: idx for idx, node in enumerate(diversion_nodes)}

        # Node-edge incidence matrix for the mass balance (Eq. 1).
        incidence = np.zeros((len(nodes), len(edges)), dtype=float)
        for edge_idx, (tail, head) in enumerate(edges):
            incidence[node_index[tail], edge_idx] = -1.0
            incidence[node_index[head], edge_idx] = 1.0

        diversion_selector = np.zeros((len(nodes), len(diversion_nodes)), dtype=float)
        for diversion_idx, node in enumerate(diversion_nodes):
            diversion_selector[node_index[node], diversion_idx] = 1.0

        outlet_selector = np.zeros((len(nodes), len(outlet_nodes)), dtype=float)
        for outlet_idx, node in enumerate(outlet_nodes):
            outlet_selector[node_index[node], outlet_idx] = 1.0

        # A routed node flow is the flow on its sole outgoing edge.
        if any(self.G.out_degree(node) > 1 for node in nodes):
            raise ValueError("The flow-matrix exporter requires at most one outgoing edge per node")

        balance_matrix = np.column_stack((incidence, -outlet_selector))

        return NetworkFlowSpec(
            nodes=nodes,
            edges=edges,
            reaches=reaches,
            edge_reaches=edge_reaches,
            diversion_nodes=diversion_nodes,
            outlet_nodes=outlet_nodes,
            node_index=node_index,
            edge_index=edge_index,
            edge_to_reach=edge_to_reach,
            reach_to_edge=reach_to_edge,
            diversion_index=diversion_index,
            incidence=_readonly(incidence),
            diversion_selector=_readonly(diversion_selector),
            outlet_selector=_readonly(outlet_selector),
            balance_matrix=_readonly(balance_matrix),
        )

    def weekly_balance_vectors(
        self, inflows, extra_inflows=None, fixed_withdrawals=None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Delegate conversion of weekly data to the deterministic node order."""
        return self.flow_spec.weekly_balance_vectors(
            inflows, extra_inflows=extra_inflows, fixed_withdrawals=fixed_withdrawals
        )

    def route_week(self, inflows, diversions=None, extra_inflows=None, fixed_withdrawals=None):
        flow_at_node = {node: 0.0 for node in self.G.nodes}
        actual_diversions = {node: 0.0 for node in self.G.nodes}
        actual_fixed_withdrawals = {node: 0.0 for node in self.G.nodes}
        reach_flows = {}

        for node, q in inflows.items():
            flow_at_node[node] = float(q)

        if extra_inflows:
            for node, q in extra_inflows.items():
                flow_at_node[node] += float(q)

        # Work on local copies so routing remains a read-only operation on the
        # caller's scenario dictionaries.
        diversions = dict(diversions or {})
        for node in self.G.nodes:
            diversions.setdefault(node, 0.0)

        fixed_withdrawals = dict(fixed_withdrawals or {})
        for node in self.G.nodes:
            fixed_withdrawals.setdefault(node, 0.0)

        returns_to = {target: source for source, target in FIXED_WITHDRAWAL_RETURNS.items()}
        # Route upstream to downstream (Eqs. 1-4).
        for node in self.topo_nodes:
            if node in returns_to:
                # The withdrawal actually taken upstream re-enters here.
                flow_at_node[node] += actual_fixed_withdrawals[returns_to[node]]
            available = float(flow_at_node[node])
            requested_fixed = max(0.0, float(fixed_withdrawals[node]))
            actual_fixed = max(0.0, min(requested_fixed, available))
            actual_fixed_withdrawals[node] = actual_fixed
            available_after_fixed = available - actual_fixed
            diversion = max(0.0, min(float(diversions[node]), available_after_fixed))
            actual_diversions[node] = diversion
            remaining_flow = available_after_fixed - diversion

            flow_at_node[node] = remaining_flow

            for child in self.G.successors(node):
                flow_at_node[child] += remaining_flow
                edge = self.G[node][child]
                reach = edge.get("reach")
                if reach is not None:
                    reach_flows[reach] = remaining_flow

        return {
            "node_flows": flow_at_node,
            "reach_flows": reach_flows,
            "actual_diversions": actual_diversions,
            "actual_fixed_withdrawals": actual_fixed_withdrawals,
        }

    def route_season(
        self,
        inflow_path,
        diversion_path=None,
        extra_inflows_path=None,
        fixed_withdrawal_path=None,
    ):
        weeks = sorted(inflow_path.keys())
        diversion_path = diversion_path or {}
        extra_inflows_path = extra_inflows_path or {}
        fixed_withdrawal_path = fixed_withdrawal_path or {}

        node_flow_path = {}
        actual_diversion_path = {}
        actual_fixed_withdrawal_path = {}
        reach_flow_path = {reach: [] for reach in self.reach_lengths}

        for week in weeks:
            routed = self.route_week(
                inflow_path[week],
                diversions=diversion_path.get(week, None),
                extra_inflows=extra_inflows_path.get(week, None),
                fixed_withdrawals=fixed_withdrawal_path.get(week, None),
            )
            node_flow_path[week] = routed["node_flows"]
            actual_diversion_path[week] = routed["actual_diversions"]
            actual_fixed_withdrawal_path[week] = routed["actual_fixed_withdrawals"]
            for reach in self.reach_lengths:
                reach_flow_path[reach].append(float(routed["reach_flows"].get(reach, 0.0)))

        return {
            "weeks": weeks,
            "node_flow_path": node_flow_path,
            "actual_diversion_path": actual_diversion_path,
            "actual_fixed_withdrawal_path": actual_fixed_withdrawal_path,
            "reach_flow_path": reach_flow_path,
        }

    def evaluate_season(self, reach_flow_path, *, WTP):
        """Report pooled abundance and its dollar value, attributed by reach (Eqs. 12, 15)."""
        WTP = float(WTP)
        if not np.isfinite(WTP) or WTP < 0.0:
            raise ValueError("WTP must be a finite, nonnegative value.")
        vm = self.valuation_model
        species = vm.SPECIES
        pooled = vm.evaluate_pooled_season(reach_flow_path, self.reach_lengths)
        reach_results = {}
        for reach, nstar in pooled["reach_nstar"].items():
            length = float(self.reach_lengths[reach])
            benefit = float(WTP * nstar)
            reach_results[reach] = {
                "length_1000ft": length,
                "benefit_per_1000ft": benefit / length,
                "benefit": benefit,
                "species_nstar_per_1000ft": {species: float(nstar / length)},
                "species_benefit_per_1000ft": {species: benefit / length},
                "species_benefit": {species: benefit},
                "details": {species: {"pooled": pooled}},
            }
        total = float(WTP * pooled["nstar"])
        return {
            "total_benefit": total,
            "total_species_benefit": {species: total},
            "reach_results": reach_results,
            "pooled": pooled,
        }

    def diversion_bounds(self, doy):
        high_cap, icicle_cap, pesh_cap = diversion_bound_lookup(int(doy))
        return {"DI1": float(icicle_cap), "DC": 0.0, "DM": 0.0, "DP": float(pesh_cap), "DH": float(high_cap)}

    def fixed_withdrawals_for_week(self, week):
        """Requested fixed withdrawals for this network's hydrograph."""
        if self.hydrograph is None:
            raise ValueError("Fixed withdrawals depend on the hydrograph; build RiverNetwork(..., hydrograph=...).")
        return fixed_withdrawal_lookup(self.hydrograph, week)

    def agmax_crop_caps(self, week):
        """Recorded-diversion caps on Ag-max crop diversion (empty if no hydrograph)."""
        if self.hydrograph is None:
            return {}
        return agmax_crop_caps(self.hydrograph, week)

    def mifr_bounds(self, doy):
        return mifr_lookup(int(doy))
