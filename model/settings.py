"""Shared settings: decision weeks and WTP grid.

See Sections 3.2-3.3.
"""

DECISION_WEEKS = tuple(range(18, 42))  # irrigation-season decision weeks: April 30 through October 14
SHARE_START_WEEK = max(w for w in DECISION_WEEKS if 1 + 7 * (w - 1) <= 152)  # Week containing June 1
BIOLOGICAL_WEEKS = list(range(1, 53))  # full annual calendar for habitat and life cycle accounting
HYDROGRAPH_SCENARIOS = ("medoid", "drought")
AF_PER_CFS_WEEK = 7 * 86400 / 43560  # acre-feet per cfs-week

# Willingness to pay per adult-equivalent fish (2024 $), in powers of ten from
# about the operating cost per returning adult at Leavenworth NFH (IEAB 2002:
# $192 in 2000 dollars). Every module takes the WTP grid from here.
WTP_CASES = {"low": 350.0, "mid": 3500.0, "high": 35000.0}
WTP_ORDER = tuple(WTP_CASES)
CENTRAL_WTP_LABEL = "mid"
WTP_DISPLAY_LABELS = {"low": "$\\$350/N^{*}$", "mid": "$\\$3{,}500/N^{*}$", "high": "$\\$35{,}000/N^{*}$"}


def hydrograph_is_drought(hydrograph: str) -> bool:
    hydrograph = str(hydrograph).lower()
    if hydrograph not in HYDROGRAPH_SCENARIOS:
        raise ValueError(f"Unknown hydrograph {hydrograph!r}; expected one of {HYDROGRAPH_SCENARIOS}.")
    return hydrograph == "drought"
