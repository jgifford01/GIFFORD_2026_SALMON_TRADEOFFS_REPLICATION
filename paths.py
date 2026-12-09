"""Repository paths. Scripts read and write through these, so they run from any directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Data
DATA = ROOT / "data"
SOURCE_DIR = DATA / "raw"  # raw source data
AG_DIR = SOURCE_DIR / "ag_model"
FRUIT_DIR = AG_DIR / "fruit"
ALFALFA_DIR = AG_DIR / "alfalfa"
CROP_MARKET_DIR = AG_DIR / "prices_and_yields"
SWE_DIR = SOURCE_DIR / "swe_inflows_data"  # gauge and snowpack data
INPUTS = DATA / "model_inputs"  # habitat, irrigation, cost and policy tables read by the model
INFLOW_DIR = INPUTS / "inflow"  # weekly medoid / drought inflow traces

# Intermediate results
RESULTS = ROOT / "results"
WTP_DIR = RESULTS / "allocations"  # seasonal allocations by policy, hydrograph and WTP
SHADOW_DIR = RESULTS / "shadow_values"
SENSITIVITY_DIR = RESULTS / "sensitivity"
INFO_FLEX_DIR = RESULTS / "information_flexibility"  # life cycle information and curtailment flexibility
DIAGNOSTICS = RESULTS / "diagnostics"  # optional CSVs from --save-data / --data-output-dir
LOG_DIR = RESULTS / "logs"

# Paper outputs
PAPER = ROOT / "paper"
FIGURES = PAPER / "figures"
TABLES = PAPER / "tables"
MANUAL_TABLES = ROOT / "tables" / "manual"  # literature and descriptive tables with no model source
