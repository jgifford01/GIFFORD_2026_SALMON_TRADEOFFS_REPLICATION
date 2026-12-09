# Spatiotemporal tradeoffs in streamflow augmentation: code

Code for "Spatiotemporal Tradeoffs in Streamflow Augmentation for Salmonid
Recovery." The model chooses weekly irrigation curtailments in the lower
Wenatchee Basin to trade crop losses against spring Chinook abundance, and
solves each case as a convex program in CVXPY.

## Quick start

You need Python 3.12 (tested with 3.12.6). From this folder:

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py --include-slow
```

The full run takes about three minutes on a laptop. It writes intermediate
results to `results/`, LaTeX tables to `paper/tables/` and figures to
`paper/figures/`. Each step's output goes to `results/logs/`, and the run stops
at the first step that fails.

## Figures and tables

| Paper | Script | Output |
|---|---|---|
| Figure 1 | made separately in GIS | not in this package |
| Figure 2 | `figures/fig02_network.py` | `paper/figures/figure_2_network.pdf` |
| Figure 3 | `figures/fig03_discharge.py` | `paper/figures/figure_3_discharge.pdf` |
| Figure 4 | `figures/fig04_marginal_benefits_costs.py` | `paper/figures/figure_4_marginal_benefits_costs.pdf` |
| Figure 5 | `figures/fig05_cross_partials.py` | `paper/figures/figure_5_cross_partials.pdf` |
| Figure 6 | `figures/fig06_wmax.py` | `paper/figures/figure_6_wmax.pdf` |
| Figure 7 | `figures/fig07_marginal_value_map.py` | `paper/figures/figure_7_marginal_value_map.pdf` |
| Figure 8 | `figures/fig08_curtailment_flexibility.py` | `paper/figures/figure_8_curtailment_flexibility.pdf` |
| Figures A1–A3 | `figures/figa1_wua.py`, `figa2_costs_duty.py`, `figa3_sensitivity.py` | `paper/figures/figure_a*.pdf` |
| Table 5 | `tables/welfare.py` (called by `tables/manuscript.py`) | `paper/tables/table_5_annual_results.tex` |
| Tables 2–4, A1, A6, A10 | `tables/manuscript.py` | `paper/tables/` |
| Tables A2, A3, A5, A8, A9 | `tables/appendix.py` | `paper/tables/` |
| Tables 1, A4, A7 | written by hand in `tables/manual/`, copied by `tables/manuscript.py` | `paper/tables/` |

Script names follow the paper: `s4_1_policies.py` goes with Section 4.1,
`a6_sensitivity.py` with Appendix A.6, `fig04_*` with Figure 4, and so on.

## Where the equations live

| Paper | Code |
|---|---|
| Section 2.1, Eqs. 1–4 (river network) | `model/network.py` |
| Section 2.2, Eqs. 5–14 (life cycle, habitat, N*, derivatives) | `model/benefit_functions.py`, `model/derivatives.py` |
| Section 2.3, Eqs. 15–16 (benefits) | `model/network.py` (`evaluate_season`) |
| Section 2.4, Eqs. 17–22 and A18 (crop costs) | `model/ag_opportunity_cost.py` |
| Section 2.5, Eqs. 23–29 (policies and GFR) | `model/optimize.py`, `analysis/s4_1_policies.py` |
| Appendix A.1, Eqs. A11–A13 (shadow values) | `model/optimize.py`, `analysis/s4_4_shadow_values.py` |
| Appendix A.2, Eqs. A14–A17 (information and fixed shares) | `analysis/s4_5_information_value.py`, `analysis/s4_5_fixed_share.py`, `model/curtailment.py` |
| Appendix A.5, Eqs. A19–A21 (cost calibration) | `data_prep/s3_4_crop_costs.py`, `data_prep/a5_hay_costs.py` |
| Appendix A.6 (sensitivity) | `analysis/a6_sensitivity.py`, `analysis/a6_pear_ratio.py` |

## Folders

```
model/        the model: river network, life cycle and habitat, crop costs, optimizer
analysis/     policy runs and the analyses in Section 4 and Appendix A.6
figures/      one script per figure, plus shared plotting helpers
tables/       table scripts; manual/ holds the hand-written tables
data_prep/    builds data/model_inputs/ from the raw data
data/         raw/ source data and model_inputs/ (what the model reads)
results/      intermediate results written by the analysis scripts
paper/        figures and tables used in the paper
paths.py      every folder the code reads or writes
```

## Running part of the pipeline

```bash
python run_pipeline.py --list                  # show every step and what it writes
python run_pipeline.py --only fig06_wmax       # run one or more steps by name
python run_pipeline.py --costs-changed         # only steps that use crop costs
python -m figures.fig06_wmax                   # run a script directly, from this folder
```

Without `--include-slow`, the run skips Figure 4. Scripts are modules, so
run them with `python -m folder.script` from this folder, not from inside
their own folder.

## Rebuilding the model inputs

The model reads only `data/model_inputs/`, and the full run does not rebuild
it. To rebuild it from the raw data, run `python run_pipeline.py --stages inputs`.
Steps that write files need `--write` when run by hand:

```bash
python -m data_prep.s3_4_crop_costs --write         # crop costs, duty, Table 4 yields and prices
python -m data_prep.s3_4_fixed_withdrawals --write  # rerun after any change to crop duty
python -m data_prep.s3_2_inflow                     # then rebuild the inflows
```

Fixed withdrawals are recorded diversions minus crop duty, so they must be
rebuilt whenever duty changes. `python -m data_prep.s3_2_hydrology_download --download`
refreshes the gauge and snowpack downloads, which takes about 40 minutes.

The raw crop files in `data/raw/ag_model/` (crop workbooks, CropSyst
simulations, and the price and yield series used with them) are not in the
replication package, because the CropSyst output is not public. Everything
else runs without them. In their place, `s3_4_crop_costs.py` reads the values
it needs from `data/model_inputs/crop_cost_inputs.json` and keeps the shipped
Table 4 yields and prices (`crop_revenue.csv`); `a5_hay_costs.py` is skipped,
and Table A8 ships prebuilt.

## A few modelling notes

- Policies are named `agmax`, `nmax`, `mifr` and `wmax` in the code and
  Ag-max, N-max, MIFR and W-max in the paper. Hydrographs are `medoid` and `drought`.
- Opportunity costs and gains from reallocation (GFR) are measured relative
  to Ag-max, so Ag-max has zero cost and zero GFR by construction.
- Weekly inputs that come as dated tables (MIFRs, irrigation duty, crop costs)
  are averaged over the seven days of each model week.
- Fixed withdrawals cannot be curtailed. They include the irrigation districts'
  non-crop withdrawals, Cascade Orchard Irrigation Company, and Leavenworth
  National Fish Hatchery. The hatchery returns its water downstream and only
  takes what reaches its intake under Ag-max.
- Clarabel is the solver. Every solution is rerouted through the network
  and checked for water balance; each summary file in `results/` records the
  solver status and these checks. Four of the pear-ratio and fixed-share runs
  end as `optimal_inaccurate` but pass the checks.
