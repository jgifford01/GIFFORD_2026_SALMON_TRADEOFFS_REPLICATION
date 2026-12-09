"""Run the model from prepared inputs through the paper's tables and figures.

Use --list to see the plan and outputs, --only for individual steps, and
--stages inputs to rebuild prepared inputs. Figure 4 runs with --include-slow
or when requested by name. Each step writes results/logs/<step>.log.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass

from paths import LOG_DIR, ROOT


@dataclass(frozen=True)
class Step:
    module: str
    stage: str
    produces: str
    costs: bool = True
    slow: bool = False
    label: str = ""

    @property
    def name(self) -> str:
        return self.label or self.module.rsplit(".", 1)[-1]

    @property
    def script(self) -> str:
        return self.module.replace(".", "/") + ".py"


STEPS = (
    Step(
        "data_prep.s3_2_hydrology_download", "inputs",
        "data/raw/swe_inflows_data/combined_swe_flow.csv (from cached raw downloads; --download to refresh)", costs=False,
    ),
    Step(
        "data_prep.s3_4_fixed_withdrawals", "inputs",
        "data/model_inputs/fixed_withdrawals_by_hydrograph.csv (add --write by hand)", costs=False,
    ),
    Step("data_prep.s3_2_inflow", "inputs", "data/model_inputs/inflow/ (medoid and drought inflow traces)", costs=False),
    Step("data_prep.s3_3_temperature", "inputs", "data/model_inputs/survival_by_hydrograph.csv (temperature-dependent survival)", costs=False),
    Step("data_prep.s3_3_wua_hatchery_reach", "inputs", "data/model_inputs/wua_icicle_hc.csv (Icicle hatchery-reach WUA)", costs=False),
    Step("data_prep.s3_3_wua_params", "inputs", "data/model_inputs/wua_param.csv", costs=False),
    Step("data_prep.a5_hay_costs", "inputs", "in-season hay cost coefficients (printed only; Table A8)", costs=False),
    Step(
        "data_prep.s3_4_crop_costs", "inputs",
        "data/model_inputs/ac_lookup.csv (weekly crop curtailment costs; add --write by hand)", costs=False,
    ),

    Step("analysis.s4_1_policies", "model", "results/allocations/ (Ag-max, N-max, W-max, MIFR)"),

    Step("analysis.s4_4_crop_curtailment", "derived", "results/allocations/crop_curtailment_wmax.csv (W-max curtailment by crop)"),
    Step("analysis.s4_4_shadow_values", "derived", "results/shadow_values/"),
    Step("analysis.a6_sensitivity", "derived", "results/sensitivity/sensitivity.csv (biological and crop-cost elasticities)"),

    Step(
        "analysis.s4_5_information_value", "flexibility",
        "results/information_flexibility/information_value/ (value of life cycle information)",
    ),
    Step(
        "analysis.s4_5_fixed_share", "flexibility",
        "results/information_flexibility/ (life cycle information and curtailment flexibility)",
    ),
    Step("analysis.a6_pear_ratio", "flexibility", "results/pear_ratio/ (pear response ratio sensitivity, Table A10)"),

    Step("tables.welfare", "tables", "Table 5 welfare diagnostics"),
    Step("tables.manuscript", "tables", "paper/tables/ (Tables 1–5, A1, A4, A6, A7, A10)"),
    Step("tables.appendix", "tables", "paper/tables/ (Tables A2, A3, A5, A8, A9)"),

    Step("figures.fig02_network", "figures", "Figure 2 network schematic", costs=False),
    Step("figures.fig03_discharge", "figures", "Figure 3 weekly streamflow", costs=False),
    Step("figures.fig04_marginal_benefits_costs", "figures", "Figure 4 marginal benefits and costs", slow=True),
    Step("figures.fig05_cross_partials", "figures", "Figure 5 cross-partials at W-max"),
    Step("figures.fig06_wmax", "figures", "Figure 6 curtailment and shadow values"),
    Step("figures.fig07_marginal_value_map", "figures", "Figure 7 marginal value map"),
    Step("figures.fig08_curtailment_flexibility", "figures", "Figure 8 weekly and fixed-share gains"),
    Step("figures.figa1_wua", "figures", "Figure A1 weighted usable area", costs=False),
    Step("figures.figa2_costs_duty", "figures", "Figure A2 curtailment costs and irrigation duty"),
    Step("figures.figa3_sensitivity", "figures", "Figure A3 biological and crop-cost sensitivity"),
)
STAGES = tuple(dict.fromkeys(step.stage for step in STEPS))
DEFAULT_STAGES = STAGES[1:]

def select(args) -> list[Step]:
    if args.only:
        by_alias = {alias: step for step in STEPS for alias in (step.name, step.script)}
        missing = set(args.only) - by_alias.keys()
        if missing:
            sys.exit(f"Unknown step(s): {', '.join(sorted(missing))}. Use --list.")
        requested = {by_alias[alias] for alias in args.only}
        return [step for step in STEPS if step in requested]

    stages = set(args.stages.split(",")) if args.stages else set(DEFAULT_STAGES)
    unknown = stages - set(STAGES)
    if unknown:
        sys.exit(f"Unknown stage(s): {', '.join(sorted(unknown))}. Choose from {', '.join(STAGES)}.")
    return [
        step for step in STEPS
        if step.stage in stages
        and (step.costs or not args.costs_changed)
        and (not step.slow or args.include_slow)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the pipeline in dependency order.")
    parser.add_argument("--stages", help=f"Comma-separated subset of: {', '.join(STAGES)}.")
    parser.add_argument("--only", nargs="+", help="Run only these steps (script name, e.g. figa1_wua).")
    parser.add_argument("--costs-changed", action="store_true", help="Only steps that depend on crop cost inputs.")
    parser.add_argument("--include-slow", action="store_true", help="Include slow steps (Figure 4).")
    parser.add_argument("--list", action="store_true", help="Show the plan and exit.")
    args = parser.parse_args()

    steps = select(args)
    if args.list:
        print(f"  {'step':<32}{'stage':<12}{'costs':<7}{'slow':<6}produces")
        for s in STEPS:
            mark = "*" if s in steps else " "
            print(
                f"{mark} {s.name:<32}{s.stage:<12}{'yes' if s.costs else '-':<7}{'yes' if s.slow else '-':<6}{s.produces}"
            )
        print("\n* = would run with these options")
        return

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg")
    total = time.perf_counter()
    for i, s in enumerate(steps, 1):
        log = LOG_DIR / f"{s.name}.log"
        start = time.perf_counter()
        print(f"[{i:>2}/{len(steps)}] {s.script:<50}", end="", flush=True)
        with log.open("w") as fh:
            rc = subprocess.run(
                [sys.executable, "-m", s.module], cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT
            ).returncode
        print(f"{'ok' if rc == 0 else 'FAILED'}  {time.perf_counter() - start:5.1f}s")
        if rc != 0:
            sys.exit(f"Stopped: {s.script} failed. See {log.relative_to(ROOT)}.")
    print(f"Done: {len(steps)} steps in {time.perf_counter() - total:.0f}s. Logs in {LOG_DIR.relative_to(ROOT)}/.")


if __name__ == "__main__":
    main()
