"""Figure 8."""

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from analysis.s4_1_policies import CENTRAL_WTP_LABEL, WTP_CASES
from analysis.s4_5_information_value import INFORMATION_LABELS, INFORMATION_ORDER

# Panels A-E from the habitat-value specifications, then F, the full life cycle model (W-max).
PLOT_ORDER = (*INFORMATION_ORDER[:-1], "nonlinear")
PLOT_LABELS = (*INFORMATION_LABELS[:-1], "F. Full life\ncycle model")
from figures.curtailment_panels import STYLE_MAP, get_palette_colors
from paths import FIGURES, INFO_FLEX_DIR


def plot_welfare(comparison, path):
    """Plot both schedules as shares of nonlinear weekly W-max gains at the central WTP."""
    colors = {"weekly": get_palette_colors()[CENTRAL_WTP_LABEL], "fixed": "0.36"}
    fig = Figure(figsize=(7.5, 2.4))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for hydro, style in STYLE_MAP.items():
        case = comparison.loc[(comparison.hydro == hydro) & (comparison.WTP == WTP_CASES[CENTRAL_WTP_LABEL])]
        case = case.set_index("allocation").loc[list(PLOT_ORDER)]
        for schedule, color in colors.items():
            ax.plot(range(len(case)), case[f"pct_wmax_{schedule}"], style, color=color, alpha=0.95)
    ax.set(
        xticks=range(len(PLOT_ORDER)),
        xticklabels=PLOT_LABELS,
        ylabel="Weekly W-max gains (%)",
        xlim=(-0.1, len(PLOT_ORDER) - 0.9),
        ylim=(0, 100),
        yticks=[0, 25, 50, 75, 100],
    )
    ax.grid(True, linestyle="--", alpha=0.5)
    handles = [
        Line2D([], [], color=colors["weekly"], label="Weekly adjustments"),
        Line2D([], [], color=colors["fixed"], label="Full-season fixed share"),
    ]
    handles.extend(
        Line2D([], [], color="0.2", ls=STYLE_MAP[hydro], label=label)
        for hydro, label in (("medoid", r"Medoid ($y^*$)"), ("drought", r"Drought ($\underset{\_\_}{y}$)"))
    )
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=[0, 0.09, 1, 1], pad=0.8)
    fig.savefig(path)


def main():
    comparison = pd.read_csv(INFO_FLEX_DIR / "paired_comparison.csv")
    runs = pd.read_csv(INFO_FLEX_DIR / "fullseason" / "fullseason_runs.csv")
    wide = runs.pivot_table(index=["hydrograph", "WTP"], columns="mode", values="gfr").reset_index()
    full = pd.DataFrame({
        "hydro": wide.hydrograph, "WTP": wide.WTP, "allocation": "nonlinear",
        "pct_wmax_weekly": 100.0, "pct_wmax_fixed": 100 * wide.fixed_share / wide.weekly,
    })
    comparison = pd.concat([comparison, full], ignore_index=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_welfare(comparison, FIGURES / "figure_8_curtailment_flexibility.pdf")


if __name__ == "__main__":
    main()
