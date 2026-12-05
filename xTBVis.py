import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Output directory
ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "orbital_level_plots"
OUTPUT_DIR.mkdir(exist_ok=True)

# Data extracted from orbital_energies.csv
data = [
    # molecule, torsion, angle_deg, HOMO_eV, LUMO_eV
    ("DR3", "A", 0, -9.2403, -9.2034),
    ("DR3", "A", 90, -9.1415, -9.1133),
    ("DR3", "B", 0, -9.0214, -8.9898),
    ("DR3", "B", 90, -8.8532, -8.8320),
    ("DR3", "C", 0, -9.2593, -9.2229),
    ("DR3", "C", 90, -9.2299, -9.1928),
    ("DR3", "D", 0, -9.2557, -9.2199),
    ("DR3", "D", 90, -9.2416, -9.2051),
    ("O-IDTBR", "E", 0, -10.8173, -10.7655),
    ("O-IDTBR", "E", 90, -10.8189, -10.7715),
    ("O-IDTBR", "F", 0, -10.7668, -10.7161),
    ("O-IDTBR", "F", 90, -10.7761, -10.7206),
]

df = pd.DataFrame(
    data,
    columns=["molecule", "torsion", "angle_deg",
             "HOMO_eV", "LUMO_eV"]
)

# Absolute orbital energies
df["abs_HOMO_eV"] = df["HOMO_eV"].abs()
df["abs_LUMO_eV"] = df["LUMO_eV"].abs()



def plot_combined_orbitals():

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    # Publication color palette
    torsion_colors = {
        "A": "#2878A5",
        "B": "#C65D4B",
        "C": "#398875",
        "D": "#9274A8",
        "E": "#C08042",
        "F": "#547E9E"
    }

    # Normalize molecule names for reliable filtering
    df_plot = df.copy()

    df_plot["molecule_normalized"] = (
        df_plot["molecule"]
        .astype(str)
        .str.upper()
        .str.replace("-", "", regex=False)
        .str.replace(" ", "", regex=False)
    )

    configurations = [
        {
            "key": "DR3",
            "display": "DR3 — HOMO",
            "column": "abs_HOMO_eV",
            "ylim": (8.5, 9.5),
            "torsions": ["A", "B", "C", "D"]
        },
        {
            "key": "OIDTBR",
            "display": "O-IDTBR — LUMO",
            "column": "abs_LUMO_eV",
            "ylim": (10.0, 11.0),
            "torsions": ["E", "F"]
        }
    ]

    # Annotation positions: (horizontal, vertical) - Adjusted to prevent overlap
    label_offsets = {
        "DR3": {
            "A": {0: (-30, -10), 90: (30, -3)},
            "B": {0: (-30, 0), 90: (30, -3)},
            "C": {0: (-30, 10),  90: (30, -5)},
            "D": {0: (-30, -1), 90: (30, 4)}
        },
        "OIDTBR": {
            "E": {0: (-30, 0), 90: (30, 0)},
            "F": {0: (-30, 0),  90: (30, 0)}
        }
    }

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 7)
    )

    for ax, config in zip(axes, configurations):

        molecule_df = df_plot[
            df_plot["molecule_normalized"] == config["key"]
        ]

        if molecule_df.empty:
            raise ValueError(
                f"No data found for {config['key']}. "
                f"Available names: {df['molecule'].unique()}"
            )

        for torsion in config["torsions"]:

            torsion_df = molecule_df[
                molecule_df["torsion"] == torsion
            ].sort_values("angle_deg")

            if len(torsion_df) != 2:
                raise ValueError(
                    f"{config['key']} torsion {torsion}: "
                    f"Expected 2 points, found {len(torsion_df)}"
                )

            x = torsion_df["angle_deg"].to_numpy()
            y = torsion_df[config["column"]].to_numpy()

            color = torsion_colors[torsion]

            # Connecting line at the original angles
            ax.plot(
                x,
                y,
                color=color,
                linewidth=2.0,
                solid_capstyle="round",
                zorder=2
            )

            # Original data points
            ax.scatter(
                x,
                y,
                color=color,
                marker="o",
                s=75,
                edgecolors="white",
                linewidths=1.2,
                zorder=3
            )

            # Numerical annotations
            for angle, xi, yi in zip(x, x, y):

                dx, dy = label_offsets[
                    config["key"]
                ][torsion][int(angle)]

                ax.annotate(
                    f"{torsion}: {yi:.4f}",
                    (xi, yi),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="#30343B",
                    bbox={
                        "boxstyle": "round,pad=0.25",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.95
                    },
                    zorder=4
                )

        # Panel title
        ax.set_title(
            config["display"],
            fontsize=15,
            fontweight="bold",
            pad=18,
            color="#252A30"
        )

        # Axes
        ax.set_xlabel(
            "Dihedral Angle (°)",
            fontsize=11,
            labelpad=10
        )

        ax.set_ylabel(
            "Absolute Orbital Energy (eV)",
            fontsize=11,
            labelpad=10
        )

        ax.set_xticks([0, 90])
        ax.set_xticklabels(["0°", "90°"])

        ax.set_xlim(-18, 108)
        ax.set_ylim(*config["ylim"])

        ax.yaxis.set_major_locator(
            MultipleLocator(0.1)
        )

        # Grid
        ax.grid(
            axis="y",
            color="#DDE2E6",
            linewidth=0.75
        )

        ax.set_axisbelow(True)

        # Clean borders
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.spines["left"].set_color("#A0A5AA")
        ax.spines["bottom"].set_color("#A0A5AA")

        ax.tick_params(
            axis="both",
            labelsize=9,
            colors="#454A50",
            pad=6
        )

    # Explicit torsion color legend
    legend_handles = [
        Line2D(
            [0], [0],
            color=torsion_colors[t],
            marker="o",
            markersize=7,
            linewidth=2,
            label=f"Torsion {t}"
        )
        for t in ["A", "B", "C", "D", "E", "F"]
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=6,
        frameon=False,
        fontsize=9.5,
        handlelength=2.0,
        columnspacing=2.0
    )

    # Manually controlled margins prevent clipping
    fig.subplots_adjust(
        left=0.09,
        right=0.98,
        top=0.86,
        bottom=0.21,
        wspace=0.23
    )

    # Export
    path = OUTPUT_DIR / "selected_orbital_energies.png"

    fig.savefig(
        path,
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
        pad_inches=0.25
    )

    plt.show()
    plt.close(fig)

    print(f"Saved: {path}")

    # Verify that all six torsions were plotted
    print("\nPlotted torsions:")
    for config in configurations:
        print(
            f"{config['display']}: "
            f"{', '.join(config['torsions'])}"
        )


plot_combined_orbitals()


# Save the plotted data
csv_path = OUTPUT_DIR / "absolute_orbital_energies.csv"
df.to_csv(csv_path, index=False)
print(f"Plotted data saved to: {csv_path}")
