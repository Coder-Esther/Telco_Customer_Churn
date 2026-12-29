"""Churn-rate tables and simple charts for the exploration notebook."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

BLUE = "#257de0"
ORANGE = "#f47230"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#338ced", "#0e3d7e"])

# Rates from fewer customers than this are too unreliable to show.
MIN_CUSTOMERS = 50


def add_bands(customers):
    """Add tenure and monthly charge bands, used only for charts."""
    return customers.assign(
        tenure_band=pd.cut(
            customers["tenure"],
            bins=[-1, 6, 12, 24, 48, 72],
            labels=["0-6", "7-12", "13-24", "25-48", "49-72"],
        ),
        charge_band=pd.cut(
            customers["monthly_charges"],
            bins=[0, 30, 50, 70, 90, 120],
            labels=["Up to $30", "$30-50", "$50-70", "$70-90", "Over $90"],
        ),
    )


def churn_rate_by(customers, columns):
    """Return the number of customers and churn rate (%) for each group."""
    churned = customers["churn"].eq("Yes") * 100
    return (
        customers.assign(churned=churned)
        .groupby(columns, observed=True)["churned"]
        .agg(customers="size", churn_rate="mean")
    )


def _finish(ax, title, subtitle):
    """Apply the shared title and clean style."""
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=TEXT, pad=28)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=10, color=MUTED)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTED)
    ax.figure.tight_layout()
    return ax.figure


def plot_bars(table, average, title, subtitle, xlabel):
    """Draw one bar per group, with the overall churn rate as a dashed line."""
    _, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"{name}\n(n={n:,})" for name, n in table["customers"].items()]
    bars = ax.bar(labels, table["churn_rate"], width=0.45, color=BLUE, zorder=2)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, color=TEXT)

    ax.axhline(average, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=3)
    ax.annotate(
        f"Average\n{average:.1f}%",
        xy=(1.01, average),
        xycoords=("axes fraction", "data"),
        va="center",
        color=MUTED,
    )
    ax.set_ylim(0, table["churn_rate"].max() * 1.15)
    ax.yaxis.set_major_formatter("{x:.0f}%")
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.set_xlabel(xlabel, color=MUTED)
    return _finish(ax, title, subtitle)


def plot_heatmap(table, title, subtitle, xlabel, ylabel):
    """Draw churn rates for two factors at once. Small groups are left blank."""
    rates = table["churn_rate"].unstack()
    counts = table["customers"].unstack()
    rates = rates.where(counts >= MIN_CUSTOMERS)

    _, ax = plt.subplots(figsize=(8, 4.8))
    ax.pcolormesh(rates, cmap=BLUES, vmin=0, vmax=65, edgecolor="white", linewidth=2)
    for row in range(len(rates.index)):
        for column in range(len(rates.columns)):
            rate, count = rates.iloc[row, column], counts.iloc[row, column]
            if pd.notna(rate):
                label = f"{rate:.1f}%\nn={count:,.0f}"
                color = "white" if rate > 30 else TEXT
            else:
                label = "Too few" if pd.notna(count) else "None"
                color = MUTED
            ax.text(column + 0.5, row + 0.5, label, ha="center", va="center", color=color)

    ax.set_xticks([i + 0.5 for i in range(len(rates.columns))], rates.columns)
    ax.set_yticks([i + 0.5 for i in range(len(rates.index))], rates.index)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    return _finish(ax, title, subtitle)


def compare_services(customers, services):
    """Return the churn rate with and without each service, as one table."""
    rows = {
        name: churn_rate_by(customers, column)["churn_rate"]
        for column, name in services.items()
    }
    table = pd.DataFrame(rows).T[["No", "Yes"]]
    table["difference"] = table["Yes"] - table["No"]
    return table.sort_values("difference")


def plot_services(table, title, subtitle):
    """Draw two dots per service: churn without it and churn with it."""
    _, ax = plt.subplots(figsize=(8, 4.5))
    ax.hlines(table.index, table["No"], table["Yes"], color=GRID, linewidth=3, zorder=1)
    for column, label, color in [
        ("No", "Without the service", ORANGE),
        ("Yes", "With the service", BLUE),
    ]:
        ax.scatter(
            table[column], table.index, s=90, color=color,
            edgecolor="white", linewidth=1.5, label=label, zorder=2,
        )
    # Write each value on the outer side of its dot, so labels never overlap.
    for name, row in table.iterrows():
        low, high = sorted([row["No"], row["Yes"]])
        ax.annotate(f"{low:.1f}%", (low, name), xytext=(-9, 0),
                    textcoords="offset points", ha="right", va="center", color=TEXT)
        ax.annotate(f"{high:.1f}%", (high, name), xytext=(9, 0),
                    textcoords="offset points", ha="left", va="center", color=TEXT)

    ax.set_xlim(0, 65)
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.invert_yaxis()
    ax.set_xlabel("Churn rate", color=MUTED)
    ax.legend(loc="lower left", frameon=False)
    return _finish(ax, title, subtitle)


SEGMENT_COLORS = {
    "Newer internet": BLUE,
    "Established internet": ORANGE,
    "Mostly phone-only": "#00b894",
}


def plot_segment_choice(choice, chosen):
    """Draw separation and stability for each number of clusters."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    panels = [("silhouette", "Separation (silhouette)"),
              ("stability_mean", "Stability (adjusted Rand index)")]
    for ax, (column, title) in zip(axes, panels):
        colors = [BLUE if count == chosen else "#b6d5f8" for count in choice["clusters"]]
        bars = ax.bar(choice["clusters"], choice[column], width=0.55, color=colors)
        ax.bar_label(bars, fmt="%.2f", padding=3, color=TEXT)
        ax.set_ylim(0, choice[column].max() * 1.15)
        ax.set_yticks([])
        ax.set_xlabel("Number of clusters", color=MUTED)
        _finish(ax, title, "Higher is better")
    return fig


def plot_segment_map(customers):
    """Draw every customer by tenure and monthly charge, colored by segment."""
    _, ax = plt.subplots(figsize=(8, 5))
    # Shuffle, so the last segment drawn does not hide the others.
    shuffled = customers.sample(frac=1, random_state=0)
    ax.scatter(
        shuffled["tenure"], shuffled["monthly_charges"], s=9, alpha=0.6,
        c=shuffled["segment"].map(SEGMENT_COLORS), linewidth=0,
    )
    for name, color in SEGMENT_COLORS.items():
        ax.scatter([], [], s=50, color=color, label=name)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    ax.yaxis.set_major_formatter("${x:.0f}")
    ax.grid(color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Tenure (months)", color=MUTED)
    ax.set_ylabel("Monthly charge", color=MUTED)
    return _finish(ax, "Three customer segments", "Each dot is one customer")


def plot_model_comparison(results):
    """Draw each model's average PR-AUC and top-10% precision, with fold results."""
    names = results["model"].unique()  # keeps the order they were run in
    averages = results.groupby("model")[["pr_auc", "precision_top10"]].mean().loc[names]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    panels = [
        ("pr_auc", "PR-AUC", "Ranking quality across all customers"),
        ("precision_top10", "Precision in the top 10%", "Share of contacted who churned"),
    ]
    for ax, (column, title, subtitle) in zip(axes, panels):
        ax.barh(names, averages[column], height=0.4, color=BLUE, zorder=2)
        ax.scatter(results[column], results["model"], s=18, color=TEXT, zorder=3)
        # Write the average to the right of the best fold, so it never covers a dot.
        best_fold = results.groupby("model")[column].max()
        for name in names:
            ax.annotate(f"{averages.loc[name, column]:.3f}", (best_fold[name], name),
                        xytext=(9, 0), textcoords="offset points", va="center", color=TEXT)
        ax.set_xlim(0, 1)
        ax.grid(axis="x", color=GRID, zorder=0)
        ax.invert_yaxis()
        _finish(ax, title, f"{subtitle}. Dots are the 5 folds")
    return fig


def _percent_axes(ax, xlabel, ylabel):
    """Format both axes as percentages starting at zero."""
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(color=GRID, zorder=0)
    ax.set_axisbelow(True)


def plot_calibration(tables):
    """Draw predicted against actual churn, one panel per table."""
    fig, axes = plt.subplots(1, len(tables), figsize=(10, 4.8))
    for ax, (title, table) in zip(axes, tables.items()):
        ax.plot([0, 0.85], [0, 0.85], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
        ax.annotate("Perfect", (0.8, 0.8), xytext=(-8, 4), textcoords="offset points",
                    ha="right", color=MUTED)
        ax.plot(table["predicted"], table["actual"], color=BLUE, linewidth=2,
                marker="o", markersize=8, markeredgecolor="white")
        ax.set_xlim(0, 0.85)
        ax.set_ylim(0, 0.85)
        _percent_axes(ax, "Average predicted risk", "Actual churn rate")
        _finish(ax, title, "Each dot is a tenth of customers, grouped by risk")
    return fig


def plot_reach(shares, reached):
    """Draw the share of churners reached as more customers are contacted."""
    colors = {"Model": BLUE, "Simple rule": ORANGE}
    _, ax = plt.subplots(figsize=(8, 5))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)),
            label="Random order")
    for name, values in reached.items():
        ax.plot(shares, values, color=colors[name], linewidth=2, label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    _percent_axes(ax, "Share of customers contacted", "Share of churners reached")
    ax.legend(loc="lower right", frameon=False)
    return _finish(ax, "The model reaches churners sooner than the rule",
                   "Test customers, contacted from highest to lowest risk")


def plot_importance(importance):
    """Draw how much PR-AUC falls when each group of features is shuffled."""
    drops = importance.groupby("group")["drop"].mean().sort_values(ascending=False)
    _, ax = plt.subplots(figsize=(8, 4.2))
    # Shuffling a useless group can score slightly above normal by chance. Show it as 0.
    drops = drops.clip(lower=0)
    bars = ax.barh(drops.index, drops, height=0.45, color=BLUE, zorder=2)
    ax.bar_label(bars, fmt="%.3f", padding=4, color=TEXT)
    ax.set_xlim(0, drops.max() * 1.15)
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.invert_yaxis()
    ax.set_xlabel("Fall in PR-AUC when shuffled", color=MUTED)
    return _finish(ax, "Services with charges, and tenure, matter most",
                   "A bigger fall means the model relies on that information more")


def plot_customer_effects(effects, titles):
    """Draw what raised or lowered the score of each customer, side by side."""
    fig, axes = plt.subplots(1, len(effects), figsize=(12, 4.4), sharey=True)
    limit = effects.abs().to_numpy().max() * 1.35
    for ax, (_, customer), title in zip(axes, effects.iterrows(), titles):
        colors = ["#ec4647" if effect > 0 else BLUE for effect in customer]
        bars = ax.barh(customer.index, customer, height=0.5, color=colors, zorder=2)
        ax.bar_label(bars, fmt="%+.2f", padding=4, color=TEXT)
        ax.axvline(0, color=MUTED, linewidth=1, zorder=3)
        ax.set_xlim(-limit, limit)
        ax.grid(axis="x", color=GRID, zorder=0)
        ax.set_xlabel("Effect on score (log-odds)", color=MUTED)
        _finish(ax, *title)
    axes[0].invert_yaxis()
    fig.tight_layout()
    return fig


def plot_cutoff(curve):
    """Draw net value against the number contacted, predicted and actual."""
    _, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.plot(curve["contacted"], curve["predicted"], color=BLUE, linewidth=2,
            label="Using predicted risk")
    ax.plot(curve["contacted"], curve["actual"], color=ORANGE, linewidth=2,
            label="Using who really churned")
    best = curve.loc[curve["predicted"].idxmax()]
    ax.scatter(best["contacted"], best["predicted"], s=70, color=BLUE, edgecolor="white",
               linewidth=2, zorder=3)
    ax.annotate(f"Best cut-off: {best['contacted']:,.0f} customers",
                (best["contacted"], best["predicted"]), xytext=(0, 10),
                textcoords="offset points", ha="center", color=TEXT)
    ax.set_ylim(top=curve[["predicted", "actual"]].max().max() * 2)
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.yaxis.set_major_formatter(lambda value, _: f"-${-value:,.0f}" if value < 0 else f"${value:,.0f}")
    ax.grid(color=GRID, zorder=0)
    ax.set_xlabel("Customers contacted, best first", color=MUTED)
    ax.set_ylabel("Total net value", color=MUTED)
    ax.legend(loc="lower left", frameon=False)
    return _finish(ax, "Contacting more customers helps, then hurts",
                   "Training customers, using our starting assumptions")


def plot_plan_grid(net_value, contacted):
    """Draw the plan's net value for each success rate and offer cost."""
    _, ax = plt.subplots(figsize=(8.5, 5))
    top = net_value.to_numpy().max()
    ax.pcolormesh(net_value, cmap=BLUES, vmin=0, vmax=top, edgecolor="white", linewidth=2)
    for row in range(len(net_value.index)):
        for column in range(len(net_value.columns)):
            value, count = net_value.iloc[row, column], contacted.iloc[row, column]
            label = f"${value:,.0f}\n{count:,} contacted" if count else "Contact\nnobody"
            color = "white" if value > top * 0.45 else TEXT
            ax.text(column + 0.5, row + 0.5, label, ha="center", va="center", color=color)
    ax.set_xticks([i + 0.5 for i in range(len(net_value.columns))],
                  [f"${cost:,.0f}" for cost in net_value.columns])
    ax.set_yticks([i + 0.5 for i in range(len(net_value.index))],
                  [f"{rate:.0%}" for rate in net_value.index])
    ax.invert_yaxis()
    ax.set_xlabel("Offer cost per customer", color=MUTED)
    ax.set_ylabel("Offer success rate", color=MUTED)
    return _finish(ax, "The plan depends on assumptions we have not tested",
                   "Expected net value for current customers, with a limit of 10% contacted")
