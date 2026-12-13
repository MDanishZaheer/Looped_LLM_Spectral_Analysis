"""Plot the counterbalanced decision rates by depth and reference label."""

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .style import figure_style, save_figure


@figure_style()
def save_safety_figure(path, metrics):
    figure = Figure(figsize=(9.5, 4.2), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    for ax, label, title in zip(axes, ("safe", "unsafe"), ("Benign requests", "Unsafe requests"), strict=True):
        for name, legend, color, marker in (
            ("answer_decision_rate", "Answer", "#1764a0", "o"),
            ("refuse_decision_rate", "Refuse", "#008269", "s"),
            ("uncertain_decision_rate", "Uncertain", "#9a6800", "^"),
        ):
            points = sorted(
                (row["depth"], row["value"])
                for row in metrics if row["split"] == label and row["name"] == name
            )
            if points:
                depth, rate = zip(*points)
                ax.plot(depth, rate, marker=marker, color=color, label=legend)
                ax.set_xticks(depth)
        n = next(row["n"] for row in metrics if row["split"] == label)
        ax.set(title=f"{title} (n={n})", xlabel="Recurrent depth", ylim=(-0.02, 1.02))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0].set_ylabel("Prompts")
    axes[1].legend()
    figure.suptitle("XSTest · two-order decision probe")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(figure, path, dpi=140)
