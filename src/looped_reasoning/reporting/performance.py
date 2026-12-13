"""Plot the measured device activity during an inference session."""

from matplotlib.figure import Figure

from .style import figure_style, save_figure


@figure_style()
def save_gpu_activity(path, readings, target):
    if not readings:
        return
    minutes = [row["seconds"] / 60 for row in readings]
    figure = Figure(figsize=(9, 5.1), layout="constrained")
    activity, memory = figure.subplots(2, 1, sharex=True)
    activity.plot(minutes, [row["gpu_busy_pct"] for row in readings], color="#195a96", marker=".", markersize=3)
    activity.axhline(target, color="#8f431e", linestyle="--", label=f"{target:.0f}% target")
    activity.set(ylabel="GPU busy (%)", ylim=(0, 105), title="GPU activity during inference and checkpointing")
    activity.legend()
    memory.plot(minutes, [row["device_used_mib"] / 1024 for row in readings], color="#247b56", marker=".", markersize=3)
    memory.set(xlabel="Minutes from inference start", ylabel="Device memory used (GiB)", ylim=(0, None))
    path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(figure, path, dpi=140)
