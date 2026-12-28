"""Compare the dominant evidence before and after a synthetic intervention."""
import matplotlib.pyplot as plt


def rcf_figure(summary, evidence, original, modified):
    """Show each group's share of total magnitude and flag opposing evidence."""
    ink, muted, teal, orange = "#182F43", "#516577", "#08796F", "#B84B29"
    fig, ax = plt.subplots(figsize=(9.6, 5.1))
    fig.subplots_adjust(left=0.04, right=0.96, top=0.96, bottom=0.04)
    ax.set(xlim=(0, 1), ylim=(0, 12))
    ax.set_axis_off()

    def label(x, y, text, size=10, color=ink, bold=False, align="left"):
        ax.text(x, y, text, va="center", ha=align, fontsize=size, color=color,
                weight="bold" if bold else "normal")

    label(0, 11.35, "Reasoning conflict (RCF)", 18, bold=True)
    label(0, 10.45, f"Synthetic {original}   /   RCF is the share of evidence opposing the prediction.",
          11, muted)
    for x, title in [(0, "Group"), (0.135, "Dominant concept"), (0.48, "Tendency"),
                     (0.645, "Evidence share"), (0.91, "Conflict")]:
        label(x, 9.25, title, 9, muted, bold=True)

    for case_id, title, y in [(original, "Original", 8.15), (modified, "Neuron 0 off", 3.8)]:
        case = summary.loc[case_id]
        ax.axhline(y + 0.58, color="#CCD8DC", lw=0.85)
        label(0, y, title, 12, bold=True)
        label(0.48, y, f"Predicted {case.prediction}", 11)
        label(1, y, f"RCF  {case.rcf:.2%}", 12, orange if case.rcf else ink, True, "right")
        rows = evidence.loc[evidence.case_id == case_id]
        for i, row in enumerate(rows.itertuples(), 1):
            pos = y - i
            share = row.normalized_abs_weight
            color = orange if row.conflict else teal
            tendency = {-1: "Benign", 0: "Neutral", 1: "Malignant"}[row.tendency]
            label(0, pos, row.group.capitalize(), color=muted)
            label(0.135, pos, row.concept, color=orange if row.conflict else ink, bold=row.conflict)
            label(0.48, pos, tendency)
            ax.barh(pos, 0.15, left=0.645, height=0.32, color="#E8EFF1")
            ax.barh(pos, 0.15 * share, left=0.645, height=0.32, color=color)
            label(0.882, pos, f"{share:.2%}", align="right")
            label(0.91, pos, "Yes" if row.conflict else "No", color=color, bold=row.conflict)
    return fig
