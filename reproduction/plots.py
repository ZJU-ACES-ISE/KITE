"""Figures built exclusively from the same rows used in the CSV tables."""



def render(tables, destination):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import numpy as np

    def save(fig, name, title, complete):
        fig.suptitle(title + ("" if complete else "  |  Partial data"), fontsize=13, fontweight="bold")
        fig.savefig(destination / (name + ".svg"), bbox_inches="tight")
        plt.close(fig)

    def bars(name, title, label, fields, complete):
        rows = tables[name]
        if not rows:
            return
        fig, axes = plt.subplots(1, len(fields), figsize=(5 * len(fields), max(3, len(rows) * .34 + 1.3)),
                                 squeeze=False, layout="constrained")
        for ax, field in zip(axes[0], fields):
            vals = [row[field] if row[field] is not None else float("nan") for row in rows]
            graph = ax.barh(range(len(rows)), vals, color="#167c80", height=.67)
            ax.set_yticks(range(len(rows)), [label(row) for row in rows], fontsize=8)
            ax.invert_yaxis()
            ax.bar_label(graph, fmt="%.2f", padding=3, fontsize=8)
            ax.margins(x=.22)
            ax.set_title(field)
            ax.spines[["top", "right"]].set_visible(False)
        save(fig, name, title, complete)

    def complete(name, size):
        return len(tables[name]) == size and all(r["scope"] == "complete" for r in tables[name])

    bars("rq1", "Real-bug detection (%) and cost", lambda r: f"{r['dataset']} / {r['backend']} / {r['method']}",
         ["RBDR", "AvTok_K"], complete("rq1", 14))
    bars("rq2", "Ablations on Defects4J (%)", lambda r: r["method"], ["GS", "RBDR"], complete("rq2", 5))
    bars("rq3", "Synthetic feedback (%)", lambda r: r["setting"], ["EMR", "SKR", "FAR"], complete("rq3", 3))
    stages = tables["rq4_stages"]
    if stages:
        fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
        edges = np.zeros(len(stages))
        for field, color in zip(("BCR", "BRI", "BTG", "ITE"), ("#264653", "#299487", "#edbf67", "#d06d4e")):
            values = np.array([r[field + "_K"] for r in stages])
            ax.barh(range(len(stages)), values, left=edges, color=color, label=field)
            edges += values
        ax.set_yticks(range(len(stages)), [r["setting"] for r in stages], fontsize=8)
        ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.09))
        save(fig, "rq4_stages", "Tokens per method (thousands)", complete("rq4_stages", 3))
    grid = tables["rq4_grid"]
    if grid:
        fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
        for ax, k in zip(axes, (2, 4, 8)):
            matrix = np.full((3, 3), np.nan)
            for row in grid:
                if row["K"] != k:
                    continue
                i, j = row["base"] // 2, row["enhance"] // 2
                matrix[i, j] = row["RBDR"]
                ax.text(j, i, f"{row['RBDR']:.2f}%\n{row['AvTok_K']:.2f}K", ha="center", va="center",
                        color="white" if row["RBDR"] > 50 else "#132d42", fontsize=9)
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
            ax.set(title=f"K = {k}", xlabel="Enhancement rounds", ylabel="Base rounds")
            ax.set_xticks(range(3), (1, 3, 5))
            ax.set_yticks(range(3), (1, 3, 5))
        save(fig, "rq4_grid", "Detection rate and token cost per method", complete("rq4_grid", 27))
    if tables["rq5_cases"]:
        bars("rq5_overlap", "Detection counts across both models", lambda r: r["method"],
             ["detected", "unique"], complete("rq5_overlap", 7))
        from .report import METHODS
        intersections = tables["rq5_intersections"]
        fig, (top, matrix) = plt.subplots(2, 1, figsize=(max(8, len(intersections) * .45), 5),
                                          sharex=True, layout="constrained", height_ratios=[2, 1.5])
        x = range(len(intersections))
        rects = top.bar(x, [v["cases"] for v in intersections],
                        color=["#dc7633" if v["methods"] == "kite" else "#167c80" for v in intersections])
        top.bar_label(rects, fontsize=8)
        top.margins(y=.15)
        top.set_ylabel("Cases")
        for i, item in enumerate(intersections):
            hits = [n for n, m in enumerate(METHODS) if m in item["methods"].split("+")]
            matrix.scatter([i] * len(METHODS), range(len(METHODS)), color="#dde6ea", s=13)
            matrix.plot([i] * len(hits), hits, color="#213d54", marker="o", markersize=5)
        matrix.set_yticks(range(len(METHODS)), METHODS, fontsize=8)
        matrix.invert_yaxis()
        matrix.set_xticks([i for i, item in enumerate(intersections) if item["methods"] == "none"], ["None"]
                          if any(v["methods"] == "none" for v in intersections) else [])
        save(fig, "rq5_intersections", "Exact sets of detecting methods", complete("rq5_overlap", 7))
