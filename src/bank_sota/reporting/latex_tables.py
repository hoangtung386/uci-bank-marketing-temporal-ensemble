"""booktabs LaTeX table with the best value per column in bold."""

from __future__ import annotations

from collections.abc import Sequence

# (key in row dict, header, higher_is_better)
Column = tuple[str, str, bool]


def booktabs_table(
    rows: Sequence[dict[str, float | str]],
    columns: Sequence[Column],
    caption: str,
    label: str,
    decimals: int = 4,
) -> str:
    best: dict[str, float] = {}
    for key, _, higher in columns:
        values = [float(r[key]) for r in rows]
        best[key] = max(values) if higher else min(values)

    header = " & ".join(["Model"] + [h for _, h, _ in columns])
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{l" + "c" * len(columns) + "}",
        "\\toprule",
        header + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        cells = [str(r["name"]).replace("_", "\\_")]
        for key, _, _ in columns:
            value = f"{float(r[key]):.{decimals}f}"
            if float(r[key]) == best[key]:
                value = f"\\textbf{{{value}}}"
            cells.append(value)
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)
