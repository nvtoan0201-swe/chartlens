"""Export the same TV1 metrics to JSON, CSV and self-contained LaTeX tables."""

import csv
import json
from pathlib import Path
import re


def _csv(path, fields, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _tex(value):
    return re.sub(r"[\\{}%$&#_^~]", lambda m: {
        "\\": r"\textbackslash{}", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
    }.get(m[0], "\\" + m[0]), str(value))


def _table(headers, rows, caption):
    def line(cells):
        return " & ".join(_tex(cell) for cell in cells) + r" \\"

    columns = "l" + "r" * (len(headers) - 1)
    return "\n".join([
        r"\begin{table*}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{" + columns + "}", r"\hline", line(headers), r"\hline",
        *(line(row) for row in rows), r"\hline", r"\end{tabular}",
        r"\caption{" + _tex(caption) + "}", r"\end{table*}", "",
    ])


def _format(value, scale=1):
    return "N/A" if value is None else f"{scale * value:.2f}"


def _rate(value, count, total):
    return f"{_format(value, 100)} ({count}/{total})" if total else "N/A"


def _latex(metrics, comparisons):
    accuracy, costs = [], []
    for m in metrics:
        n, verified = m["n"], m["verified_n"]
        accuracy.append([
            m["config"], m["chart_type"], m["tables"],
            _rate(m["micro_acc5"], m["correct_n"], n), _format(m["macro_acc5"], 100),
            _format(m["mre"], 100), m["mre_n"],
        ])
        if m["chart_type"] == "overall":
            costs.append([
                m["config"], f"{verified}/{n}", _format(m["mean_model_calls"]),
                _format(m["mean_tool_calls"]), _rate(m["tool_use_rate"], m["tool_use_n"], verified),
                _rate(m["missing_rate"], m["missing_n"], n), _format(m["mean_latency_ms"]), m["latency_n"],
            ])
    text = _table(
        ["Config", "Chart type", "Tables", "Micro (correct/N)", "Macro", "MRE", "MRE N"],
        accuracy, "Micro and table-macro Acc@5% and mean relative error, all in percent. "
        "MRE uses valid numeric predictions with nonzero targets.",
    )
    text += _table(
        ["Config", "Verified", "Model", "Tools", "Tool use (%)", "Missing (%)", "Time (ms)", "Time N"],
        costs, "Mean call counts and tool use cover verified rows. Missing answers include failures. "
        "Time is averaged over recorded latencies. N/A indicates no observations.",
    )
    if comparisons:
        text += _table(
            ["Pair", "Acc@5%", "Delta (pp)", "95% lower", "95% upper"],
            [[c["pair"], c["metric"], _format(c["delta_pp"]), _format(c["lower_pp"]),
              _format(c["upper_pp"])] for c in comparisons],
            "Paired differences in percentage points with 95% bootstrap intervals over source tables.",
        )
    return text


def write_report(report, path):
    """Write aggregate tables and a separate per-ID trace checklist next to the JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics, comparisons = [], []
    for config, data in report["metrics"].items():
        for kind, values in [("overall", data["overall"]), *data["by_type"].items()]:
            metrics.append({"config": config, "chart_type": kind, **values})
    for pair, results in report["comparisons"].items():
        for metric, interval in results.items():
            low, high = interval["ci95_pp"]
            comparisons.append(dict(pair=pair, metric=metric, delta_pp=interval["delta_pp"],
                                    lower_pp=low, upper_pp=high))
    base = path.with_suffix("") if path.suffix == ".json" else path
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    _csv(f"{base}.metrics.csv", list(metrics[0]), metrics)
    _csv(f"{base}.comparisons.csv", ["pair", "metric", "delta_pp", "lower_pp", "upper_pp"], comparisons)
    _csv(f"{base}.trace.csv", ["id", "config", "reason"], report["trace_issues"])
    Path(f"{base}.tex").write_text(_latex(metrics, comparisons), encoding="utf-8")
