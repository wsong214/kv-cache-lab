"""Summarize paired trials and draw quality and latency from results.csv."""

import argparse
import csv
from pathlib import Path
from statistics import mean, median


STRATEGIES = {
    "full": ("Full FP16", "#687889"),
    "eviction": ("Eviction", "#ba5a33"),
    "compression": ("INT8 storage", "#167d79"),
}
RESULT_FIELDS = (
    "strategy", "status", "paired_cases", "cache_slots", "stored_kv_bytes",
    "budget_bytes", "prompt_ppl", "tail_ppl", "recall_rate", "decode_ms_per_token",
    "cuda_peak_allocated_mib",
)


def write_csv(path, rows, fields):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(trials, planned_cases):
    from math import exp

    paired_cases = {
        case for case in range(planned_cases)
        if {row["strategy"] for row in trials if row["case"] == case} == set(STRATEGIES)
    }
    summary = []
    for strategy in STRATEGIES:
        row = {"strategy": strategy, "status": "not yet measured", "paired_cases": 0}
        rows = [r for r in trials if r["strategy"] == strategy and r["case"] in paired_cases]
        if rows:
            row.update(
                status="measured" if len(rows) == planned_cases else "partial",
                paired_cases=len(rows),
                cache_slots=rows[0]["cache_slots"],
                stored_kv_bytes=rows[0]["stored_kv_bytes"],
                budget_bytes=rows[0]["budget_bytes"],
                prompt_ppl=exp(sum(r["prompt_nll_sum"] for r in rows)
                               / sum(r["prompt_target_count"] for r in rows)),
                tail_ppl=exp(sum(r["tail_nll_sum"] for r in rows)
                             / sum(r["tail_target_count"] for r in rows)),
                recall_rate=mean(r["exact_recall"] for r in rows),
                decode_ms_per_token=median(r["decode_ms_per_token"] for r in rows),
                cuda_peak_allocated_mib=(
                    max(r["cuda_peak_allocated_mib"] for r in rows)
                    if rows[0]["cuda_peak_allocated_mib"] is not None else None
                ),
            )
        summary.append(row)
    return summary


def plot(results_file, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with results_file.open(newline="") as file:
        rows = list(csv.DictReader(file))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    fig.suptitle("KV Cache Lab · Quality and decode latency", fontweight="bold")
    metrics = (
        ("tail_ppl", "Tail perplexity ↓"),
        ("recall_rate", "Early fact recall ↑"),
        ("decode_ms_per_token", "Decode latency (ms/token) ↓"),
    )
    for axis, (field, title) in zip(axes, metrics):
        axis.set_title(title, fontsize=11, pad=12)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.2)
        axis.set_xticks(range(len(rows)), [STRATEGIES[r["strategy"]][0] for r in rows])
        axis.set_xlim(-0.55, len(rows) - 0.45)
        axis.tick_params(axis="x", labelsize=9)
        measured = False
        for index, row in enumerate(rows):
            if not row.get(field):
                continue
            value = float(row[field])
            bar = axis.bar(index, value, width=0.57, color=STRATEGIES[row["strategy"]][1])
            labels = {"tail_ppl": ".3f", "recall_rate": ".0%", "decode_ms_per_token": ".1f"}
            label = format(value, labels[field])
            axis.bar_label(bar, labels=[label], padding=3, fontsize=9)
            measured = True
        if measured:
            axis.margins(y=0.18)
            if field == "recall_rate":
                axis.set_ylim(0, 1.16)
                axis.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
        else:
            axis.text(0.5, 0.5, "Not yet measured", ha="center", va="center",
                      color="#56616b", transform=axis.transAxes)
            axis.set_yticks([])
    if rows and rows[0]["status"] != "not yet measured":
        count = int(rows[0]["paired_cases"])
        budget = next(int(row["budget_bytes"]) for row in rows if row["budget_bytes"])
        cases = "case" if count == 1 else "cases"
        caption = (f"Eviction and INT8 share a {budget / 2**20:g} MiB KV cap"
                   f" · Full FP16 reference · {count} paired {cases}")
        if rows[0]["status"] == "partial":
            caption += " · Partial run"
    else:
        caption = "Eviction and INT8 share a KV storage cap · Full FP16 is a reference"
    fig.supxlabel(caption, fontsize=10, color="#56616b")
    fig.savefig(path, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/results.csv"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    plot(args.results, args.out or args.results.with_name("quality_latency.png"))
