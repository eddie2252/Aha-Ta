from pathlib import Path

from engine.benchmark import (
    APP_FITNESS,
    SENSITIVITY,
    real_instances,
    quality,
    summarize,
    write_csv,
    _print_table,
)


def main():
    instances = real_instances(count=30, seed=174)
    configurations = {"default": APP_FITNESS, **SENSITIVITY}
    rows = []

    for name, fitness in configurations.items():
        print(f"\nRunning configuration: {name}", flush=True)

        rows.extend(
            quality(
                instances=instances,
                seeds=30,
                fitness=fitness,
                label=name,
            )
        )

    summary = summarize(rows)
    out = Path("results/sensitivity_final")

    out.mkdir(parents=True, exist_ok=True)

    write_csv(out / "sensitivity_runs.csv", rows)
    write_csv(out / "sensitivity_summary.csv", summary)

    _print_table(
        "SENSITIVITY ANALYSIS",
        summary,
        [
            "class",
            "method",
            "runs",
            "success_rate",
            "mean_gap_pct",
            "mean_evaluations",
            "mean_ms",
            "violations",
        ],
    )

    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()