"""
CLI entry point for IVT Pipeline v2.

Usage:
    python -m ivt_pipeline_v2 plan experiment.yaml
    python -m ivt_pipeline_v2 analyze experiment.yaml --raw data1.xlsx data2.xlsx
    python -m ivt_pipeline_v2 summary experiment.yaml
"""

import argparse
import sys
import os
import logging

from .schema import load_config, print_summary
from .planner import run_planner
from .parser import process_file
from .analysis import run_analysis
from .plotting import generate_all_plots
from .multirep import run_multirep


def main():
    parser = argparse.ArgumentParser(
        prog="ivt_pipeline_v2",
        description="IVT Pipeline v2 — block-based experiment planning & analysis",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── plan ─────────────────────────────────────────────────────────
    p_plan = sub.add_parser("plan", help="Generate platemap and pipetting guide")
    p_plan.add_argument("config", help="Path to experiment YAML config")
    p_plan.add_argument("-o", "--output", help="Output platemap path (default: auto)")

    # ── analyze ──────────────────────────────────────────────────────
    p_analyze = sub.add_parser("analyze", help="Run full analysis on kinetic data")
    p_analyze.add_argument("config", help="Path to experiment YAML config")
    p_analyze.add_argument("--raw", nargs="+", help="Raw plate reader .xlsx files")
    p_analyze.add_argument("--reader", choices=["auto", "biotek", "varioskan"],
                           default=None, help="Plate reader type (default: from YAML or auto)")
    p_analyze.add_argument("--platemap", help="Path to platemap .xlsx (default: auto)")
    p_analyze.add_argument("--no-plots", action="store_true", help="Skip plot generation")

    # ── multirep ────────────────────────────────────────────────────
    p_mr = sub.add_parser("multirep", help="Aggregate biological replicates")
    p_mr.add_argument("config", help="Path to experiment YAML config")
    p_mr.add_argument("--reps", nargs="+", required=True,
                       help="Replicate specs as label:raw1,raw2[:platemap]. "
                            "Example: rep_a:data_a.xlsx rep_b:data_b.xlsx:pm_b.xlsx")
    p_mr.add_argument("--error", choices=["SEM", "SD"], default="SEM",
                       help="Error mode for cross-replicate aggregation")
    p_mr.add_argument("--reader", choices=["auto", "biotek", "varioskan"],
                       default=None, help="Plate reader type")

    # ── summary ──────────────────────────────────────────────────────
    p_summary = sub.add_parser("summary", help="Print config summary (no file I/O)")
    p_summary.add_argument("config", help="Path to experiment YAML config")

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "summary":
        config = load_config(args.config)
        print_summary(config)

    elif args.command == "plan":
        config = load_config(args.config)
        print_summary(config)
        output = args.output or None
        run_planner(config, output_path=output)

    elif args.command == "analyze":
        config = load_config(args.config)
        print_summary(config)

        output_dir = config["output_dir"]
        os.makedirs(output_dir, exist_ok=True)

        # Parse raw files if provided
        reader = args.reader or config.get("plate_reader", "auto")
        kinetic_csvs = []
        if args.raw:
            for xlsx in args.raw:
                if not os.path.isfile(xlsx):
                    print(f"WARNING: Raw file not found: {xlsx}")
                    continue
                results = process_file(xlsx, output_dir=output_dir, reader=reader)
                kinetic_csvs.extend([path for path, ch in results])

        # Determine platemap
        platemap = args.platemap
        if platemap is None:
            eid = config["experiment_id"]
            default_pm = f"experiment_platemap_{eid}.xlsx"
            if os.path.isfile(default_pm):
                platemap = default_pm

        # Run analysis
        result = run_analysis(
            config,
            kinetic_csvs=kinetic_csvs if kinetic_csvs else None,
            platemap_path=platemap,
        )

        # Generate plots
        if not args.no_plots:
            generate_all_plots(result, config, output_dir=output_dir)

        print(f"\n  Analysis complete. Results in {os.path.abspath(output_dir)}/")

    elif args.command == "multirep":
        config = load_config(args.config)
        print_summary(config)

        # Override reader if specified
        if args.reader:
            config["plate_reader"] = args.reader

        # Parse replicate specs: label:raw1,raw2[:platemap]
        replicates = []
        for spec in args.reps:
            parts = spec.split(":")
            if len(parts) < 2:
                print(f"ERROR: Invalid replicate spec '{spec}'. "
                      f"Use label:raw1,raw2[:platemap]")
                sys.exit(1)
            label = parts[0]
            raw_files = parts[1].split(",")
            platemap = parts[2] if len(parts) > 2 else None
            replicates.append({
                "label": label,
                "raw_files": raw_files,
                "platemap": platemap,
            })

        run_multirep(config, replicates, error_mode=args.error)


if __name__ == "__main__":
    main()
