"""Command line: `cra run`, `cra report`, `cra download`, `cra benchmark`, `cra finetune`."""

from __future__ import annotations

import argparse

from cra.data import download_coco_images, load_mmeb_i2t
from cra.experiments import ExperimentConfig, run
from cra.report import write_summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="cra")
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser("run", help="run an experiment config")
    run_parser.add_argument("config")

    report_parser = commands.add_parser("report", help="summarize a results folder")
    report_parser.add_argument("results_dir")

    download_parser = commands.add_parser("download", help="fetch MMEB-eval COCO images")
    download_parser.add_argument("--task", default="MSCOCO_i2t")
    download_parser.add_argument("--n-queries", type=int, default=1000)
    download_parser.add_argument("--image-root", default="data/images")

    bench_parser = commands.add_parser("benchmark", help="time PGD and project run times")
    bench_parser.add_argument("configs", nargs="+")
    bench_parser.add_argument("--steps", type=int, default=5)

    finetune_parser = commands.add_parser("finetune", help="adversarially fine-tune with FARE")
    finetune_parser.add_argument("config")

    args = parser.parse_args(argv)
    if args.command == "run":
        out_dir = run(ExperimentConfig.from_yaml(args.config))
        print(write_summary(out_dir))
        print(f"\nWrote {out_dir}")
    elif args.command == "report":
        print(write_summary(args.results_dir))
    elif args.command == "download":
        queries = load_mmeb_i2t(args.task, limit=args.n_queries)
        failed = download_coco_images([q.image_path for q in queries], args.image_root)
        print(f"{len(queries) - len(failed)} images ready, {len(failed)} failed")
    elif args.command == "benchmark":
        from cra.benchmark import benchmark

        configs = [ExperimentConfig.from_yaml(path) for path in args.configs]
        print("\n".join(benchmark(configs, steps=args.steps)))
    elif args.command == "finetune":
        from cra.finetune import FinetuneConfig, finetune

        print(f"Wrote {finetune(FinetuneConfig.from_yaml(args.config))}")


if __name__ == "__main__":
    main()
