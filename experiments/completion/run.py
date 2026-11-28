"""Command line for the completion experiments. Run `python run.py -h` for commands.

Typical order (see README.md):
  plan            freeze protocol.json and draws.csv (done once, committed)
  cache           build the African cache from raw NIfTI files
  run             train and evaluate one shard of stage 1 or stage 2
  choose-boost    after the two tuning runs, record the size-weight strength
  summarize       tables and figures from all finished runs (CPU is fine)
  final-test      once, after the method is frozen
"""
import argparse
import json
import sys
import time
from pathlib import Path

import completion as c


def source_checkpoint(path):
    path = Path(path)
    if path.is_dir():
        for name in ("best.pt", "weights.pt"):
            if (path / name).is_file():
                return path / name
        raise FileNotFoundError(f"No best.pt or weights.pt in {path}")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="write protocol.json and draws.csv (once)")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("cache", help="build the cache from raw BraTS-Africa NIfTI files")
    p.add_argument("--raw-root", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--include-test", action="store_true", help="only for the final test")

    p = sub.add_parser("tasks", help="list the runs in a stage or shard")
    p.add_argument("--stage", type=int, required=True)
    p.add_argument("--experiment", nargs="+", choices=["A", "B", "tune", "diagnosis"],
                   help="only these parts, e.g. --experiment A")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--of", type=int, default=1)

    p = sub.add_parser("run", help="train and evaluate one shard")
    p.add_argument("--stage", type=int, required=True)
    p.add_argument("--experiment", nargs="+", choices=["A", "B", "tune", "diagnosis"],
                   help="only these parts, e.g. --experiment A")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--of", type=int, default=1)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--runs-root", required=True)
    p.add_argument("--source", required=True, help="Elvis's source best.pt, or its folder")
    p.add_argument("--raw-root", help="build any missing cache entries first")
    p.add_argument("--hours", type=float, default=11.0, help="stop starting new runs after this")

    p = sub.add_parser("choose-boost", help="pick the size-weight strength from the tuning runs")
    p.add_argument("--runs-root", nargs="+", required=True)
    p.add_argument("--write", action="store_true", help="record the choice in protocol.json")

    p = sub.add_parser("summarize", help="tables and figures from finished runs")
    p.add_argument("--runs-root", nargs="+", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("describe-data", help="tumour volumes per patient with centre and scanner")
    p.add_argument("--cache-root", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("final-test", help="the single test-set evaluation")
    p.add_argument("--runs", nargs="+", required=True, help="run ids, e.g. standard_b00 standard_b20_d0")
    p.add_argument("--runs-root", nargs="+", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--confirm", required=True)

    args = parser.parse_args(argv)

    if args.command == "plan":
        draws = c.write_plan(force=args.force)
        print(f"Wrote {c.PROTOCOL_PATH.name} and {c.DRAWS_PATH.name} ({draws.draw.nunique()} draws)")

    elif args.command == "cache":
        target = c.read_target()
        splits = ["adaptation", "validation"] + (["test"] if args.include_test else [])
        ids = sorted(target.loc[target.split.isin(splits), "patient_id"])
        built = c.prepare_cache(ids, args.raw_root, args.cache_root)
        print(f"Cache ready for {len(ids)} patients ({built} newly built)")

    elif args.command == "tasks":
        tasks = c.shard(c.tasks_for_stage(c.load_protocol(), args.stage, args.experiment), args.shard, args.of)
        for task in tasks:
            print(task["run_id"], task["purpose"])
        print(f"{len(tasks)} runs")

    elif args.command == "run":
        ctx = c.Context(args.cache_root, args.runs_root, source_checkpoint(args.source))
        if args.raw_root:
            c.prepare_cache(ctx.development_ids(), args.raw_root, args.cache_root)
        tasks = c.shard(c.tasks_for_stage(ctx.protocol, args.stage, args.experiment), args.shard, args.of)
        print(f"Stage {args.stage}, shard {args.shard + 1} of {args.of}: {len(tasks)} runs on {ctx.device}")
        deadline = time.time() + args.hours * 3600
        for i, task in enumerate(tasks, 1):
            if time.time() > deadline:
                print("Time budget reached; rerun this shard to continue where it stopped.")
                break
            print(f"\n[{i}/{len(tasks)}] {task['run_id']} ({task['purpose']})", flush=True)
            c.run_task(task, ctx)

    elif args.command == "choose-boost":
        protocol = c.load_protocol()
        found = None
        for root in args.runs_root:
            try:
                found = c.choose_size_boost(root, protocol)
                break
            except FileNotFoundError:
                continue
        if found is None:
            sys.exit("Both tuning runs must be finished and in one runs folder")
        chosen, scores = found
        print("Validation macro Dice by boost:", json.dumps(scores), "-> chosen", chosen)
        if args.write:
            c.set_size_boost(chosen)
            print("Recorded in protocol.json; commit it before stage 2.")

    elif args.command == "summarize":
        c.summarize(args.runs_root, args.out)

    elif args.command == "describe-data":
        frame = c.describe_data(args.cache_root, args.out)
        print(f"Described {len(frame)} patients in {args.out}")

    elif args.command == "final-test":
        ctx = c.Context(args.cache_root, args.out, source_checkpoint(args.source))
        results = c.final_test(args.runs, ctx, args.runs_root, args.out, args.confirm)
        print(results.to_string(index=False))


if __name__ == "__main__":
    main()
