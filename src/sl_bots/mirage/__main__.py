import argparse
from pathlib import Path

from .contract import read


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("squad-data", "squad-train", "league", "selfplay", "manifest", "compare", "export", "evaluate", "train", "dataset", "index", "extract",):
        sub = commands.add_parser(command)
        sub.add_argument("--run", type=Path, required=True)
        if command == "extract":
            sub.add_argument("--replay", type=Path)
        elif command == "league":
            sub.add_argument("--stage", required=True, choices=("series", "league"))
        elif command in ("manifest", "squad-train"):
            sub.add_argument("--previous-run", type=Path)
        elif command == "selfplay":
            sub.add_argument("--source", type=Path, required=True)
            sub.add_argument("--history", type=Path)
            sub.add_argument("--replay", type=Path)
            sub.add_argument("--central-critic", action="store_true")
        elif command == "train":
            sub.add_argument("--device", choices=["cuda"], required=True)
            group = sub.add_mutually_exclusive_group(required=True)
            group.add_argument("--seeds", nargs="+", type=int)
            group.add_argument("--smoke-only", action="store_true")
        elif command == "evaluate":
            sub.add_argument("--split", choices=["test"], required=True)
            sub.add_argument("--frozen", action="store_true", required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    baseline = read(run / "inputs/baseline.json")
    if baseline["run_id"] != run.name or baseline["purpose"] != "test_only":
        parser.error("run identity mismatch")
    if args.command == "squad-data":
        from .squad_data import prepare
        prepare(run)
    elif args.command == "squad-train":
        from .squad import train
        train(run, previous=args.previous_run)
    elif args.command == "league":
        from .league import train
        train(run, args.stage)
    elif args.command == "selfplay":
        from .selfplay import train_selfplay
        train_selfplay(run, args.source, args.replay, args.history, args.central_critic)
    elif args.command == "manifest":
        from .manifest import generate
        generate(run, baseline, args.previous_run)
    elif args.command == "extract":
        from .extract import extract
        extract(run, baseline, args.replay)
    elif args.command == "index":
        from .catalog import index
        index(run, baseline)
    elif args.command == "dataset":
        from .dataset import dataset
        dataset(run)
    elif args.command == "train":
        from .train import train
        train(run, args.device, args.seeds, args.smoke_only)
    elif args.command == "evaluate":
        from .evaluate import evaluate
        evaluate(run)
    elif args.command == "export":
        from .export import export
        export(run)
    elif args.command == "compare":
        from .evaluate import compare
        compare(run)


if __name__ == "__main__":
    main()
