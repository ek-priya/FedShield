"""
FedShield - scripts/run_federated_training.py

Main command-line entry point for federated training (Flower + FedAvg, 3 organizations).

It is a thin wrapper over federated_learning.experiment_manager.run_experiment(), which:
  preflight checks -> Phase 5 training_manager (server + 3 client processes) -> evaluation of the saved
  global model -> experiment record.

Examples (from the FedShield folder):
  python scripts\\run_federated_training.py --check --dataset synthetic
  python scripts\\run_federated_training.py --dataset synthetic --prepare --rounds 3 --local-epochs 1
  python scripts\\run_federated_training.py --dataset cicids2017 --prepare --rounds 3
  python scripts\\run_federated_training.py --list
  python scripts\\run_federated_training.py --show latest
  python scripts\\run_federated_training.py --verify latest

--dataset current (default) uses whatever dataset_manager build prepared last.
--prepare runs the real Phase 2 build first. WARNING: it overwrites data\\clients\\* and the shared preprocessor.
--threshold affects the FINAL evaluation only (the Phase 5 training manager evaluates at 0.5).
Exit code: 0 on success, 1 on failure, 130 if interrupted.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import constants as C  # noqa: E402
from federated_learning.evaluation import DEFAULT_THRESHOLD  # noqa: E402
from federated_learning.experiment_manager import (  # noqa: E402
    DATASET_CHOICES,
    DEFAULT_VALIDATION_FRACTION,
    format_experiment_list,
    format_experiment_summary,
    format_preflight,
    get_latest_experiment_id,
    list_experiments,
    load_experiment,
    run_experiment,
    run_preflight_checks,
    verify_experiment,
)
from machine_learning.evaluate_mlp import format_mlp_evaluation  # noqa: E402


def _resolve_id(text: str) -> str:
    """Turn 'latest' into the newest experiment id."""
    if text.lower() == "latest":
        experiment_id = get_latest_experiment_id()
        if experiment_id is None:
            raise FileNotFoundError("No experiments found yet.")
        return experiment_id
    return text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run FedShield federated training (Flower + FedAvg).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="only run the preflight checks")
    mode.add_argument("--list", action="store_true", help="list saved experiments")
    mode.add_argument("--show", metavar="EXPERIMENT_ID", help="show one saved experiment ('latest' allowed)")
    mode.add_argument("--verify", metavar="EXPERIMENT_ID", help="re-evaluate a saved experiment's model ('latest' allowed)")

    parser.add_argument("--dataset", choices=DATASET_CHOICES, default="current",
                        help="synthetic | cicids2017 | current (default: the dataset prepared last)")
    parser.add_argument("--prepare", action="store_true",
                        help="build the three client datasets first (overwrites data\\clients\\*)")
    parser.add_argument("--strategy", choices=["iid", "balanced", "non_iid"], default=None,
                        help="partition strategy for --prepare (default non_iid)")
    parser.add_argument("--rounds", type=int, default=None, help="federated rounds (default from settings)")
    parser.add_argument("--local-epochs", type=int, default=None, help="local epochs per round (default from settings)")
    parser.add_argument("--batch-size", type=int, default=None, help="local batch size (default from settings)")
    parser.add_argument("--learning-rate", type=float, default=None, help="Adam learning rate (default from settings)")
    parser.add_argument("--seed", type=int, default=None, help="random seed for training (and for --prepare)")
    parser.add_argument("--validation-fraction", type=float, default=None,
                        help=f"share of each client's training rows kept for local validation (default {DEFAULT_VALIDATION_FRACTION})")
    parser.add_argument("--min-successful-clients", type=int, default=None, help="default 2")
    parser.add_argument("--no-pos-weight", action="store_true", help="do not weight classes in the local loss")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="FINAL evaluation threshold (default 0.5)")
    parser.add_argument("--client-tests", action="store_true", help="also evaluate on each client's own test.csv")
    parser.add_argument("--no-promote", action="store_true", help="do not copy the model to models\\global\\global_mlp.pt")
    parser.add_argument("--no-deep-check", action="store_true", help="skip the per-client data/leakage check")
    parser.add_argument("--name", default=None, help="optional label stored in the experiment record")
    parser.add_argument("--limit", type=int, default=20, help="rows shown by --list")
    parser.add_argument("--quiet", action="store_true", help="do not stream the server progress")
    return parser


def _print_checks(rows: list) -> None:
    for row in rows:
        detail = f"  ({row['detail']})" if row["detail"] else ""
        print(f"[{'PASS' if row['passed'] else 'FAIL'}] {row['check']}{detail}")


def main(argv=None) -> int:
    """Return 0 on success and a non-zero code on any failure."""
    args = build_parser().parse_args(argv)
    try:
        if args.list:
            print(format_experiment_list(list_experiments(limit=args.limit)))
            return 0

        if args.show:
            record = load_experiment(_resolve_id(args.show))
            print(format_experiment_summary(record))
            metrics = (record.get("final_evaluation") or {}).get("metrics")
            if metrics:
                print("\nFull final evaluation\n" + "-" * 70)
                print(format_mlp_evaluation(metrics))
            return 0

        if args.verify:
            experiment_id = _resolve_id(args.verify)
            outcome = verify_experiment(experiment_id)
            print(f"Verifying {experiment_id}")
            _print_checks(outcome["checks"])
            passed = sum(c["passed"] for c in outcome["checks"])
            print(f"\n{passed} of {len(outcome['checks'])} checks passed.")
            return 0 if outcome["ok"] else 1

        if args.check:
            preflight = run_preflight_checks(args.dataset, not args.no_deep_check,
                                             args.validation_fraction or DEFAULT_VALIDATION_FRACTION, args.seed)
            print(format_preflight(preflight))
            return 0 if preflight["ok"] else 1

        if args.strategy and not args.prepare:
            print("NOTE: --strategy is ignored without --prepare (the existing client datasets keep their partition).")
        print(f"Starting FedShield federated experiment | dataset: {args.dataset} | prepare: {args.prepare}")
        record = run_experiment(
            dataset=args.dataset, prepare=args.prepare, strategy=args.strategy, num_rounds=args.rounds,
            local_epochs=args.local_epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
            random_seed=args.seed, validation_fraction=args.validation_fraction,
            min_successful_clients=args.min_successful_clients,
            use_pos_weight=False if args.no_pos_weight else None, threshold=args.threshold,
            promote=not args.no_promote, deep_check=not args.no_deep_check, client_tests=args.client_tests,
            show_progress=not args.quiet, name=args.name,
        )
        print()
        print(format_experiment_summary(record))
        metrics = (record.get("final_evaluation") or {}).get("metrics")
        if record["status"] == C.RUN_STATUS_COMPLETED and metrics:
            print("\nFull final evaluation of the saved global model\n" + "-" * 70)
            print(format_mlp_evaluation(metrics))
        return 0 if record["status"] == C.RUN_STATUS_COMPLETED else 1
    except KeyboardInterrupt:
        print("\nInterrupted. The experiment was recorded as failed (interrupted).")
        return 130
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())