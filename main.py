import argparse
import os
import yaml

from utils import utils as U
from engine import Trainer, Trainer_tb, Trainer_tb_one


def parse_args():
    parser = argparse.ArgumentParser(
        description="DGG: Dynamic Gesture-Guided Pedestrian Intention Prediction via Dual-Stream Information Fusion"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dgg_fusion.yaml",
        help="Path to the YAML config file (or config name inside configs/).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["PIE", "JAAD", "PSI2.0", "PSI1.0"],
        help="Optional override for WORK_SET.dataset.",
    )
    parser.add_argument(
        "--gpus",
        type=int,
        nargs="+",
        default=None,
        help="Optional override for WORK_SET.gpus (e.g. --gpus 0 or --gpus 0 1).",
    )
    parser.add_argument(
        "--extract_mod",
        action="store_true",
        help="Extract and save train/val/test logits for Stage-3 decision-level fusion.",
    )
    parser.add_argument(
        "--test_only",
        action="store_true",
        help="Evaluate a trained checkpoint on the test set without training.",
    )
    parser.add_argument(
        "--decision",
        action="store_true",
        help="Run Stage-3 decision-level fusion using extracted predictions.",
    )
    return parser.parse_args()


def resolve_config_path(config_arg: str) -> str:
    candidates = [
        config_arg,
        f"{config_arg}.yaml",
        os.path.join("configs", config_arg),
        os.path.join("configs", f"{config_arg}.yaml"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"Config file not found: {config_arg}")


def main(opts):
    config_path = resolve_config_path(opts.config)
    config_name = os.path.splitext(os.path.basename(config_path))[0]

    with open(config_path, "r") as f:
        configs = yaml.safe_load(f)

    work_set = configs["WORK_SET"]
    if opts.dataset is not None:
        work_set["dataset"] = opts.dataset
    if opts.gpus is not None:
        work_set["gpus"] = opts.gpus

    dataset_name = work_set["dataset"]
    if dataset_name not in configs:
        raise KeyError(f"Dataset '{dataset_name}' section not found in {config_path}")

    args = dict(configs[dataset_name])
    for k, v in work_set.items():
        args[k] = v

    gate_type = args.get("gate_type", "single")
    is_decision = opts.decision or gate_type == "logist"
    args["extract_mod"] = opts.extract_mod
    args["decision_mode"] = is_decision
    args["config"] = config_name

    if gate_type == "single":
        trainer = Trainer(args)
    elif gate_type == "weight":
        trainer = Trainer_tb(args)
    else:
        trainer = Trainer_tb_one(args)

    if is_decision:
        trainer.decision_with_thresh()
        return

    if opts.extract_mod:
        prob_all, preds_all, uncertainty_all, label_all = trainer.extract()
    elif opts.test_only:
        prob_all, preds_all, uncertainty_all, label_all = trainer.test()
    else:
        trainer.start()
        prob_all, preds_all, uncertainty_all, label_all = trainer.test()

    if args.get("uncertainty", False) and len(prob_all) > 0:
        U.cal_metric_with_uncertainty(
            args["uncertainty"],
            args["uncertainty_thresh"],
            preds_all,
            prob_all,
            uncertainty_all,
            label_all,
        )


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    opts = parse_args()
    main(opts)
