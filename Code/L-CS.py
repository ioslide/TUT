import argparse
import csv
import gc
import sys
from pathlib import Path

import torch
from loguru import logger
from tqdm import trange

import methods
from conf import get_cfg
from core.model import build_model
from data import build_imagenetc_loader


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate_loader(model, loader, device):
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images, y=labels).detach()
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.numel()
    return correct / max(total, 1)


def write_rows(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(cfg, device):
    source_model = build_model(cfg).to(device)
    adapter_module = getattr(methods, cfg.ADAPTER.NAME)
    model = adapter_module.setup(source_model, cfg).to(device)

    base_info = {
        "method": cfg.ADAPTER.NAME,
        "dataset": cfg.CORRUPTION.DATASET,
        "model": cfg.MODEL.ARCH,
        "batch_size": cfg.TEST.BATCH_SIZE,
        "seed": cfg.SEED,
        "order": cfg.CORRUPTION.ORDER_NUM,
    }
    summary = dict(base_info)
    details = []

    for round_index in trange(cfg.TEST.ROUNDS, desc=cfg.ADAPTER.NAME):
        accuracies = []
        detail = dict(base_info, round=round_index)
        for corruption in cfg.CORRUPTION.TYPE:
            loader = build_imagenetc_loader(
                cfg.DATA_DIR,
                corruption,
                cfg.CORRUPTION.SEVERITY[0],
                cfg.TEST.BATCH_SIZE,
                cfg.CORRUPTION.NUM_EX,
                cfg.TEST.NUM_WORKERS,
            )
            accuracy = evaluate_loader(model, loader, device)
            accuracies.append(accuracy)
            detail[corruption] = round(accuracy * 100, 4)
            logger.info(
                "round={} corruption={} accuracy={:.2f}",
                round_index,
                corruption,
                accuracy * 100,
            )
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        round_accuracy = 100 * sum(accuracies) / len(accuracies)
        detail["Avg"] = round(round_accuracy, 4)
        summary[f"round_{round_index}"] = round(round_accuracy, 4)
        details.append(detail)
        logger.info("round={} avg_accuracy={:.2f}", round_index, round_accuracy)

    round_values = [summary[f"round_{i}"] for i in range(cfg.TEST.ROUNDS)]
    summary["Avg"] = round(sum(round_values) / len(round_values), 4)
    run_name = (
        f"{cfg.ADAPTER.NAME}_order{cfg.CORRUPTION.ORDER_NUM}"
        f"_seed{cfg.SEED}_rounds{cfg.TEST.ROUNDS}"
    )
    write_rows(Path(cfg.OUTPUT_DIR) / "detail" / f"{run_name}.csv", details)
    write_rows(Path(cfg.OUTPUT_DIR) / f"{run_name}.csv", [summary])
    return summary


def parse_args():
    parser = argparse.ArgumentParser("Long-horizon ImageNet-C test-time adaptation")
    parser.add_argument("-acfg", "--adapter-config-file", required=True)
    parser.add_argument("-dcfg", "--dataset-config-file", required=True)
    parser.add_argument("-ocfg", "--order-config-file", required=True)
    parser.add_argument("-mcfg", "--model-config-file", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = get_cfg()
    for path in (
        args.adapter_config_file,
        args.dataset_config_file,
        args.order_config_file,
        args.model_config_file,
    ):
        cfg.merge_from_file(path)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    if cfg.CORRUPTION.DATASET != "imagenet":
        raise ValueError("This public entrypoint currently supports ImageNet-C only")
    if len(cfg.CORRUPTION.SEVERITY) != 1:
        raise ValueError("Exactly one corruption severity must be configured")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; pass --device cpu for smoke tests")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    Path(cfg.LOG_DIR).mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if cfg.DEBUG else "INFO")
    logger.add(Path(cfg.LOG_DIR) / f"{cfg.ADAPTER.NAME}.log", level="DEBUG")
    seed_everything(cfg.SEED)
    logger.info("configuration:\n{}", cfg)
    evaluate(cfg, device)


if __name__ == "__main__":
    main()
