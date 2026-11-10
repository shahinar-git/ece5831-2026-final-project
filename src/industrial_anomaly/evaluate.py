"""Evaluate image and pixel anomaly scores on an MVTec AD test split."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .data import MVTecDataset, seed_everything
from .metrics import evaluate_outputs
from .model import ConvAutoencoder
from .scoring import collect_scores
from .visualization import save_diagnostic_panels, save_roc_plot
from torch.utils.data import DataLoader


def evaluate(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    category = args.category or checkpoint["category"]
    if category != checkpoint["category"]:
        raise ValueError("Evaluation category must match the category used to train the checkpoint")
    seed_everything(checkpoint["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = ConvAutoencoder(base_channels=checkpoint["base_channels"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    dataset = MVTecDataset(args.data_root, category, "test", checkpoint["image_size"])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    output = collect_scores(model, loader, device, checkpoint["ssim_weight"])
    output["images"] = np.stack([
        dataset._image_tensor(Path(path)).permute(1, 2, 0).numpy() for path in output["paths"]
    ])
    metrics = evaluate_outputs(output, checkpoint["threshold"])
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (report_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "label", "score", "prediction"])
        writer.writeheader()
        for path, label, score in zip(output["paths"], output["labels"], output["scores"]):
            writer.writerow({"path": path, "label": int(label), "score": float(score),
                             "prediction": int(score >= checkpoint["threshold"])})
    save_diagnostic_panels(output, report_dir / "figures", args.panel_count)
    if len(np.unique(output["labels"])) == 2:
        save_roc_plot(output["labels"], output["scores"], report_dir / "image_roc.png")
    print(json.dumps(metrics, indent=2))
    print(f"reports={report_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/mvtec_anomaly_detection")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--category", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--panel-count", type=int, default=8)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
