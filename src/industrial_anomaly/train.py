"""Train on fault-free samples and calibrate a normal-data threshold."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from .data import make_loaders, seed_everything
from .model import ConvAutoencoder
from .scoring import collect_scores


def train(args):
    noise_std = getattr(args, "noise_std", 0.02)
    if not 0 <= noise_std <= 1:
        raise ValueError("noise_std must be between 0 and 1")
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_loader, val_loader, _ = make_loaders(
        args.data_root, args.category, args.image_size, args.batch_size, args.seed
    )
    model = ConvAutoencoder(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.MSELoss()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    history = []
    for epoch in range(args.epochs):
        model.train()
        total, seen = 0.0, 0
        for batch in tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}", leave=False):
            image = batch["image"].to(device)
            optimizer.zero_grad(set_to_none=True)
            model_input = image
            if noise_std > 0:
                model_input = (image + noise_std * torch.randn_like(image)).clamp(0, 1)
            loss = criterion(model(model_input), image)
            loss.backward()
            optimizer.step()
            total += loss.item() * image.size(0)
            seen += image.size(0)
        train_loss = total / seen
        model.eval()
        val_total, val_seen = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                image = batch["image"].to(device)
                val_total += criterion(model(image), image).item() * image.size(0)
                val_seen += image.size(0)
        val_loss = val_total / val_seen
        history.append({"epoch": epoch + 1, "train_mse": train_loss, "val_mse": val_loss})
        print(f"epoch={epoch + 1:03d} train_mse={train_loss:.6f} val_mse={val_loss:.6f}")
        if val_loss < best_loss:
            best_loss = val_loss
            normal = collect_scores(model, val_loader, device, args.ssim_weight)["scores"]
            threshold = float(torch.quantile(torch.tensor(normal), args.threshold_quantile))
            torch.save({
                "model_state": model.state_dict(), "category": args.category,
                "image_size": args.image_size, "base_channels": args.base_channels,
                "threshold": threshold, "threshold_quantile": args.threshold_quantile,
                "noise_std": noise_std, "ssim_weight": args.ssim_weight, "seed": args.seed, "history": history,
            }, output)
    print(f"saved={output} normal_threshold={threshold:.6f} device={device}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/mvtec_anomaly_detection")
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--threshold-quantile", type=float, default=0.995)
    parser.add_argument("--ssim-weight", type=float, default=0.5)
    parser.add_argument("--noise-std", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="checkpoints/bottle_256.pt")
    parser.add_argument("--cpu", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    if not 0 < args.threshold_quantile < 1:
        raise SystemExit("--threshold-quantile must be between 0 and 1")
    train(args)


if __name__ == "__main__":
    main()
