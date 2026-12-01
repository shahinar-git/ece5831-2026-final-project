"""Structural and pixel reconstruction anomaly scores."""

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity


def residual_map(image: torch.Tensor, reconstruction: torch.Tensor, ssim_weight: float = 0.5):
    """Return a per-pixel map blending channel-mean absolute error and SSIM dissimilarity."""
    if image.shape != reconstruction.shape:
        raise ValueError(f"Image/reconstruction shape mismatch: {image.shape} != {reconstruction.shape}")
    absolute = (image - reconstruction).abs().mean(dim=1, keepdim=True)
    image_np = image.detach().cpu().permute(0, 2, 3, 1).numpy()
    recon_np = reconstruction.detach().cpu().permute(0, 2, 3, 1).numpy()
    maps = []
    for original, rebuilt in zip(image_np, recon_np):
        _, similarity = structural_similarity(
            original, rebuilt, channel_axis=-1, data_range=1.0, full=True
        )
        if similarity.ndim == 3:
            similarity = similarity.mean(axis=-1)
        maps.append(np.clip(1.0 - similarity, 0.0, 1.0))
    structural = torch.from_numpy(np.stack(maps)).to(image.device, dtype=image.dtype)[:, None]
    structural = F.interpolate(structural, size=image.shape[-2:], mode="bilinear", align_corners=False)
    weight = float(np.clip(ssim_weight, 0.0, 1.0))
    return (1.0 - weight) * absolute + weight * structural


@torch.no_grad()
def collect_scores(model, loader, device, ssim_weight=0.5, *, include_examples=False):
    model.eval()
    image_scores, labels, masks, maps, paths = [], [], [], [], []
    images, reconstructions = [], []
    for batch in loader:
        image = batch["image"].to(device)
        reconstruction = model(image)
        if include_examples:
            images.extend(batch["image"].permute(0, 2, 3, 1).numpy())
            reconstructions.extend(reconstruction.cpu().permute(0, 2, 3, 1).numpy())
        anomaly_map = residual_map(image, reconstruction, ssim_weight)
        # Proposal's image decision uses a single global mean-squared residual;
        # SSIM plus absolute difference is reserved for the localization map.
        image_mse = (image - reconstruction).square().flatten(1).mean(1)
        image_scores.extend(image_mse.cpu().numpy().tolist())
        labels.extend(batch["label"].cpu().numpy().astype(int).tolist())
        masks.extend(batch["mask"].numpy())
        maps.extend(anomaly_map[:, 0].cpu().numpy())
        paths.extend(batch["path"])
    outputs = {
        "scores": np.asarray(image_scores), "labels": np.asarray(labels, dtype=int),
        "masks": np.asarray(masks)[:, 0], "maps": np.asarray(maps), "paths": paths,
    }
    if include_examples:
        outputs["images"] = np.asarray(images)
        outputs["reconstructions"] = np.asarray(reconstructions)
    return outputs
