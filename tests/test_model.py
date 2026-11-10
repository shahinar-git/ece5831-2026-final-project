import torch

from industrial_anomaly.model import ConvAutoencoder


def test_autoencoder_preserves_spatial_shape_and_output_range():
    model = ConvAutoencoder(in_channels=3, base_channels=8)
    image = torch.rand(2, 3, 64, 64)

    reconstruction = model(image)

    assert reconstruction.shape == image.shape
    assert torch.all((reconstruction >= 0) & (reconstruction <= 1))
