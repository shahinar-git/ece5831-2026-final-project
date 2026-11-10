import numpy as np
from PIL import Image

from industrial_anomaly.data import MVTecDataset


def test_dataset_resizes_images_and_keeps_masks_binary(tmp_path):
    category = tmp_path / "bottle"
    (category / "train" / "good").mkdir(parents=True)
    (category / "test" / "good").mkdir(parents=True)
    (category / "test" / "scratch").mkdir(parents=True)
    (category / "ground_truth" / "scratch").mkdir(parents=True)

    Image.fromarray(np.full((20, 30, 3), 128, dtype=np.uint8)).save(
        category / "train" / "good" / "train.png"
    )
    Image.fromarray(np.zeros((20, 30, 3), dtype=np.uint8)).save(
        category / "test" / "good" / "good.png"
    )
    Image.fromarray(np.full((20, 30, 3), 255, dtype=np.uint8)).save(
        category / "test" / "scratch" / "defect.png"
    )
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[5:10, 10:15] = 255
    Image.fromarray(mask).save(category / "ground_truth" / "scratch" / "defect_mask.png")

    train = MVTecDataset(tmp_path, "bottle", "train", image_size=32)
    test = MVTecDataset(tmp_path, "bottle", "test", image_size=32)
    good = next(sample for sample in test if sample["label"].item() == 0)
    defect = next(sample for sample in test if sample["label"].item() == 1)

    assert train[0]["image"].shape == (3, 32, 32)
    assert 0.0 <= train[0]["image"].min() <= train[0]["image"].max() <= 1.0
    assert good["mask"].shape == (1, 32, 32)
    assert set(np.unique(defect["mask"].numpy())).issubset({0.0, 1.0})
