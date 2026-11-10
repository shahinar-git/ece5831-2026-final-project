from industrial_anomaly.metrics import binary_metrics


def test_binary_metrics_match_confusion_counts():
    result = binary_metrics(labels=[0, 0, 1, 1], scores=[0.1, 0.8, 0.7, 0.9], threshold=0.5)

    assert result["tp"] == 2
    assert result["fp"] == 1
    assert result["tn"] == 1
    assert result["fn"] == 0
    assert result["accuracy"] == 0.75
    assert result["precision"] == 2 / 3
    assert result["recall"] == 1.0
