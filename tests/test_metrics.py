from semguard.metrics import binary_metrics


def test_binary_metrics():
    m = binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)
    assert m["tp"] == 2 and m["fp"] == 0 and m["fn"] == 0
    assert m["recall"] == 1.0
