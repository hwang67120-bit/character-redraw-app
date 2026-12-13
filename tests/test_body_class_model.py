import numpy as np
import pytest

from genai_lab.experiments import body_class_model as bcm

TAGS = ["1boy", "1girl", "flat_chest", "androgynous", "noise"]


def synthetic(n_per_class=40, seed=0):
    rng = np.random.default_rng(seed)
    centres = {"남성": [0.9, 0.05, 0.1, 0.1], "중성": [0.6, 0.3, 0.6, 0.6], "여성": [0.05, 0.9, 0.1, 0.1]}
    X, y = [], []
    for c, centre in centres.items():
        for _ in range(n_per_class):
            X.append(np.clip(np.array(centre + [0.5]) + rng.normal(0, 0.08, 5), 0, 1))
            y.append(c)

    return np.array(X, np.float32), y, list(range(len(y)))


def test_train_and_predict_without_sklearn_at_runtime():
    X, y, groups = synthetic()
    weights, report = bcm.train(X, y, groups, TAGS)
    assert report["accuracy"] > 0.9 and set(report["recall"]) == set(bcm.CLASSES)
    result = bcm.predict(weights, tuple(zip(TAGS, [0.6, 0.3, 0.6, 0.6, 0.5])))
    assert result["suggestion"] == "중성" and result["user_confirmation_required"] is True
    assert abs(sum(result["probabilities"].values()) - 1) < 0.01


def test_refuses_with_too_little_data():
    X, y, groups = synthetic(n_per_class=10)
    with pytest.raises(ValueError, match="자료 부족"):
        bcm.train(X, y, groups, TAGS)


def test_unsure_and_label_mismatch():
    X, y, groups = synthetic()
    weights, _ = bcm.train(X, y, groups, TAGS)
    weights = dict(weights, coef=[[0.0] * 5] * 3, intercept=[0.0, 0.0, 0.0])
    assert bcm.predict(weights, tuple(zip(TAGS, [0.5] * 5)))["suggestion"] is None     # 확률 1/3씩 → 모름
    with pytest.raises(ValueError):
        bcm.predict(weights, tuple(zip(["x"] * 5, [0.5] * 5)))


def test_duplicate_groups_keep_copies_together():
    a = np.zeros(256, bool)
    b = a.copy()
    b[:3] = True          # 거리 3 → 같은 묶음
    c = ~a                              # 거리 256 → 다른 묶음
    g = bcm.duplicate_groups([a, b, c])
    assert g[0] == g[1] != g[2]
