import numpy as np

from src.eval.metrics import bootstrap_ci, scores


def test_scores_perfect_and_confusion():
    r = scores([0, 0, 1, 1], [0, 1, 1, 1])
    assert r["acc"] == 0.75
    assert r["confusion"] == [[1, 1], [0, 2]]


def test_group_bootstrap_wider_than_clip_bootstrap():
    # two big trials, one all-correct and one all-wrong: clip bootstrap underestimates spread
    y = np.array([1] * 20 + [0] * 20)
    p = np.array([1] * 20 + [1] * 20)
    g = np.array(["a"] * 20 + ["b"] * 20)
    clip = bootstrap_ci(y, p, n_boot=500)["acc_ci"]
    grp = bootstrap_ci(y, p, groups=g, n_boot=500)["acc_ci"]
    assert (grp[1] - grp[0]) > (clip[1] - clip[0])
