import numpy as np
import pandas as pd
import pytest

from roman_explorer.data.dataset import label_kind
from roman_explorer.data.splits import assign_splits, split_report
from roman_explorer.data.transforms import to_model_input
from roman_explorer.eval.knn import KNNScorer
from roman_explorer.eval.metrics import per_type_metrics, recovery_curve, summary_metrics
from roman_explorer.models.baselines import PCAKNN, PCAIsolationForest
from roman_explorer.synth import inject


def _index(n_cells=20, per_cell=50, seed=0):
    rng = np.random.default_rng(seed)
    cells = np.repeat(np.arange(n_cells), per_cell)
    return pd.DataFrame(
        {
            "gid": np.arange(len(cells)),
            "healpix": cells,
            "truth_type": rng.choice(["galaxy", "star", "unmatched"], len(cells)),
            "bright_dist": rng.uniform(0, 500, len(cells)),
        }
    ).assign(kind=lambda d: label_kind(d))


def test_label_kind():
    df = pd.DataFrame(
        {"truth_type": ["galaxy", "star", "unmatched", "unmatched"], "bright_dist": [1, 1, 10, 900]}
    )
    assert label_kind(df).tolist() == ["galaxy", "star", "spike", "other"]


def test_splits_disjoint_by_cell_and_roughly_proportional():
    idx = _index()
    split = assign_splits(idx, seed=1)
    rep = split_report(idx, split)  # asserts disjoint cells
    frac = rep["cutouts"] / rep["cutouts"].sum()
    assert frac["train"] == pytest.approx(0.7, abs=0.1)
    assert set(split.unique()) == {"train", "val", "test"}


def test_splits_deterministic():
    idx = _index()
    assert assign_splits(idx, seed=3).equals(assign_splits(idx, seed=3))


def test_to_model_input_monotonic_and_bounded():
    x = np.array([-10.0, 0.0, 10.0, 1e4], dtype=np.float32)
    y = to_model_input(x)
    assert np.all(np.diff(y) > 0)
    assert y[1] == 0.0
    assert y[-1] < 3.0


@pytest.mark.parametrize("fn", [inject.cosmic_ray, inject.trail, inject.hot_column])
def test_artefacts_add_flux_without_mutating(fn):
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, (64, 64)).astype(np.float32)
    before = base.copy()
    out = fn(base, rng, 50.0)
    assert np.array_equal(base, before)
    assert (out - base).max() > 20
    assert (out - base).min() >= 0


def test_anomalies_inject_near_peak_amplitude():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:64, :64]
    blob = 50 * np.exp(-((xx - 32) ** 2 + (yy - 32) ** 2) / 8.0).astype(np.float32)
    host = blob + rng.normal(0, 1, (64, 64)).astype(np.float32)
    for out in (
        inject.merger(host, blob, rng, 20.0),
        inject.point_on_galaxy(host, blob, rng, 20.0),
        inject.arc(host, rng, 20.0),
    ):
        added = out - host
        assert 10.0 < added.max() <= 20.0 + 1e-3


def test_knn_scorer_euclidean_and_cosine():
    bank = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    knn = KNNScorer(k=1, metric="euclidean").fit(bank)
    d, i = knn.kneighbors(np.array([[0.9, 0.1]], dtype=np.float32))
    assert i[0, 0] == 1
    assert d[0, 0] == pytest.approx(np.hypot(0.1, 0.1), rel=1e-4)
    cos = KNNScorer(k=1, metric="cosine").fit(bank[1:])
    assert cos.score(np.array([[2.0, 0.0]], dtype=np.float32))[0] == pytest.approx(0.0, abs=1e-6)


def _toy_meta(scores_pos_shift=3.0, seed=0):
    rng = np.random.default_rng(seed)
    meta = pd.DataFrame(
        {
            "label": ["normal"] * 500 + ["arc"] * 100 + ["trail"] * 100,
            "group": ["normal"] * 500 + ["anomaly"] * 100 + ["artefact"] * 100,
            "strength": np.r_[np.full(500, np.nan), np.geomspace(2, 50, 100), np.full(100, 10.0)],
        }
    )
    scores = rng.normal(0, 1, len(meta))
    scores[500:600] += scores_pos_shift
    return scores, meta


def test_metrics_separate_easy_case():
    scores, meta = _toy_meta()
    per = per_type_metrics(scores, meta)
    assert per.loc["arc", "auroc"] > 0.95
    assert per.loc["trail", "auroc"] == pytest.approx(0.5, abs=0.1)
    summ = summary_metrics(scores, meta)
    assert summ["anomaly_auroc"] > 0.95
    assert 0 <= summ["anomaly_precision_at_50"] <= 1


def test_recovery_curve_bins():
    scores, meta = _toy_meta()
    curve = recovery_curve(scores, meta, "arc", np.geomspace(2, 50, 4))
    assert curve["n"].sum() == 100
    assert curve["recovered"].between(0, 1).all()


@pytest.mark.parametrize("cls", [PCAIsolationForest, PCAKNN])
def test_baselines_flag_outliers(cls):
    rng = np.random.default_rng(0)
    train = rng.normal(0, 1, (300, 16, 16)).astype(np.float32)
    normal = rng.normal(0, 1, (50, 16, 16)).astype(np.float32)
    weird = normal.copy()
    weird[:, 6:10, 6:10] += 200
    model = cls(n_components=8, seed=0).fit(train)
    assert model.score(weird).mean() > model.score(normal).mean()
