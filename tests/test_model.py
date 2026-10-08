"""Sanity tests for the model code.

These tests use their OWN fixed settings, not config.yaml, so that experimenting with
config.yaml never breaks them. Whether a config is good enough is the quality gate's job.
"""

from src.evaluate import compute_metrics
from src.train import load_data, split_data, train_model

DATA = {
    "path": "data/jobs_sample.csv",
    "text_fields": ["title", "company_profile", "description", "requirements", "benefits"],
    "label": "fraudulent",
    "test_size": 0.25,
    "seed": 42,
}
MODEL = {"C": 1.0, "max_features": 10000, "ngram_max": 2, "class_weight": "balanced", "max_iter": 2000}


def test_data_loads_with_both_classes():
    texts, labels = load_data(DATA)
    assert len(texts) == len(labels) > 1000
    assert set(labels) == {0, 1}


def test_model_trains_and_beats_floor():
    texts, labels = load_data(DATA)
    x_train, x_test, y_train, y_test = split_data(DATA, texts, labels)
    model = train_model(MODEL, x_train, y_train)

    proba = model.predict_proba(x_test)
    assert proba.shape == (len(x_test), 2)
    assert ((proba >= 0) & (proba <= 1)).all()

    metrics = compute_metrics(y_test, model.predict(x_test))
    # A low floor: it catches broken code, not merely a weaker model.
    assert metrics["f1_fraud"] > 0.45
