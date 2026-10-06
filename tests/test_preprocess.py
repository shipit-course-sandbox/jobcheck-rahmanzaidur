"""Tests for src/preprocess.py. Run with:  python -m pytest"""

from src.preprocess import tokenize


def test_tokenize_lowercases_and_splits_on_punctuation():
    assert tokenize("Data Scientist, NYC!") == ["data", "scientist", "nyc"]


def test_tokenize_keeps_numbers():
    assert tokenize("Earn $500 per week in 2024") == ["earn", "500", "per", "week", "in", "2024"]
