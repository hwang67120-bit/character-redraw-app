import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import lash_app_path_trial as ap  # noqa: E402


def test_insert_after_identity_sentence_only():
    p = "style words. Adult. Image 1: purple eyes; fair skin; fang. Keep face/colours. Full-body view."
    out = ap.insert_after_identity(p, "LASH.")
    assert out == "style words. Adult. Image 1: purple eyes; fair skin; fang. LASH. Keep face/colours. Full-body view."
    assert out.replace("LASH. ", "") == p


def test_insert_refuses_without_identity_sentence():
    with pytest.raises(ValueError):
        ap.insert_after_identity("no identity here.", "LASH.")
