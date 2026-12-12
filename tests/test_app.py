"""Smoke tests for the Streamlit demo (uses Streamlit's headless AppTest; skipped if streamlit or the model is missing)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
st_testing = pytest.importorskip("streamlit.testing.v1")
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "phishing_rf.joblib").exists(), reason="model not trained")


def run(url):
    at = st_testing.AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    at.text_input[0].set_value(url); at.button[0].click(); at.run()
    return at


def test_phishing_like_url_is_flagged():
    at = run("http://sbi-kyc-update-login.verify-account-secure.top/index.php?id=88213")
    assert not at.exception and any("likely phishing" in e.value for e in at.error)


def test_simple_legit_url_is_not_flagged():
    at = run("https://www.google.com/")
    assert not at.exception and any("likely legitimate" in s.value for s in at.success)


def test_empty_and_overlong_input_do_not_crash():
    at = run("   "); assert not at.exception and at.info
    at = run("http://a.com/" + "x" * 3000); assert not at.exception and at.error


def test_garbage_input_does_not_crash():
    at = run("http://[::1"); assert not at.exception
