"""Tests for phishing_byop.data.  NOTE: the URL-Phish tests use a tiny SYNTHETIC file written to a
temp dir purely to test the loader code. It is not real data and no result depends on it."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishing_byop import data as D  # noqa: E402


def test_normalize_url():
    assert D.normalize_url("HTTP://www.Example.com/Path/") == "example.com/Path"
    assert D.normalize_url("https://example.com/Path") == "example.com/Path"


def test_registered_domain():
    assert D.registered_domain("http://a.b.example.co.uk/x") == "example.co.uk"
    assert D.registered_domain("http://secure.login.paypal.com.evil.net/") == "evil.net"
    assert D.registered_domain("http://174.138.36.47/banks") == "174.138.36.47"


def test_dedupe_exact_near_and_conflict():
    df = pd.DataFrame({
        "url": ["http://a.com/x", "http://a.com/x", "https://www.a.com/x/", "http://b.com", "http://b.com/", "http://c.com"],
        "label": [1, 1, 1, 0, 1, 0]})
    out, rep = D.dedupe(df)
    assert rep["exact_duplicate_rows"] == 1
    assert rep["label_conflict_groups"] == 1          # b.com appears with both labels -> dropped
    assert sorted(out["url"]) == ["http://a.com/x", "http://c.com"]


def test_mendeley_matches_paper():
    if not D.MENDELEY_FILE.exists():
        pytest.skip("Mendeley file not present")
    df = D.load_mendeley()                              # asserts shape / balance / no NaN
    g = D.feature_groups(df.columns.tolist())
    assert [len(g[k]) for k in ("url", "content", "external")] == [56, 24, 7]
    assert g["external"][-1] == "page_rank" and g["url"][0] == "length_url"


def test_url_phish_loader_with_synthetic_file(tmp_path):
    p = tmp_path / "fake_url_phish.csv"
    pd.DataFrame({"url": ["http://x.com/a", "http://y.org"], "dom": ["x", "y"], "tld": ["com", "org"],
                  "label": [1, 0]}).to_csv(p, index=False)
    df = D.load_url_phish(p)
    assert df["label"].tolist() == [1, 0] and "url" in df
    p2 = tmp_path / "fake2.csv"
    pd.DataFrame({"URL": ["http://x.com"], "Label": ["Phishing"]}).to_csv(p2, index=False)
    assert D.load_url_phish(p2)["label"].tolist() == [1]


def test_url_phish_missing_file_message():
    with pytest.raises(FileNotFoundError, match="mendeley.com/datasets/65z9twcx3r"):
        D.load_url_phish(Path("/nonexistent/url_phish.csv"))
