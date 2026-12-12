import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishing_byop import features as F  # noqa: E402


def test_basic_counts():
    f = F.extract("https://secure-login.example.com/verify/account?id=123")
    assert f["is_https"] == 1 and f["has_ip"] == 0 and f["has_at"] == 0
    assert f["hostname_length"] == len("secure-login.example.com")
    assert f["num_dots"] == 2 and f["num_hyphens"] == 1
    assert f["keyword_count"] == 2                      # login, verify
    assert f["digit_ratio"] == pytest.approx(3 / len("https://secure-login.example.com/verify/account?id=123"))


def test_ip_detection():
    assert F.extract("http://192.168.1.1/login")["has_ip"] == 1
    assert F.extract("http://999.1.1.1/")["has_ip"] == 0                  # not a valid IPv4
    assert F.extract("http://[2001:db8::1]/x")["has_ip"] == 1
    assert F.extract("http://3232235777/")["has_ip"] == 1                 # single-number IPv4
    assert F.extract("http://example.com/192.168.1.1")["has_ip"] == 0     # IP only in the path
    assert F.extract("http://a1b2c3d4e5f6a7b8c9.com/")["has_ip"] == 0     # hex-looking, but not an IP


def test_at_symbol_and_scheme():
    assert F.extract("http://paypal.com@evil.com/")["has_at"] == 1
    assert F.extract("http://paypal.com@evil.com/")["is_https"] == 0
    assert F.extract("HTTPS://Example.COM")["is_https"] == 1
    assert F.extract("example.com/x")["is_https"] == 0                    # no scheme given


def test_entropy():
    assert F.shannon_entropy("") == 0 and F.shannon_entropy("aaaa") == 0
    assert F.shannon_entropy("ab") == pytest.approx(1.0)
    assert F.shannon_entropy("xk3q9zvjw") > F.shannon_entropy("google")   # random-looking > dictionary-like
    assert math.isfinite(F.extract("http://x.com")["hostname_entropy"])


def test_malformed_urls_do_not_crash():
    for u in ["", "   ", "http://", "http://[::1", "://", "http://exa mple.com", "\u00e9\u00e8://x"]:
        f = F.extract(u)
        assert list(f) == F.FEATURE_NAMES


def test_extract_df_shape():
    df = F.extract_df(["http://a.com", "https://b.org/x"])
    assert df.shape == (2, len(F.FEATURE_NAMES)) and list(df.columns) == F.FEATURE_NAMES
