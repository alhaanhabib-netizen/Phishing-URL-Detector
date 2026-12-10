"""URL feature extractor.

Turns a raw URL *string* into numbers. Nothing is ever opened, resolved or requested.
The feature list is exactly the one in the project proposal:

    url_length, hostname_length, num_dots, num_hyphens, digit_ratio,
    has_ip, has_at, is_https, keyword_count, hostname_entropy
"""
from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlparse

import pandas as pd

KEYWORDS = ("login", "verify", "update", "bank")

FEATURE_NAMES = [
    "url_length",        # characters in the whole URL
    "hostname_length",   # characters in the hostname (no port)
    "num_dots",          # '.' anywhere in the URL
    "num_hyphens",       # '-' anywhere in the URL
    "digit_ratio",       # digits / URL length
    "has_ip",            # hostname is an IP address (IPv4, IPv6 or a single-number/hex IPv4)
    "has_at",            # '@' anywhere in the URL
    "is_https",          # scheme is https
    "keyword_count",     # how many of login/verify/update/bank appear (0-4)
    "hostname_entropy",  # Shannon entropy (bits per character) of the hostname
]

_IPV4 = re.compile(r"^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$")
_INT_IP = re.compile(r"^(\d{8,10}|0x[0-9a-f]{6,8})$", re.I)  # e.g. 3232235777 or 0xC0A80101


def shannon_entropy(s: str) -> float:
    """Bits per character. 0 for an empty or single-symbol string; random-looking text scores high."""
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def _is_ip(host: str) -> bool:
    if not host:
        return False
    m = _IPV4.match(host)
    if m:
        return all(int(g) <= 255 for g in m.groups())
    if ":" in host:                      # IPv6 literal (urlparse strips the brackets)
        return bool(re.fullmatch(r"[0-9a-f:.]+", host, re.I))
    return bool(_INT_IP.match(host))


def _parse(url: str) -> tuple[str, str]:
    """Return (scheme, hostname), tolerating missing schemes and malformed URLs."""
    u = url.strip()
    to_parse = u if "://" in u else "http://" + u
    try:
        p = urlparse(to_parse)
        host = (p.hostname or "").lower()
    except ValueError:                   # e.g. an unbalanced '[' in the host
        p, host = None, ""
    scheme = (p.scheme if p is not None else "").lower() if "://" in u else ""
    return scheme, host


def extract(url: str) -> dict:
    """Features for one URL (a dict keyed by FEATURE_NAMES)."""
    u = url.strip()
    scheme, host = _parse(u)
    n = len(u)
    low = u.lower()
    return {
        "url_length": n,
        "hostname_length": len(host),
        "num_dots": u.count("."),
        "num_hyphens": u.count("-"),
        "digit_ratio": (sum(ch.isdigit() for ch in u) / n) if n else 0.0,
        "has_ip": int(_is_ip(host)),
        "has_at": int("@" in u),
        "is_https": int(scheme == "https"),
        "keyword_count": sum(k in low for k in KEYWORDS),
        "hostname_entropy": shannon_entropy(host),
    }


def extract_df(urls) -> pd.DataFrame:
    """Features for many URLs, one row per URL, columns in FEATURE_NAMES order."""
    return pd.DataFrame([extract(u) for u in urls], columns=FEATURE_NAMES)
