"""Data loading, URL normalisation and de-duplication helpers.

Everything here treats URLs strictly as *text*: nothing is ever opened or requested.

Label convention used everywhere in this project: 1 = phishing, 0 = legitimate.
"""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import tldextract

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

MENDELEY_FILE = RAW / "mendeley_dataset_phishing.csv"
URL_PHISH_FILE = RAW / "url_phish.csv"

# --- documented facts about the Mendeley dataset (Hannousse & Yahiouche, 2021) ---------
MENDELEY_ROWS = 11_430
MENDELEY_PER_CLASS = 5_715
MENDELEY_FEATURES = 87
# CSV column order follows the paper's f1..f87: 56 URL-based, 24 content-based, 7 external.
N_URL, N_CONTENT, N_EXTERNAL = 56, 24, 7

# --- offline public-suffix handling (no network access needed) --------------------------
_extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


def registered_domain(url: str) -> str:
    """eTLD+1, e.g. 'a.b.example.co.uk' -> 'example.co.uk'. IP hosts are returned as-is."""
    e = _extract(url)
    if e.suffix:
        return f"{e.domain}.{e.suffix}".lower()
    return e.domain.lower()  # IP address or unknown suffix


def hostname(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


def normalize_url(url: str) -> str:
    """Identity key for 'the same page': ignores scheme, leading www., host case and
    a trailing slash. Path/query case is preserved (it can matter)."""
    u = url.strip()
    u = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", u)
    u = re.sub(r"^www\d*\.", "", u, flags=re.I)
    host, sep, rest = u.partition("/")
    return (host.lower() + sep + rest).rstrip("/")


# --- loaders ----------------------------------------------------------------------------
def feature_groups(columns: list[str]) -> dict[str, list[str]]:
    """Split the 87 Mendeley feature columns into the paper's three classes."""
    feats = [c for c in columns if c not in ("url", "status", "label")]
    assert len(feats) == MENDELEY_FEATURES, f"expected 87 features, got {len(feats)}"
    return {
        "url": feats[:N_URL],
        "content": feats[N_URL:N_URL + N_CONTENT],
        "external": feats[N_URL + N_CONTENT:],
    }


def load_mendeley(path: Path = MENDELEY_FILE, validate: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["label"] = (df["status"] == "phishing").astype(int)
    if validate:
        assert df.shape == (MENDELEY_ROWS, MENDELEY_FEATURES + 3), df.shape  # url+87+status+label
        assert df["label"].value_counts().to_dict() == {
            0: MENDELEY_PER_CLASS, 1: MENDELEY_PER_CLASS}, "class balance differs from paper"
        assert not df.isna().any().any(), "unexpected missing values"
    return df


def load_url_phish(path: Path = URL_PHISH_FILE) -> pd.DataFrame:
    """Load URL-Phish (Mendeley record 10.17632/65z9twcx3r) and standardise columns.

    The record exists in more than one version (111,660 or 116,600 URLs); this loader accepts either.
    Columns: 22 numeric features + reference columns url, dom, tld + label (0 = benign, 1 = phishing).
    Column names are auto-detected case-insensitively.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download URL-Phish from "
            "https://data.mendeley.com/datasets/65z9twcx3r/1 and save the CSV there "
            "(see data/README.md).")
    df = pd.read_csv(path)
    lower = {c.lower(): c for c in df.columns}
    if "url" not in lower:
        raise ValueError(f"No 'url' column found. Columns: {list(df.columns)[:10]}...")
    label_col = next((lower[k] for k in ("label", "status", "class", "target") if k in lower), None)
    if label_col is None:
        raise ValueError(f"No label column found. Columns: {list(df.columns)}")
    df = df.rename(columns={lower["url"]: "url", label_col: "label"})
    if not pd.api.types.is_numeric_dtype(df["label"]):  # tolerate text labels
        df["label"] = df["label"].str.lower().map(
            {"phishing": 1, "malicious": 1, "bad": 1, "benign": 0, "legitimate": 0, "good": 0})
    df["label"] = df["label"].astype(int)
    assert set(df["label"].unique()) <= {0, 1}, "labels must be 0/1"
    return df


# --- cleaning ---------------------------------------------------------------------------
def add_keys(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["norm_url"] = out["url"].map(normalize_url)
    out["domain"] = out["url"].map(registered_domain)
    return out


def dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove exact and near-duplicate URLs. Returns (clean_df, report).

    Order of operations:
      1. drop rows whose normalised URL appears with BOTH labels (ambiguous ground truth);
      2. drop exact duplicate URL strings (keep first);
      3. drop near-duplicates (same normalised URL; keep first).
    """
    d = add_keys(df)
    rep = {"rows_in": len(d)}
    rep["exact_duplicate_rows"] = int(d["url"].duplicated().sum())
    g = d.groupby("norm_url")["label"].agg(["size", "nunique"])
    rep["near_duplicate_groups"] = int((g["size"] > 1).sum())
    rep["near_duplicate_rows_extra"] = int((g["size"] - 1).clip(lower=0).sum())
    conflict = g.index[g["nunique"] > 1]
    rep["label_conflict_groups"] = int(len(conflict))
    d = d[~d["norm_url"].isin(conflict)]
    d = d.drop_duplicates("url", keep="first")
    d = d.drop_duplicates("norm_url", keep="first")
    rep["rows_out"] = len(d)
    rep["rows_removed"] = rep["rows_in"] - rep["rows_out"]
    rep["class_counts_out"] = {int(k): int(v) for k, v in d["label"].value_counts().sort_index().items()}
    return d.reset_index(drop=True), rep
