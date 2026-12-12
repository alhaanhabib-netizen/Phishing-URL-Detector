"""Phishing URL Detector - public demo.

Paste a URL, get a verdict and a probability. The URL is only ever treated as TEXT:
this app never opens, resolves or requests it, and it does not store what you paste.

Run locally:  streamlit run app/streamlit_app.py
(first run `PYTHONPATH=src python -m phishing_byop.train_final` if models/phishing_rf.joblib is missing)
"""
import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from phishing_byop import data as D  # noqa: E402
from phishing_byop import features as F  # noqa: E402

MODEL_PATH = ROOT / "models" / "phishing_rf.joblib"
REPO_URL = "https://github.com/alhaanhabib-netizen/Phishing-URL-Detector"
SHORTENERS = {"bit.ly", "qrco.de", "q-r.to", "t.co", "tinyurl.com", "is.gd", "rb.gy", "ow.ly", "cutt.ly", "shorturl.at"}
MAX_LEN = 2000

# Hand-written examples. The '.invalid' domain is reserved and can never exist. Nothing here is ever opened.
EXAMPLES = [
    ("Genuine: Wikipedia", "https://en.wikipedia.org/wiki/Phishing"),
    ("Genuine: IIT Roorkee", "https://www.iitr.ac.in/"),
    ("Phishing-style (made up)", "http://sbi-kyc-update-login.verify-account-secure.invalid/index.php?id=88213"),
    ("Phishing-style: IP + @", "http://192.168.4.7/paypal/login/verify.php"),
    ("Known weakness: genuine page flagged", "https://www.amazon.in/dp/B08N5WRWNW"),
]

st.set_page_config(page_title="Phishing URL Detector", page_icon="🎣")


@st.cache_resource
def load_model():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = joblib.load(MODEL_PATH)
    mismatch = any("version" in str(w.message).lower() for w in caught)
    return bundle, mismatch


def hints(url: str, f: dict) -> list[str]:
    """Plain-language things that stand out. These are simple rules, NOT the model's reasoning."""
    out = []
    if not f["is_https"]:
        out.append("The link does not use https.")
    if f["has_ip"]:
        out.append("The address is a raw IP address instead of a name.")
    if f["has_at"]:
        out.append("It contains an @ sign, which can hide the real destination.")
    if f["keyword_count"]:
        out.append(f"It contains {f['keyword_count']} of the words login / verify / update / bank.")
    if f["url_length"] > 75:
        out.append(f"It is long ({f['url_length']} characters).")
    if f["digit_ratio"] > 0.15:
        out.append(f"{f['digit_ratio']:.0%} of its characters are digits.")
    if f["num_hyphens"] >= 3:
        out.append(f"It has {f['num_hyphens']} hyphens.")
    if D.registered_domain(url) in SHORTENERS:
        out.append("It is a link-shortener address: the real destination is hidden, so this tool cannot judge it.")
    return out


def use_example(u: str) -> None:
    st.session_state["url_input"] = u
    st.session_state["run_check"] = True


st.title("🎣 Phishing URL Detector")
st.caption("BYOP 2026 · DSG IIT Roorkee · machine learning on the URL text only")
st.warning(
    "**Research prototype, not a security product.** It looks only at the *text* of a link and never opens it. "
    "It makes mistakes in both directions: real sites with long, digit-heavy https links are sometimes flagged, "
    "and phishing pages on legitimate platforms can look clean. Do not rely on it for decisions about money or passwords."
)

try:
    (bundle, version_mismatch) = load_model()
except Exception as exc:  # missing or unreadable model file
    st.error("The model file could not be loaded. If you run this yourself, rebuild it with "
             "`PYTHONPATH=src python -m phishing_byop.train_final`.")
    st.caption(f"Details: {type(exc).__name__}")
    st.stop()
model, meta = bundle["model"], bundle["meta"]
if version_mismatch or meta.get("sklearn") != sklearn.__version__:
    st.info(f"Note: the model was saved with scikit-learn {meta.get('sklearn')}, this server runs {sklearn.__version__}. "
            "Results should be the same, but rebuilding the model would remove this notice.")

st.write("**Try an example** (the links are only shown as text, never opened):")
cols = st.columns(2)
for i, (label, u) in enumerate(EXAMPLES):
    cols[i % 2].button(label, key=f"ex{i}", on_click=use_example, args=(u,), use_container_width=True)

url = st.text_input("…or paste a URL to check", placeholder="https://example.com/some/page", key="url_input")
st.caption("Please do not paste private links (for example ones containing passwords or tokens). "
           "The text is analysed in memory and is not saved by this app.")
clicked = st.button("Check URL", type="primary")
run = clicked or st.session_state.pop("run_check", False)

if run:
    url = url.strip()
    if not url:
        st.info("Please paste a URL first.")
    elif len(url) > MAX_LEN:
        st.error(f"That is longer than {MAX_LEN} characters; please paste a single URL.")
    else:
        f = F.extract(url)
        p = float(model.predict_proba(pd.DataFrame([f], columns=F.FEATURE_NAMES).to_numpy(float))[0, 1])
        st.code(url, language=None)           # shown as plain text, never as a clickable link
        if p >= 0.5:
            st.error(f"**Verdict: likely phishing**  ·  phishing probability {p:.0%}")
        else:
            st.success(f"**Verdict: likely legitimate**  ·  phishing probability {p:.0%}")
        st.progress(p)
        if 0.3 <= p <= 0.7:
            st.caption("The score is close to the middle, so the model is not sure about this one.")
        h = hints(url, f)
        st.subheader("Things that stand out")
        if h:
            for line in h:
                st.write("• " + line)
        else:
            st.write("Nothing unusual in the simple checks above.")
        with st.expander("The 10 numbers the model actually saw"):
            st.dataframe(pd.DataFrame({"feature": list(f), "value": [round(v, 3) if isinstance(v, float) else v for v in f.values()]}),
                         hide_index=True)

with st.expander("How good is this model?"):
    st.markdown(
        f"""
- Random Forest on 10 URL features, trained on **{meta['n_urls']:,} URLs** ({', '.join(f'{k}: {v:,}' for k, v in meta['trained_on'].items())}), trained {meta['trained_at']}.
- Honest numbers come from tests on websites the model had never seen (domain-wise cross-validation): on a 2020 dataset
  **F1 about 0.77** (precision 0.78, recall 0.76); on a 2024-25 dataset precision 0.70 and recall 0.86. This final model was trained on all
  data, so it cannot be scored on held-out data itself.
- Known weaknesses: it is poor on link shorteners, it flags some genuine sites with long https links (try the last example), and models
  trained only on 2020 data were clearly worse on 2024-25 phishing.
- Because phishing is rare in real traffic, a larger share of its alerts would be false than the precision above suggests.
"""
    )

st.divider()
st.caption(f"Code, data, notebooks and results: [{REPO_URL}]({REPO_URL})")
