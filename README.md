# Phishing URL Detector (BYOP 2026, DSG IIT Roorkee)

Machine learning on the **text of a URL only** (a link is never opened), plus a time-drift test:
train on 2020 URLs (Mendeley), test on 2024-25 URLs (URL-Phish).

## Layout
```
data/raw/            input CSVs (see data/README.md)
data/processed/      cleaned data written by the notebooks (git-ignored)
src/phishing_byop/   data.py (loaders, URL normalisation, de-dup) | features.py (10 URL features) | train_final.py (demo model)
notebooks/           01_eda | 02_features_baselines | 03_evaluation | 04_drift_experiment
reports/             results_*.csv (all numbers behind the notebooks) and figures/
models/              phishing_rf.joblib (model used by the demo)
app/streamlit_app.py the demo: paste a URL, get a verdict and a probability
tests/               pytest tests (features, data cleaning, demo app)
```

## Run
```
pip install -r requirements.txt
python -m pytest -q tests
jupyter notebook notebooks/            # run 01, 02, 03, 04 in order
PYTHONPATH=src python -m phishing_byop.train_final   # only needed to rebuild models/phishing_rf.joblib
streamlit run app/streamlit_app.py
```
Notebooks 03 and 04 take about 5 minutes the first time and cache results in `reports/cache/`.

## Run on Google Colab
```
!git clone https://github.com/alhaanhabib-netizen/Phishing-URL-Detector.git
%cd Phishing-URL-Detector
!pip install -q tldextract
```
Upload `url_phish.csv` into `data/raw/`, open a notebook in `notebooks/` and run all cells. Keep the folder structure.

## Decisions
- URL-Phish: the 116,600-row file (a later version of the record than the 111,660 rows quoted in the proposal) is used.
- Features: the 10 features from the proposal, no more.
- The 337 registered domains that appear in both datasets are kept in both (notebook 04 reports the result without them as a supplementary check).

## Main results (all domain-wise, i.e. no website is in both training and test data)
| | Mendeley 2020 | URL-Phish 2024-25 |
|---|---|---|
| Random Forest F1 / ROC-AUC | 0.77 / 0.87 | 0.77 / 0.97 |
| Logistic Regression F1 | 0.69 | 0.63 |

Drift (2020 model tested on 2024-25): Random Forest recall 0.76 to 0.72 (not clearly different from zero change), Logistic Regression 0.63 to 0.43; a model trained on 2024-25 data is far better on 2024-25 data (ROC-AUC 0.97 vs 0.86); mixing in a small share of new data recovers most of the gap. Details and limits are in notebooks 03 and 04.

## Data sources and credit
- Mendeley "Web page phishing detection" (Hannousse & Yahiouche, DOI 10.17632/c2gw7fy2j4), CC BY 4.0. Paper: Hannousse & Yahiouche (2021), *Towards benchmark datasets for machine learning based website phishing detection*, Engineering Applications of Artificial Intelligence, arXiv:2010.12847.
- URL-Phish, Mendeley Data (DOI 10.17632/65z9twcx3r), CC BY 4.0; the 116,600-row version is used.
- Libraries: scikit-learn, pandas, tldextract, Streamlit.
No license has been chosen for this repository's own code yet; add one (for example MIT) if you want others to reuse it.

## Limits
URL-only models miss phishing on legitimate platforms and flag some genuine long https links; the two datasets differ in more than time; models are untuned; the demo is a research prototype, not a security tool.

## Status
- [x] 5-8 Dec: data import, de-duplication, EDA
- [x] 11-14 Dec: feature extractor + first models
- [x] 17-19 Dec: proper evaluation
- [x] 23-28 Dec: drift experiment (done early)
- [x] Streamlit demo (optional item, done early)
- [ ] README polish, final report, presentation (your part)
