# Phishing URL Detector (BYOP 2026, DSG IIT Roorkee)

Machine learning on URL text only (nothing is ever opened), plus a time-drift test:
train on 2020 URLs (Mendeley), test on 2024-25 URLs (URL-Phish).

## Layout
```
data/raw/            input CSVs (see data/README.md)
data/processed/      cleaned data written by the notebook
src/phishing_byop/   data.py: loaders, URL normalisation, de-duplication | features.py: URL feature extractor
notebooks/01_eda.ipynb   5-8 Dec: import, de-dup, class balance, domain structure, data checks, dataset comparison
notebooks/02_features_baselines.ipynb   11-14 Dec: feature extractor check, Logistic Regression + Random Forest, first results table
reports/results_first_baselines.csv   first results table (all numbers behind the notebook 02 tables)
reports/figures/     plots saved by the notebooks
tests/               pytest tests for data.py
```

## Run
```
pip install -r requirements.txt
python -m pytest -q tests
jupyter notebook notebooks/01_eda.ipynb
```

## Run on Google Colab
```
!git clone https://github.com/alhaanhabib-netizen/Phishing-URL-Detector.git
%cd Phishing-URL-Detector
!pip install -q tldextract
```
Then upload `url_phish.csv` into `data/raw/` (left panel, Files), open `notebooks/01_eda.ipynb` and run all cells.
Keep the folder structure (`src/`, `data/`, `notebooks/`): the notebook imports from `src/phishing_byop`.

## Status
- [x] 5-8 Dec: Mendeley and URL-Phish imported, de-duplicated, EDA notebook
- [x] 11-14 Dec: feature extractor (10 features from the proposal, 12 tests) + first Logistic Regression / Random Forest results
- [ ] decide: keep the 116,600-row URL-Phish version (update numbers in the report) or re-download the earlier one
- [ ] decide: keep the 10-feature list or add more features
- [ ] 17-19 Dec: proper evaluation (ROC curves, feature importance, benchmark comparison, mid-term summary)
- [ ] 23-28 Dec: time-drift experiment
