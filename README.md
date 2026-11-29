# ECG Arrhythmia Beat Classifier
Classifies single-lead ECG heartbeats from the MIT-BIH Arrhythmia Database into AAMI
classes: **N** (normal), **S** (supraventricular), **V** (ventricular), **F** (fusion), **Q** (unknown).
No deep learning frameworks. Everything runs on a normal laptop CPU.

> **Research prototype. Not a medical device.** Do not use it for diagnosis or any clinical decision.

## Quick start

### 1. Environment (Python 3.10+)

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# If activation is blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python download_data.py        # ~100 MB from PhysioNet into data/mitdb
python data.py 100             # optional sanity check on one record
python features.py             # preprocess + features -> data/features.csv (a few minutes)
python train.py --quick        # first pass, then drop --quick for the full grid
python evaluate.py             # metrics, confusion matrices, feature importance
streamlit run app.py           # the demo app
```

Optional SHAP: `pip install shap` then `python evaluate.py --shap`.

## Project structure

```
ecg-arrhythmia/
  config.py          paths, DS1/DS2 records, AAMI map, filter and window settings
  download_data.py   step 1: download MIT-BIH with wfdb
  data.py            step 2 + 4: loading, filtering, R-peaks, segmentation, DS1/DS2 split
  features.py        step 3: RR, morphology, QRS width and wavelet features -> CSV
  classifier.py      model wrapper + factory (kept separate so joblib can reload it)
  train.py           step 5: LR / RF / XGBoost, GroupKFold tuning, saves models
  evaluate.py        step 6: DS2 metrics, confusion matrices, importance, optional SHAP
  app.py             step 7: Streamlit app
  requirements.txt
  data/              mitdb/ and features.csv (created by the scripts)
  artifacts/         *.joblib models, metrics.json, plots (created by the scripts)
```

## How it works

1. **Preprocessing.** Median-filter baseline removal, then a zero-phase 0.5-40 Hz Butterworth
   band-pass. Lead MLII is used when available.
2. **Beats.** For training, the annotated R-peak positions are used (snapped to the local
   maximum), so classification is judged separately from detection. In the app you can use
   neurokit2 detection or the database annotations.
3. **Segmentation.** 0.25 s before and 0.40 s after each R-peak.
4. **Features (about 60).** RR features (previous and next RR, ratio to the local 10-beat average,
   ratio to the patient average), QRS width and area, amplitude and statistical features,
   and db4 wavelet coefficients. Amplitudes are divided by the record's median R-peak height.
5. **Split.** de Chazal inter-patient split. DS1 (22 records) trains and is tuned with
   `GroupKFold` by record. DS2 (22 other patients) is only used in `evaluate.py`.
   Paced records 102, 104, 107 and 217 are excluded.
6. **Models.** Logistic Regression baseline, Random Forest, XGBoost. Imbalance is handled with
   class weights, and the strength of the weighting is tuned as a hyperparameter.
   The "best" model is picked by grouped-CV macro-F1 on DS1, never by DS2.

## Pitfalls this project tries to avoid

- **Data leakage.** A random beat-level split mixes one patient's beats into train and test and
  inflates scores. The split is by patient, and the tuning CV is grouped by record.
- **Class imbalance.** About 90% of beats are N. Accuracy hides everything else, so the evaluation
  reports per-class precision/recall/F1, macro-F1 and sensitivity/specificity for S and V.
- **Overfitting.** Grouped CV, small grids and a held-out patient set. Still, 22 training
  patients is small, and per-patient variation is large.
- **S and F are hard.** S beats often look like N beats and differ mostly by timing. F beats are a
  blend of N and V morphology and are rare. Expect much weaker results on them than on N and V.
- **Q is nearly absent.** After excluding paced records only about 15 Q beats remain across DS1 and
  DS2. Treat Q numbers as noise (macro-F1 is reported with and without Q).
- **Patient-level features.** The "ratio to patient average" feature uses the whole record's mean
  RR. That uses no labels, but it needs the full record, so it would need a running estimate in
  a real-time setting.

## Limitations

- One public database, 47 patients, mostly a single lead (MLII). No external validation yet.
- Annotation-based peaks are used for training, while the app may use a detector, so real-world
  performance also depends on detection quality.
- The QRS width is a slope heuristic, not a clinical delineation.
- Uploaded signals are resampled to 360 Hz and amplitude-normalised, but different leads, noise
  levels and hardware (for example wearables) will behave differently from MIT-BIH.
- Beat-level labels only. It does not detect rhythm problems such as atrial fibrillation episodes.
- Predicted probabilities are not calibrated.

## Next steps

- External validation on other databases (INCART, MIT-BIH Supraventricular, St Petersburg) and
  PTB-XL for multi-lead work.
- Test on noisy, ambulatory or wearable data, and add a signal-quality check before classifying.
- Probability calibration (for example isotonic) and a "low confidence" abstain option.
- Add patient-specific adaptation or a small amount of per-patient fine-tuning.
- Try more features (HRV windows, P-wave features, second lead) and stacked or ensembled models.

## Contributing
- Contributions are welcome, especially around external dataset validation, feature engineering, and signal-quality checks.
1. Fork the repository and create a new branch 
- `(git checkout -b feature/your-feature).`
2. Keep changes focused and preserve the patient-level split (DS1/DS2) to avoid data leakage.
3. Run `python evaluate.py` to verify your changes do not break the pipeline or metrics reporting.
4. Open a pull request describing what you changed and why.
5. For major changes, please open an issue first to discuss what you would like to propose.

## License
- This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.