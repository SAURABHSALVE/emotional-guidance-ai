# ArvyaX Machine Learning Internship Assignment

**Theme:** From Understanding Humans → To Guiding Them

## Setup Instructions

### Run on Google Colab (Recommended)
1. Upload `ArvyaX_Assignment.ipynb` to Google Colab
2. Go to **Runtime → Change runtime type → GPU (T4)**
3. **Runtime → Run all** — everything runs end-to-end

### Run Locally
```bash
pip install xgboost scikit-learn pandas numpy matplotlib seaborn openpyxl joblib
jupyter notebook ArvyaX_Assignment.ipynb
```

## Approach

### Architecture: Two-Stage Stacking Pipeline

```
Journal Text → TF-IDF (2000 features, bigrams)
                    ↓
              XGBoost Text Model → Class Probabilities (6 dims)
                    ↓
              [Text Probabilities + Metadata] → Stack Model → Emotional State
                    ↓
              [Combined Features + State Proba] → XGBoost Regressor → Intensity
                    ↓
              Rule-Based Decision Engine → what_to_do + when_to_do
                    ↓
              Uncertainty Module → confidence + uncertain_flag
                    ↓
              Template Generator → Supportive Message
```

**Why stacking instead of simple concatenation?**
- Direct concatenation of 2000 TF-IDF features with 42 metadata features causes metadata signal to be drowned out
- Stacking compresses text signal to 6 probability dimensions, giving metadata equal footing
- Result: +1.2% accuracy over text-only (ablation study confirms)

### Feature Engineering

**Text Features:**
- TF-IDF with bigrams (1,2-grams), sublinear TF, max 2000 features
- Handcrafted: word count, text length, avg word length
- Lexicon-based: positive/negative word counts, sentiment polarity
- Short text flag (<=3 words)

**Metadata Features:**
- Numeric: sleep_hours, energy_level, stress_level, duration_min
- Categorical (one-hot): ambience_type, time_of_day, previous_day_mood, face_emotion_hint, reflection_quality
- Derived: stress/energy ratio, stress-energy diff, fatigue index, energy-sleep product
- Missing value indicators for each potentially missing feature

### Model Choice

- **Emotional State:** XGBoost Stacking — text model probabilities + metadata → second-level XGBoost
- **Intensity:** XGBoost Regressor — ordinal scale (1-5), regression preserves ordering
- **Decision Engine:** Rule-based — interpretable, maps 6 states to 10 activities
- **Uncertainty:** Confidence = f(max_prob, entropy, text_length, missingness)

### Why XGBoost over Deep Learning?
- 1200 samples is insufficient for transformer fine-tuning without overfitting
- TF-IDF + XGBoost matches or exceeds fine-tuned transformers on small datasets
- Fast training (<2 min) and inference (<15ms)
- Interpretable (feature importances directly available)
- Edge/mobile deployable via ONNX conversion (~10MB)

## Results

| Component | Metric | Value |
|-----------|--------|-------|
| Emotional State | CV Accuracy | 64.42% |
| Emotional State | Macro F1 | 64.60% |
| Intensity | MAE | 1.25 |
| Intensity | Within-1 Accuracy | 62.2% |
| Uncertainty | Certain Accuracy | 85.88% |
| Uncertainty | Uncertain Accuracy | 22.60% |
| Decision Engine | Activities | 7/10 |
| Decision Engine | Timings | 5/5 |

## How to Run

1. Open notebook in Colab with GPU runtime
2. Run all cells — the notebook will:
   - Download data from Google Sheets
   - Train models with 5-fold cross-validation
   - Generate `predictions.csv`
   - Save model artifacts (`.joblib` files)
   - Produce all analyses (Parts 1–9 + Bonus)
3. Download `predictions.csv` from Colab files panel

## Deliverables

| File | Description |
|------|-------------|
| `ArvyaX_Assignment.ipynb` | Complete notebook (Parts 1–9 + Bonus) |
| `predictions.csv` | Test predictions with all required columns |
| `README.md` | This file |
| `ERROR_ANALYSIS.md` | 12 failure cases with detailed analysis |
| `EDGE_PLAN.md` | Edge/mobile deployment plan |
| `app.py` | FastAPI endpoint scaffold (Bonus) |

## predictions.csv Format

| Column | Description |
|--------|-------------|
| id | Sample identifier |
| predicted_state | Predicted emotional state |
| predicted_intensity | Predicted intensity (1–5) |
| confidence | Confidence score (0–1) |
| uncertain_flag | 1 if uncertain, 0 otherwise |
| what_to_do | Recommended activity |
| when_to_do | Recommended timing |
