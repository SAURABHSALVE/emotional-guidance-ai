# Error Analysis

## Overview

- **Total errors:** 427 / 1200 (35.6%)
- **Model:** XGBoost Stacking (text probabilities + metadata)
- **CV Accuracy:** 64.42%, Macro F1: 64.60%

## Error Categories

| Error Type | Count | % of Errors | Description |
|-----------|-------|-------------|-------------|
| Ambiguous text | 220 | 51.5% | No clear emotion words in text |
| Very short text | 101 | 23.7% | ≤3 words, insufficient signal |
| Other | 55 | 12.9% | Complex cases |
| Conflicting signals | 33 | 7.7% | Text contradicts ground truth label |
| Similar states | 18 | 4.2% | Semantically overlapping states confused |

---

## Detailed Failure Cases

### Case 1 — Very Short Text
- **Text:** "fine i guess"
- **True:** calm → **Predicted:** focused | **Confidence:** 0.349
- **Context:** Stress=5, Energy=5, Sleep=6
- **Why it failed:** Only 3 words. "fine" has weak positive signal but doesn't distinguish calm from focused.
- **Fix:** Increase metadata weight for short texts. Prompt user for more detail.

### Case 2 — Very Short Text
- **Text:** "kinda calm"
- **True:** restless → **Predicted:** focused | **Confidence:** 0.276
- **Context:** Stress=5, Energy=3, Sleep=6
- **Why it failed:** Text says "calm" but label is "restless." With only 2 words, model trusts text literally. User was likely restless earlier but felt calm at writing time.
- **Fix:** Temporal modeling — capture emotion changes during a session, not just the final snapshot.

### Case 3 — Very Short Text
- **Text:** "still heavy"
- **True:** calm → **Predicted:** mixed | **Confidence:** 0.256
- **Context:** Stress=1, Energy=1, Sleep=8
- **Why it failed:** "heavy" is negative, but label is "calm." Possible label noise — feeling heavy and calm simultaneously is unusual.
- **Fix:** Label smoothing and cross-annotator verification for edge cases.

### Case 4 — Ambiguous Text
- **Text:** "mind was all over the place"
- **True:** neutral → **Predicted:** overwhelmed | **Confidence:** 0.263
- **Context:** Stress=5, Energy=3, Sleep=6
- **Why it failed:** "all over the place" semantically implies overwhelm, yet label is "neutral." The model's prediction is arguably more reasonable than the label.
- **Fix:** Accept some label subjectivity. Consider hierarchical classification.

### Case 5 — Ambiguous Text
- **Text:** "At first kept thinking about work."
- **True:** mixed → **Predicted:** restless | **Confidence:** 0.322
- **Context:** Stress=4, Energy=1, Sleep=7
- **Why it failed:** No emotion words in our lexicon. The distinction between "mixed" and "restless" is subtle — rumination could be either.
- **Fix:** Transformer embeddings (DistilBERT) to capture contextual meaning beyond keywords.

### Case 6 — Ambiguous Text (High Confidence Error)
- **Text:** "Honestly honestly not much change."
- **True:** focused → **Predicted:** restless | **Confidence:** 0.695
- **Context:** Stress=1, Energy=4, Sleep=4
- **Why it failed:** High confidence but wrong. Text is emotionally flat. Repetition of "honestly" may be interpreted as agitation. Low sleep (4) may have biased toward restless.
- **Fix:** Repetition detection as feature. Lower confidence when text is emotionally neutral.

### Case 7 — Conflicting Signals (Negation)
- **Text:** "not gonna lie i felt less tense. cafe ambience weirdly helped."
- **True:** calm → **Predicted:** neutral | **Confidence:** 0.579
- **Context:** Stress=4, Energy=5, Sleep=7
- **Why it failed:** "less tense" = positive, but "tense" is in negative lexicon → polarity=-1. TF-IDF/bag-of-words cannot handle negation ("less tense" ≠ "tense").
- **Fix:** Negation handling in preprocessing. Transformer models handle negation natively.

### Case 8 — Conflicting Signals (Temporal)
- **Text:** "Honestly kinda calm now."
- **True:** overwhelmed → **Predicted:** focused | **Confidence:** 0.437
- **Context:** Stress=1, Energy=3, Sleep=7
- **Why it failed:** Text says "calm" but label is "overwhelmed." Low stress=1 also supports calm. Label likely reflects session start, text reflects session end.
- **Fix:** Model session trajectory. Label audit for start-vs-end contradictions.

### Case 9 — Conflicting Signals (Temporal)
- **Text:** "By the end kinda calm now."
- **True:** overwhelmed → **Predicted:** restless | **Confidence:** 0.652
- **Context:** Stress=4, Energy=2, Sleep=5
- **Why it failed:** Same temporal pattern — user was overwhelmed initially but calm by end. Temporal marker "By the end" not captured.
- **Fix:** Detect temporal markers ("by the end", "at first") as features.

### Case 10 — Similar States
- **Text:** "The forest track helped a little, though something still feels off underneath."
- **True:** mixed → **Predicted:** restless | **Confidence:** 0.733
- **Context:** Stress=2, Energy=4, Sleep=5.5
- **Why it failed:** "helped a little" (positive) + "feels off" (negative) = mixed. But this also matches restless. The mixed/restless boundary is inherently fuzzy.
- **Fix:** Hierarchical classification. Accept mixed/restless overlap as a dataset design issue.

### Case 11 — Similar States
- **Text:** "For some reason some moments felt peaceful, others not though I'm not sure why."
- **True:** mixed → **Predicted:** restless | **Confidence:** 0.330
- **Context:** Stress=4, Energy=4, Sleep=4
- **Why it failed:** Oscillating emotions ("peaceful" + "not"). Low confidence correctly signals uncertainty. Model maps oscillation to restless instead of mixed.
- **Fix:** Train a "mixed vs non-mixed" pre-filter; mixed is characterized by oscillation.

### Case 12 — Similar States
- **Text:** "i guess kinda calm now. ..."
- **True:** mixed → **Predicted:** restless | **Confidence:** 0.299
- **Context:** Stress=4, Energy=3, Sleep=5
- **Why it failed:** Very low confidence correctly flags this as hard. Trailing "..." suggests hesitation. "kinda" and "i guess" are hedging language.
- **Fix:** Detect hedging markers ("kinda", "i guess", "sort of") as uncertainty features.

---

## Key Insights

1. **51% of errors come from ambiguous text** — the biggest improvement opportunity is better text representation (transformers > TF-IDF)

2. **Conflicting signals often indicate temporal dynamics** — users were overwhelmed at session start but calm at the end. The model sees the final text but the label may reflect the initial state

3. **Similar states (mixed/restless, calm/neutral) have fuzzy boundaries** — this is partly a dataset design issue, not purely a model failure

4. **Short texts need special handling** — when text is ≤3 words, metadata should be weighted more heavily

5. **The uncertainty module works well** — 86% accuracy on certain predictions vs 23% on uncertain ones. The model knows what it doesn't know

## Recommended Improvements (Priority Order)

1. **DistilBERT embeddings** — contextual understanding, negation handling, implicit emotions
2. **Hierarchical classification** — valence (positive/negative/mixed) → specific state
3. **Label noise detection** — flag samples where text explicitly contradicts label
4. **Temporal features** — detect "at first" / "by the end" markers for session trajectory
5. **Hedging detection** — "kinda", "i guess", "sort of" as uncertainty features
