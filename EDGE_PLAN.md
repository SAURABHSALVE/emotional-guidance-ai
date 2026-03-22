# Edge / Offline Deployment Plan

## Target: Mobile On-Device Inference

### Architecture

```
┌─────────────────────────────────────┐
│         Mobile App (UI)             │
│  Input: Journal + Context Signals   │
│              ↓                      │
│  Text Preprocessor (regex, <2ms)    │
│              ↓                      │
│  TF-IDF Vectorizer (~1MB, <3ms)    │
│              ↓                      │
│  XGBoost via ONNX Runtime (<5ms)   │
│  - Text model: ~2MB                │
│  - Stack model: ~1MB               │
│  - Intensity model: ~2MB           │
│              ↓                      │
│  Decision Engine (pure code, <1ms) │
│              ↓                      │
│  Supportive Message (templates)    │
│              ↓                      │
│  Total: ~10MB footprint, <15ms     │
└─────────────────────────────────────┘
```

## Model Size

| Component | Size | Notes |
|-----------|------|-------|
| XGBoost text model | ~2-3 MB | Can prune to 100 trees |
| XGBoost stack model | ~1 MB | Only 42 + 6 input features |
| XGBoost intensity model | ~1-2 MB | Similar to text model |
| TF-IDF vocabulary | ~1 MB | Prune to top 1000 features |
| ONNX Runtime Mobile | ~5 MB | Inference engine |
| **Total app increase** | **~10-12 MB** | |

## Latency Budget

| Step | Time |
|------|------|
| Text preprocessing (regex) | <2 ms |
| TF-IDF vectorization | <3 ms |
| XGBoost inference (all models) | <5 ms |
| Decision engine (pure code) | <1 ms |
| Message generation (templates) | <1 ms |
| **Total** | **<15 ms** |

Real-time capable. No perceptible delay to the user.

## Deployment Options

### Option 1: ONNX Runtime Mobile (Recommended)
- Convert XGBoost models to ONNX format via `onnxmltools`
- ONNX Runtime Mobile is ~5MB, runs on CPU
- Supports Android and iOS
- Well-maintained by Microsoft

### Option 2: TensorFlow Lite
- Convert XGBoost via `treelite` → TFLite
- Excellent mobile ecosystem
- Slightly more complex conversion pipeline

### Option 3: Custom C++ Inference
- Export XGBoost trees as JSON
- Write tree traversal in C/C++
- Smallest footprint (<1MB) but requires more dev effort
- Best for extreme size constraints (wearables)

## Cloud vs On-Device Tradeoffs

| Aspect | Cloud | On-Device |
|--------|-------|-----------|
| Latency | 100-500ms (network) | <15ms |
| Privacy | Data sent to server | Data stays on phone |
| Offline | No | Yes |
| Battery | Network radio cost | Minimal CPU |
| Model updates | Instant | App update required |
| Model size limit | None | ~10MB target |
| Accuracy | Full model | ~95% of cloud |

## Privacy Advantage

Journal text is deeply personal — users write about anxiety, stress, emotional struggles. On-device inference means:
- Emotional data **never leaves the user's phone**
- No server logs of personal reflections
- Works in airplane mode, low connectivity
- GDPR/CCPA compliant by design

This is a strong product differentiator for mental wellness apps.

## Optimization Paths

1. **INT8 Quantization:** 2-4x model size reduction with <1% accuracy loss
2. **Feature Pruning:** Remove low-importance TF-IDF terms (keep top 500-1000)
3. **Model Distillation:** Train a tiny neural network to mimic XGBoost ensemble
4. **Tree Pruning:** Reduce `n_estimators` from 300 to 100, `max_depth` from 6 to 4
5. **Delta Updates:** Ship model weight updates (~100KB) instead of full model (~2MB)

## Implementation Steps

1. **Phase 1 — Export:** Convert models to ONNX format
   ```python
   import onnxmltools
   onnx_model = onnxmltools.convert_xgboost(state_model)
   onnxmltools.utils.save_model(onnx_model, 'state_model.onnx')
   ```

2. **Phase 2 — Integrate:** Add ONNX Runtime Mobile to Android/iOS project
   ```gradle
   implementation 'com.microsoft.onnxruntime:onnxruntime-mobile:1.16.0'
   ```

3. **Phase 3 — Optimize:** Profile on target devices, apply quantization

4. **Phase 4 — Test:** Validate on-device accuracy matches Colab results (within 1%)

## Scaling Considerations

- **Model Updates:** Ship new models via app store updates or delta downloads
- **A/B Testing:** Embed model version in predictions, compare outcomes server-side
- **Personalization:** Fine-tune on user's historical data (federated learning)
- **Fallback:** If on-device model is uncertain (uncertain_flag=1), optionally prompt for more input instead of guessing
