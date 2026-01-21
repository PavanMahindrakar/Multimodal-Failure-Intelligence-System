# Multimodal Failure Intelligence System (MFIS)

**A production‑grade predictive maintenance and failure intelligence system** that combines **classical machine learning, deep learning, multimodal fusion, and GenAI (RAG + local LLMs)** to predict imminent engine failures and generate **actionable, human‑readable maintenance explanations**.

This project demonstrates how **AIML systems can move beyond black‑box predictions** toward **decision‑support systems** that engineers can trust, interpret, and operationalize.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?logo=pytorch)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-green)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-purple)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🚀 Problem Statement

Modern aircraft engines generate large volumes of multivariate sensor data, but **predicting failures early and explaining them clearly** remains challenging.

Traditional predictive maintenance systems often:

* Treat sensor readings as static tabular data
* Fail to model long‑term degradation dynamics
* Provide limited interpretability for maintenance engineers
* Output probabilities without actionable guidance

This project addresses these gaps by building a **Multimodal Failure Intelligence System** that:

* Predicts **imminent engine failure** (binary classification)
* Estimates **Remaining Useful Life (RUL)**
* Fuses **tabular sensor features with temporal deep representations**
* Generates **natural‑language maintenance explanations using GenAI**

---

## 📊 Dataset: NASA C-MAPSS FD001

The system is developed using the **NASA C‑MAPSS FD001 dataset**, a standard benchmark for aircraft engine prognostics and health management.

**Dataset characteristics:**

| Aspect | Details |
|--------|---------|
| **Engines** | 100 turbofan units |
| **Sensor Channels** | 21 multisensory readings (temperature, pressure, speed, etc.) |
| **Operating Conditions** | Single constant condition set |
| **Run-to-Failure Data** | Complete degradation trajectories with ground-truth RUL |
| **Data Points** | ~20,600+ multivariate time-series records |
| **Cycles per Engine** | 192 to 2,540 operational cycles |
| **Fault Mode** | High-pressure compressor degradation |

**Challenges addressed:**

* Sensor noise and redundancy
* Engine‑specific degradation patterns
* Strong class imbalance near failure
* Label engineering (RUL computation from run-to-failure data)

---

## 📈 Exploratory Data Analysis (EDA)

### RUL Distribution (FD001)
![RUL Distribution](assets/rul_distribution_fd001.png)

*Distribution of Remaining Useful Life (RUL) across training and test engines.  
The shift between train and test distributions highlights the challenge of generalization and motivates robust temporal and multimodal modeling.*

---

## 🧠 System Architecture

> **End‑to‑end flow from raw sensor data to GenAI explanations**

```
Sensor Time-Series
        │
        ▼
┌──────────────────────┐
│ Feature Engineering │
│ (windows, trends)   │
└─────────┬────────────┘
        │
┌───────┼───────────┐
│       │           │
▼       ▼           ▼
ML   LSTM-RUL   Tabular
Models Regression Features
│       │           │
└───────┼───────────┘
        ▼
Multimodal Fusion
(stacked representations)
        ▼
Failure Probability
        ▼
GenAI Explanation Layer
(RAG + Local LLM)
        ▼
Actionable Maintenance Insight
```

---

## 🔧 Data Processing & Feature Engineering

* Removal of constant and non‑informative sensors
* Per‑engine normalization to reduce inter‑engine variance
* RUL computation per cycle
* Binary failure labeling (≤ 30 cycles to failure)
* Degradation‑oriented features:
  * Rolling statistics
  * Trend and slope indicators

**Processed datasets:**

```
data/processed/
├── train_fd001_processed.csv         # Raw sensor sequences
├── train_fd001_tabular.csv           # Engineered features
├── train_fd001_lstm_embeddings.csv   # LSTM temporal representations
└── test_fd001_processed.csv          # Test sensor sequences
```

### Sensor Degradation Patterns

![Sensor vs RUL](assets/sensor_trends_vs_rul.png)

*Representative sensor trajectories plotted against Remaining Useful Life (RUL) for sample engines.  
Sensors such as sensor_11, sensor_4, sensor_12, sensor_7, and sensor_15 exhibit consistent monotonic or nonlinear degradation trends, validating their relevance for both feature engineering and temporal modeling.*

---

## ✨ Core Features

| Feature | Description | Impact |
|---------|-------------|--------|
| **Stacked ML-to-GenAI Pipeline** | Sequential layers from classical ML through GenAI | Interpretability + incremental improvements |
| **ML Baselines** | Logistic Regression, Random Forest on engineered features | Fast inference, performance floor (ROC-AUC ~0.99) |
| **Deep LSTM Models** | Bidirectional LSTM for temporal degradation modeling | Superior RUL estimation (RMSE ~22 cycles) |
| **Multimodal Fusion** | Integrates tabular features + LSTM temporal embeddings | Achieves F1 ~0.90 via hybrid representations |
| **RAG-Enhanced GenAI** | Retrieval-Augmented Generation with domain knowledge base | Context-aware, explainable recommendations |
| **Local LLM Integration** | Ollama (Mistral) for offline inference | No external API calls, privacy-preserving |
| **FastAPI Serving** | REST API for batch and interactive prediction | Production-ready deployment |
| **Confidence Classification** | Risk-level output (LOW / MEDIUM / HIGH) | Risk-aware decision support for operators |
| **Rigorous Validation** | Cross-validation, ablation studies, calibration curves | Production-grade quality assurance |
| **Batch Processing** | Scalable inference on engine fleets | Handles 1000s of engines efficiently |

---

## 🤖 Machine Learning Baselines

**Tabular‑only models** (feature engineering only, no temporal modeling):

* Logistic Regression
* Random Forest

**Validation results:**

| Model               | ROC‑AUC | Precision | Recall | F1   | Inference Time |
| ------------------- | ------- | --------- | ------ | ---- | -------------- |
| Logistic Regression | 0.986   | 0.76      | 0.91   | 0.83 | ~1ms           |
| Random Forest       | 0.990   | 0.94      | 0.78   | 0.86 | ~5ms           |

**Insights**: These baseline models provide strong performance but lack explicit temporal modeling of degradation dynamics.

---

## 🧬 Deep Learning: Temporal Modeling

### LSTM for RUL Regression

* Sliding windows of 30 cycles per engine
* Engine‑wise normalization to reduce inter‑engine variance
* Regression objective using MSE loss
* Bidirectional LSTM architecture for forward/backward context

**Performance comparison (RUL estimation):**

| Model                  | RMSE  | MAE  | R² Score |
| ---------------------- | ----- | ---- | -------- |
| Tabular Ridge          | ~41   | ~33  | 0.78     |
| Tabular Random Forest  | ~38   | ~28  | 0.82     |
| **LSTM (Time‑Series)** | **22**| **15** | **0.91** |

**Key finding**: The LSTM significantly outperforms tabular baselines by explicitly modeling degradation trajectories over time.

---

## 🔗 Multimodal Fusion

To capture both **instantaneous engine state** and **long‑term degradation behavior**, the system fuses:

* Engineered tabular sensor‑based features
* LSTM‑derived temporal embeddings (learned representations)

**Fusion architecture:**

1. Extract tabular features from raw sensors
2. Train LSTM on time‑series, extract hidden representations
3. Concatenate both feature sets
4. Train fusion classifier (Logistic Regression or MLP)

**Multimodal results (binary failure classification):**

| Model              | ROC‑AUC | Precision | Recall | F1   | Inference |
| ------------------ | ------- | --------- | ------ | ---- | --------- |
| Tabular Only       | 0.992   | 0.75      | 0.97   | 0.85 | ~5ms      |
| Fusion (LogReg)    | 0.995   | 0.83      | 0.97   | 0.89 | ~10ms     |
| **Fusion (MLP)**   | **0.993** | **0.90**  | **0.90** | **0.90** | **~15ms**     |

**Key insight**: Multimodal fusion consistently outperforms single‑modality approaches by leveraging complementary information from tabular and temporal domains.

---

## 🧠 Explainability Strategy

Rather than exposing low‑level model internals, this project focuses on **decision‑oriented explainability**:

* **Sensor trends** with strong degradation correlation
* **Temporal health summaries** from LSTM attention
* **Risk‑level interpretation** (LOW / MEDIUM / HIGH)
* **Actionable maintenance recommendations** from GenAI

This approach aligns with how maintenance engineers reason about system health and make operational decisions.

### Sensor–RUL Correlation Analysis

![Sensor Correlation](assets/sensor_rul_correlation.png)

*Pearson (linear) and Spearman (rank-based) correlations between sensor signals and RUL.  
Strong monotonic relationships confirm that selected sensors encode degradation behavior, supporting both classical ML baselines and explainable GenAI outputs.*

---

## 🔍 GenAI Extension (RAG + Local LLM)

### Architecture

**Components:**

* **FAISS Vector Store**: Index of domain-specific knowledge (sensor semantics, maintenance patterns)
* **Sentence-Transformers**: Embedding model for document retrieval
* **Local LLM via Ollama**: Mistral or similar model for explanation generation
* **Retrieval-Augmented Generation (RAG)**: Retrieves relevant context, then generates explanations

**Capabilities:**

* Context‑aware explanations grounded in domain knowledge
* Sensor‑level reasoning and diagnostic insights
* Risk classification (LOW / MEDIUM / HIGH)
* Actionable maintenance recommendations

### Sample GenAI Output

```json
{
  "engine_id": 54,
  "cycle": 257,
  "predicted_rul": 18,
  "risk_level": "HIGH",
  "failure_probability": 0.98,
  "explanation": "Multiple degradation-related sensors show accelerating trends. Sensor 2 and sensor 7 deviations indicate imminent compressor failure.",
  "key_factors": [
    "sensor_2_decay_rate: -0.45 units/cycle",
    "sensor_7_anomaly_score: 0.92",
    "lstm_temporal_degradation: strong negative slope"
  ],
  "recommended_action": "Schedule maintenance within 15 cycles to prevent unplanned failure",
  "confidence": 0.98
}
```

---

## 🌐 FastAPI Serving & API

The GenAI explanation layer is exposed via **FastAPI** for interactive and batch usage.

### Start the API server:

```bash
uvicorn genai_layer.api:app --reload --host 0.0.0.0 --port 8000
```

### Interactive Swagger UI:

```
http://127.0.0.1:8000/docs
```

### Example API request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "engine_id": 54,
    "sensor_data": [45.2, 52.1, ..., 89.3]
  }'
```

### Response:

```json
{
  "engine_id": 54,
  "failure_probability": 0.98,
  "risk_level": "HIGH",
  "explanation": "...",
  "recommended_action": "Schedule maintenance within 15 cycles"
}
```

---

## � Project Structure

```
Multimodal_Failure_Intelligence_System/
├── data/
├── eda/
├── feature_engineering/
├── ml_baselines/
├── dl_models/
├── evaluation/
├── genai_layer/
│   ├── knowledge_base/
│   ├── vector_store/
│   ├── rag_explainer.py
│   ├── api.py
│   └── batch_generate_explanations.py
├── explainability/
├── report/
└── README.md
```

---

## 🔍 Explainability & Interpretability

### Model-Level Explanations
- **SHAP values** for global and local feature importance
- **LIME** for local interpretability on individual predictions
- **LSTM Attention Visualization** for temporal focus analysis
- **Ablation Studies** quantifying contribution of each modality

### Prediction-Level Explanations

Each prediction includes structured explanation:

```json
{
  "engine_id": "Engine-001",
  "cycle": 257,
  "predicted_rul": 45,
  "failure_probability": 0.92,
  "confidence_level": "HIGH",
  "tabular_score": 0.88,
  "lstm_score": 0.95,
  "fusion_score": 0.92,
  "contributing_features": [
    {"feature": "sensor_2_decay_rate", "importance": 0.34},
    {"feature": "sensor_7_anomaly_score", "importance": 0.28},
    {"feature": "lstm_embedding_dim_5", "importance": 0.21}
  ],
  "genai_explanation": "Engine showing rapid sensor 2 degradation combined with thermal anomalies. Recommend maintenance within 50 cycles to prevent cascade failure.",
  "maintenance_recommendation": "Inspect compressor stage 3, monitor fuel injection parameters",
  "risk_level": "MEDIUM"
}
```

---

## 📊 Data Quality & Handling

The pipeline handles common data quality issues:

| Issue | Detection | Handling |
|-------|-----------|----------|
| Missing sensor readings | NaN detection | Forward-fill + linear interpolation |
| Sensor drift | Anomaly detection (IQR) | Z-score normalization |
| Outliers | Statistical outliers | Robust scaling / capping to percentiles |
| Inconsistent cycles | Non-monotonic timestamps | Reindex to operational cycles |

---

## 🧪 Validation Strategy

* **Hold-out Test Set**: 20 unseen engines from C-MAPSS FD001
* **Cross-Validation**: 5-fold stratified CV on training engines
* **Temporal Split**: Train on early degradation cycles, test on late (prevents leakage)
* **Ablation Study**: Quantify contribution of tabular vs. LSTM vs. GenAI components
* **Confidence Calibration**: Reliability diagrams for confidence bands
* **Bootstrap Resampling**: Uncertainty estimation for predictions

---

## ⚠️ Limitations

* **Evaluated only on FD001**: Single operating condition; transfer to FD002–FD004 (multiple conditions) requires validation
* **Simulated dataset**: Lab-generated degradation; may not capture all real-world failure modes
* **Offline batch inference**: No streaming/online ingestion; assumes periodic batch processing
* **Knowledge-base quality**: GenAI explanations depend on domain knowledge base completeness
* **No automated retraining**: Manual model updates needed for concept drift
* **Label engineering**: RUL computed from degradation thresholds, not actual field failures
* **Model complexity**: Multimodal fusion adds latency (~150ms with GenAI explanations)

---

## 🚀 Future Work

| Direction | Description | Timeline |
|-----------|-------------|----------|
| **Multi-fault modeling** | Extend to FD002–FD004 (multiple operating conditions, fault modes) | Q1 2026 |
| **Online inference** | Streaming data ingestion and real-time predictions | Q2 2026 |
| **Concept drift detection** | Automatic detection and adaptive retraining | Q2 2026 |
| **Hybrid explainability** | Combine SHAP + GenAI for richer explanations | Q1 2026 |
| **Dashboard integration** | Streamlit / Grafana UI for operator monitoring | Q2 2026 |
| **MLOps pipeline** | CI/CD for continuous deployment and monitoring | Q3 2026 |
| **Uncertainty quantification** | Bayesian neural networks for calibrated confidence intervals | Q3 2026 |

---

## 📚 References

* [NASA C-MAPSS Dataset](https://data.nasa.gov/dataset/CMAPSS-Jet-Engine-Run-to-Failure-Data) – Saxena & Goebel (2008)
* [LSTM for RUL Prediction](https://www.researchgate.net/publication/313755009) – Zheng et al. (2017)
* [Multimodal Learning](https://arxiv.org/abs/1706.05098) – Baltrušaitis et al. (2018)
* [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401) – Lewis et al. (2020)

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. **Fork** the repository
2. **Create** a feature branch: `git checkout -b feature/YourFeature`
3. **Commit** changes: `git commit -m 'Add YourFeature with description'`
4. **Push** to branch: `git push origin feature/YourFeature`
5. **Open** a Pull Request with detailed description

For major changes, please open an issue first to discuss proposed modifications.

---

## 📝 Citation

If you use this project in your research, please cite:

```bibtex
@repository{mfis_2026,
  title={Multimodal Failure Intelligence System (MFIS)},
  author={Pavan Mahindrakar},
  year={2026},
  url={https://github.com/PavanMahindrakar/Multimodal-Failure-Intelligence-System}
}
```

---

## 👨‍💻 Author

**Pavan Mahindrakar**
Applied Machine Learning Engineer | Applied Researcher

- GitHub: [@PavanMahindrakar](https://github.com/PavanMahindrakar)
- Focus: AIML systems for industrial diagnostics and decision support

---

## 📄 License

This project is licensed under the **MIT License** – see [LICENSE](LICENSE) file for details.

---

**If you find this project useful, please consider giving it a ⭐ star!**

---

*Last Updated: January 2026 | NASA C-MAPSS FD001 | PyTorch + LSTM + FAISS + Ollama + FastAPI*