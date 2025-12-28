# Steel Cable Fault Detection System
## 鋼纜故障檢測系統

A machine learning-based system for detecting faults in steel cables using thermal imaging cooling curve analysis.

基於機器學習的鋼纜故障檢測系統，透過熱影像冷卻曲線分析來識別鋼纜故障。

---

## 📋 Project Overview | 專案概述

This system analyzes the cooling curves of heated steel cables to detect internal faults. By extracting temperature-based features and using a Random Forest classifier, it can distinguish between normal and faulty cables with 88.89% accuracy.

本系統分析加熱後鋼纜的冷卻曲線來檢測內部故障。透過提取溫度特徵並使用隨機森林分類器，可以以 88.89% 的準確率區分正常與故障鋼纜。

**Fault Types Detected | 可檢測的故障類型:**
- Bird-caging (鳥籠狀變形)
- Core Exposure (纜芯外露)
- Wire Break (鋼絲斷裂)

---

## 🛠️ Requirements | 環境需求

### Python Version
- Python 3.7 or higher

### Required Libraries
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

**Specific packages:**
- `pandas` - Data manipulation
- `numpy` - Numerical computation
- `scikit-learn` - Machine learning model
- `matplotlib` - Visualization
- `seaborn` - Statistical visualization

---

## 📁 Project Structure | 專案結構

```
rope_temperature-night/
├── pythonProject/
│   ├── 02_feature_extraction.py       # Step 1: Extract features from raw data
│   ├── 03_model_training.py           # Step 2: Train the classification model
│   ├── 04_model_inference.py          # Step 3: Predict on new cables
│   ├── 05_generate_visualizations.py  # Step 4: Generate training reports
│   ├── 06_all_cooling_curves.py       # Extra: Plot all cooling curves
│   ├── data/
│   │   └── cabledata.csv              # Raw temperature time-series data
│   └── result/                        # Output folder (auto-generated)
│       ├── cable_features.csv         # Extracted features
│       ├── cable_fault_model.pkl      # Trained model
│       └── training_visualizations/   # Charts and reports
└── README.md
```

---

## 🚀 Quick Start | 快速開始

### Step 1: Feature Extraction | 特徵提取
Extract 8 features from temperature cooling curves:

從溫度冷卻曲線中提取 8 個特徵：

```bash
cd pythonProject
python 02_feature_extraction.py
```

**Output | 輸出:** `result/cable_features.csv`

**Features extracted | 提取的特徵:**
- `initial_temp` - Initial temperature (初始溫度)
- `stable_temp` - Stable temperature (穩定溫度)
- `10s_drop` - Temperature drop in first 10 seconds (前10秒溫降)
- `max_rate` - Maximum cooling rate (最大冷卻速率)
- `mean_rate` - Mean cooling rate (平均冷卻速率)
- `std_rate` - Standard deviation of cooling rate (冷卻速率標準差)
- `max_curvature` - Maximum curvature (最大曲率)
- `mean_curvature` - Mean curvature (平均曲率)

---

### Step 2: Model Training | 模型訓練
Train a Random Forest classifier using Leave-One-Out Cross-Validation:

使用留一法交叉驗證訓練隨機森林分類器：

```bash
python 03_model_training.py
```

**Output | 輸出:** `result/cable_fault_model.pkl`

**Model Configuration | 模型配置:**
- Algorithm: Random Forest
- Parameters: n_estimators=50, max_depth=3
- Validation: Leave-One-Out CV (suitable for small datasets)
- Accuracy: 88.89% (8/9 correct predictions)

---

### Step 3: Model Inference | 模型預測
Predict fault status for all cables:

預測所有鋼纜的故障狀態：

```bash
python 04_model_inference.py
```

**Output | 輸出:** Console display of predictions for each cable

---

### Step 4: Generate Visualizations | 生成視覺化報告
Create comprehensive training analysis charts:

建立完整的訓練分析圖表：

```bash
python 05_generate_visualizations.py
```

**Output | 輸出:** `result/training_visualizations/`
- `1_feature_importance.png` - Feature importance ranking
- `2_confusion_matrix.png` - Prediction confusion matrix
- `3_feature_distributions.png` - Feature distributions by class
- `4_feature_correlation.png` - Feature correlation heatmap
- `5_cooling_curves.png` - Cooling curves comparison
- `6_prediction_summary.png` - Prediction summary chart
- `7_all_cooling_curves.png` - All cables on one plot
- `training_report.txt` - Detailed text report

---

## 📊 Understanding the Results | 理解結果

### Confusion Matrix | 混淆矩陣
```
                Predicted Normal    Predicted Fault
Actual Normal          5                   0
Actual Fault           1                   3
```

- **True Negatives (5):** Normal cables correctly identified
- **False Negatives (1):** Faulty cable misclassified as normal ⚠️
- **True Positives (3):** Faulty cables correctly identified
- **False Positives (0):** No normal cables misclassified

### Key Findings | 關鍵發現

**Most Important Features | 最重要特徵:**
1. `stable_temp` (19.72%) - Final stable temperature
2. `max_rate` (18.86%) - Maximum cooling rate
3. `10s_drop` (17.89%) - Initial temperature drop

**Physical Interpretation | 物理解釋:**
- Faulty cables cool faster due to structural damage
- Normal cables maintain higher stable temperatures
- Damaged areas create heat dissipation anomalies

---

## 📝 Input Data Format | 輸入資料格式

The `cabledata.csv` should have the following structure:

`cabledata.csv` 應具有以下結構：

```csv
cable_id,time,temperature
N1,0,90.0
N1,10,88.8
N1,20,87.5
...
F_Bird-caging,0,90.0
F_Bird-caging,10,88.5
...
```

**Columns | 欄位:**
- `cable_id` - Unique cable identifier (鋼纜編號)
- `time` - Time in seconds (時間，秒)
- `temperature` - Temperature in Celsius (溫度，攝氏度)

**Naming Convention | 命名規則:**
- Normal cables: Start with `N` (e.g., N1, N2, N3)
- Faulty cables: Start with `F_` (e.g., F_Bird-caging, F_Wire Break)

---

## 🔧 Technical Details | 技術細節

### Why Leave-One-Out CV? | 為什麼使用留一法交叉驗證？

With only 9 cable samples, traditional train-test split would be unreliable. Leave-One-Out Cross-Validation:

資料集只有 9 個樣本，傳統的訓練測試分割不可靠。留一法交叉驗證：

- Tests each sample as if it's unseen data
- Maximizes training data usage
- Provides realistic generalization estimates
- Prevents overfitting on small datasets

### Model Improvements | 模型改進項目

✅ **Fixed Calculation Errors:**
- Corrected `10s_drop` calculation (was measuring 100s instead of 10s)
- Replaced `np.roll` with `np.gradient` for derivative calculations
- Eliminated boundary errors in numerical differentiation

✅ **Optimized for Small Dataset:**
- Changed from GridSearchCV to Leave-One-Out CV
- Simplified Random Forest parameters (max_depth=3)
- Prevents overfitting while maintaining accuracy

✅ **Code Quality:**
- Changed to relative paths (portable across systems)
- Added comprehensive visualization outputs
- Full English documentation

---

## 📈 Performance Metrics | 效能指標

| Metric | Value |
|--------|-------|
| Accuracy | 88.89% |
| Precision (Normal) | 0.83 |
| Precision (Fault) | 1.00 |
| Recall (Normal) | 1.00 |
| Recall (Fault) | 0.75 |
| F1-Score (Normal) | 0.91 |
| F1-Score (Fault) | 0.86 |

---

## ⚠️ Important Notes | 重要提醒

1. **Small Dataset:** This model is trained on only 9 samples. For production use, collect more data to improve reliability.

   **小資料集：** 此模型僅用 9 個樣本訓練。實際應用時，應收集更多資料以提高可靠性。

2. **False Negatives:** The model has 1 false negative (faulty cable classified as normal). In safety-critical applications, consider additional verification methods.

   **漏檢：** 模型有 1 個漏檢（故障鋼纜被判為正常）。在安全關鍵應用中，應考慮額外的驗證方法。

3. **Feature Importance:** Focus on measuring `stable_temp` and `max_rate` accurately as they are the most important predictors.

   **特徵重要性：** 應著重準確測量 `stable_temp` 和 `max_rate`，因為它們是最重要的預測因子。

---

## 📧 Contact | 聯絡方式

For questions or issues, please open an issue on GitHub.

如有問題，請在 GitHub 上開啟 issue。

---

## 📄 License | 授權

This project is provided as-is for research and educational purposes.

此專案按原樣提供，用於研究和教育目的。

---

**Generated with Claude Code** 🤖
