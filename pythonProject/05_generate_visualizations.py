import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report

# 設定中文字體
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 使用相對路徑
BASE_DIR = Path(__file__).parent
FEATURE_CSV = BASE_DIR / 'result' / 'cable_features.csv'
MODEL_PATH = BASE_DIR / 'save' / 'cable_classifier_model.pkl'
RAW_DATA_CSV = BASE_DIR / 'data' / 'cabledata.csv'
OUTPUT_DIR = BASE_DIR / 'result' / 'training_visualizations'

# 確保輸出目錄存在
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("="*60)
print("Generating Training Visualization Charts")
print("="*60)
print()

# ========== 1. Load Data ==========
print("1. Loading data...")
df_feat = pd.read_csv(FEATURE_CSV)
X = df_feat.drop(columns=['cable_id', 'label'])
y = df_feat['label']
model = joblib.load(MODEL_PATH)

# 使用 LOO CV 進行預測
loo = LeaveOneOut()
y_pred = cross_val_predict(model, X, y, cv=loo)

# ========== 2. Feature Importance Chart ==========
print("2. Generating feature importance chart...")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(feature_importance['feature'], feature_importance['importance'], color='steelblue')
plt.xlabel('Importance', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title('Feature Importance Ranking', fontsize=14, fontweight='bold')
plt.grid(axis='x', alpha=0.3)
for i, (idx, row) in enumerate(feature_importance.iterrows()):
    plt.text(row['importance'], i, f" {row['importance']:.4f}",
             va='center', fontsize=10)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / '1_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   [OK] Saved: {OUTPUT_DIR / '1_feature_importance.png'}")

# ========== 3. Confusion Matrix Heatmap ==========
print("3. Generating confusion matrix...")
cm = confusion_matrix(y, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted Normal', 'Predicted Fault'],
            yticklabels=['Actual Normal', 'Actual Fault'],
            cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('Actual Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)

# Add percentage in each cell
for i in range(2):
    for j in range(2):
        percentage = cm[i, j] / cm.sum() * 100
        plt.text(j+0.5, i+0.7, f'({percentage:.1f}%)',
                ha='center', va='center', fontsize=10, color='gray')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '2_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   [OK] Saved: {OUTPUT_DIR / '2_confusion_matrix.png'}")

# ========== 4. Feature Distribution Box Plots ==========
print("4. Generating feature distribution plots...")
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

features = X.columns.tolist()
for idx, feature in enumerate(features):
    ax = axes[idx]

    # Prepare data
    normal_data = df_feat[df_feat['label'] == 0][feature]
    fault_data = df_feat[df_feat['label'] == 1][feature]

    # Draw box plots
    bp = ax.boxplot([normal_data, fault_data],
                     labels=['Normal', 'Fault'],
                     patch_artist=True,
                     widths=0.6)

    # Set colors
    bp['boxes'][0].set_facecolor('lightgreen')
    bp['boxes'][1].set_facecolor('lightcoral')

    ax.set_title(feature, fontsize=11, fontweight='bold')
    ax.set_ylabel('Value', fontsize=9)
    ax.grid(axis='y', alpha=0.3)

plt.suptitle('Feature Distribution Comparison: Normal vs Fault Cables', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / '3_feature_distributions.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   [OK] Saved: {OUTPUT_DIR / '3_feature_distributions.png'}")

# ========== 5. Feature Correlation Heatmap ==========
print("5. Generating feature correlation heatmap...")
corr = X.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            vmin=-1, vmax=1, center=0,
            square=True, linewidths=0.5,
            cbar_kws={'label': 'Correlation Coefficient'})
plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / '4_feature_correlation.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   [OK] Saved: {OUTPUT_DIR / '4_feature_correlation.png'}")

# ========== 6. Cooling Curve Comparison ==========
print("6. Generating cooling curve comparison...")
df_raw = pd.read_csv(RAW_DATA_CSV)

fig, axes = plt.subplots(2, 1, figsize=(12, 10))

# 6.1 Fault Cable Cooling Curves
ax1 = axes[0]
fault_cables = df_feat[df_feat['label'] == 1]['cable_id'].tolist()
for cable_id in fault_cables:
    cable_data = df_raw[df_raw['cable_id'] == cable_id].sort_values('time')
    ax1.plot(cable_data['time'], cable_data['temperature'],
             marker='o', markersize=3, label=cable_id, linewidth=2)

ax1.set_xlabel('Time (seconds)', fontsize=11)
ax1.set_ylabel('Temperature (°C)', fontsize=11)
ax1.set_title('Fault Cable Cooling Curves', fontsize=12, fontweight='bold')
ax1.legend(loc='best', fontsize=9)
ax1.grid(True, alpha=0.3)

# 6.2 Normal Cable Cooling Curves
ax2 = axes[1]
normal_cables = df_feat[df_feat['label'] == 0]['cable_id'].tolist()
# Only show one curve (since N1-N5 have identical data)
cable_data = df_raw[df_raw['cable_id'] == normal_cables[0]].sort_values('time')
ax2.plot(cable_data['time'], cable_data['temperature'],
         marker='o', markersize=3, label='Normal Cables (N1-N5)',
         linewidth=2, color='green')

ax2.set_xlabel('Time (seconds)', fontsize=11)
ax2.set_ylabel('Temperature (°C)', fontsize=11)
ax2.set_title('Normal Cable Cooling Curves', fontsize=12, fontweight='bold')
ax2.legend(loc='best', fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '5_cooling_curves.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   [OK] Saved: {OUTPUT_DIR / '5_cooling_curves.png'}")

# ========== 7. Prediction Summary ==========
print("7. Generating prediction summary...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 7.1 Actual Label Distribution
ax1 = axes[0]
labels_count = y.value_counts().sort_index()
colors = ['lightgreen', 'lightcoral']
bars1 = ax1.bar(['Normal', 'Fault'], labels_count.values, color=colors, edgecolor='black', linewidth=1.5)
ax1.set_ylabel('Count', fontsize=11)
ax1.set_title('Actual Label Distribution', fontsize=12, fontweight='bold')
ax1.set_ylim(0, max(labels_count.values) + 1)
for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}',
            ha='center', va='bottom', fontsize=12, fontweight='bold')

# 7.2 Prediction Accuracy
ax2 = axes[1]
correct = (y == y_pred).sum()
incorrect = (y != y_pred).sum()
bars2 = ax2.bar(['Correct', 'Incorrect'], [correct, incorrect],
                color=['lightblue', 'lightyellow'], edgecolor='black', linewidth=1.5)
ax2.set_ylabel('Count', fontsize=11)
ax2.set_title(f'Prediction Accuracy (Accuracy: {correct/len(y)*100:.1f}%)', fontsize=12, fontweight='bold')
ax2.set_ylim(0, max(correct, incorrect) + 1)
for bar in bars2:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}',
            ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / '6_prediction_summary.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   [OK] Saved: {OUTPUT_DIR / '6_prediction_summary.png'}")

# ========== 8. Generate Training Report ==========
print("8. Generating training report text file...")
report_path = OUTPUT_DIR / 'training_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("="*60 + "\n")
    f.write("Cable Fault Detection Model Training Report\n")
    f.write("="*60 + "\n\n")

    f.write("1. Dataset Information\n")
    f.write("-"*60 + "\n")
    f.write(f"   Total Samples: {len(df_feat)}\n")
    f.write(f"   Normal Cables: {(y==0).sum()}\n")
    f.write(f"   Fault Cables: {(y==1).sum()}\n")
    f.write(f"   Number of Features: {X.shape[1]}\n\n")

    f.write("2. Model Configuration\n")
    f.write("-"*60 + "\n")
    f.write("   Model Type: Random Forest Classifier\n")
    f.write("   Parameters:\n")
    f.write("     - n_estimators: 50\n")
    f.write("     - max_depth: 3\n")
    f.write("     - min_samples_split: 2\n")
    f.write("     - min_samples_leaf: 1\n")
    f.write("   Evaluation Method: Leave-One-Out Cross-Validation\n\n")

    f.write("3. Model Performance\n")
    f.write("-"*60 + "\n")
    accuracy = (y == y_pred).sum() / len(y)
    f.write(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n")
    f.write(f"   Correct Predictions: {(y == y_pred).sum()}/{len(y)}\n")
    f.write(f"   Incorrect Predictions: {(y != y_pred).sum()}/{len(y)}\n\n")

    f.write("4. Confusion Matrix\n")
    f.write("-"*60 + "\n")
    f.write(f"                Predicted Normal    Predicted Fault\n")
    f.write(f"   Actual Normal        {cm[0,0]}                   {cm[0,1]}\n")
    f.write(f"   Actual Fault         {cm[1,0]}                   {cm[1,1]}\n\n")

    f.write("5. Feature Importance Ranking\n")
    f.write("-"*60 + "\n")
    for idx, row in feature_importance.sort_values('importance', ascending=False).iterrows():
        f.write(f"   {row['feature']:20s}: {row['importance']:.4f}\n")
    f.write("\n")

    f.write("6. Detailed Classification Report\n")
    f.write("-"*60 + "\n")
    report = classification_report(y, y_pred, target_names=['Normal', 'Fault'], zero_division=0)
    f.write(report)
    f.write("\n")

    f.write("7. Improvements Made\n")
    f.write("-"*60 + "\n")
    f.write("   [OK] Used np.gradient instead of np.roll to avoid boundary errors\n")
    f.write("   [OK] Fixed 10s_drop calculation (T[0]-T[1] instead of T[0]-T[10])\n")
    f.write("   [OK] Used Leave-One-Out CV optimized for small datasets\n")
    f.write("   [OK] Simplified model parameters to prevent overfitting\n")
    f.write("\n")

print(f"   [OK] Saved: {report_path}")

print()
print("="*60)
print("[OK] All visualization charts generated successfully!")
print("="*60)
print(f"\nOutput Directory: {OUTPUT_DIR}")
print("\nGenerated Files:")
print("  1. 1_feature_importance.png    - Feature Importance Ranking")
print("  2. 2_confusion_matrix.png      - Confusion Matrix")
print("  3. 3_feature_distributions.png - Feature Distribution Box Plots")
print("  4. 4_feature_correlation.png   - Feature Correlation Heatmap")
print("  5. 5_cooling_curves.png        - Cooling Curve Comparison")
print("  6. 6_prediction_summary.png    - Prediction Summary")
print("  7. training_report.txt         - Training Report (Text)")
print()
