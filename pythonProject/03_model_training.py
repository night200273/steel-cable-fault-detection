import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import LeaveOneOut, cross_val_score, cross_val_predict
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import joblib

# 使用相對路徑
BASE_DIR = Path(__file__).parent
FEATURE_CSV = BASE_DIR / 'result' / 'cable_features.csv'
MODEL_PATH = BASE_DIR / 'save' / 'cable_classifier_model.pkl'

"""
針對小資料集優化的訓練策略：
1. 使用 Leave-One-Out Cross-Validation 代替 train/test split
2. 簡化模型參數避免過擬合
3. 使用全部資料訓練最終模型
"""


def main():
    # 1. Load features
    df = pd.read_csv(FEATURE_CSV)
    X = df.drop(columns=['cable_id', 'label'])
    y = df['label']

    print(f"資料集大小: {len(df)} 筆 (正常: {(y==0).sum()}, 故障: {(y==1).sum()})")
    print(f"特徵數量: {X.shape[1]}")
    print()

    # 2. 針對小資料集使用 Leave-One-Out CV
    loo = LeaveOneOut()

    # 3. 使用固定參數避免過擬合（針對小資料集）
    model = RandomForestClassifier(
        n_estimators=50,           # 減少樹的數量
        max_depth=3,               # 限制深度避免過擬合
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    )

    # 4. 使用 LOO 評估模型效能
    print("使用 Leave-One-Out Cross-Validation 評估模型...")
    scores = cross_val_score(model, X, y, cv=loo, scoring='accuracy')
    y_pred = cross_val_predict(model, X, y, cv=loo)

    print(f"LOO CV Accuracy: {scores.mean():.4f} (±{scores.std():.4f})")
    print(f"正確預測: {(y_pred == y).sum()}/{len(y)} 筆")
    print()
    print("分類報告:")
    print(classification_report(y, y_pred, zero_division=0, target_names=['正常', '故障']))
    print()
    print("混淆矩陣:")
    print(confusion_matrix(y, y_pred))
    print()

    # 5. 用全部資料訓練最終模型
    print("使用全部資料訓練最終模型...")
    model.fit(X, y)

    # 6. 顯示特徵重要性
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\n特徵重要性排名:")
    for idx, row in feature_importance.iterrows():
        print(f"  {row['feature']:15s}: {row['importance']:.4f}")

    # 7. Save model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\n模型已儲存至 {MODEL_PATH}")


if __name__ == '__main__':
    main()