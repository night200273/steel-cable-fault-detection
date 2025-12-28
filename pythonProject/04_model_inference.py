import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# 使用相對路徑
BASE_DIR = Path(__file__).parent
RAW_CSV = BASE_DIR / 'data' / 'cabledata.csv'
MODEL_PATH = BASE_DIR / 'save' / 'cable_classifier_model.pkl'
OUTPUT_CSV = BASE_DIR / 'result' / 'final_result' / 'predictions.csv'

"""
讀取原始溫度資料，使用訓練好的模型做分類推論，
將結果輸出成 predictions.csv。

修正內容：
1. 使用 np.gradient 代替 np.roll 避免邊界錯誤
2. 修正 10s_drop 計算（應為 T[0]-T[1]，而非 T[0]-T[10]）
3. 與 02_feature_extraction.py 保持一致的特徵計算方式
"""

def extract_features(df: pd.DataFrame, default_dt: float = 1.0) -> pd.DataFrame:
    feats = []
    for cid, group in df.groupby('cable_id'):
        group = group.sort_values('time')
        T = group['temperature'].values
        t = group['time'].values

        # 計算一階導數（冷卻速率）- 使用 np.gradient 避免邊界問題
        dT_dt = np.gradient(T, t)

        # 計算二階導數（冷卻加速度）
        d2T_dt2 = np.gradient(dT_dt, t)

        # 計算曲率
        kappa = np.abs(d2T_dt2) / (1 + dT_dt**2) ** 1.5

        # 修正 10s_drop：T[1] 才是 10 秒時的溫度（假設時間間隔為 10 秒）
        drop_10s = float(T[0] - T[1]) if len(T) > 1 else 0.0

        feat = {
            'cable_id': cid,
            'initial_temp': float(T[0]),
            'stable_temp': float(np.mean(T[-5:])),
            'max_rate': float(np.max(np.abs(dT_dt))),
            'mean_rate': float(np.mean(np.abs(dT_dt))),
            'std_rate': float(np.std(dT_dt)),
            'max_curvature': float(np.max(kappa)),
            'std_curvature': float(np.std(kappa)),
            '10s_drop': drop_10s
        }
        feats.append(feat)

    return pd.DataFrame(feats)


def main():
    # 1. Load raw data
    print(f"讀取原始資料: {RAW_CSV}")
    df_raw = pd.read_csv(RAW_CSV)

    # 1.1 Ensure numeric types and drop invalid rows
    df_raw['time'] = pd.to_numeric(df_raw['time'], errors='coerce')
    df_raw['temperature'] = pd.to_numeric(df_raw['temperature'], errors='coerce')
    df_raw = df_raw.dropna(subset=['time', 'temperature'])

    print(f"共 {df_raw['cable_id'].nunique()} 條鋼纜待預測")
    print()

    # 2. Extract features
    print("萃取特徵...")
    df_feat = extract_features(df_raw)

    # 3. Prepare input for model
    X = df_feat.drop(columns=['cable_id'])

    # 4. Load model
    print(f"載入模型: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)

    # 5. Predict
    print("執行預測...")
    y_pred = model.predict(X)

    # 6. Save predictions
    df_out = pd.DataFrame({
        'cable_id': df_feat['cable_id'],
        'prediction': y_pred,
        'status': ['故障' if p == 1 else '正常' for p in y_pred]
    })

    # 確保輸出目錄存在
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUTPUT_CSV, index=False)

    print(f"\n預測結果已儲存至: {OUTPUT_CSV}")
    print("\n預測結果:")
    print(df_out.to_string(index=False))
    print(f"\n統計: 正常={(y_pred==0).sum()} 條, 故障={(y_pred==1).sum()} 條")

if __name__ == '__main__':
    main()
