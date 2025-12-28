import pandas as pd
import numpy as np
from pathlib import Path

# 使用相對路徑
BASE_DIR = Path(__file__).parent
INPUT_CSV = BASE_DIR / 'data' / 'cabledata.csv'
OUTPUT_CSV = BASE_DIR / 'result' / 'cable_features.csv'

"""
從 CSV 讀取溫度資料，計算速度、加速度、曲率，
並萃取統計特徵輸出 CSV。
每筆資料代表一條鋼纜。
CSV 欄位：cable_id, time, temperature, label

修正內容：
1. 使用 np.gradient 代替 np.roll 避免邊界錯誤
2. 修正 10s_drop 計算（應為 T[0]-T[1]，而非 T[0]-T[10]）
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
            '10s_drop': drop_10s,
            'label': int(group['label'].iloc[0])
        }
        feats.append(feat)

    return pd.DataFrame(feats)


def main():
    df = pd.read_csv(INPUT_CSV)
    # －－－－－－－－－－－－－－－－－－
    # 確保 time／temperature 是數值型別
    df['time'] = pd.to_numeric(df['time'], errors='coerce')
    df['temperature'] = pd.to_numeric(df['temperature'], errors='coerce')
    df = df.dropna(subset=['time','temperature'])
    # －－－－－－－－－－－－－－－－－－
    df_feat = extract_features(df)
    df_feat.to_csv(OUTPUT_CSV, index=False)
    print(f"已為 {len(df_feat)} 條鋼纜萃取特徵，並儲存至 {OUTPUT_CSV}")



if __name__ == '__main__':
    main()