import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# 使用相對路徑
BASE_DIR = Path(__file__).parent
RAW_DATA_CSV = BASE_DIR / 'data' / 'cabledata.csv'
FEATURE_CSV = BASE_DIR / 'result' / 'cable_features.csv'
OUTPUT_DIR = BASE_DIR / 'result' / 'training_visualizations'

# 確保輸出目錄存在
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("="*60)
print("Generating Cooling Curve Comparison for All Cables")
print("="*60)
print()

# 讀取資料
print("Loading data...")
df_raw = pd.read_csv(RAW_DATA_CSV)
df_feat = pd.read_csv(FEATURE_CSV)

# 建立圖表
plt.figure(figsize=(12, 8))

# 定義顏色配置
fault_cables = df_feat[df_feat['label'] == 1]['cable_id'].tolist()
normal_cables = df_feat[df_feat['label'] == 0]['cable_id'].tolist()

# 繪製所有鋼纜的冷卻曲線
for cable_id in df_raw['cable_id'].unique():
    cable_data = df_raw[df_raw['cable_id'] == cable_id].sort_values('time')

    # 根據是否為故障鋼纜選擇顏色和線條樣式
    if cable_id in fault_cables:
        # 故障鋼纜使用暖色系
        plt.plot(cable_data['time'], cable_data['temperature'],
                marker='', linewidth=2, label=cable_id)
    else:
        # 正常鋼纜使用冷色系
        plt.plot(cable_data['time'], cable_data['temperature'],
                marker='', linewidth=2, label=cable_id)

# 設定圖表標籤和標題
plt.xlabel('Time (s)', fontsize=12)
plt.ylabel('Temperature (°C)', fontsize=12)
plt.title('Cooling Curve Comparison for All Cables', fontsize=14, fontweight='bold')
plt.legend(loc='upper right', fontsize=10, ncol=2)
plt.grid(True, alpha=0.3)

# 儲存圖表
plt.tight_layout()
output_path = OUTPUT_DIR / '7_all_cooling_curves.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"[OK] Saved: {output_path}")
print()
print("="*60)
print("Chart generated successfully!")
print("="*60)
