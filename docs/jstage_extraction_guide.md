# 📊 J-STAGE データ抽出ガイド

**化学プラントのストレーナー詰まり履歴データをCSV化するための手順書**

## 🎯 抽出対象データ

### 検索キーワード（J-STAGE）
```
- "化学プラント" AND "ストレーナー" AND "詰まり"
- "chemical plant" AND "strainer" AND "blockage"
- "メンテナンス" AND "故障データ" AND "化学プロセス"
- "maintenance" AND "failure data" AND "chemical process"
```

### 対象論文の特徴
- **期間**: 2015年以降（センサーデータが豊富）
- **分野**: 化学工学、プロセス工学、メンテナンス工学
- **データ**: 時系列センサーデータ + 故障/修繕記録

## 📋 必要なデータカラム

### 必須カラム（Core Fields）
| カラム名 | データ型 | 説明 | 例 |
|----------|----------|------|-----|
| `unit_id` | string | プラント設備識別子 | "STRAINER_001" |
| `timestamp` | datetime | データ測定時刻 | "2023-01-15 14:30:00" |
| `failure_event` | binary | 故障発生フラグ | 0 or 1 |
| `repair_event` | binary | 修繕実施フラグ | 0 or 1 |
| `sensor_pressure` | float | 圧力センサー値 | 1.23 (MPa) |
| `sensor_flow` | float | 流量センサー値 | 45.6 (L/min) |

### 拡張カラム（Extended Fields）
| カラム名 | データ型 | 説明 | 例 |
|----------|----------|------|-----|
| `runtime_hours` | float | 稼働時間 | 1234.5 |
| `downtime_minutes` | float | 停止時間 | 120.0 |
| `maintenance_type` | string | 修繕種類 | "preventive", "corrective" |
| `sensor_vibration` | float | 振動センサー値 | 0.05 (mm/s) |
| `sensor_temperature` | float | 温度センサー値 | 85.2 (°C) |
| `operator_notes` | string | オペレーター記録 | "異常音あり" |

## 🔍 データ抽出手順

### Step 1: 論文検索と選定
```bash
1. J-STAGE (https://www.jstage.jst.go.jp/) にアクセス
2. 検索キーワードで論文を検索
3. 表やグラフにセンサーデータが含まれる論文を選定
4. PDFをダウンロード
```

### Step 2: 表データの抽出
```bash
# 手動抽出の場合
1. PDF内の表を特定
2. 表データをExcelにコピー&ペースト
3. カラム名を標準化

# 自動抽出の場合（推奨）
1. tabula-py でPDF表を自動抽出
2. pandasで前処理
3. 標準CSVフォーマットに変換
```

### Step 3: データ前処理
```python
import pandas as pd
import numpy as np
from datetime import datetime

def preprocess_jstage_data(raw_df):
    """J-STAGEから抽出した生データを前処理"""
    
    # 1. カラム名標準化
    column_mapping = {
        '設備ID': 'unit_id',
        '時刻': 'timestamp', 
        '故障': 'failure_event',
        '修繕': 'repair_event',
        '圧力': 'sensor_pressure',
        '流量': 'sensor_flow'
    }
    df = raw_df.rename(columns=column_mapping)
    
    # 2. データ型変換
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['failure_event'] = df['failure_event'].astype(int)
    df['repair_event'] = df['repair_event'].astype(int)
    
    # 3. 異常値除去
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        df = df[~((df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR)))]
    
    return df
```

## 📁 データファイル構成

### ファイル命名規則
```
chemical_plant_strainer_YYYY_MM_DD.csv
jstage_paper_[著者名]_[年].csv
synthetic_repair_events_v[バージョン].csv
```

### ディレクトリ構造
```
data/
├── raw/
│   ├── jstage_paper_tanaka_2023.csv      # 原論文データ
│   ├── jstage_paper_suzuki_2022.csv      # 原論文データ
│   └── chemical_plant_combined.csv       # 統合データ
├── processed/
│   ├── repair_segmented_data.csv         # 修繕イベント分割済み
│   └── feature_engineered_data.csv       # 特徴量エンジニアリング済み
└── synthetic/
    └── weibull_repair_simulation.csv     # 合成データ
```

## 🛠️ 自動抽出スクリプト

### PDF表抽出（tabula-py使用）
```python
import tabula
import pandas as pd

def extract_tables_from_jstage_pdf(pdf_path, output_path):
    """J-STAGE論文PDFから表を自動抽出"""
    
    # PDF内の全表を抽出
    tables = tabula.read_pdf(pdf_path, pages='all', multiple_tables=True)
    
    combined_df = pd.DataFrame()
    
    for i, table in enumerate(tables):
        # センサーデータらしい表を特定
        if is_sensor_data_table(table):
            processed_table = preprocess_table(table)
            combined_df = pd.concat([combined_df, processed_table], ignore_index=True)
    
    # 標準フォーマットで保存
    combined_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"抽出完了: {len(combined_df)} rows saved to {output_path}")

def is_sensor_data_table(df):
    """表がセンサーデータかどうか判定"""
    sensor_keywords = ['圧力', '流量', '温度', '振動', 'pressure', 'flow', 'temperature']
    
    # カラム名にセンサーキーワードが含まれるかチェック
    for col in df.columns:
        if any(keyword in str(col).lower() for keyword in sensor_keywords):
            return True
    return False
```

## 📈 データ品質チェック

### 必須検証項目
```python
def validate_jstage_data(df):
    """抽出データの品質チェック"""
    
    issues = []
    
    # 1. 必須カラムの存在確認
    required_cols = ['unit_id', 'timestamp', 'failure_event', 'repair_event']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        issues.append(f"Missing required columns: {missing_cols}")
    
    # 2. データ型チェック
    if 'timestamp' in df.columns:
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            issues.append("timestamp column is not datetime type")
    
    # 3. 修繕イベントの妥当性
    if 'repair_event' in df.columns and 'failure_event' in df.columns:
        repair_before_failure = df[
            (df['repair_event'] == 1) & (df['failure_event'] == 0)
        ].shape[0]
        if repair_before_failure == 0:
            issues.append("No repair events before failures (suspicious)")
    
    # 4. データ量チェック
    if len(df) < 100:
        issues.append(f"Dataset too small: {len(df)} rows")
    
    return issues
```

## 🎯 目標データセット

### 統計指標
- **総レコード数**: 10,000+ rows
- **設備数**: 20+ units
- **観測期間**: 2+ years
- **故障イベント**: 100+ failures
- **修繕イベント**: 200+ repairs
- **センサー種類**: 4+ sensor types

### 期待される時系列パターン
```
正常稼働 → センサー値異常 → 修繕実施 → 正常復旧 → 再劣化 → 故障発生
```

## 📞 サポートとトラブルシューティング

### よくある問題
1. **PDF表の抽出失敗**: 手動でExcel経由で抽出
2. **文字化け**: UTF-8-SIGエンコーディング使用
3. **時刻フォーマット不統一**: `pd.to_datetime()` で統一
4. **センサー単位不明**: 論文の説明文から推定

### 追加データソース
- **NEDO産業技術データベース**
- **化学工学会論文集**
- **石油学会誌**
- **公開プラントデータセット**

---

**次のステップ**: データ抽出完了後、`src/repair_segmenter.py` でのセグメント分析に進む