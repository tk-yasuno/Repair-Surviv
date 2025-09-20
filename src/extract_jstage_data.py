"""
J-STAGE PDF Table Extraction Tool
化学プラント論文からセンサーデータ表を自動抽出

Usage:
    python extract_jstage_data.py --pdf_path "paper.pdf" --output_path "data.csv"
"""

import pandas as pd
import tabula
import argparse
import numpy as np
from datetime import datetime
import re
import warnings
warnings.filterwarnings('ignore')

class JStageDataExtractor:
    """J-STAGE論文からセンサーデータを抽出するクラス"""
    
    def __init__(self):
        self.sensor_keywords = [
            # 日本語キーワード
            '圧力', '流量', '温度', '振動', '密度', '粘度', 
            '差圧', '流速', '回転数', '電流', '電圧',
            # 英語キーワード
            'pressure', 'flow', 'temperature', 'vibration', 
            'density', 'viscosity', 'current', 'voltage', 'rpm'
        ]
        
        self.time_keywords = [
            '時刻', '時間', 'time', 'timestamp', '日時', 'datetime'
        ]
        
        self.event_keywords = [
            '故障', '修繕', '異常', 'failure', 'repair', 'maintenance', 
            'fault', 'error', '停止', 'stop', 'shutdown'
        ]
    
    def extract_tables_from_pdf(self, pdf_path, pages='all'):
        """PDFから表を抽出"""
        try:
            tables = tabula.read_pdf(
                pdf_path, 
                pages=pages, 
                multiple_tables=True,
                encoding='utf-8'
            )
            print(f"Found {len(tables)} tables in PDF")
            return tables
        except Exception as e:
            print(f"Error extracting tables: {e}")
            return []
    
    def is_sensor_data_table(self, df):
        """表がセンサーデータかどうか判定"""
        if df.empty or len(df.columns) < 3:
            return False
        
        # カラム名をチェック
        column_text = ' '.join([str(col).lower() for col in df.columns])
        
        # センサーキーワードが含まれるかチェック
        sensor_found = any(keyword.lower() in column_text for keyword in self.sensor_keywords)
        
        # 時刻関連キーワードが含まれるかチェック
        time_found = any(keyword.lower() in column_text for keyword in self.time_keywords)
        
        # 数値データが多いかチェック
        numeric_ratio = len(df.select_dtypes(include=[np.number]).columns) / len(df.columns)
        
        return sensor_found and (time_found or numeric_ratio > 0.5)
    
    def standardize_column_names(self, df):
        """カラム名を標準化"""
        column_mapping = {
            # 日本語 → 英語
            '設備ID': 'unit_id',
            '設備番号': 'unit_id', 
            'ユニットID': 'unit_id',
            '時刻': 'timestamp',
            '時間': 'timestamp',
            '日時': 'timestamp',
            '故障': 'failure_event',
            '故障フラグ': 'failure_event',
            '修繕': 'repair_event',
            '修理': 'repair_event',
            'メンテナンス': 'repair_event',
            '圧力': 'sensor_pressure',
            '差圧': 'sensor_pressure_diff',
            '流量': 'sensor_flow',
            '流速': 'sensor_flow_rate',
            '温度': 'sensor_temperature',
            '振動': 'sensor_vibration',
            '回転数': 'sensor_rpm',
            '電流': 'sensor_current',
            '電圧': 'sensor_voltage',
            # 英語はそのまま
            'unit': 'unit_id',
            'time': 'timestamp',
            'failure': 'failure_event',
            'repair': 'repair_event',
            'pressure': 'sensor_pressure',
            'flow': 'sensor_flow',
            'temperature': 'sensor_temperature',
            'vibration': 'sensor_vibration'
        }
        
        # カラム名の標準化
        new_columns = []
        for col in df.columns:
            col_str = str(col).strip()
            # 完全一致での置換
            if col_str in column_mapping:
                new_columns.append(column_mapping[col_str])
            # 部分一致での置換
            else:
                matched = False
                for jp_key, en_key in column_mapping.items():
                    if jp_key in col_str:
                        new_columns.append(en_key)
                        matched = True
                        break
                if not matched:
                    # センサーデータらしいカラムを自動検出
                    if any(keyword in col_str.lower() for keyword in self.sensor_keywords):
                        sensor_name = col_str.lower().replace(' ', '_').replace('(', '').replace(')', '')
                        new_columns.append(f'sensor_{sensor_name}')
                    else:
                        new_columns.append(col_str)
        
        df.columns = new_columns
        return df
    
    def preprocess_data(self, df):
        """データの前処理"""
        if df.empty:
            return df
        
        # カラム名標準化
        df = self.standardize_column_names(df)
        
        # 欠損値処理
        df = df.dropna(how='all')  # 全て欠損の行を削除
        
        # データ型変換
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        
        # イベントフラグの変換
        for col in ['failure_event', 'repair_event']:
            if col in df.columns:
                # 文字列から数値への変換
                df[col] = df[col].astype(str).str.lower()
                df[col] = df[col].map({
                    '1': 1, '0': 0, 'true': 1, 'false': 0, 
                    'yes': 1, 'no': 0, 'あり': 1, 'なし': 0,
                    '有': 1, '無': 0, '○': 1, '×': 0
                }).fillna(0).astype(int)
        
        # 数値カラムの処理
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            # 異常値の除去（IQR method）
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
        
        # unit_idがない場合は生成
        if 'unit_id' not in df.columns:
            df['unit_id'] = 'UNIT_01'
        
        return df
    
    def extract_and_process(self, pdf_path, output_path):
        """PDF抽出から処理まで一括実行"""
        print(f"Processing PDF: {pdf_path}")
        
        # 表を抽出
        tables = self.extract_tables_from_pdf(pdf_path)
        
        if not tables:
            print("No tables found in PDF")
            return None
        
        # センサーデータ表を特定・結合
        sensor_tables = []
        for i, table in enumerate(tables):
            if self.is_sensor_data_table(table):
                print(f"Found sensor data table {i+1}: {table.shape}")
                processed_table = self.preprocess_data(table.copy())
                if not processed_table.empty:
                    sensor_tables.append(processed_table)
        
        if not sensor_tables:
            print("No sensor data tables found")
            return None
        
        # 表を結合
        combined_df = pd.concat(sensor_tables, ignore_index=True, sort=False)
        
        # 最終検証
        issues = self.validate_data(combined_df)
        if issues:
            print("Data validation issues:")
            for issue in issues:
                print(f"  - {issue}")
        
        # 保存
        combined_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"Extracted data saved: {output_path}")
        print(f"Final dataset: {combined_df.shape[0]} rows, {combined_df.shape[1]} columns")
        
        return combined_df
    
    def validate_data(self, df):
        """データ品質チェック"""
        issues = []
        
        if df.empty:
            issues.append("Dataset is empty")
            return issues
        
        # 基本統計
        if len(df) < 10:
            issues.append(f"Dataset too small: {len(df)} rows")
        
        # センサーデータの存在確認
        sensor_cols = [col for col in df.columns if col.startswith('sensor_')]
        if len(sensor_cols) == 0:
            issues.append("No sensor columns found")
        
        # 時刻データの確認
        if 'timestamp' in df.columns:
            if df['timestamp'].isna().all():
                issues.append("All timestamp values are missing")
        
        # イベントデータの確認
        if 'failure_event' in df.columns:
            failure_rate = df['failure_event'].mean()
            if failure_rate == 0:
                issues.append("No failure events found")
            elif failure_rate > 0.5:
                issues.append(f"Failure rate too high: {failure_rate:.2%}")
        
        return issues

def main():
    parser = argparse.ArgumentParser(description='Extract sensor data from J-STAGE papers')
    parser.add_argument('--pdf_path', type=str, required=True, help='Path to PDF file')
    parser.add_argument('--output_path', type=str, required=True, help='Output CSV path')
    parser.add_argument('--pages', type=str, default='all', help='Pages to extract (default: all)')
    
    args = parser.parse_args()
    
    extractor = JStageDataExtractor()
    result = extractor.extract_and_process(args.pdf_path, args.output_path)
    
    if result is not None:
        print("\nData extraction completed successfully!")
        print(f"Columns: {list(result.columns)}")
    else:
        print("Data extraction failed!")

if __name__ == "__main__":
    main()