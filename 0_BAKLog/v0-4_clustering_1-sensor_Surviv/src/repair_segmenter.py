"""
Repair Event Segmentation Module
修繕イベントによる時系列データセグメント分割

Repair-Aware Survival Analysisの核心となる、修繕イベントを基準とした
時系列データの分割処理を実装。

Classes:
    RepairSegmenter: 修繕イベント分割の主要クラス
    SegmentAnalyzer: 分割後セグメントの統計分析
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Optional
from datetime import datetime, timedelta
import warnings

class RepairSegmenter:
    """
    修繕イベントによる生存時間データの分割クラス
    
    機能:
    - 修繕イベント前後でのデータセグメント分割
    - 各セグメントでの生存時間・イベント定義
    - セグメント品質評価
    """
    
    def __init__(self, 
                 min_segment_size: int = 10,
                 max_gap_hours: float = 24.0,
                 verbose: bool = True):
        """
        Parameters:
        -----------
        min_segment_size : int
            最小セグメントサイズ（レコード数）
        max_gap_hours : float  
            許容する最大時間ギャップ（時間）
        verbose : bool
            詳細ログ出力フラグ
        """
        self.min_segment_size = min_segment_size
        self.max_gap_hours = max_gap_hours
        self.verbose = verbose
        
        # 分割結果の保存
        self.segments_ = {}
        self.segment_stats_ = {}
        
    def segment_by_repair(self, 
                         data: pd.DataFrame, 
                         unit_col: str = 'unit_id',
                         time_col: str = 'timestamp', 
                         repair_col: str = 'repair_event',
                         failure_col: str = 'failure_event') -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        修繕イベントを基準にデータを pre_repair / post_repair に分割
        
        Parameters:
        -----------
        data : pd.DataFrame
            入力データ（unit_id, timestamp, repair_event, failure_event含む）
        unit_col : str
            設備ID列名  
        time_col : str
            時刻列名
        repair_col : str
            修繕イベント列名
        failure_col : str
            故障イベント列名
            
        Returns:
        --------
        pre_repair_data : pd.DataFrame
            修繕前データ（生存分析用に変換済み）
        post_repair_data : pd.DataFrame  
            修繕後データ（生存分析用に変換済み）
        """
        
        if self.verbose:
            print("Starting repair event segmentation...")
            print(f"Input data shape: {data.shape}")
        
        # データ検証
        self._validate_input_data(data, unit_col, time_col, repair_col, failure_col)
        
        # 時刻でソート
        data_sorted = data.sort_values([unit_col, time_col]).copy()
        
        pre_repair_segments = []
        post_repair_segments = []
        
        # 設備ごとに処理
        for unit_id in data_sorted[unit_col].unique():
            unit_data = data_sorted[data_sorted[unit_col] == unit_id].copy()
            
            # 修繕イベントを特定
            repair_events = unit_data[unit_data[repair_col] == 1]
            
            if len(repair_events) == 0:
                # 修繕イベントなし → 全期間を1つのセグメントとして扱う
                segment = self._create_survival_segment(
                    unit_data, unit_id, 'no_repair', 0
                )
                if len(segment) >= self.min_segment_size:
                    pre_repair_segments.append(segment)
                continue
            
            # 最初の修繕イベント時刻を取得
            first_repair_time = repair_events.iloc[0][time_col]
            
            # Pre-repair segment (修繕前)
            pre_repair_data = unit_data[unit_data[time_col] < first_repair_time]
            if len(pre_repair_data) >= self.min_segment_size:
                pre_segment = self._create_survival_segment(
                    pre_repair_data, unit_id, 'pre_repair', 0
                )
                pre_repair_segments.append(pre_segment)
            
            # Post-repair segment (修繕後)  
            post_repair_data = unit_data[unit_data[time_col] >= first_repair_time]
            if len(post_repair_data) >= self.min_segment_size:
                post_segment = self._create_survival_segment(
                    post_repair_data, unit_id, 'post_repair', 1
                )
                post_repair_segments.append(post_segment)
        
        # セグメントを結合
        pre_repair_df = pd.concat(pre_repair_segments, ignore_index=True) if pre_repair_segments else pd.DataFrame()
        post_repair_df = pd.concat(post_repair_segments, ignore_index=True) if post_repair_segments else pd.DataFrame()
        
        # 結果の保存
        self.segments_ = {
            'pre_repair': pre_repair_df,
            'post_repair': post_repair_df
        }
        
        # 統計情報の計算
        self._calculate_segment_statistics()
        
        if self.verbose:
            print(f"Pre-repair segments: {len(pre_repair_df)} records")
            print(f"Post-repair segments: {len(post_repair_df)} records")
        
        return pre_repair_df, post_repair_df
    
    def _create_survival_segment(self, 
                                segment_data: pd.DataFrame, 
                                unit_id: str, 
                                segment_type: str,
                                repair_flag: int) -> pd.DataFrame:
        """
        生存分析用セグメントデータを作成
        
        Parameters:
        -----------
        segment_data : pd.DataFrame
            セグメント生データ
        unit_id : str
            設備ID
        segment_type : str
            セグメント種別 ('pre_repair', 'post_repair', 'no_repair')
        repair_flag : int
            修繕フラグ (0: 修繕前, 1: 修繕後)
            
        Returns:
        --------
        survival_segment : pd.DataFrame
            生存分析用データ（duration, event, features含む）
        """
        
        if len(segment_data) == 0:
            return pd.DataFrame()
        
        # 時刻を基準にした相対時間（時間単位）
        start_time = segment_data['timestamp'].min()
        segment_data = segment_data.copy()
        segment_data['relative_hours'] = (
            segment_data['timestamp'] - start_time
        ).dt.total_seconds() / 3600
        
        # 故障イベントの検出
        failure_occurred = segment_data['failure_event'].max() == 1
        
        if failure_occurred:
            # 故障発生時刻を取得
            failure_idx = segment_data[segment_data['failure_event'] == 1].index[0]
            duration = segment_data.loc[failure_idx, 'relative_hours']
            event = 1  # 故障発生（観測イベント）
        else:
            # 故障なし → 打ち切り
            duration = segment_data['relative_hours'].max()
            event = 0  # 右側打ち切り
        
        # 特徴量の計算（センサーデータの統計量）
        features = self._calculate_segment_features(segment_data)
        
        # 結果データフレーム作成
        result = pd.DataFrame([{
            'unit_id': unit_id,
            'segment_type': segment_type,
            'repair_flag': repair_flag,
            'duration': duration,
            'event': event,
            'n_records': len(segment_data),
            'start_time': start_time,
            'end_time': segment_data['timestamp'].max(),
            **features
        }])
        
        return result
    
    def _calculate_segment_features(self, segment_data: pd.DataFrame) -> Dict:
        """
        セグメントデータから特徴量を計算
        
        Parameters:
        -----------
        segment_data : pd.DataFrame
            セグメント生データ
            
        Returns:
        --------
        features : Dict
            計算された特徴量辞書
        """
        
        features = {}
        
        # センサーデータ列を特定
        sensor_cols = [col for col in segment_data.columns if col.startswith('sensor_')]
        
        for col in sensor_cols:
            if segment_data[col].notna().sum() > 0:
                features[f'{col}_mean'] = segment_data[col].mean()
                features[f'{col}_std'] = segment_data[col].std()
                features[f'{col}_max'] = segment_data[col].max()
                features[f'{col}_min'] = segment_data[col].min()
                features[f'{col}_trend'] = self._calculate_trend(segment_data[col])
        
        # その他の特徴量
        if 'runtime_hours' in segment_data.columns:
            features['runtime_hours'] = segment_data['runtime_hours'].max()
        
        if 'downtime_minutes' in segment_data.columns:
            features['total_downtime'] = segment_data['downtime_minutes'].sum()
        
        return features
    
    def _calculate_trend(self, series: pd.Series) -> float:
        """時系列データのトレンド（傾き）を計算"""
        if len(series) < 2:
            return 0.0
        
        x = np.arange(len(series))
        y = series.values
        
        # 欠損値を除去
        mask = ~np.isnan(y)
        if mask.sum() < 2:
            return 0.0
        
        # 線形回帰で傾きを計算
        slope = np.polyfit(x[mask], y[mask], 1)[0]
        return slope
    
    def _validate_input_data(self, data: pd.DataFrame, 
                           unit_col: str, time_col: str, 
                           repair_col: str, failure_col: str):
        """入力データの検証"""
        
        required_cols = [unit_col, time_col, repair_col, failure_col]
        missing_cols = [col for col in required_cols if col not in data.columns]
        
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        if data.empty:
            raise ValueError("Input data is empty")
        
        # 時刻データの検証
        if not pd.api.types.is_datetime64_any_dtype(data[time_col]):
            raise ValueError(f"Column '{time_col}' must be datetime type")
        
        # イベントデータの検証
        for col in [repair_col, failure_col]:
            if not data[col].isin([0, 1]).all():
                warnings.warn(f"Column '{col}' contains non-binary values")
    
    def _calculate_segment_statistics(self):
        """セグメント統計情報を計算"""
        
        stats = {}
        
        for segment_type, segment_data in self.segments_.items():
            if len(segment_data) > 0:
                stats[segment_type] = {
                    'n_segments': len(segment_data),
                    'n_units': segment_data['unit_id'].nunique(),
                    'event_rate': segment_data['event'].mean(),
                    'mean_duration': segment_data['duration'].mean(),
                    'median_duration': segment_data['duration'].median(),
                    'total_observation_time': segment_data['duration'].sum()
                }
            else:
                stats[segment_type] = {
                    'n_segments': 0,
                    'n_units': 0,
                    'event_rate': 0,
                    'mean_duration': 0,
                    'median_duration': 0,
                    'total_observation_time': 0
                }
        
        self.segment_stats_ = stats
    
    def get_segment_summary(self) -> pd.DataFrame:
        """セグメント統計サマリーを取得"""
        
        if not self.segment_stats_:
            return pd.DataFrame()
        
        summary_data = []
        for segment_type, stats in self.segment_stats_.items():
            summary_data.append({
                'segment_type': segment_type,
                **stats
            })
        
        return pd.DataFrame(summary_data)
    
    def plot_segment_timeline(self, figsize=(12, 8)):
        """セグメント分割のタイムライン可視化"""
        
        try:
            import matplotlib.pyplot as plt
            import matplotlib.dates as mdates
        except ImportError:
            print("matplotlib is required for plotting")
            return None
        
        if not self.segments_:
            print("No segments to plot. Run segment_by_repair() first.")
            return None
        
        fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
        
        # Pre-repair segments
        pre_data = self.segments_['pre_repair']
        if len(pre_data) > 0:
            for i, row in pre_data.iterrows():
                color = 'red' if row['event'] == 1 else 'blue'
                axes[0].barh(row['unit_id'], row['duration'], 
                           left=mdates.date2num(row['start_time']),
                           color=color, alpha=0.7)
        
        axes[0].set_title('Pre-Repair Segments')
        axes[0].set_ylabel('Unit ID')
        
        # Post-repair segments  
        post_data = self.segments_['post_repair']
        if len(post_data) > 0:
            for i, row in post_data.iterrows():
                color = 'red' if row['event'] == 1 else 'green'
                axes[1].barh(row['unit_id'], row['duration'],
                           left=mdates.date2num(row['start_time']),
                           color=color, alpha=0.7)
        
        axes[1].set_title('Post-Repair Segments')
        axes[1].set_ylabel('Unit ID')
        axes[1].set_xlabel('Timeline')
        
        # フォーマット
        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        return fig


class SegmentAnalyzer:
    """
    分割されたセグメントの詳細分析クラス
    
    機能:
    - セグメント間の統計比較
    - 修繕効果の定量評価
    - セグメント品質メトリクス
    """
    
    def __init__(self):
        self.comparison_results_ = {}
    
    def compare_segments(self, 
                        pre_repair: pd.DataFrame, 
                        post_repair: pd.DataFrame) -> Dict:
        """
        修繕前後セグメントの比較分析
        
        Parameters:
        -----------
        pre_repair : pd.DataFrame
            修繕前セグメントデータ
        post_repair : pd.DataFrame
            修繕後セグメントデータ
            
        Returns:
        --------
        comparison : Dict
            比較分析結果
        """
        
        results = {}
        
        # 基本統計比較
        results['basic_stats'] = self._compare_basic_statistics(pre_repair, post_repair)
        
        # 故障率比較
        results['failure_rates'] = self._compare_failure_rates(pre_repair, post_repair)
        
        # 生存時間比較
        results['survival_times'] = self._compare_survival_times(pre_repair, post_repair)
        
        # 特徴量比較
        results['feature_changes'] = self._compare_features(pre_repair, post_repair)
        
        # 修繕効果指標
        results['repair_effectiveness'] = self._calculate_repair_effectiveness(pre_repair, post_repair)
        
        self.comparison_results_ = results
        return results
    
    def _compare_basic_statistics(self, pre_repair: pd.DataFrame, post_repair: pd.DataFrame) -> Dict:
        """基本統計量の比較"""
        
        return {
            'pre_repair': {
                'n_segments': len(pre_repair),
                'n_units': pre_repair['unit_id'].nunique() if len(pre_repair) > 0 else 0,
                'mean_duration': pre_repair['duration'].mean() if len(pre_repair) > 0 else 0,
                'event_rate': pre_repair['event'].mean() if len(pre_repair) > 0 else 0
            },
            'post_repair': {
                'n_segments': len(post_repair),
                'n_units': post_repair['unit_id'].nunique() if len(post_repair) > 0 else 0,
                'mean_duration': post_repair['duration'].mean() if len(post_repair) > 0 else 0,
                'event_rate': post_repair['event'].mean() if len(post_repair) > 0 else 0
            }
        }
    
    def _compare_failure_rates(self, pre_repair: pd.DataFrame, post_repair: pd.DataFrame) -> Dict:
        """故障率の比較分析"""
        
        pre_rate = pre_repair['event'].mean() if len(pre_repair) > 0 else 0
        post_rate = post_repair['event'].mean() if len(post_repair) > 0 else 0
        
        rate_reduction = (pre_rate - post_rate) / pre_rate if pre_rate > 0 else 0
        
        return {
            'pre_repair_rate': pre_rate,
            'post_repair_rate': post_rate,
            'rate_reduction': rate_reduction,
            'rate_reduction_pct': rate_reduction * 100
        }
    
    def _compare_survival_times(self, pre_repair: pd.DataFrame, post_repair: pd.DataFrame) -> Dict:
        """生存時間の比較分析"""
        
        pre_times = pre_repair['duration'] if len(pre_repair) > 0 else pd.Series([])
        post_times = post_repair['duration'] if len(post_repair) > 0 else pd.Series([])
        
        return {
            'pre_repair_median': pre_times.median() if len(pre_times) > 0 else 0,
            'post_repair_median': post_times.median() if len(post_times) > 0 else 0,
            'median_improvement': (post_times.median() - pre_times.median()) if len(pre_times) > 0 and len(post_times) > 0 else 0
        }
    
    def _compare_features(self, pre_repair: pd.DataFrame, post_repair: pd.DataFrame) -> Dict:
        """特徴量変化の比較"""
        
        feature_changes = {}
        
        # センサー関連特徴量を抽出
        if len(pre_repair) > 0 and len(post_repair) > 0:
            sensor_features = [col for col in pre_repair.columns if 'sensor_' in col and '_mean' in col]
            
            for feature in sensor_features:
                if feature in post_repair.columns:
                    pre_mean = pre_repair[feature].mean()
                    post_mean = post_repair[feature].mean()
                    change_pct = ((post_mean - pre_mean) / pre_mean * 100) if pre_mean != 0 else 0
                    
                    feature_changes[feature] = {
                        'pre_repair_mean': pre_mean,
                        'post_repair_mean': post_mean,
                        'change_pct': change_pct
                    }
        
        return feature_changes
    
    def _calculate_repair_effectiveness(self, pre_repair: pd.DataFrame, post_repair: pd.DataFrame) -> Dict:
        """修繕効果の総合評価指標"""
        
        if len(pre_repair) == 0 or len(post_repair) == 0:
            return {'effectiveness_score': 0, 'interpretation': 'Insufficient data'}
        
        # 故障率改善
        failure_improvement = (
            pre_repair['event'].mean() - post_repair['event'].mean()
        ) / pre_repair['event'].mean() if pre_repair['event'].mean() > 0 else 0
        
        # 生存時間改善  
        duration_improvement = (
            post_repair['duration'].median() - pre_repair['duration'].median()
        ) / pre_repair['duration'].median() if pre_repair['duration'].median() > 0 else 0
        
        # 総合効果スコア（重み付き平均）
        effectiveness_score = (0.7 * failure_improvement + 0.3 * duration_improvement)
        
        # 解釈
        if effectiveness_score > 0.3:
            interpretation = 'High effectiveness'
        elif effectiveness_score > 0.1:
            interpretation = 'Moderate effectiveness'
        elif effectiveness_score > 0:
            interpretation = 'Low effectiveness'
        else:
            interpretation = 'No improvement or negative effect'
        
        return {
            'effectiveness_score': effectiveness_score,
            'failure_improvement': failure_improvement,
            'duration_improvement': duration_improvement,
            'interpretation': interpretation
        }