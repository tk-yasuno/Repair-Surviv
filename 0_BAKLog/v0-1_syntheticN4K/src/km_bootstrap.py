"""
Kaplan-Meier Estimator with Bootstrap Confidence Intervals
修繕対応Kaplan-Meier推定器とブートストラップ信頼区間

Repair-Survivプロジェクト専用のKM推定器実装。
修繕前後セグメントの生存曲線比較とブートストラップ信頼区間を提供。

Classes:
    KMBootstrap: ブートストラップ信頼区間付きKM推定器
    RepairAwareKM: 修繕対応KM比較分析
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Tuple, List
import warnings

# 生存分析ライブラリ
try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
except ImportError:
    print("Warning: lifelines not installed. Please install with: pip install lifelines")
    KaplanMeierFitter = None
    logrank_test = None

# 統計ライブラリ  
try:
    from scipy import stats
except ImportError:
    print("Warning: scipy not installed. Please install with: pip install scipy")
    stats = None


class KMBootstrap:
    """
    ブートストラップ信頼区間付きKaplan-Meier推定器
    
    機能:
    - Kaplan-Meier生存曲線の推定
    - ブートストラップによる信頼区間計算
    - 生存関数の統計的比較
    """
    
    def __init__(self, 
                 alpha: float = 0.05,
                 n_bootstrap: int = 100,
                 random_state: int = 42,
                 verbose: bool = True):
        """
        Parameters:
        -----------
        alpha : float
            信頼区間の有意水準（0.05で95%信頼区間）
        n_bootstrap : int
            ブートストラップ反復回数
        random_state : int
            乱数シード
        verbose : bool
            詳細ログ出力フラグ
        """
        
        if KaplanMeierFitter is None:
            raise ImportError("lifelines is required. Install with: pip install lifelines")
        
        self.alpha = alpha
        self.n_bootstrap = n_bootstrap
        self.random_state = random_state
        self.verbose = verbose
        
        # 推定結果
        self.kmf_ = None
        self.survival_function_ = None
        self.confidence_interval_ = None
        self.median_survival_ = None
        self.is_fitted_ = False
        
    def fit(self, duration: pd.Series, event: pd.Series, label: str = "KM") -> 'KMBootstrap':
        """
        Kaplan-Meier推定器の学習
        
        Parameters:
        -----------
        duration : pd.Series
            生存時間
        event : pd.Series
            イベント発生フラグ（1: 故障, 0: 打ち切り）
        label : str
            生存曲線のラベル
            
        Returns:
        --------
        self : KMBootstrap
            学習済み推定器
        """
        
        if self.verbose:
            print(f"Fitting KM estimator with {len(duration)} samples")
            print(f"Event rate: {event.mean():.3f}")
        
        # 基本KM推定
        self.kmf_ = KaplanMeierFitter()
        self.kmf_.fit(duration, event, label=label)
        
        # 生存関数の取得
        self.survival_function_ = self.kmf_.survival_function_
        
        # ブートストラップ信頼区間の計算
        self.confidence_interval_ = self._calculate_bootstrap_ci(duration, event)
        
        # 中央生存時間
        self.median_survival_ = self.kmf_.median_survival_time_
        
        self.is_fitted_ = True
        
        if self.verbose:
            print(f"Median survival time: {self.median_survival_:.2f}")
        
        return self
    
    def predict_survival_probability(self, times: np.ndarray) -> np.ndarray:
        """
        指定時刻での生存確率を予測
        
        Parameters:
        -----------
        times : np.ndarray
            予測したい時刻の配列
            
        Returns:
        --------
        probabilities : np.ndarray
            各時刻での生存確率
        """
        
        self._check_is_fitted()
        return self.kmf_.predict(times)
    
    def get_survival_function(self) -> pd.DataFrame:
        """生存関数の取得"""
        self._check_is_fitted()
        return self.survival_function_
    
    def get_confidence_interval(self) -> Dict:
        """ブートストラップ信頼区間の取得"""
        self._check_is_fitted()
        return self.confidence_interval_
    
    def _calculate_bootstrap_ci(self, duration: pd.Series, event: pd.Series) -> Dict:
        """
        ブートストラップによる信頼区間計算
        
        Parameters:
        -----------
        duration : pd.Series
            生存時間
        event : pd.Series
            イベントフラグ
            
        Returns:
        --------
        ci_results : Dict
            信頼区間結果
        """
        
        np.random.seed(self.random_state)
        n_samples = len(duration)
        
        # ブートストラップサンプル生成
        bootstrap_curves = []
        bootstrap_medians = []
        
        for i in range(self.n_bootstrap):
            # リサンプリング
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            boot_duration = duration.iloc[indices].reset_index(drop=True)
            boot_event = event.iloc[indices].reset_index(drop=True)
            
            try:
                # KM推定
                boot_kmf = KaplanMeierFitter()
                boot_kmf.fit(boot_duration, boot_event)
                
                # 生存関数を共通時間軸に補間
                common_times = self.survival_function_.index
                boot_survival = boot_kmf.predict(common_times)
                bootstrap_curves.append(boot_survival.values)
                
                # 中央生存時間
                bootstrap_medians.append(boot_kmf.median_survival_time_)
                
            except Exception as e:
                if self.verbose:
                    print(f"Bootstrap iteration {i} failed: {e}")
                continue
        
        if len(bootstrap_curves) == 0:
            return {'lower': None, 'upper': None, 'median_ci': None}
        
        # 信頼区間の計算
        bootstrap_curves = np.array(bootstrap_curves)
        lower_percentile = (self.alpha / 2) * 100
        upper_percentile = (1 - self.alpha / 2) * 100
        
        lower_ci = np.nanpercentile(bootstrap_curves, lower_percentile, axis=0)
        upper_ci = np.nanpercentile(bootstrap_curves, upper_percentile, axis=0)
        
        # 中央生存時間の信頼区間
        valid_medians = [m for m in bootstrap_medians if not np.isnan(m)]
        if len(valid_medians) > 0:
            median_lower = np.percentile(valid_medians, lower_percentile)
            median_upper = np.percentile(valid_medians, upper_percentile)
            median_ci = (median_lower, median_upper)
        else:
            median_ci = None
        
        return {
            'lower': pd.Series(lower_ci, index=self.survival_function_.index),
            'upper': pd.Series(upper_ci, index=self.survival_function_.index),
            'median_ci': median_ci
        }
    
    def _check_is_fitted(self):
        """推定器が学習済みかチェック"""
        if not self.is_fitted_:
            raise ValueError("KM estimator not fitted. Call fit() first.")


class RepairAwareKM:
    """
    修繕対応Kaplan-Meier比較分析
    
    機能:
    - 修繕前後の生存曲線比較
    - ログランク検定による統計的比較
    - ハザード比の推定
    """
    
    def __init__(self, 
                 alpha: float = 0.05,
                 n_bootstrap: int = 100,
                 random_state: int = 42,
                 verbose: bool = True):
        """
        Parameters:
        -----------
        alpha : float
            信頼区間の有意水準
        n_bootstrap : int
            ブートストラップ反復回数
        random_state : int
            乱数シード
        verbose : bool
            詳細ログ出力フラグ
        """
        
        self.alpha = alpha
        self.n_bootstrap = n_bootstrap
        self.random_state = random_state
        self.verbose = verbose
        
        # 推定器
        self.pre_repair_km_ = None
        self.post_repair_km_ = None
        
        # 比較結果
        self.comparison_results_ = {}
        self.is_fitted_ = False
    
    def fit(self, 
            pre_repair_data: pd.DataFrame,
            post_repair_data: pd.DataFrame) -> 'RepairAwareKM':
        """
        修繕前後データでのKM推定
        
        Parameters:
        -----------
        pre_repair_data : pd.DataFrame
            修繕前データ（duration, event含む）
        post_repair_data : pd.DataFrame
            修繕後データ（duration, event含む）
            
        Returns:
        --------
        self : RepairAwareKM
            学習済み推定器
        """
        
        if self.verbose:
            print("Fitting Repair-Aware KM estimators...")
        
        # Pre-repair KM
        if len(pre_repair_data) > 0:
            self.pre_repair_km_ = KMBootstrap(
                alpha=self.alpha,
                n_bootstrap=self.n_bootstrap,
                random_state=self.random_state,
                verbose=self.verbose
            )
            self.pre_repair_km_.fit(
                pre_repair_data['duration'],
                pre_repair_data['event'],
                label="Pre-Repair"
            )
        
        # Post-repair KM
        if len(post_repair_data) > 0:
            self.post_repair_km_ = KMBootstrap(
                alpha=self.alpha,
                n_bootstrap=self.n_bootstrap,
                random_state=self.random_state,
                verbose=self.verbose
            )
            self.post_repair_km_.fit(
                post_repair_data['duration'],
                post_repair_data['event'],
                label="Post-Repair"
            )
        
        # 比較分析
        self._perform_comparison_analysis(pre_repair_data, post_repair_data)
        
        self.is_fitted_ = True
        
        if self.verbose:
            print("Repair-Aware KM analysis completed.")
        
        return self
    
    def plot_survival_curves(self, figsize=(12, 8), save_path=None):
        """
        修繕前後の生存曲線プロット
        
        Parameters:
        -----------
        figsize : tuple
            図のサイズ
        save_path : str, optional
            保存パス
            
        Returns:
        --------
        fig : matplotlib.figure.Figure
            生成された図
        """
        
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            # 日本語フォント設定
            matplotlib.rcParams['font.family'] = ['MS Gothic', 'DejaVu Sans']
        except ImportError:
            print("matplotlib is required for plotting")
            return None
        
        self._check_is_fitted()
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Pre-repair curve
        if self.pre_repair_km_ is not None:
            survival_func = self.pre_repair_km_.get_survival_function()
            ci = self.pre_repair_km_.get_confidence_interval()
            
            # 主線
            ax.plot(survival_func.index, survival_func.iloc[:, 0], 
                   label='修繕前 (Pre-Repair)', color='blue', linewidth=2)
            
            # 信頼区間
            if ci['lower'] is not None and ci['upper'] is not None:
                ax.fill_between(survival_func.index, ci['lower'], ci['upper'],
                               alpha=0.3, color='blue', label='95% CI (修繕前)')
        
        # Post-repair curve  
        if self.post_repair_km_ is not None:
            survival_func = self.post_repair_km_.get_survival_function()
            ci = self.post_repair_km_.get_confidence_interval()
            
            # 主線
            ax.plot(survival_func.index, survival_func.iloc[:, 0],
                   label='修繕後 (Post-Repair)', color='green', linewidth=2)
            
            # 信頼区間
            if ci['lower'] is not None and ci['upper'] is not None:
                ax.fill_between(survival_func.index, ci['lower'], ci['upper'],
                               alpha=0.3, color='green', label='95% CI (修繕後)')
        
        # スタイリング
        ax.set_xlabel('時間 (Hours)', fontsize=12)
        ax.set_ylabel('生存確率', fontsize=12)
        ax.set_title('修繕前後の生存曲線比較\nRepair-Aware Survival Analysis', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        
        # 統計情報の追加
        if self.comparison_results_:
            stats_text = self._format_statistics_text()
            ax.text(0.02, 0.02, stats_text, transform=ax.transAxes, 
                   verticalalignment='bottom', fontsize=9,
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            if self.verbose:
                print(f"Plot saved to: {save_path}")
        
        return fig
    
    def get_comparison_results(self) -> Dict:
        """比較分析結果の取得"""
        return self.comparison_results_
    
    def _perform_comparison_analysis(self, 
                                   pre_repair_data: pd.DataFrame,
                                   post_repair_data: pd.DataFrame):
        """修繕前後の比較分析"""
        
        comparison = {}
        
        # 基本統計
        comparison['basic_stats'] = {
            'pre_repair': self._calculate_basic_stats(pre_repair_data),
            'post_repair': self._calculate_basic_stats(post_repair_data)
        }
        
        # 中央生存時間比較
        if self.pre_repair_km_ and self.post_repair_km_:
            comparison['median_survival'] = {
                'pre_repair': self.pre_repair_km_.median_survival_,
                'post_repair': self.post_repair_km_.median_survival_,
                'improvement': (
                    self.post_repair_km_.median_survival_ - self.pre_repair_km_.median_survival_
                ) if (self.pre_repair_km_.median_survival_ and self.post_repair_km_.median_survival_) else None
            }
        
        # ログランク検定
        if len(pre_repair_data) > 0 and len(post_repair_data) > 0:
            comparison['logrank_test'] = self._perform_logrank_test(pre_repair_data, post_repair_data)
        
        # ハザード比推定
        comparison['hazard_ratio'] = self._estimate_hazard_ratio(pre_repair_data, post_repair_data)
        
        self.comparison_results_ = comparison
    
    def _calculate_basic_stats(self, data: pd.DataFrame) -> Dict:
        """基本統計量の計算"""
        
        if len(data) == 0:
            return {'n_samples': 0, 'event_rate': 0, 'mean_duration': 0}
        
        return {
            'n_samples': len(data),
            'event_rate': data['event'].mean(),
            'mean_duration': data['duration'].mean(),
            'median_duration': data['duration'].median()
        }
    
    def _perform_logrank_test(self, 
                             pre_repair_data: pd.DataFrame,
                             post_repair_data: pd.DataFrame) -> Dict:
        """ログランク検定の実行"""
        
        if logrank_test is None:
            return {'p_value': None, 'test_statistic': None, 'interpretation': 'logrank_test not available'}
        
        try:
            # データの準備
            durations_A = pre_repair_data['duration']
            events_A = pre_repair_data['event']
            durations_B = post_repair_data['duration']
            events_B = post_repair_data['event']
            
            # ログランク検定実行
            results = logrank_test(durations_A, durations_B, events_A, events_B)
            
            # 解釈
            significance_level = 0.05
            is_significant = results.p_value < significance_level
            interpretation = "統計的に有意な差あり" if is_significant else "統計的に有意な差なし"
            
            return {
                'p_value': results.p_value,
                'test_statistic': results.test_statistic,
                'is_significant': is_significant,
                'interpretation': interpretation
            }
            
        except Exception as e:
            return {
                'p_value': None,
                'test_statistic': None,
                'interpretation': f"Test failed: {e}"
            }
    
    def _estimate_hazard_ratio(self, 
                              pre_repair_data: pd.DataFrame,
                              post_repair_data: pd.DataFrame) -> Dict:
        """ハザード比の推定"""
        
        if len(pre_repair_data) == 0 or len(post_repair_data) == 0:
            return {'hazard_ratio': None, 'interpretation': 'Insufficient data'}
        
        # 単純なハザード比推定（イベント率ベース）
        pre_event_rate = pre_repair_data['event'].mean()
        post_event_rate = post_repair_data['event'].mean()
        
        if pre_event_rate == 0:
            return {'hazard_ratio': None, 'interpretation': 'No events in pre-repair group'}
        
        hazard_ratio = post_event_rate / pre_event_rate
        
        # 解釈
        if hazard_ratio < 0.5:
            interpretation = "大幅なリスク低下"
        elif hazard_ratio < 0.8:
            interpretation = "中程度のリスク低下"
        elif hazard_ratio < 1.2:
            interpretation = "ほぼ変化なし"
        else:
            interpretation = "リスク増加"
        
        return {
            'hazard_ratio': hazard_ratio,
            'pre_event_rate': pre_event_rate,
            'post_event_rate': post_event_rate,
            'interpretation': interpretation
        }
    
    def _format_statistics_text(self) -> str:
        """統計情報をテキスト形式でフォーマット"""
        
        text_lines = []
        
        if 'median_survival' in self.comparison_results_:
            ms = self.comparison_results_['median_survival']
            text_lines.append(f"中央生存時間:")
            text_lines.append(f"  修繕前: {ms['pre_repair']:.1f}h")
            text_lines.append(f"  修繕後: {ms['post_repair']:.1f}h")
        
        if 'logrank_test' in self.comparison_results_:
            lr = self.comparison_results_['logrank_test']
            if lr['p_value'] is not None:
                text_lines.append(f"ログランク検定: p={lr['p_value']:.3f}")
        
        if 'hazard_ratio' in self.comparison_results_:
            hr = self.comparison_results_['hazard_ratio']
            if hr['hazard_ratio'] is not None:
                text_lines.append(f"ハザード比: {hr['hazard_ratio']:.2f}")
        
        return '\n'.join(text_lines)
    
    def _check_is_fitted(self):
        """推定器が学習済みかチェック"""
        if not self.is_fitted_:
            raise ValueError("RepairAwareKM not fitted. Call fit() first.")