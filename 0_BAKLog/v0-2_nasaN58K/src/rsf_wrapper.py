"""
Random Survival Forest Wrapper for Repair-Aware Analysis
修繕対応Random Survival Forestモデルのラッパークラス

Repair-Survivプロジェクト専用のRSFモデル実装。
修繕前後セグメントに対する特化した機能を提供。

Classes:
    RSFWrapper: 基本RSFモデルラッパー
    RepairAwareRSF: 修繕対応拡張RSFモデル
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Tuple, List
import warnings

# scikit-survival imports
try:
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.metrics import concordance_index_censored
    permutation_importance = None  # This module may not exist in all versions
    try:
        from sksurv.inspection import permutation_importance
    except ImportError:
        pass  # permutation_importance is optional
except ImportError:
    print("Warning: scikit-survival not installed. Please install with: pip install scikit-survival")
    RandomSurvivalForest = None
    permutation_importance = None

class RSFWrapper:
    """
    Random Survival Forest の基本ラッパークラス
    
    機能:
    - scikit-survivalのRSFモデルの簡易インターフェース
    - Repair-Survivプロジェクト用の標準化された出力
    - C-index計算とリスクスコア予測
    """
    
    def __init__(self, 
                 n_estimators: int = 100,
                 max_depth: Optional[int] = None,
                 min_samples_split: int = 6,
                 min_samples_leaf: int = 3,
                 random_state: int = 42,
                 n_jobs: int = -1,
                 verbose: bool = True):
        """
        Parameters:
        -----------
        n_estimators : int
            決定木の数
        max_depth : int, optional
            決定木の最大深度
        min_samples_split : int
            ノード分割の最小サンプル数
        min_samples_leaf : int
            葉ノードの最小サンプル数
        random_state : int
            乱数シード
        n_jobs : int
            並列処理数（-1で全CPU使用）
        verbose : bool
            詳細ログ出力フラグ
        """
        
        if RandomSurvivalForest is None:
            raise ImportError("scikit-survival is required. Install with: pip install scikit-survival")
        
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        
        # モデルインスタンス
        self.model_ = None
        self.feature_names_ = None
        self.feature_importance_ = None
        self.c_index_ = None
        self.is_fitted_ = False
        
    def fit(self, X: pd.DataFrame, duration: pd.Series, event: pd.Series) -> 'RSFWrapper':
        """
        RSFモデルの学習
        
        Parameters:
        -----------
        X : pd.DataFrame
            特徴量データ
        duration : pd.Series
            生存時間
        event : pd.Series
            イベント発生フラグ（1: 故障, 0: 打ち切り）
            
        Returns:
        --------
        self : RSFWrapper
            学習済みモデル
        """
        
        if self.verbose:
            print(f"Training RSF with {len(X)} samples, {X.shape[1]} features")
        
        # 特徴量名を保存
        self.feature_names_ = list(X.columns)
        
        # scikit-survivalの構造化配列を作成
        y = self._create_structured_array(duration, event)
        
        # RSFモデルの初期化
        self.model_ = RandomSurvivalForest(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            n_jobs=self.n_jobs
        )
        
        # モデル学習
        self.model_.fit(X.values, y)
        
        # 特徴量重要度の計算（Permutation Importance使用）
        self._calculate_feature_importance(X, y)
        
        # C-indexの計算
        risk_scores = self.model_.predict(X.values)
        self.c_index_ = concordance_index_censored(event.astype(bool), duration, risk_scores)[0]
        
        self.is_fitted_ = True
        
        if self.verbose:
            print(f"Training completed. C-index: {self.c_index_:.4f}")
        
        return self
    
    def predict_risk_score(self, X: pd.DataFrame) -> np.ndarray:
        """
        リスクスコアの予測
        
        Parameters:
        -----------
        X : pd.DataFrame
            予測対象の特徴量データ
            
        Returns:
        --------
        risk_scores : np.ndarray
            予測されたリスクスコア（高いほど高リスク）
        """
        
        self._check_is_fitted()
        return self.model_.predict(X.values)
    
    def predict_survival_function(self, X: pd.DataFrame) -> np.ndarray:
        """
        生存関数の予測
        
        Parameters:
        -----------
        X : pd.DataFrame
            予測対象の特徴量データ
            
        Returns:
        --------
        survival_functions : np.ndarray
            各サンプルの生存関数
        """
        
        self._check_is_fitted()
        return self.model_.predict_survival_function(X.values)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        特徴量重要度の取得
        
        Returns:
        --------
        importance_df : pd.DataFrame
            特徴量重要度データフレーム
        """
        
        self._check_is_fitted()
        
        if self.feature_importance_ is None:
            return pd.DataFrame()
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names_,
            'importance': self.feature_importance_
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def evaluate(self, X: pd.DataFrame, duration: pd.Series, event: pd.Series) -> Dict:
        """
        モデルの評価
        
        Parameters:
        -----------
        X : pd.DataFrame
            評価用特徴量データ
        duration : pd.Series
            評価用生存時間
        event : pd.Series
            評価用イベントフラグ
            
        Returns:
        --------
        metrics : Dict
            評価指標辞書
        """
        
        self._check_is_fitted()
        
        # リスクスコア予測
        risk_scores = self.predict_risk_score(X)
        
        # C-index計算
        c_index = concordance_index_censored(event.astype(bool), duration, risk_scores)[0]
        
        # リスクグループ分析
        risk_groups = self._create_risk_groups(risk_scores, n_groups=3)
        group_analysis = self._analyze_risk_groups(risk_groups, duration, event)
        
        return {
            'c_index': c_index,
            'n_samples': len(X),
            'event_rate': event.mean(),
            'risk_groups': group_analysis
        }
    
    def _create_structured_array(self, duration: pd.Series, event: pd.Series) -> np.ndarray:
        """scikit-survival用の構造化配列を作成"""
        
        # Structured array with dtype=[('event', bool), ('time', float)]
        y = np.empty(len(duration), dtype=[('event', bool), ('time', float)])
        y['event'] = event.astype(bool)
        y['time'] = duration.astype(float)
        
        return y
    
    def _calculate_feature_importance(self, X: pd.DataFrame, y: np.ndarray):
        """特徴量重要度の計算（Permutation Importance）"""
        
        try:
            # Permutation Importanceの計算
            result = permutation_importance(
                self.model_, X.values, y, 
                n_repeats=10, random_state=self.random_state
            )
            self.feature_importance_ = result.importances_mean
            
        except Exception as e:
            if self.verbose:
                print(f"Warning: Could not calculate feature importance: {e}")
            # フォールバック: 全て0で初期化
            self.feature_importance_ = np.zeros(len(self.feature_names_))
    
    def _create_risk_groups(self, risk_scores: np.ndarray, n_groups: int = 3) -> np.ndarray:
        """リスクスコアに基づくリスクグループの作成"""
        
        quantiles = np.linspace(0, 1, n_groups + 1)
        thresholds = np.quantile(risk_scores, quantiles[1:-1])
        
        risk_groups = np.zeros(len(risk_scores), dtype=int)
        for i, threshold in enumerate(thresholds):
            risk_groups[risk_scores > threshold] = i + 1
        
        return risk_groups
    
    def _analyze_risk_groups(self, risk_groups: np.ndarray, 
                           duration: pd.Series, event: pd.Series) -> Dict:
        """リスクグループ別の分析"""
        
        group_analysis = {}
        
        for group_id in np.unique(risk_groups):
            mask = risk_groups == group_id
            group_analysis[f'group_{group_id}'] = {
                'n_samples': mask.sum(),
                'event_rate': event[mask].mean(),
                'median_duration': duration[mask].median()
            }
        
        return group_analysis
    
    def _check_is_fitted(self):
        """モデルが学習済みかチェック"""
        if not self.is_fitted_:
            raise ValueError("Model not fitted. Call fit() first.")


class RepairAwareRSF:
    """
    修繕対応拡張Random Survival Forestモデル
    
    機能:
    - 修繕前後セグメント別のRSF学習
    - セグメント間での予測性能比較
    - 修繕効果の定量化
    """
    
    def __init__(self, 
                 base_rsf_params: Optional[Dict] = None,
                 verbose: bool = True):
        """
        Parameters:
        -----------
        base_rsf_params : Dict, optional
            基底RSFモデルのパラメータ
        verbose : bool
            詳細ログ出力フラグ
        """
        
        self.base_rsf_params = base_rsf_params or {}
        self.verbose = verbose
        
        # セグメント別モデル
        self.pre_repair_model_ = None
        self.post_repair_model_ = None
        
        # 比較結果
        self.comparison_results_ = {}
        self.is_fitted_ = False
    
    def fit(self, 
            pre_repair_data: pd.DataFrame,
            post_repair_data: pd.DataFrame) -> 'RepairAwareRSF':
        """
        修繕前後データでの学習
        
        Parameters:
        -----------
        pre_repair_data : pd.DataFrame
            修繕前データ（duration, event, 特徴量含む）
        post_repair_data : pd.DataFrame  
            修繕後データ（duration, event, 特徴量含む）
            
        Returns:
        --------
        self : RepairAwareRSF
            学習済みモデル
        """
        
        if self.verbose:
            print("Training Repair-Aware RSF models...")
        
        # 特徴量列を特定
        feature_cols = self._identify_feature_columns(pre_repair_data)
        
        # Pre-repair model
        if len(pre_repair_data) > 0:
            self.pre_repair_model_ = RSFWrapper(
                verbose=self.verbose, **self.base_rsf_params
            )
            self.pre_repair_model_.fit(
                pre_repair_data[feature_cols],
                pre_repair_data['duration'],
                pre_repair_data['event']
            )
        
        # Post-repair model
        if len(post_repair_data) > 0:
            self.post_repair_model_ = RSFWrapper(
                verbose=self.verbose, **self.base_rsf_params
            )
            self.post_repair_model_.fit(
                post_repair_data[feature_cols],
                post_repair_data['duration'],
                post_repair_data['event']
            )
        
        # モデル比較分析
        self._compare_models(pre_repair_data, post_repair_data, feature_cols)
        
        self.is_fitted_ = True
        
        if self.verbose:
            print("Repair-Aware RSF training completed.")
        
        return self
    
    def predict_repair_effect(self, X: pd.DataFrame) -> Dict:
        """
        修繕効果の予測
        
        Parameters:
        -----------
        X : pd.DataFrame
            予測対象特徴量
            
        Returns:
        --------
        predictions : Dict
            修繕前後の予測結果
        """
        
        self._check_is_fitted()
        
        feature_cols = self._identify_feature_columns(X)
        X_features = X[feature_cols]
        
        predictions = {}
        
        if self.pre_repair_model_ is not None:
            predictions['pre_repair_risk'] = self.pre_repair_model_.predict_risk_score(X_features)
        
        if self.post_repair_model_ is not None:
            predictions['post_repair_risk'] = self.post_repair_model_.predict_risk_score(X_features)
        
        # リスク変化の計算
        if 'pre_repair_risk' in predictions and 'post_repair_risk' in predictions:
            risk_reduction = predictions['pre_repair_risk'] - predictions['post_repair_risk']
            predictions['risk_reduction'] = risk_reduction
            predictions['risk_reduction_pct'] = (risk_reduction / predictions['pre_repair_risk']) * 100
        
        return predictions
    
    def get_comparison_results(self) -> Dict:
        """モデル比較結果の取得"""
        return self.comparison_results_
    
    def _identify_feature_columns(self, data: pd.DataFrame) -> List[str]:
        """特徴量列を自動識別"""
        
        # 除外する列
        exclude_cols = ['unit_id', 'segment_type', 'repair_flag', 'duration', 'event', 
                       'n_records', 'start_time', 'end_time']
        
        feature_cols = [col for col in data.columns if col not in exclude_cols]
        return feature_cols
    
    def _compare_models(self, 
                       pre_repair_data: pd.DataFrame,
                       post_repair_data: pd.DataFrame, 
                       feature_cols: List[str]):
        """修繕前後モデルの比較分析"""
        
        comparison = {}
        
        # C-index比較
        if self.pre_repair_model_ is not None:
            comparison['pre_repair_c_index'] = self.pre_repair_model_.c_index_
        
        if self.post_repair_model_ is not None:
            comparison['post_repair_c_index'] = self.post_repair_model_.c_index_
        
        # 特徴量重要度比較
        if self.pre_repair_model_ is not None and self.post_repair_model_ is not None:
            pre_importance = self.pre_repair_model_.get_feature_importance()
            post_importance = self.post_repair_model_.get_feature_importance()
            
            # 特徴量重要度の変化
            importance_changes = self._calculate_importance_changes(pre_importance, post_importance)
            comparison['importance_changes'] = importance_changes
        
        # データ統計比較
        comparison['data_stats'] = {
            'pre_repair': {
                'n_samples': len(pre_repair_data),
                'event_rate': pre_repair_data['event'].mean() if len(pre_repair_data) > 0 else 0,
                'mean_duration': pre_repair_data['duration'].mean() if len(pre_repair_data) > 0 else 0
            },
            'post_repair': {
                'n_samples': len(post_repair_data),
                'event_rate': post_repair_data['event'].mean() if len(post_repair_data) > 0 else 0,
                'mean_duration': post_repair_data['duration'].mean() if len(post_repair_data) > 0 else 0
            }
        }
        
        self.comparison_results_ = comparison
    
    def _calculate_importance_changes(self, 
                                    pre_importance: pd.DataFrame,
                                    post_importance: pd.DataFrame) -> Dict:
        """特徴量重要度の変化を計算"""
        
        changes = {}
        
        # 共通特徴量での比較
        common_features = set(pre_importance['feature']) & set(post_importance['feature'])
        
        for feature in common_features:
            pre_imp = pre_importance[pre_importance['feature'] == feature]['importance'].iloc[0]
            post_imp = post_importance[post_importance['feature'] == feature]['importance'].iloc[0]
            
            change_pct = ((post_imp - pre_imp) / pre_imp * 100) if pre_imp > 0 else 0
            
            changes[feature] = {
                'pre_importance': pre_imp,
                'post_importance': post_imp,
                'change_pct': change_pct
            }
        
        return changes
    
    def _check_is_fitted(self):
        """モデルが学習済みかチェック"""
        if not self.is_fitted_:
            raise ValueError("Model not fitted. Call fit() first.")