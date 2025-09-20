"""
Synthetic Repair Event Data Generator
修繕イベント付き合成データセット生成器

Weibull分布ベースで修繕イベントの効果をシミュレートした
化学プラント故障データを生成。

Classes:
    WeibullRepairSimulator: Weibull分布ベースの修繕効果シミュレータ
    ChemicalPlantDataGenerator: 化学プラント特化データ生成器
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple
from datetime import datetime, timedelta
import warnings

# 統計ライブラリ
try:
    from scipy import stats
    from scipy.special import gamma
except ImportError:
    print("Warning: scipy not installed. Please install with: pip install scipy")
    stats = None


class WeibullRepairSimulator:
    """
    Weibull分布ベースの修繕効果シミュレータ
    
    機能:
    - 修繕前後で異なるハザード関数のシミュレーション
    - Weibullパラメータの動的変更
    - 修繕効果の定量化
    """
    
    def __init__(self, 
                 random_state: int = 42,
                 verbose: bool = True):
        """
        Parameters:
        -----------
        random_state : int
            乱数シード
        verbose : bool
            詳細ログ出力フラグ
        """
        
        if stats is None:
            raise ImportError("scipy is required. Install with: pip install scipy")
        
        self.random_state = random_state
        self.verbose = verbose
        
        np.random.seed(random_state)
        
        # デフォルトWeibullパラメータ
        self.default_params = {
            'pre_repair': {
                'shape': 2.0,    # β (形状パラメータ)
                'scale': 100.0   # η (尺度パラメータ) 
            },
            'post_repair': {
                'shape': 1.5,    # 修繕後は故障率が改善
                'scale': 150.0   # 修繕後は寿命が延長
            }
        }
    
    def generate_failure_times(self, 
                             n_samples: int,
                             segment_type: str = 'pre_repair',
                             weibull_params: Optional[Dict] = None) -> np.ndarray:
        """
        Weibull分布に従う故障時間を生成
        
        Parameters:
        -----------
        n_samples : int
            生成するサンプル数
        segment_type : str
            セグメント種別 ('pre_repair' or 'post_repair')
        weibull_params : Dict, optional
            Weibullパラメータ (shape, scale)
            
        Returns:
        --------
        failure_times : np.ndarray
            生成された故障時間
        """
        
        if weibull_params is None:
            weibull_params = self.default_params[segment_type]
        
        shape = weibull_params['shape']
        scale = weibull_params['scale']
        
        # Weibull分布からサンプリング
        failure_times = stats.weibull_min.rvs(
            c=shape, scale=scale, size=n_samples, random_state=self.random_state
        )
        
        if self.verbose:
            print(f"Generated {n_samples} failure times for {segment_type}")
            print(f"  Weibull params: shape={shape:.2f}, scale={scale:.2f}")
            print(f"  Mean failure time: {failure_times.mean():.2f}")
        
        return failure_times
    
    def simulate_repair_effect(self, 
                             baseline_params: Dict,
                             repair_effectiveness: float = 0.3) -> Dict:
        """
        修繕効果をWeibullパラメータ変化として計算
        
        Parameters:
        -----------
        baseline_params : Dict
            修繕前のWeibullパラメータ
        repair_effectiveness : float
            修繕効果の強度 (0-1, 1が最大効果)
            
        Returns:
        --------
        post_repair_params : Dict
            修繕後のWeibullパラメータ
        """
        
        # 修繕効果の計算
        # 1. 形状パラメータの改善（故障率パターンの改善）
        shape_improvement = 1 - (repair_effectiveness * 0.3)  # 最大30%改善
        new_shape = baseline_params['shape'] * shape_improvement
        
        # 2. 尺度パラメータの改善（寿命延長）
        scale_improvement = 1 + (repair_effectiveness * 0.5)  # 最大50%延長
        new_scale = baseline_params['scale'] * scale_improvement
        
        post_repair_params = {
            'shape': max(new_shape, 0.5),  # 最小値制限
            'scale': new_scale
        }
        
        if self.verbose:
            print(f"Repair effectiveness: {repair_effectiveness:.2f}")
            print(f"Shape change: {baseline_params['shape']:.2f} → {new_shape:.2f}")
            print(f"Scale change: {baseline_params['scale']:.2f} → {new_scale:.2f}")
        
        return post_repair_params
    
    def calculate_hazard_ratio(self, 
                              pre_params: Dict, 
                              post_params: Dict,
                              time_point: float = 50.0) -> float:
        """
        指定時点でのハザード比を計算
        
        Parameters:
        -----------
        pre_params : Dict
            修繕前Weibullパラメータ
        post_params : Dict
            修繕後Weibullパラメータ
        time_point : float
            評価時点
            
        Returns:
        --------
        hazard_ratio : float
            ハザード比 (post/pre)
        """
        
        # Weibullハザード関数: h(t) = (β/η) * (t/η)^(β-1)
        def weibull_hazard(t, shape, scale):
            return (shape / scale) * (t / scale) ** (shape - 1)
        
        pre_hazard = weibull_hazard(time_point, pre_params['shape'], pre_params['scale'])
        post_hazard = weibull_hazard(time_point, post_params['shape'], post_params['scale'])
        
        hazard_ratio = post_hazard / pre_hazard if pre_hazard > 0 else 0
        
        return hazard_ratio


class ChemicalPlantDataGenerator:
    """
    化学プラント特化合成データ生成器
    
    機能:
    - 化学プラント設備の時系列センサーデータ生成
    - 修繕イベントと故障イベントの現実的なシミュレーション
    - センサーデータと故障の相関関係モデリング
    """
    
    def __init__(self, 
                 repair_simulator: Optional[WeibullRepairSimulator] = None,
                 random_state: int = 42,
                 verbose: bool = True):
        """
        Parameters:
        -----------
        repair_simulator : WeibullRepairSimulator, optional
            修繕効果シミュレータ
        random_state : int
            乱数シード
        verbose : bool
            詳細ログ出力フラグ
        """
        
        self.repair_simulator = repair_simulator or WeibullRepairSimulator(random_state, verbose)
        self.random_state = random_state
        self.verbose = verbose
        
        np.random.seed(random_state)
        
        # 化学プラント設備パラメータ
        self.plant_config = {
            'units': ['STRAINER_001', 'STRAINER_002', 'STRAINER_003', 'STRAINER_004'],
            'sensor_ranges': {
                'pressure': (1.0, 2.0),      # MPa
                'flow': (30.0, 50.0),        # L/min
                'temperature': (75.0, 90.0), # °C
                'vibration': (0.01, 0.15)    # mm/s
            },
            'degradation_rates': {
                'pressure': 0.002,    # MPa per hour
                'flow': -0.01,        # L/min per hour
                'temperature': 0.001, # °C per hour
                'vibration': 0.0001   # mm/s per hour
            }
        }
    
    def generate_plant_dataset(self, 
                             n_units: int = 4,
                             observation_hours: int = 200,
                             measurement_interval: float = 0.5,
                             repair_schedule: Optional[Dict] = None) -> pd.DataFrame:
        """
        化学プラント全体の合成データセット生成
        
        Parameters:
        -----------
        n_units : int
            生成する設備数
        observation_hours : int
            観測期間（時間）
        measurement_interval : float
            測定間隔（時間）
        repair_schedule : Dict, optional
            修繕スケジュール設定
            
        Returns:
        --------
        plant_data : pd.DataFrame
            生成された化学プラントデータ
        """
        
        if self.verbose:
            print(f"Generating chemical plant dataset...")
            print(f"Units: {n_units}, Hours: {observation_hours}, Interval: {measurement_interval}h")
        
        # デフォルト修繕スケジュール
        if repair_schedule is None:
            repair_schedule = {
                'repair_interval_hours': 80,  # 80時間ごとに修繕
                'repair_effectiveness': 0.4,  # 40%の効果
                'repair_duration_hours': 2    # 修繕に2時間
            }
        
        all_data = []
        
        # 設備ごとにデータ生成
        for unit_idx in range(n_units):
            unit_id = f"STRAINER_{unit_idx+1:03d}"
            
            if self.verbose:
                print(f"  Generating data for {unit_id}...")
            
            unit_data = self._generate_unit_timeseries(
                unit_id=unit_id,
                observation_hours=observation_hours,
                measurement_interval=measurement_interval,
                repair_schedule=repair_schedule
            )
            
            all_data.append(unit_data)
        
        # 全データを結合
        plant_data = pd.concat(all_data, ignore_index=True)
        
        if self.verbose:
            print(f"\n✅ Dataset generated: {len(plant_data)} records")
            print(f"   Repair events: {plant_data['repair_event'].sum()}")
            print(f"   Failure events: {plant_data['failure_event'].sum()}")
        
        return plant_data
    
    def _generate_unit_timeseries(self, 
                                 unit_id: str,
                                 observation_hours: int,
                                 measurement_interval: float,
                                 repair_schedule: Dict) -> pd.DataFrame:
        """単一設備の時系列データ生成"""
        
        # 時間軸生成
        timestamps = []
        current_time = datetime(2023, 1, 1)
        
        while len(timestamps) * measurement_interval < observation_hours:
            timestamps.append(current_time)
            current_time += timedelta(hours=measurement_interval)
        
        n_points = len(timestamps)
        
        # 修繕イベント計画
        repair_times = self._plan_repair_events(observation_hours, repair_schedule)
        
        # センサーデータ生成
        sensor_data = self._generate_sensor_timeseries(
            n_points=n_points,
            measurement_interval=measurement_interval,
            repair_times=repair_times,
            repair_schedule=repair_schedule
        )
        
        # 故障イベント生成
        failure_events = self._generate_failure_events(
            sensor_data=sensor_data,
            timestamps=timestamps,
            repair_times=repair_times
        )
        
        # データフレーム構築
        unit_data = pd.DataFrame({
            'unit_id': unit_id,
            'timestamp': timestamps,
            'sensor_pressure': sensor_data['pressure'],
            'sensor_flow': sensor_data['flow'],
            'sensor_temperature': sensor_data['temperature'],
            'sensor_vibration': sensor_data['vibration'],
            'failure_event': failure_events['failure_flag'],
            'repair_event': failure_events['repair_flag'],
            'runtime_hours': np.arange(n_points) * measurement_interval,
            'downtime_minutes': failure_events['downtime']
        })
        
        return unit_data
    
    def _plan_repair_events(self, observation_hours: int, repair_schedule: Dict) -> List[float]:
        """修繕イベントの計画"""
        
        repair_interval = repair_schedule['repair_interval_hours']
        repair_times = []
        
        current_time = repair_interval
        while current_time < observation_hours:
            # ±10%のランダムネスを追加
            actual_time = current_time + np.random.normal(0, repair_interval * 0.1)
            repair_times.append(max(0, actual_time))
            current_time += repair_interval
        
        return repair_times
    
    def _generate_sensor_timeseries(self, 
                                   n_points: int,
                                   measurement_interval: float,
                                   repair_times: List[float],
                                   repair_schedule: Dict) -> Dict[str, np.ndarray]:
        """センサー時系列データ生成"""
        
        sensor_data = {}
        time_points = np.arange(n_points) * measurement_interval
        
        for sensor_type in ['pressure', 'flow', 'temperature', 'vibration']:
            # 基準値とレンジ
            sensor_range = self.plant_config['sensor_ranges'][sensor_type]
            base_value = np.mean(sensor_range)
            degradation_rate = self.plant_config['degradation_rates'][sensor_type]
            
            # 基本トレンド（劣化）
            trend = base_value + degradation_rate * time_points
            
            # 修繕効果の適用
            for repair_time in repair_times:
                repair_idx = int(repair_time / measurement_interval)
                if repair_idx < n_points:
                    # 修繕後は値がリセット
                    reset_effect = repair_schedule['repair_effectiveness']
                    post_repair_mask = time_points >= repair_time
                    
                    if sensor_type in ['pressure', 'temperature', 'vibration']:
                        # 悪化系センサー（修繕で改善）
                        trend[post_repair_mask] -= (trend[repair_idx] - base_value) * reset_effect
                    else:
                        # 改善系センサー（修繕で回復）
                        trend[post_repair_mask] += (base_value - trend[repair_idx]) * reset_effect
            
            # ノイズ追加
            noise_std = (sensor_range[1] - sensor_range[0]) * 0.05
            noise = np.random.normal(0, noise_std, n_points)
            
            # 最終値
            sensor_values = trend + noise
            
            # 範囲制限
            sensor_values = np.clip(sensor_values, sensor_range[0] * 0.8, sensor_range[1] * 1.2)
            
            sensor_data[sensor_type] = sensor_values
        
        return sensor_data
    
    def _generate_failure_events(self, 
                                sensor_data: Dict[str, np.ndarray],
                                timestamps: List[datetime],
                                repair_times: List[float]) -> Dict[str, np.ndarray]:
        """故障イベントと修繕フラグの生成"""
        
        n_points = len(timestamps)
        failure_flags = np.zeros(n_points, dtype=int)
        repair_flags = np.zeros(n_points, dtype=int)
        downtime = np.zeros(n_points)
        
        # 修繕フラグの設定
        for repair_time in repair_times:
            repair_idx = int(repair_time / (timestamps[1] - timestamps[0]).total_seconds() * 3600)
            if 0 <= repair_idx < n_points:
                repair_flags[repair_idx] = 1
                downtime[repair_idx] = 120  # 2時間 = 120分
        
        # 故障確率の計算（センサー値に基づく）
        pressure = sensor_data['pressure']
        flow = sensor_data['flow']
        vibration = sensor_data['vibration']
        
        # 故障リスクスコア計算
        pressure_range = self.plant_config['sensor_ranges']['pressure']
        flow_range = self.plant_config['sensor_ranges']['flow']
        vibration_range = self.plant_config['sensor_ranges']['vibration']
        
        # 正規化
        pressure_norm = (pressure - pressure_range[0]) / (pressure_range[1] - pressure_range[0])
        flow_norm = 1 - (flow - flow_range[0]) / (flow_range[1] - flow_range[0])  # 流量は低いほどリスク
        vibration_norm = (vibration - vibration_range[0]) / (vibration_range[1] - vibration_range[0])
        
        # 複合リスクスコア
        risk_score = (0.4 * pressure_norm + 0.3 * flow_norm + 0.3 * vibration_norm)
        risk_score = np.clip(risk_score, 0, 1)
        
        # 故障確率（リスクスコアに基づく）
        base_failure_rate = 0.02  # 2%の基本故障率
        failure_probability = base_failure_rate * (1 + 3 * risk_score)  # 最大8%まで
        
        # 故障イベント生成
        for i in range(n_points):
            if repair_flags[i] == 1:
                continue  # 修繕中は故障しない
            
            if np.random.random() < failure_probability[i]:
                failure_flags[i] = 1
                downtime[i] = np.random.uniform(30, 180)  # 30分-3時間のダウンタイム
        
        return {
            'failure_flag': failure_flags,
            'repair_flag': repair_flags,
            'downtime': downtime
        }
    
    def generate_validation_dataset(self, 
                                  true_repair_effectiveness: float = 0.4) -> Tuple[pd.DataFrame, Dict]:
        """モデル検証用データセット生成"""
        
        # 検証用パラメータ
        validation_config = {
            'n_units': 6,
            'observation_hours': 300,
            'measurement_interval': 0.25,
            'repair_schedule': {
                'repair_interval_hours': 100,
                'repair_effectiveness': true_repair_effectiveness,
                'repair_duration_hours': 1.5
            }
        }
        
        # データセット生成
        validation_data = self.generate_plant_dataset(**validation_config)
        
        # 真の効果パラメータ
        true_effects = {
            'repair_effectiveness': true_repair_effectiveness,
            'expected_hazard_ratio': 1 - true_repair_effectiveness,
            'expected_failure_reduction': true_repair_effectiveness * 0.5,
            'weibull_params': {
                'pre_repair': self.repair_simulator.default_params['pre_repair'],
                'post_repair': self.repair_simulator.simulate_repair_effect(
                    self.repair_simulator.default_params['pre_repair'],
                    true_repair_effectiveness
                )
            }
        }
        
        return validation_data, true_effects


def create_sample_datasets():
    """サンプルデータセット作成用便利関数"""
    
    # データ生成器の初期化
    simulator = WeibullRepairSimulator(random_state=42, verbose=True)
    generator = ChemicalPlantDataGenerator(simulator, random_state=42, verbose=True)
    
    print("🔄 Creating sample datasets...")
    
    # 1. 小規模デモ用データ
    demo_data = generator.generate_plant_dataset(
        n_units=2,
        observation_hours=100,
        measurement_interval=1.0
    )
    
    # 2. 検証用データ
    validation_data, true_effects = generator.generate_validation_dataset(
        true_repair_effectiveness=0.35
    )
    
    # 保存
    output_dir = '../data/synthetic'
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    demo_data.to_csv(f'{output_dir}/demo_chemical_plant_data.csv', index=False)
    validation_data.to_csv(f'{output_dir}/validation_chemical_plant_data.csv', index=False)
    
    import json
    with open(f'{output_dir}/validation_true_effects.json', 'w') as f:
        json.dump(true_effects, f, indent=2, default=str)
    
    print(f"✅ Sample datasets created:")
    print(f"   Demo data: {len(demo_data)} records")
    print(f"   Validation data: {len(validation_data)} records")
    print(f"   True repair effectiveness: {true_effects['repair_effectiveness']:.2f}")
    
    return demo_data, validation_data, true_effects


if __name__ == "__main__":
    # スクリプト直接実行時のテスト
    demo_data, validation_data, true_effects = create_sample_datasets()
    
    print("\n📊 Demo Data Sample:")
    print(demo_data.head())
    
    print("\n📈 Event Statistics:")
    print(f"Demo - Repairs: {demo_data['repair_event'].sum()}, Failures: {demo_data['failure_event'].sum()}")
    print(f"Validation - Repairs: {validation_data['repair_event'].sum()}, Failures: {validation_data['failure_event'].sum()}")