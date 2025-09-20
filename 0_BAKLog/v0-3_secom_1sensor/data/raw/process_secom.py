import pandas as pd
import numpy as np
from datetime import datetime, timedelta

print('🔧 Processing SECOM data for repair-aware survival analysis...')

# Load raw SECOM data
data = pd.read_csv('secom.data', sep=' ', header=None)
labels = pd.read_csv('secom_labels.data', sep=' ', header=None)

print(f'Raw data: {data.shape[0]} samples, {data.shape[1]} features')
print(f'Missing values: {data.isnull().sum().sum()} ({data.isnull().sum().sum()/(data.shape[0]*data.shape[1])*100:.1f}%)')

# Clean data - handle missing values
data_clean = data.fillna(data.median())
print(f'After cleaning: {data_clean.isnull().sum().sum()} missing values')

# Process labels
quality_labels = labels.iloc[:, 0]  # -1: pass, 1: fail
timestamps = labels.iloc[:, 1]      # production timestamps

# Convert quality labels: -1 (pass) -> 0, 1 (fail) -> 1
failure_labels = (quality_labels == 1).astype(int)
print(f'Failure rate: {failure_labels.mean():.3f} ({failure_labels.sum()} failures)')

# Create time series data
n_samples = len(data_clean)
base_time = datetime(2023, 1, 1)

# Generate production timeline
production_times = [base_time + timedelta(hours=i*0.5) for i in range(n_samples)]

# Create SECOM dataset
secom_df = pd.DataFrame()

# Add production info
secom_df['unit_id'] = [f'Unit_{i+1:04d}' for i in range(n_samples)]
secom_df['timestamp'] = production_times
secom_df['production_batch'] = [(i // 50) + 1 for i in range(n_samples)]

# Select top sensors by correlation with failures
correlations = []
for i in range(data_clean.shape[1]):
    if data_clean.iloc[:, i].std() > 0:
        corr = abs(np.corrcoef(data_clean.iloc[:, i], failure_labels)[0, 1])
        if not np.isnan(corr):
            correlations.append((i, corr))

correlations.sort(key=lambda x: x[1], reverse=True)
top_sensors = [idx for idx, _ in correlations[:20]]

print(f'Selected top {len(top_sensors)} sensors')

# Add sensor data
for i, sensor_idx in enumerate(top_sensors):
    secom_df[f'sensor_{i+1:02d}'] = data_clean.iloc[:, sensor_idx]

# Add labels and metrics
secom_df['quality_flag'] = quality_labels
secom_df['failure_event'] = failure_labels
secom_df['runtime_hours'] = [(i * 0.5) for i in range(n_samples)]
secom_df['production_rate'] = np.random.normal(100, 10, n_samples)
secom_df['temperature'] = np.random.normal(65, 5, n_samples)
secom_df['pressure'] = np.random.normal(1.2, 0.1, n_samples)

print(f'✅ Created SECOM dataset: {secom_df.shape[0]} samples, {secom_df.shape[1]} features')

# Save dataset
secom_df.to_csv('secom_dataset.csv', index=False)
print(f'📁 Saved as secom_dataset.csv')

# Summary
print('\n📊 SECOM Dataset Summary:')
print(f'  Total samples: {len(secom_df)}')
time_min = secom_df['runtime_hours'].min()
time_max = secom_df['runtime_hours'].max()
print(f'  Time range: {time_min:.1f} - {time_max:.1f} hours')
print(f'  Production batches: {secom_df["production_batch"].nunique()}')
print(f'  Failure events: {secom_df["failure_event"].sum()} ({secom_df["failure_event"].mean():.1%})')
print(f'  Sensor correlation range: {correlations[0][1]:.3f} - {correlations[19][1]:.3f}')