# 🚀 Repair-Surviv Quick Guide

**Get started with repair-aware survival analysis in 5 minutes!**

## 📦 Installation

```bash
# Clone repository
git clone https://github.com/TakatoYasuno/Repair-Surviv.git
cd Repair-Surviv

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import sksurv; print('✅ scikit-survival installed')"
```

## 🎯 Quick Start Examples

### 1. NASA CMAPSS Analysis (Aerospace Domain)

```bash
# Run NASA CMAPSS analysis
jupyter notebook notebooks/phase4_repair_aware_survival.ipynb

# Expected output:
# - C-index: 0.848
# - 58,286 records processed
# - Repair effectiveness: 1.562
```

### 2. SECOM Manufacturing Analysis

```bash
# Run SECOM manufacturing analysis
jupyter notebook notebooks/secom_phase4_repair_aware_survival.ipynb

# Expected output:
# - 590→10 sensor optimization (93.3% variance retained)
# - C-index range: 0.817-0.957
# - 9/10 sensors statistically significant
```

## 📊 Expected Results

### NASA CMAPSS Dataset
- **Scale**: 58,286 records, 200 engines
- **Performance**: C-index 0.848 (Excellent)
- **Key Finding**: Mean survival time doubled after repair
- **Output**: 4-panel survival analysis dashboard

### SECOM Manufacturing Dataset  
- **Scale**: 1,567 units, 590→10 optimized sensors
- **Performance**: C-index 0.817-0.957 (Excellent range)
- **Key Finding**: Individual sensor repair effectiveness
- **Output**: Survival curves + hazard functions + statistics

## 🔧 Core Components

### RepairSegmenter
```python
from src.repair_segmenter import RepairSegmenter

# Automatic repair event detection
segmenter = RepairSegmenter()
pre_repair, post_repair = segmenter.segment_by_repair(data)
```

### RSFWrapper  
```python
from src.rsf_wrapper import RSFWrapper

# Random Survival Forest with repair-aware features
rsf = RSFWrapper(n_estimators=100)
rsf.fit(features, duration, event)
c_index = rsf.c_index_  # Get prediction accuracy
```

### RepairAwareKM
```python
from src.km_bootstrap import RepairAwareKM

# Kaplan-Meier with Bootstrap CI
km = RepairAwareKM()
km.fit(pre_repair_data, post_repair_data)
results = km.get_comparison_results()
```

## 📁 Key Output Files

```
output/
├── figures/
│   ├── phase4/                    # NASA CMAPSS visualizations
│   │   ├── phase4_analysis_*.png  # Main dashboard
│   │   └── phase4_analysis_*.svg  # Vector graphics
│   └── secom/                     # SECOM visualizations
│       ├── secom_10sensors_*.png  # Sensor optimization
│       ├── secom_individual_*.png # Individual analysis
│       └── secom_survival_*.png   # Survival curves
├── data/
│   ├── processed_data.csv         # Cleaned NASA data
│   └── secom_processed_data.csv   # Cleaned SECOM data
└── results/
    ├── analysis_results.json      # NASA results
    └── secom_analysis_results.json # SECOM results
```

## 🎯 Use Cases

### Industrial Maintenance
- **Turbofan Engines**: NASA CMAPSS validated
- **Manufacturing**: SECOM semiconductor production
- **Chemical Plants**: Target application (J-STAGE data)
- **Energy Systems**: Future expansion

### Research Applications
- Repair intervention effectiveness quantification
- Multi-domain survival analysis comparison
- Sensor optimization for maintenance prediction
- Statistical validation of maintenance strategies

## ⚡ Performance Benchmarks

| Metric | NASA CMAPSS | SECOM Manufacturing |
|--------|-------------|-------------------|
| **Dataset Size** | 58,286 records | 1,567 units |
| **Features** | Multi-sensor | 590→10 optimized |
| **C-index** | 0.848 | 0.817-0.957 |
| **Processing Time** | ~5 minutes | ~3 minutes |
| **Memory Usage** | ~2GB | ~500MB |

## 🐛 Troubleshooting

### Common Issues

**Installation Error**: `ModuleNotFoundError: No module named 'sksurv'`
```bash
# Solution: Install scikit-survival
pip install scikit-survival>=0.25.0
```

**Memory Error**: Large dataset processing
```bash
# Solution: Use data sampling
df_sample = df.sample(n=10000, random_state=42)
```

**Visualization Error**: Matplotlib display issues
```bash
# Solution: Backend configuration
import matplotlib
matplotlib.use('Agg')  # For headless environments
```

### Data Requirements

**Minimum Data Format**:
```csv
timestamp,duration,event,feature1,feature2,...
2023-01-01,100,0,1.5,2.3,...
2023-01-02,150,1,1.8,2.1,...
```

**Required Columns**:
- `duration`: Survival time (numeric)
- `event`: Event indicator (0=censored, 1=event)
- Features: Sensor/measurement data

## 📚 Next Steps

1. **Explore Advanced Features**:
   - Custom repair event detection
   - Multi-domain transfer learning
   - Real-time analysis pipelines

2. **Extend to Your Domain**:
   - Chemical plant maintenance data
   - Energy system monitoring
   - Manufacturing quality control

3. **Contribute**:
   - Add new datasets
   - Improve algorithms
   - Share case studies

## 🔗 Resources

- **Documentation**: [README.md](README.md)
- **Notebooks**: `notebooks/` directory
- **Source Code**: `src/` directory
- **Issues**: GitHub Issues tab
- **Discussions**: GitHub Discussions

## 💡 Pro Tips

1. **Start Small**: Use sample data first
2. **Check C-index**: Values >0.7 indicate good performance
3. **Visualize Results**: Always generate survival curves
4. **Statistical Testing**: Verify significance with Log-rank test
5. **Export Results**: Save in multiple formats (PNG/SVG/JSON)

---

**Ready to analyze your maintenance data? Start with the notebooks!** 🚀