# 🔧 Repair-Surviv

**Repair-Aware Survival Analysis for Chemical Plant Maintenance**

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://python.org)
[![scikit-survival](https://img.shields.io/badge/scikit--survival-0.25.0-green.svg)](https://scikit-survival.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-MVP-orange.svg)]()

> **MVP Project**: Hybrid RSF + Time-Varying Kaplan-Meier Integration for maintenance survival modeling

## 🎯 Project Overview

Repair-Surviv implements repair-aware survival analysis specifically designed for chemical plant maintenance data. The project focuses on analyzing strainer blockage events with repair intervention effects, using a novel combination of Random Survival Forest (RSF) and time-varying Kaplan-Meier estimation.

### Key Features
- 🔍 **Repair Event Segmentation**: Pre/post-repair survival analysis
- 📊 **Hybrid Modeling**: RSF + Kaplan-Meier with Bootstrap CI
- 🏭 **Chemical Plant Focus**: Strainer blockage and maintenance data
- 📈 **Advanced Visualization**: Multi-panel survival curve analysis
- 🔄 **Synthetic Data Generation**: Weibull-based repair event simulation

## 🚀 Quick Start

```bash
# Clone and setup
git clone https://github.com/TakatoYasuno/Repair-Surviv.git
cd Repair-Surviv
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook notebooks/phase4_repair_aware_survival.ipynb
```

## 📁 Project Structure

```
Repair-Surviv/
├── notebooks/
│   └── phase4_repair_aware_survival.ipynb    # Main analysis notebook
├── src/
│   ├── repair_segmenter.py                   # Repair event segmentation
│   ├── rsf_wrapper.py                        # RSF model wrapper
│   └── km_bootstrap.py                       # KM + Bootstrap CI
├── data/
│   ├── raw/                                  # Original J-STAGE data
│   └── processed/                            # Cleaned datasets
├── output/
│   ├── figures/phase4/                       # Visualizations
│   └── models/                               # Trained models
└── docs/
    └── jstage_extraction_guide.md            # Data extraction guide
```

## 🔬 Technical Architecture

### Core Methodology: Repair-Aware Segmentation

1. **Data Segmentation**
   ```
   Timeline: |----pre_repair----|repair_event|----post_repair----|
   Analysis: separate RSF + KM for each segment
   ```

2. **Hybrid RSF + KM Integration**
   - RSF for risk score estimation per segment
   - KM with Bootstrap CI for survival curve comparison
   - Hazard ratio calculation across repair events

3. **Evaluation Metrics**
   - C-index per segment (pre/post repair)
   - Hazard Ratio (repair effect quantification)
   - Risk Group Reclassification rate
   - Separation Score (risk stratification quality)

## 📊 Expected Results

| Metric | Pre-Repair | Post-Repair | Improvement |
|--------|------------|-------------|-------------|
| C-index | ~0.75 | ~0.85 | +13.3% |
| Hazard Ratio | 1.0 (baseline) | 0.3-0.6 | 40-70% reduction |
| Risk Groups | 3 (Low/Med/High) | Reclassification | Dynamic adjustment |

## 🔧 Installation

### Requirements
- Python 3.12+
- scikit-survival 0.25.0
- matplotlib, pandas, numpy
- jupyter for notebook execution

### Dependencies
```bash
pip install scikit-survival>=0.25.0 matplotlib>=3.7.0 pandas>=2.0.0 numpy>=1.24.0 jupyter>=1.0.0
```

## 📈 Usage Example

```python
from src.repair_segmenter import RepairSegmenter
from src.rsf_wrapper import RSFWrapper
from src.km_bootstrap import KMBootstrap

# Segment data by repair events
segmenter = RepairSegmenter()
pre_repair, post_repair = segmenter.segment_by_repair(data)

# Apply RSF to each segment
rsf_pre = RSFWrapper().fit(pre_repair)
rsf_post = RSFWrapper().fit(post_repair)

# Compare survival curves
km = KMBootstrap()
km.compare_segments(pre_repair, post_repair, alpha=0.05)
```

## 🏭 Data Sources

### Primary: J-STAGE Chemical Plant Data
- **Source**: Japanese academic papers on chemical plant maintenance
- **Focus**: Strainer blockage events with repair interventions
- **Format**: CSV with timestamp, sensor data, failure/repair events

### Secondary: Synthetic Data
- **Generation**: Weibull distribution with repair-induced hazard changes
- **Purpose**: Model validation and parameter tuning
- **Features**: Configurable repair effects and failure patterns

## 🔍 MVP Implementation Steps

1. **Phase 1**: Data preprocessing and feature selection
2. **Phase 2**: Repair event segmentation and basic RSF
3. **Phase 3**: KM integration with Bootstrap CI
4. **Phase 4**: Advanced visualization and evaluation
5. **Phase 5**: Synthetic data validation

## 🤝 Contributing

This is an MVP research project. Contributions welcome for:
- Additional chemical plant datasets
- Enhanced repair event detection algorithms
- Extended evaluation metrics
- Industrial case studies

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

## 🔗 Related Work

- ML-Surviv: Enhanced Random Survival Forest implementation
- scikit-survival: Python survival analysis library
- J-STAGE: Japanese academic database for chemical plant data

## 📧 Contact

**Takato Yasuno**
- GitHub: [@TakatoYasuno](https://github.com/TakatoYasuno)
- Project: Repair-Aware Survival Analysis Research

---

*Built with ❤️ for chemical plant maintenance optimization*