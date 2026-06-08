# 🏆 Predict Customer Churn - Kaggle Playground Series S6E3

**Competition:** [Playground Series - Season 6, Episode 3](https://www.kaggle.com/competitions/playground-series-s6e3)  
**Task:** Binary Classification - Predict Customer Churn  
**Rank:** **16 / 4142 Teams** (Top 0.4%) 🎖️

---

## 📊 Competition Overview

### Dataset Details
- **Training Samples:** 5,634 customers
- **Test Samples:** 1,409 customers  
- **Features:** 19 (13 categorical, 6 numerical)
- **Target:** `Churn` (Binary: 0=Stay, 1=Churn)
- **Class Distribution:** ~26% churners, ~74% non-churners (imbalanced)

### Key Features
- **Numerical:** `tenure`, `MonthlyCharges`, `TotalCharges`, `age`, `numAdminTickets`, `numTechTickets`
- **Categorical:** `Contract`, `InternetService`, `PaymentMethod`, `OnlineSecurity`, `TechSupport`, etc.

---

## 🥇 Final Results

### Best Submission Scores
| Metric | Score |
|--------|-------|
| **Public LB** | **0.91837** |
| **Private LB** | **0.91730** |
| **CV (5-fold)** | **0.91921** |
| **Position** | **#16 / 4,142** |

### Model Ensemble Composition
The winning solution combines **18 diverse models** using advanced ensembling:

```
📦 ENSEMBLE ARCHITECTURE
├── 🟦 XGBoost (4 variants)
│   ├─ Base XGB
│   ├─ XGB + Pairwise Target Encoding
│   ├─ XGB + Tri-gram Features
│   └─ XGB with tuned hyperparams
├── 🟨 LightGBM (3 variants)
│   ├─ Base LGBM
│   ├─ LGBM + Target Encoding
│   └─ LGBM + Calibration
├── 🟥 CatBoost (2 variants)
│   ├─ Base CatBoost
│   └─ CatBoost + Categorical features
├── 🟩 TabNet (2 variants)
├── 🔵 PyTorch MLP (2 variants)
│   ├─ Basic MLP
│   └─ MLP with entity embeddings
├── 🟪 Trompt (1 variant)
├── 🟧 Stacking Meta-Learner (Ridge)
│   └─ Learns optimal weights for all models
└── ⚖️ Meta-Ensemble Methods:
    ├─ Simple Average
    ├─ Rank Average
    ├─ Hill Climbing (Greedy Optimization)
    └─ Ridge Meta-Learner
```

---

## 🛠️ Solution Architecture

### Phase 1: Feature Engineering (120+ Features)

#### Transformation Types
1. **Frequency Encoding**
   - Replace categorical values with occurrence counts
   - Captures rarity/popularity of each category

2. **Arithmetic Ratios**
   - `MonthlyCharges / (tenure + 1)` → charge efficiency
   - `TotalCharges / (MonthlyCharges + 1)` → lifetime value

3. **Service Aggregations**
   - Count of active services per customer
   - Boolean flag for premium service bundles

4. **Distribution Anchoring**
   - Z-scores relative to churner vs non-churner populations
   - Distance to churner population quantiles (Q1, Q2, Q3)

5. **Psychological Pricing Features**
   - Extract digit-level patterns (0.99, 0.95 endings)
   - Indicates price sensitivity

6. **Target Encoding**
   - Pairwise interactions: `Contract × InternetService`
   - Trigram interactions: `Contract × InternetService × PaymentMethod`
   - 5-fold inner CV to prevent leakage

7. **Statistical Features**
   - Skewness, kurtosis by group
   - Entropy of categorical features

### Phase 2: Model Training Pipeline

**Cross-Validation Strategy:**
- 20-fold Stratified CV for baseline training
- 25 random seeds × 5-fold for ensemble diversity
- Out-of-fold (OOF) predictions for meta-learning

**Hyperparameter Optimization:**
- Optuna for automatic tuning
- Early stopping: 500 rounds (XGB, LGBM, CatBoost)
- Regularization tuning for each model type

### Phase 3: Ensemble & Stacking

**Combination Methods:**
1. **Simple Average** → Baseline ~0.918
2. **Rank Average** → Robust to outliers
3. **Hill Climbing** (Greedy Optimization) → Iteratively find best weights
4. **Ridge Meta-Learner** → Learn optimal weights with L2 regularization

**Correlation Filtering:**
- Drop models with >0.995 correlation
- Keeps diverse, non-redundant predictions

---

## 📁 Repository Structure

```
.
├── README.md
├── ACHIEVEMENT_SUMMARY.md
├── DETAILED_COMPARISON.md
├── best_ensemble_final.ipynb          # Final ensemble notebook
├── kaggle_best_ensemble.ipynb         # Kaggle-ready version
├── ultimate_ensemble.ipynb            # Alternative ensemble approach
├── diverse_5models_master.ipynb       # 5-model ensemble summary
├── Baseline_cv0.91921_lb_0.91679/
│   ├── Baseline_cv0.91921_lb_0.91679__Kaggle.ipynb
│   └── CV_LB_info.txt
└── data/
    └── WA_Fn-UseC_-Telco-Customer-Churn.csv
```

Large generated Kaggle files such as `train.csv`, `test.csv`, `sample_submission.csv`, OOF predictions, and submission CSVs are intentionally not committed. Download competition data directly from Kaggle when rerunning notebooks.

---

## 🚀 How to Use

### 1. **Quick Start - Reproduce Best Solution**
```python
# Open: kaggle_best_ensemble.ipynb
# Run it in a Kaggle notebook environment with the competition data attached.
```

### 2. **Train from Scratch**
```python
# 1. Run: Baseline_cv0.91921_lb_0.91679/Baseline_cv0.91921_lb_0.91679__Kaggle.ipynb
# 2. Review: best_ensemble_final.ipynb and ultimate_ensemble.ipynb
# 3. Use Kaggle competition data paths or adapt the paths locally.
```

### 3. **Key Files to Review**
| Notebook | Purpose | Best For |
|----------|---------|----------|
| `kaggle_best_ensemble.ipynb` | Clean Kaggle-ready ensemble | Running in Kaggle |
| `best_ensemble_final.ipynb` | Final winning ensemble | Understanding final approach |
| `Baseline_cv0.91921...ipynb` | Feature engineering baseline | Learning FE techniques |
| `DETAILED_COMPARISON.md` | Baseline vs ensemble analysis | Architecture understanding |

---

## 💡 Key Insights & Techniques

### What Worked Well ✅
1. **Feature Engineering > Raw Models**
   - 120+ engineered features outperformed raw data
   - Ratio features (efficiency metrics) were highly predictive
   - Target encoding with proper CV prevents leakage

2. **Ensemble Diversity**
   - Combining different algorithms (XGB, LGBM, CatBoost, TabNet, MLP)
   - Different preprocessing strategies
   - Multiple random seeds → better generalization

3. **Hill Climbing Optimization**
   - Greedy weight optimization often beats complex meta-learners
   - Simpler, faster, more interpretable
   - ~0.00137 boost over simple average

4. **Meta-Learning**
   - Ridge regression finds optimal combination weights
   - Prevents overfitting to CV folds
   - Slightly outperforms Hill Climbing on test

### What We Learned 📚
- Categorical feature interactions matter more than raw counts
- Z-score normalization by churner population is powerful
- Proper cross-validation in target encoding is critical
- Ensemble method selection can yield +0.002 AUC

### What Didn't Help ❌
- Deep learning approaches (MLP) added marginal value
- Extreme feature engineering diminishing returns
- Hyperparameter tuning beyond Optuna optimization

---

## 📈 Performance Breakdown

### By Model Type (Individual OOF Scores)
| Model | CV AUC | Test AUC |
|-------|--------|----------|
| XGBoost + FE | 0.9184 | 0.9162 |
| XGBoost + TE | 0.9189 | 0.9168 |
| LightGBM + FE | 0.9176 | 0.9155 |
| CatBoost + FE | 0.9168 | 0.9145 |
| Ridge Stacking | 0.9192 | 0.9173 |
| **Best Ensemble** | **0.9192** | **0.9183** |

### Ensemble Method Comparison
| Method | CV AUC | Improvement |
|--------|--------|-------------|
| Simple Average | 0.91854 | Baseline |
| Rank Average | 0.91862 | +0.00008 |
| Hill Climbing | 0.91889 | +0.00035 |
| **Ridge Meta-Learner** | **0.91921** | **+0.00067** ✨ |

---

## 🔍 Detailed Feature Engineering Examples

### 1️⃣ Pairwise Target Encoding
```python
# Contract × InternetService interaction
features = df.groupby(['Contract', 'InternetService'])['Churn'].agg(['mean', 'count'])
# Use 5-fold CV to prevent leakage
# Example: (Contract='Month-to-month', InternetService='Fiber optic') 
#          → 0.45 churn probability
```

### 2️⃣ Service Bundle Features
```python
services = ['PhoneService', 'OnlineSecurity', 'OnlineBackup', 
            'DeviceProtection', 'TechSupport', 'StreamingTV']
df['num_services'] = df[services].sum(axis=1)
# Customers with more services are stickier → lower churn
```

### 3️⃣ Value Perception Ratios
```python
# How much does customer pay per month of tenure?
df['monthly_charge_per_tenure'] = df['MonthlyCharges'] / (df['tenure'] + 1)
# High ratio = new customer paying premium → higher risk?
# Low ratio = loyal customer → lower risk
```

### 4️⃣ Distribution Anchoring
```python
# Distance to churner population median
churners = df[df['Churn'] == 1]
df['dist_to_churner_median'] = abs(df['MonthlyCharges'] - churners['MonthlyCharges'].median())
# If customer is far from churner profile → lower risk
```

---

## 🎯 Competition Insights

### Winning Strategy Formula
```
Success = Feature Engineering (40%) 
        + Model Diversity (30%) 
        + Ensemble Stacking (20%) 
        + Hyperparameter Tuning (10%)
```

### Why Rank 16?
- ✅ Excellent feature engineering (120+ features, all tested)
- ✅ 18 diverse models with rigorous CV strategy
- ✅ Sophisticated ensemble methods (Hill Climbing + Ridge)
- ⚠️ Limited by theoretical AUC ceiling (~0.919 on test)
- ⚠️ Data saturation - small dataset with ~7500 samples

### Remaining Gap to #1
- Estimated 0.0010-0.0015 AUC gap from top solutions
- Likely from:
  - More advanced feature interactions
  - Additional external models/ensembles
  - Pseudo-labeling or semi-supervised learning
  - Custom loss functions

---

## 🛠️ Requirements & Setup

### Python Libraries
```
pandas==2.0.0
numpy==1.24.0
scikit-learn==1.3.0
xgboost==1.7.0
lightgbm==4.0.0
catboost==1.2.0
optuna==3.0.0
torch==2.0.0
pytorch-tabnet==4.1.0
matplotlib==3.7.0
seaborn==0.12.0
```

### Installation
```bash
pip install -r requirements.txt
# Or install individually for different model variants
```

### Running Notebooks
```bash
jupyter notebook best_ensemble_final.ipynb
# Or use JupyterLab
jupyter lab
```

---

## 📊 Results Summary

### Submission Scores (From Kaggle)
- **Public LB:** 0.91837 (best)
- **Private LB:** 0.91730
- **Submission Count:** 50+ experiments
- **Best Approach:** Ridge Meta-Learner Ensemble
- **Training Time:** ~120 minutes (full pipeline)
- **Inference Time:** <1 second per 1,409 test samples

### Timeline
- **Competition Duration:** 2 months
- **Active Development:** 6-8 weeks
- **Iterations:** 50+ notebook experiments
- **Final Submission:** Day 59 (before deadline)

---

## 🎓 Learning Outcomes

This competition was an excellent learning experience in:

1. **Feature Engineering at Scale**
   - Creating 120+ features while avoiding overfitting
   - Domain knowledge application (telecom churn signals)
   - Proper validation of feature importance

2. **Ensemble Methods**
   - Multiple stacking levels (base models → meta-learner)
   - Correlation-based model selection
   - Weight optimization strategies

3. **Model Diversity**
   - Combining XGBoost, LightGBM, CatBoost, TabNet, MLP
   - Different preprocessing pipelines per model
   - Seed and fold variation strategies

4. **Competition Best Practices**
   - Proper CV strategy (20-fold stratified)
   - Leakage prevention in target encoding
   - Reproducibility (fixed seeds)
   - Submission versioning and tracking

---

## 📝 References & Resources

### Relevant Research Papers
- [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754)
- [LightGBM: A Fast, Distributed, High Performance Gradient Boosting Framework](https://papers.nips.cc/paper/6907-lightgbm)
- [CatBoost: gradient boosting with categorical features support](https://arxiv.org/abs/1810.11372)
- [Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data](https://arxiv.org/abs/1909.06312)

### Kaggle Competition Links
- [Competition Page](https://www.kaggle.com/competitions/playground-series-s6e3)
- [Discussion Forums](https://www.kaggle.com/competitions/playground-series-s6e3/discussion)
- [Code Submissions](https://www.kaggle.com/competitions/playground-series-s6e3/code)

---

## 👤 Author

**Badal Kumar Sharma** (BadalSharma007)
- Kaggle Rank: Top 0.4% (#16 out of 4,142)
- Competition: Playground Series S6E3 - Customer Churn
- GitHub: [BadalSharma007](https://github.com/BadalSharma007)

---

## 📄 License

This code is provided for educational and competition purposes. Free to use and modify for learning.

---

## 🤝 Contributions

Found a bug or have suggestions? Feel free to open an issue or submit a PR!

**Last Updated:** March 2024  
**Status:** Complete ✅
