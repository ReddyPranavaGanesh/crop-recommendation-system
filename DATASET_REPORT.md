# Crop Recommendation Dataset Report

**Dataset file:** `dataset/Crop_recommendation.csv`  
**Total records:** 2,200 rows  
**Total columns:** 8 columns (7 numeric input features + 1 categorical output label)

---

## 1. Input and Output Columns

### Input Features (7 Numerical Columns)
| Column | Data Type | Description | Min | Median (50%) | Mean | Max | Std Dev |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `N` | `int64` | Nitrogen content ratio in soil | 0.00 | 37.00 | 50.55 | 140.00 | 36.92 |
| `P` | `int64` | Phosphorus content ratio in soil | 5.00 | 51.00 | 53.36 | 145.00 | 32.99 |
| `K` | `int64` | Potassium content ratio in soil | 5.00 | 32.00 | 48.15 | 205.00 | 50.65 |
| `temperature` | `float64` | Temperature (°C) | 8.83 | 25.60 | 25.62 | 43.68 | 5.06 |
| `humidity` | `float64` | Relative humidity (%) | 14.26 | 80.47 | 71.48 | 99.98 | 22.26 |
| `ph` | `float64` | Soil pH value | 3.50 | 6.43 | 6.47 | 9.94 | 0.77 |
| `rainfall` | `float64` | Rainfall (mm) | 20.21 | 94.87 | 103.46 | 298.56 | 54.96 |

### Output Target (1 Categorical Column)
- `label` (`object`): The recommended crop name across **22 distinct crop categories**:
  `apple`, `banana`, `blackgram`, `chickpea`, `coconut`, `coffee`, `cotton`, `grapes`, `jute`, `kidneybeans`, `lentil`, `maize`, `mango`, `mothbeans`, `mungbean`, `muskmelon`, `orange`, `papaya`, `pigeonpeas`, `pomegranate`, `rice`, `watermelon`.

---

## 2. Data Quality Checks
- **Missing values:** `0` missing values across all 8 columns.
- **Duplicate rows:** `0` duplicate records.
- **Zero values:** Only `N` contains `0` values (`27` rows); all other features (`P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`) are strictly positive.
- **Original CSV integrity:** `dataset/Crop_recommendation.csv` was inspected read-only and was not modified.

---

## 3. Crop Category Distribution
- Every one of the **22 crop classes** has **exactly 100 samples** (`22 × 100 = 2,200` total rows).
- Because all classes have equal counts, the dataset is **perfectly balanced**, meaning standard accuracy and stratified train/test splitting work reliably without resampling or class weighting.
- Generated chart: [`plots/crop_distribution.png`](plots/crop_distribution.png)

---

## 4. Key Statistical & Feature Observations
1. **Feature scales differ widely:** `rainfall` reaches `298.56` and `K` reaches `205`, while `ph` stays between `3.50` and `9.94`. Distance-based or linear models (like Logistic Regression) benefit from feature scaling (`StandardScaler`), whereas tree-based models (like Random Forest) handle different scales natively.
2. **Strongest feature correlation (`P` & `K`):** Phosphorus (`P`) and Potassium (`K`) have a strong positive correlation (`r = 0.736`), while most other feature pairs show weak correlation (`|r| <= 0.231`). See [`plots/correlation_heatmap.png`](plots/correlation_heatmap.png).
3. **Skewed vs. symmetric features:** `K` (skewness `2.38`), `P` (`1.01`), and `rainfall` (`0.97`) are right-skewed (high-value tail for specific crops like grapes/apple or high-rainfall rice), `humidity` is left-skewed (`-1.09`, most crops clustered in humid conditions), and `temperature` (`0.18`) and `ph` (`0.28`) are nearly symmetric. See [`plots/feature_distributions.png`](plots/feature_distributions.png).

---

## 5. Readiness for Next Step
The dataset is clean, complete, and balanced—ready for model training whenever you decide to proceed with `python src/train_model.py`.
