# AI Crop Recommendation System

A beginner-friendly Python machine learning project that recommends the best crop to grow based on soil nutrients (**N, P, K**), **soil pH**, and weather conditions (**temperature, humidity, rainfall**).

## Project Structure

```text
Crop recomendation system/
├── dataset/                  # Place your CSV dataset here (e.g., Crop_recommendation.csv)
├── models/                   # Trained ML model and metadata are saved here after training
├── plots/                    # Charts created by EDA and model evaluation
├── src/
│   ├── __init__.py           # Marks src/ as a Python package
│   ├── config.py             # Shared folder paths, column names, and CSV loading helper
│   ├── eda.py                # Step 1: Data inspection & charts (Pandas, NumPy, Matplotlib, Seaborn)
│   ├── train_model.py        # Step 2: Train & compare models (Scikit-learn)
│   └── predict.py            # Step 3: Load trained model and make predictions
├── app.py                    # Step 4: Interactive web interface (Streamlit)
├── requirements.txt          # Required Python libraries
└── README.md                 # Project guide
```

## Expected Dataset Format

Place your CSV dataset inside the `dataset/` folder (for example, `dataset/Crop_recommendation.csv`).
The default configuration in `src/config.py` expects these columns:

- `N` — Nitrogen content in soil
- `P` — Phosphorus content in soil
- `K` — Potassium content in soil
- `temperature` — Temperature in °C
- `humidity` — Relative humidity in %
- `ph` — Soil pH value
- `rainfall` — Rainfall in mm
- `label` — Target crop name (e.g., `rice`, `maize`, `apple`)

*(If your dataset uses slightly different column names, update `FEATURE_COLUMNS` and `TARGET_COLUMN` in `src/config.py` before running EDA or training.)*

## Step-by-Step Setup & Workflow

### 1. Create and Activate a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Add Your Dataset

Copy your CSV file into the `dataset/` folder.

### 4. Run Exploratory Data Analysis (EDA)

Inspect dataset rows, missing values, summary statistics, and generate plots in `plots/`:

```bash
python src/eda.py
```

### 5. Train the Machine Learning Model

Compare Scikit-learn classifiers, evaluate accuracy, save evaluation charts in `plots/`, and save the best model to `models/`:

```bash
python src/train_model.py
```

### 6. Run the Streamlit Web App

Launch the interactive web interface in your browser:

```bash
streamlit run app.py
```
