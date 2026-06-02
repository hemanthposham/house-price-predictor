# House Price ML Project

This project contains exploratory analysis and a small Streamlit app that trains a RandomForest model to predict house prices from the `Housing.csv` dataset.

## What I did

- Performed EDA and visualization in `house_price_analysis.ipynb` (data summary, plots, correlations).
- Preprocessed the data (mapped yes/no to 1/0, encoded `furnishingstatus`).
- Trained a `RandomForestRegressor` on selected features and evaluated performance (MAE/RMSE/R²).
- Built a standalone Streamlit app (`app.py`) that lets you input a single house's features and get a predicted price.

## How it works

1. `app.py` loads `Housing.csv` from the project root.
2. Preprocessing: binary yes/no columns are mapped to 0/1 and `furnishingstatus` is label-encoded.
3. The app trains a `RandomForestRegressor` on the preprocessed data at startup (in-memory).
4. The sidebar exposes inputs (area, bedrooms, bathrooms, etc.). Clicking `Predict price` runs `model.predict(...)` and displays the result.
5. The app also shows dataset preview, summary statistics, and a feature-importance chart.

## Files

| File                         | Description                                  |
| ---------------------------- | -------------------------------------------- |
| `app.py`                     | Streamlit app for prediction and exploration |
| `house_price_analysis.ipynb` | Notebook for EDA and experiments             |
| `Housing.csv`                | Dataset (must be in project root)            |

## Setup & Run

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Generate requirements.txt

```powershell
pip freeze > requirements.txt
```

## .gitignore

```
.venv/
__pycache__/
*.pyc
.ipynb_checkpoints/
.DS_Store
```
