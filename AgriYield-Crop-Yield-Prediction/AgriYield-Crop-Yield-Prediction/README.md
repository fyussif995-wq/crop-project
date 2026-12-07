# AgriYield: Crop Yield Prediction

An end-to-end machine learning project that predicts crop yield (regression) and flags farms at risk of a low yield (classification).

## Project Overview
The project follows the full ML workflow: data cleaning, exploratory analysis, feature engineering, model development, class imbalance handling, cross-validation, hyperparameter tuning, interpretation and recommendations. It is part of the **AgriYield Ghana** team project, where the same pipeline will later be retrained on real Ghana data.

## Business Problem
Yield in Ghana varies with rainfall, dry spells and farm inputs. Farmers, extension officers and planners need early, understandable yield estimates so they can decide when to irrigate, where to send inputs, and which farms need help first.

- **Regression:** predict yield in tonnes per hectare.
- **Classification:** flag farms with `Low_Yield = 1` (yield below 3.0 t/ha).

## Dataset
`crop_yield.csv`: 1,000,000 rows and 10 columns (Region, Soil_Type, Crop, Rainfall_mm, Temperature_Celsius, Fertilizer_Used, Irrigation_Used, Weather_Condition, Days_to_Harvest, Yield_tons_per_hectare).

**Important:** the data appears to be synthetic (computer-generated). It has no year or district and is not specific to Ghana; every crop, region and soil type has the same average yield. It is used to build and test the workflow, not to draw conclusions about real Ghanaian farms.

To run the project, put the file at `data/raw_data/crop_yield.csv` (it is not stored in this repository because of its size).

## Tools and Technologies
Python 3.11, pandas, NumPy, SciPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Jupyter, VS Code.

## Project Workflow
Business understanding → Data collection → Data cleaning → EDA → Feature engineering → Preprocessing → Model development → Evaluation → Class imbalance handling → Hyperparameter tuning → Final model selection → Feature importance → Business insights → Recommendations.

## Exploratory Data Analysis
12 visualisations are saved in `visuals/`. Main findings:
- 231 rows with impossible negative yields were removed; no missing values or duplicates.
- Rainfall is the strongest driver (correlation 0.76 with yield).
- Fertiliser adds about 1.5 t/ha and irrigation about 1.2 t/ha on average.
- 53% of low-rainfall farms (<300 mm) have a low yield, against 0.1% of high-rainfall farms (>700 mm).
- Farms using neither fertiliser nor irrigation: 43% low yield; using both: 0.4%.
- Crop, region, soil type and weather condition make no measurable difference; days to harvest is unrelated to yield.

## Machine Learning Models
- **Regression:** Linear Regression, Decision Tree, Random Forest, XGBoost.
- **Classification:** Logistic Regression (baseline), Decision Tree, Random Forest, XGBoost.
- Class imbalance (82% not low / 18% low) handled with class weights and random oversampling.
- 5-fold cross-validation and `RandomizedSearchCV` tuning for the tree-based models.

## Evaluation Metrics
- **Regression:** MAE, MSE, RMSE, R².
- **Classification:** accuracy, precision, recall, F1, F2, ROC-AUC, confusion matrix. The final classifier is chosen on F2 (recall counts twice as much as precision), because missing a low-yield farm is costlier than a false alarm. Accuracy alone is not used: always predicting "not low" scores 82%.

## Key Findings
Results from one run on a 100,000-row modelling sample (yours may differ slightly):
- Regression: Linear Regression is best, with RMSE about 0.50 t/ha, MAE about 0.40 and R² about 0.91. Tree models and XGBoost match it but do not beat it, because yield is close to a linear function of the inputs in this dataset.
- A fully grown decision tree overfits (train R² 1.00, test R² 0.82); tuning fixes this (test R² about 0.91).
- Classification: class weighting raises recall from about 0.81 to about 0.94 at the cost of precision (about 0.83 down to about 0.68); ROC-AUC is about 0.98.
- Most important features: rainfall, then fertiliser, then irrigation; temperature has a small effect.

## Business Recommendations
1. Prioritise irrigation support in low-rainfall areas.
2. Promote fertiliser together with irrigation.
3. Use rainfall as the main early-warning signal.
4. Target advice using the low-yield risk flag, accepting some false alarms.
5. Do not allocate resources by crop, region or soil from this dataset; repeat the analysis with real Ghana data.
6. Report a yield range rather than a single number.

## How to Run the Project
```
git clone <repo-url>
cd AgriYield-Crop-Yield-Prediction
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
# copy crop_yield.csv into data/raw_data/
jupyter lab                        # open notebooks/crop_yield_analysis.ipynb
# or run the script version:
python src/preprocessing_and_modeling.py
```
In VS Code, open the folder, install the Python and Jupyter extensions, choose your interpreter (Ctrl+Shift+P, "Python: Select Interpreter"), then open the notebook and click "Run All".

## Project Structure
```
AgriYield-Crop-Yield-Prediction/
├── data/
│   ├── raw_data/            # crop_yield.csv (not committed)
│   └── processed_data/      # cleaned data (created by the notebook)
├── notebooks/
│   └── crop_yield_analysis.ipynb
├── src/
│   └── preprocessing_and_modeling.py
├── visuals/                 # saved charts
├── README.md
└── requirements.txt
```

## Limitations and Future Work
- Synthetic, non-Ghana data with no year or district; results are not findings about real farms.
- With real data, validate by holding out whole years or regions, not random rows.
- Next: retrain on real Ghana data with CHIRPS rainfall, NASA POWER temperature and SoilGrids soil features; add SHAP explanations and prediction intervals; connect to the AgriYield API and AI Farm Advisor.
