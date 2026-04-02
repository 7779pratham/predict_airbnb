# Airbnb Nightly Price Prediction with MLflow and AWS S3

## 1. Project Overview
This project builds a machine learning pipeline to predict **nightly Airbnb listing prices** using the **AB_NYC_2019** dataset. The work focuses on preparing the dataset, training multiple regression models, tracking experiments with **MLflow**, comparing model performance, and registering the best model in the **MLflow Model Registry**.

This project was completed as part of an academic assessment on reproducible machine learning workflows using cloud storage and experiment tracking.

---

## 2. Objectives
The main objectives of this project are:

- Load the Airbnb listings dataset and prepare it for machine learning.
- Clean missing values and handle noisy or extreme observations.
- Encode categorical features and scale numerical features.
- Train **three regression models** to predict nightly listing prices.
- Use **MLflow** to log parameters, metrics, models, and artifacts.
- Compare model runs and identify the best-performing model.
- Register the top model in the **MLflow Model Registry**.
- Use **AWS S3** for dataset storage.

---

## 3. Dataset Description
The dataset used is **AB_NYC_2019**, which contains Airbnb listing information for New York City.

Important features used in training include:

- `neighbourhood_group`
- `neighbourhood`
- `latitude`
- `longitude`
- `room_type`
- `minimum_nights`
- `number_of_reviews`
- `reviews_per_month`
- `calculated_host_listings_count`
- `availability_365`
- date-derived features from `last_review`

Target variable:

- `price`

Columns such as `id`, `name`, `host_id`, and `host_name` were dropped because they were not directly useful for price prediction.

---

## 4. Tools and Technologies Used
- **Python**
- **Pandas** and **NumPy** for data processing
- **Scikit-learn** for preprocessing and model training
- **XGBoost** for gradient boosting regression
- **MLflow** for experiment tracking and model registry
- **AWS S3** for dataset storage
- **Jupyter Notebook** for implementation

---

## 5. Models Trained
The following three regression models were trained and compared:

1. **Linear Regression**
2. **Random Forest Regressor**
3. **XGBoost Regressor**

These models were selected to provide:
- a simple baseline model,
- a tree-based ensemble model,
- a boosting-based advanced model.

---

## 6. Setup Instructions
### 6.1 Clone the repository
```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 6.2 Create and activate virtual environment
#### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

#### macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

### 6.3 Install required libraries
```bash
pip install -r requirements.txt
```

If `requirements.txt` is not available yet, install manually:
```bash
pip install pandas numpy scikit-learn xgboost mlflow boto3
```

---

## 7. AWS S3 Setup
### 7.1 Configure AWS CLI
```bash
aws configure
```
Provide:
- AWS Access Key ID
- AWS Secret Access Key
- Region
- Output format

### 7.2 Create an S3 bucket
Use a **globally unique** name:
```bash
aws s3 mb s3://your-unique-bucket-name/
```

### 7.3 Upload dataset to S3
```bash
aws s3 cp "AB_NYC_2019.csv" s3://your-unique-bucket-name/AB_NYC_2019.csv
```

---

## 8. Running the Project Step by Step
### Step 1: Load the dataset
Read the Airbnb CSV file from local storage or S3.

### Step 2: Preprocess the data
The preprocessing workflow includes:
- dropping irrelevant columns,
- handling missing values,
- converting `last_review` into useful date features,
- removing extreme outliers,
- one-hot encoding categorical columns,
- scaling numeric features,
- splitting data into training and testing sets.

### Step 3: Train three regression models
Train:
- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

### Step 4: Track experiments in MLflow
For each model run, log:
- model name,
- hyperparameters,
- evaluation metrics,
- prediction sample artifacts,
- trained model artifact.

### Step 5: Compare all runs
Use MLflow UI to compare RMSE, MAE, and R² across experiments.

### Step 6: Register the best model
Select the model with the strongest performance and register it in the **MLflow Model Registry**.

---

## 9. MLflow Server Commands
### 9.1 Start MLflow server
Run this command from the project directory so that `mlflow.db` and `mlruns` stay in the same location:

```bash
mlflow server ^
--backend-store-uri sqlite:///mlflow.db ^
--default-artifact-root ./mlruns ^
--host 127.0.0.1 ^
--port 5000
```

### 9.2 Open MLflow UI
Open this in your browser:
```text
http://127.0.0.1:5000
```

### 9.3 Set tracking URI in Python
```python
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Airbnb_Price_Prediction")
```

---

## 10. Repository Structure
```text
Airbnb-Price-Prediction/
│
├── data/
│   └── AB_NYC_2019.csv
│
├── notebooks/
│   └── download_data.ipynb
│
├── screenshots/
│   ├── 01-runs.png
│   ├── 02-models.png
│   ├── 03-traces.png
│   ├── 04-model-registry.png
│   ├── 05-linear-regression.png
│   ├── 06-random-forest.png
│   ├── 07-xgboost.png
│   └── 08-s3-upload.png
│
├── mlruns/
├── mlflow.db
├── requirements.txt
└── README.md
```

---

## 11. Workflow Description
The workflow followed in this project is:

1. Upload dataset to AWS S3.
2. Read and inspect the dataset.
3. Clean and preprocess the dataset.
4. Create training and testing sets.
5. Train three regression models.
6. Log each experiment in MLflow.
7. Compare evaluation metrics.
8. Register the best model in the Model Registry.
9. Review runs, artifacts, and registered models in the MLflow UI.

---

## 12. Evaluation Metrics
The following metrics were used to compare model performance:

- **RMSE (Root Mean Squared Error)**
- **MAE (Mean Absolute Error)**
- **R² Score**

Interpretation:
- lower **RMSE** is better,
- lower **MAE** is better,
- higher **R²** is better.

---

## 13. Key Results and Observations
From the experiment results:

- **Linear Regression** performed as the basic baseline model.
- **Random Forest** improved the results over Linear Regression.
- **XGBoost** achieved the best overall performance among the three models.
- The best model was registered in the MLflow Model Registry as **AirbnbPricePredictor**.

Observed metric values from the logged runs:

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Linear Regression | 88.34 | 53.25 | 0.3713 |
| Random Forest | 83.70 | 48.34 | 0.4356 |
| XGBoost | 82.35 | 47.59 | 0.4538 |

### Main insights
- Tree-based models captured non-linear relationships better than Linear Regression.
- XGBoost gave the best balance of error reduction and predictive power.
- MLflow made model comparison much easier by storing all runs in one place.
- The Model Registry provides a clean way to keep track of the best approved model version.

---

## 14. Screenshots of MLflow UI
### 14.1 Experiment runs
![MLflow Runs](screenshots/01-runs.png)

### 14.2 Logged models
![MLflow Models](screenshots/02-models.png)

### 14.3 Traces tab
![MLflow Traces](screenshots/03-traces.png)

### 14.4 Model Registry
![MLflow Model Registry](screenshots/04-model-registry.png)

### 14.5 Linear Regression metrics
![Linear Regression](screenshots/05-linear-regression.png)

### 14.6 Random Forest metrics
![Random Forest](screenshots/06-random-forest.png)

### 14.7 XGBoost metrics
![XGBoost](screenshots/07-xgboost.png)

### 14.8 AWS S3 upload confirmation
![AWS S3 Upload](screenshots/08-s3-upload.png)

---

## 15. Conclusion
This project demonstrates a complete machine learning workflow for nightly price prediction using Airbnb data. It covers data preprocessing, model training, experiment tracking, run comparison, and model registration. The final outcome shows that **XGBoost** performed best and was successfully registered for future use.

---

## 16. Future Improvements
Possible future improvements include:

- hyperparameter tuning using MLflow runs,
- feature engineering using text fields such as listing name,
- using cross-validation for stronger evaluation,
- storing MLflow artifacts directly in AWS S3,
- deploying the best model as an API service.
