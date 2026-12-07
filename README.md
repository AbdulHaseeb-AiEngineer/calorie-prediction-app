# Calorie Prediction App

A Streamlit app that predicts calories burned during exercise using an
XGBoost regression model trained on your own data.

## Data

Upload two CSV files in the sidebar (e.g. the Kaggle "Calories Burnt
Prediction" dataset):

- `exercise.csv`: `User_ID, Gender, Age, Height, Weight, Duration, Heart_Rate, Body_Temp`
- `calories.csv`: `User_ID, Calories`

Sample copies are included in the `data/` folder.

## Structure

```
Calorie prediction/
├── app.py
├── requirements.txt
├── README.md
└── data/
    ├── exercise.csv
    └── calories.csv
```

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

## Features

- Data preview, summary statistics and optional correlation heatmap
- Model training with Mean Absolute Error on a 20% test split
- Form to predict calories for custom inputs
