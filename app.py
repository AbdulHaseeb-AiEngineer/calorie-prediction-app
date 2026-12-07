"""Streamlit app that predicts calories burned during exercise."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn import metrics
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor


@st.cache_resource
def train_model(x_train, y_train):
    """Train an XGBoost regressor once and reuse it across reruns."""
    model = XGBRegressor()
    model.fit(x_train, y_train)
    return model


# Title and description
st.title("Calorie Prediction App")
st.write(
    "This app predicts the calories burned during exercise "
    "based on user data."
)

# Sidebar: upload the two CSV files
st.sidebar.header("Upload your CSV files")
exercise_file = st.sidebar.file_uploader("Upload Exercise Data", type=["csv"])
calories_file = st.sidebar.file_uploader("Upload Calories Data", type=["csv"])

if exercise_file and calories_file:
    # Load datasets
    exercise_data = pd.read_csv(exercise_file)
    calories_data = pd.read_csv(calories_file)

    # Merge on User_ID when available, otherwise align by row position
    has_id = (
        "User_ID" in exercise_data.columns
        and "User_ID" in calories_data.columns
    )
    if has_id:
        combined_data = exercise_data.merge(
            calories_data[["User_ID", "Calories"]], on="User_ID"
        )
    else:
        combined_data = pd.concat(
            [exercise_data, calories_data["Calories"]], axis=1
        )
    st.write("### Combined Data Preview")
    st.dataframe(combined_data.head())

    # Preprocessing: encode gender as numbers
    combined_data.replace({"Gender": {"male": 0, "female": 1}}, inplace=True)

    # Basic statistics
    st.write("### Data Summary")
    st.write(combined_data.describe())

    # Optional correlation heatmap
    if st.checkbox("Show Correlation Heatmap"):
        st.write("### Correlation Heatmap")
        correlation = combined_data.corr(numeric_only=True)
        fig = plt.figure(figsize=(10, 10))
        sns.heatmap(
            correlation,
            cbar=True,
            square=True,
            fmt=".1f",
            annot=True,
            annot_kws={"size": 8},
            cmap="Blues",
        )
        st.pyplot(fig)

    # Split features and target, then hold out 20% for testing
    X = combined_data.drop(columns=["User_ID", "Calories"], axis=1)
    Y = combined_data["Calories"]
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=2
    )

    # Train the model (cached) and predict on the test set
    model = train_model(X_train, Y_train)
    test_data_prediction = model.predict(X_test)

    # Evaluate with mean absolute error
    mae = metrics.mean_absolute_error(Y_test, test_data_prediction)
    st.write("### Model Performance")
    st.write(f"Mean Absolute Error: {mae}")

    # User input for a custom prediction
    st.write("### Predict Calories")
    gender = st.radio("Gender", options=["Male", "Female"])
    age = st.number_input("Age", min_value=0, max_value=100, value=25)
    height = st.number_input(
        "Height (in cm)", min_value=100, max_value=250, value=170
    )
    weight = st.number_input(
        "Weight (in kg)", min_value=20, max_value=200, value=70
    )
    duration = st.number_input(
        "Duration of Exercise (in minutes)",
        min_value=0,
        max_value=300,
        value=30,
    )
    heart_rate = st.number_input(
        "Heart Rate", min_value=50, max_value=200, value=100
    )
    body_temp = st.number_input(
        "Body Temperature (in Celsius)",
        min_value=30.0,
        max_value=45.0,
        value=36.5,
        step=0.1,
    )

    if st.button("Predict"):
        # Column order must match the training features
        user_data = pd.DataFrame(
            [[
                0 if gender == "Male" else 1,
                age,
                height,
                weight,
                duration,
                heart_rate,
                body_temp,
            ]],
            columns=X.columns,
        )
        prediction = model.predict(user_data)
        st.write(f"### Predicted Calories Burned: {prediction[0]:.2f}")
else:
    st.write("Please upload both Exercise and Calories CSV files.")
