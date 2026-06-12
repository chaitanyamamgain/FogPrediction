import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import xgboost as xgb
from imblearn.over_sampling import SMOTE
import pickle

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.linear_model")

# Global LabelEncoder initialization
le = LabelEncoder()

# -----------------------------
# Utility Functions
# -----------------------------

def get_fog_sheets(filepath):
    try:
        xl = pd.ExcelFile(filepath)
        return xl.sheet_names
    except Exception as e:
        print(f"Error loading Excel file: {e}")
        return None

def load_sheet(file_path, sheet_name):
    try:
        df = pd.read_excel(file_path, sheet_name=sheet_name, header=1)
        df.columns = df.columns.str.strip().str.replace("\n", " ").str.replace("\r", " ")
        date_col = None
        for col in df.columns:
            if col.lower().strip() == "date":
                date_col = col
                break
        if date_col is None:
            raise KeyError(f"No 'Date' column found in sheet '{sheet_name}'.")
        df["Date"] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
        # Add WD_Latitude and WD_Longitude if missing
        if 'WD_Latitude' not in df.columns:
            df['WD_Latitude'] = 30.0  # Default value
            print(f"Warning: Added WD_Latitude with default value 30.0 to sheet {sheet_name}")
        if 'WD_Longitude' not in df.columns:
            df['WD_Longitude'] = 77.0  # Default value
            print(f"Warning: Added WD_Longitude with default value 77.0 to sheet {sheet_name}")
        return df
    except Exception as e:
        print(f"Error loading sheet {sheet_name}: {e}")
        return None

def assign_imd_fog_category(visibility):
    if pd.isna(visibility):
        return "Unknown"
    try:
        v = float(visibility)
    except:
        return "Unknown"
    if v <= 49:
        return "Very dense"
    elif v <= 199:
        return "Dense"
    elif v <= 499:
        return "Moderate"
    elif v <= 999:
        return "Shallow"
    else:
        return "No fog"

def add_temporal_features(df):
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['DayOfYear'] = df['Date'].dt.dayofyear
    df['Weekday'] = df['Date'].dt.weekday
    return df

def apply_additional_criteria(df):
    # Handle non-numeric wind directions
    for col in ["Safdarjung_Direction_00UTC", "Safdarjung_Direction_15UTC"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].replace(['CALM', 'VRB'], 0), errors="coerce").fillna(0)

    if "Safdarjung_Direction_00UTC" in df.columns and "Safdarjung_Direction_15UTC" in df.columns:
        df["WindDir_Favourable"] = (
            df["Safdarjung_Direction_00UTC"].between(270, 340) |
            df["Safdarjung_Direction_15UTC"].between(270, 340)
        ).astype(int)

    for col in ["Safdarjung_Speed_00UTC", "Safdarjung_Speed_15UTC"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    if "Safdarjung_Speed_00UTC" in df.columns:
        df["WindSpeed_Favourable"] = (df["Safdarjung_Speed_00UTC"] <= 2).astype(int)

    if "Safdarjung_RH_1730" in df.columns and "Safdarjung_RH_2030" in df.columns:
        df["RH_Change_Favourable"] = (abs(df["Safdarjung_RH_1730"] - df["Safdarjung_RH_2030"]) > 20).astype(int)

    if "WD_Latitude" in df.columns and "WD_Longitude" in df.columns:
        df["WD_Favourable"] = (
            (df["WD_Longitude"] > 77) & (abs(df["WD_Latitude"] - 30) <= 2)
        ).astype(int)

    return df

def preprocess_missing_aqi(df):
    if 'AQI' in df.columns:
        df['AQI'] = pd.to_numeric(df['AQI'], errors='coerce')
        df['AQI_missing'] = df['AQI'].isna().astype(int)
        median_aqi = df['AQI'].median()
        df['AQI'].fillna(median_aqi, inplace=True)
    else:
        df['AQI_missing'] = 1
        df['AQI'] = 0
    return df

def prepare_features(df):
    exclude = ["Fog_Category", "Date", "Visibility observed(m)"]  # Exclude visibility to prevent leakage
    features = [c for c in df.columns if c not in exclude]
    if "AQI_missing" not in features:
        df['AQI_missing'] = 0
        features.append("AQI_missing")

    # Encode categorical features
    categorical_cols = ['AQI_Category', 'Primary_Pollutant', 'Secondary_Pollutant']
    for col in categorical_cols:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str).fillna('Unknown'))

    # Convert all features to numeric
    df[features] = df[features].apply(pd.to_numeric, errors="coerce")
    return df, features

def plot_digital_forecast_screen(forecast_df, vis_max=2000, title="Fog Forecast Digital Screen"):
    vis_map = {
        "Very dense": 0,
        "Dense": 200,
        "Moderate": 500,
        "Shallow": 1000,
        "No fog": 2000
    }
    plt.figure(figsize=(10, 4))
    plt.bar(forecast_df['Date'].astype(str), forecast_df['Predicted_Fog'].map(vis_map), color='skyblue')
    plt.ylim(0, vis_max)
    plt.ylabel("Visibility (m)")
    plt.title(title)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def get_forecast_inputs(start_date, end_date, model_features):
    weather_data = []
    num_days = (end_date - start_date).days + 1
    for i in range(num_days):
        day = start_date + timedelta(days=i)
        print(f"\nEnter weather data for {day.strftime('%Y-%m-%d')}:")
        data = {}
        for feature in model_features:
            if feature in ['Month', 'Day', 'DayOfYear', 'Weekday']:
                continue  # These will be computed
            elif feature == 'WindDir_Favourable':
                continue  # Computed from wind directions
            elif feature == 'WindSpeed_Favourable':
                continue  # Computed from wind speed
            elif feature == 'RH_Change_Favourable':
                continue  # Computed from RH
            elif feature == 'WD_Favourable':
                continue  # Computed from WD_Latitude and WD_Longitude
            elif feature == 'AQI_missing':
                data[feature] = 0  # Assume AQI is provided
            else:
                try:
                    value = float(input(f"Enter {feature} (e.g., Safdarjung_Max_Temp=20.0, WD_Latitude=30.0): "))
                    data[feature] = value
                except ValueError:
                    print(f"Invalid input for {feature}. Using default 0.")
                    data[feature] = 0

        # Compute derived features
        data['Month'] = day.month
        data['Day'] = day.day
        data['DayOfYear'] = day.timetuple().tm_yday
        data['Weekday'] = day.weekday()
        if 'Safdarjung_Direction_00UTC' in data and 'Safdarjung_Direction_15UTC' in data:
            data['WindDir_Favourable'] = 1 if (270 <= data['Safdarjung_Direction_00UTC'] <= 340 or
                                              270 <= data['Safdarjung_Direction_15UTC'] <= 340) else 0
        if 'Safdarjung_Speed_00UTC' in data:
            data['WindSpeed_Favourable'] = 1 if data['Safdarjung_Speed_00UTC'] <= 2 else 0
        if 'Safdarjung_RH_1730' in data and 'Safdarjung_RH_2030' in data:
            data['RH_Change_Favourable'] = 1 if abs(data['Safdarjung_RH_1730'] - data['Safdarjung_RH_2030']) > 20 else 0
        if 'WD_Latitude' in data and 'WD_Longitude' in data:
            data['WD_Favourable'] = 1 if (data['WD_Longitude'] > 77 and abs(data['WD_Latitude'] - 30) <= 2) else 0
        weather_data.append(data)
    return pd.DataFrame(weather_data)

def main():
    print("--- Starting Data Loading and Preprocessing ---")
    weather_path = r'C:\Users\35515\Desktop\Fog_Prediction_App\safdarjung data (1).xlsx'
    if not os.path.exists(weather_path):
        print(f"Excel file not found at {weather_path}. Please provide the correct path.")
        weather_path = input("Enter the correct path to the Excel file: ")
        if not os.path.exists(weather_path):
            print(f"File {weather_path} still not found. Exiting.")
            return

    sheets = get_fog_sheets(weather_path)
    if sheets is None:
        print("No sheets loaded. Exiting.")
        return
    print("Sheets found and loading:", sheets)

    weather_dfs = [load_sheet(weather_path, sheet) for sheet in sheets]
    weather_dfs = [df for df in weather_dfs if df is not None]
    if not weather_dfs:
        print("No valid sheets loaded. Exiting.")
        return
    weather_df = pd.concat(weather_dfs, ignore_index=True)
    weather_df.columns = weather_df.columns.str.strip()

    vis_col = 'Visibility observed(m)'
    if vis_col not in weather_df.columns:
        print(f"\nColumn '{vis_col}' not found! Available columns:")
        print(weather_df.columns.tolist())
        return

    weather_df['Fog_Category'] = weather_df[vis_col].apply(assign_imd_fog_category)
    weather_df = weather_df[weather_df['Fog_Category'] != 'Unknown'].copy()
    weather_df = add_temporal_features(weather_df)
    weather_df = apply_additional_criteria(weather_df)
    weather_df = preprocess_missing_aqi(weather_df)

    weather_df, model_features = prepare_features(weather_df)
    weather_df.dropna(subset=['Fog_Category', 'Date'], inplace=True)

    split_date = pd.Timestamp('2023-12-01')
    train_df = weather_df[weather_df['Date'] < split_date]
    test_df = weather_df[weather_df['Date'] >= split_date]

    if train_df.empty or test_df.empty:
        print("Training or test dataset is empty. Check date split or data availability.")
        return

    X_train = train_df[model_features]
    y_train = train_df['Fog_Category']
    X_test = test_df[model_features]
    y_test = test_df['Fog_Category']

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train_scaled)
    X_test_imputed = imputer.transform(X_test_scaled)

    # Encode target variable
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)

    class_counts = np.bincount(y_train_enc)
    min_samples = class_counts.min() if len(class_counts) > 0 else 0
    k_neighbors = min(3, min_samples - 1) if min_samples > 1 else 1
    smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
    X_train_res, y_train_res = smote.fit_resample(X_train_imputed, y_train_enc)

    print("--- Data Preprocessing Complete ---")
    print("\nEnter forecast date range for all models (e.g., 2025-09-29 to 2025-10-03):")
    try:
        start_date = pd.to_datetime(input("Enter forecast start date (YYYY-MM-DD): "))
        end_date = pd.to_datetime(input("Enter forecast end date (YYYY-MM-DD): "))
    except Exception as e:
        print(f"Invalid forecast dates: {e}. Exiting.")
        return

    models_to_train = [
        ("XGBoost", xgb.XGBClassifier(objective='multi:softprob', eval_metric='mlogloss',
                                      random_state=42), {
            'n_estimators': [100, 150, 200, 250],
            'max_depth': [3, 5, 7, 9],
            'learning_rate': [0.01, 0.05, 0.1, 0.15],
            'subsample': [0.7, 0.8, 1],
            'colsample_bytree': [0.7, 0.8, 1],
            'gamma': [0, 0.1, 0.3],
            'min_child_weight': [1, 3, 5]
        }),
        ("Random Forest", RandomForestClassifier(random_state=42, n_jobs=1), {
            'n_estimators': [100, 200, 300],
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'bootstrap': [True, False]
        }),
        ("Logistic Regression", LogisticRegression(random_state=42, max_iter=1000), {
            'C': [0.01, 0.1, 1, 10, 100],
            'solver': ['liblinear']
        }),
        ("KNN", KNeighborsClassifier(), {
            'n_neighbors': [3, 5, 7, 9],
            'weights': ['uniform', 'distance'],
            'p': [1, 2]
        }),
        ("Gaussian Naive Bayes", GaussianNB(), {
            'var_smoothing': np.logspace(0, -9, num=10)
        }),
        ("SVC", SVC(random_state=42, probability=True), {
            'C': [0.1, 1, 10],
            'gamma': [0.1, 0.01],
            'kernel': ['rbf']
        })
    ]

    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)

    # Get forecast inputs once for all models
    forecast_df = get_forecast_inputs(start_date, end_date, model_features)

    for model_name, model, param_dist in models_to_train:
        print(f"\n\n--- Training and Evaluating {model_name} ---")
        random_search = RandomizedSearchCV(
            model, param_distributions=param_dist, n_iter=10, cv=skf,
            scoring='f1_weighted', verbose=1, random_state=42, n_jobs=1
        )
        random_search.fit(X_train_res, y_train_res)
        print(f"Best params for {model_name}:", random_search.best_params_)
        best_model = random_search.best_estimator_
        y_pred = best_model.predict(X_test_imputed)
        print(f"Validation Performance (Chronological Test Set, {model_name}):")
        print(classification_report(y_test_enc, y_pred, target_names=le.classes_, zero_division=0))
        r2 = r2_score(y_test_enc, y_pred)
        mae = mean_absolute_error(y_test_enc, y_pred)
        rmse = mean_squared_error(y_test_enc, y_pred, squared=False)
        print(f"R²: {r2:.3f}")
        print(f"MAE: {mae:.3f}")
        print(f"RMSE: {rmse:.3f}")
        cm = confusion_matrix(y_test_enc, y_pred, labels=range(len(le.classes_)))
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', xticklabels=le.classes_, yticklabels=le.classes_, cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title(f'Confusion Matrix ({model_name})')
        plt.show()
        if hasattr(best_model, 'feature_importances_'):
            importances = best_model.feature_importances_
            feature_names = np.array(model_features)
            indices = np.argsort(importances)[::-1]
            top_indices = indices[:15]
            plt.figure(figsize=(10, 6))
            plt.title(f'Top 15 Feature Importance ({model_name})')
            plt.bar(range(15), importances[top_indices])
            plt.xticks(range(15), feature_names[top_indices], rotation=90)
            plt.tight_layout()
            plt.show()
        save_dir = r'C:\Users\35515\Desktop\Fog_Prediction_App'
        os.makedirs(save_dir, exist_ok=True)
        print(f"Saving the {model_name} model and preprocessing objects to {save_dir}...")
        with open(os.path.join(save_dir, f'model_{model_name.replace(" ", "_")}.pkl'), 'wb') as f:
            pickle.dump(best_model, f)
        with open(os.path.join(save_dir, 'scaler.pkl'), 'wb') as f:
            pickle.dump(scaler, f)
        with open(os.path.join(save_dir, 'imputer.pkl'), 'wb') as f:
            pickle.dump(imputer, f)
        with open(os.path.join(save_dir, 'label_encoder.pkl'), 'wb') as f:
            pickle.dump(le, f)
        with open(os.path.join(save_dir, 'model_features.pkl'), 'wb') as f:
            pickle.dump(model_features, f)
        print(f"Model and objects saved for {model_name}")

        print(f"\nRolling forecast for {model_name} from {start_date.date()} to {end_date.date()}:")
        forecast_results = []
        for _, row in forecast_df.iterrows():
            forecast_date = pd.to_datetime(f"{start_date.year}-{int(row['Month']):02d}-{int(row['Day']):02d}")
            X_forecast = pd.DataFrame([row[model_features]])
            X_forecast_scaled = scaler.transform(X_forecast)
            X_forecast_imputed = imputer.transform(X_forecast_scaled)
            pred_enc = best_model.predict(X_forecast_imputed)[0]
            pred_label = le.inverse_transform([pred_enc])[0]
            forecast_results.append({'Date': forecast_date, 'Predicted_Fog': pred_label})
        forecast_df_out = pd.DataFrame(forecast_results)
        print(forecast_df_out)
        plot_digital_forecast_screen(
            forecast_df_out, vis_max=2000,
            title=f"{model_name} Fog Forecast Digital Screen\n{start_date.date()} to {end_date.date()}"
        )
        print("\n" + "=" * 50 + "\n")

if __name__ == "__main__":
    main()