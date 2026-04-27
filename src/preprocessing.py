import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Remove colunas inúteis
    df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")

    # Converte diagnóstico para numérico
    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

    return df


def split_data(df: pd.DataFrame):
    X = df.drop("diagnosis", axis=1)
    y = df["diagnosis"]

    return train_test_split(X, y, test_size=0.2, random_state=42)


def scale_data(X_train, X_test):
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, scaler
