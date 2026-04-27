import os
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score


def save_model_comparison(log_model, tree_model, X_test, y_test):
    os.makedirs("outputs/metrics", exist_ok=True)

    # Previsões
    log_pred = log_model.predict(X_test)
    tree_pred = tree_model.predict(X_test)

    data = [
        {
            "Modelo": "Logistic Regression",
            "Accuracy": log_model.score(X_test, y_test),
            "Precision": precision_score(y_test, log_pred),
            "Recall": recall_score(y_test, log_pred),
            "F1": f1_score(y_test, log_pred),
        },
        {
            "Modelo": "Decision Tree",
            "Accuracy": tree_model.score(X_test, y_test),
            "Precision": precision_score(y_test, tree_pred),
            "Recall": recall_score(y_test, tree_pred),
            "F1": f1_score(y_test, tree_pred),
        },
    ]

    df = pd.DataFrame(data)
    path = "outputs/metrics/model_comparison.csv"
    df.to_csv(path, index=False)

    print(f"Tabela comparativa salva em: {path}")
