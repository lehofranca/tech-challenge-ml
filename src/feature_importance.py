import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_feature_importance(model, feature_names):
    os.makedirs("outputs/graphs", exist_ok=True)

    importances = model.feature_importances_
    df = pd.DataFrame(
        {"Feature": feature_names, "Importance": importances}
    ).sort_values(by="Importance", ascending=False)

    plt.figure(figsize=(10, 8))
    plt.barh(df["Feature"], df["Importance"])
    plt.xlabel("Importance")
    plt.title("Feature Importance - Decision Tree")
    plt.gca().invert_yaxis()

    path = "outputs/graphs/feature_importance.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()

    print(f"Feature importance salvo em: {path}")
