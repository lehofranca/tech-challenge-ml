import matplotlib

matplotlib.use("TkAgg")

import os
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


def plot_confusion_matrix(model, X_test, y_test, title, filename):
    # Gera a matriz
    disp = ConfusionMatrixDisplay.from_estimator(model, X_test, y_test)
    plt.title(title)

    # Garante que a pasta exista
    os.makedirs("outputs/graphs", exist_ok=True)

    # Salva o arquivo
    path = f"outputs/graphs/{filename}"
    plt.savefig(path, bbox_inches="tight")

    # Fecha a figura para não acumular memória
    plt.close()

    print(f"Gráfico salvo em: {path}")
