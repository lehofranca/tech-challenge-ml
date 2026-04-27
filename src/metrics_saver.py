import os


def save_metrics(log_acc, log_report, tree_acc, tree_report):
    os.makedirs("outputs/metrics", exist_ok=True)

    path = "outputs/metrics/metrics.txt"

    with open(path, "w", encoding="utf-8") as f:
        f.write("===== Logistic Regression =====\n\n")
        f.write(f"Acurácia: {log_acc:.4f}\n\n")
        f.write(log_report)
        f.write("\n\n")

        f.write("===== Decision Tree =====\n\n")
        f.write(f"Acurácia: {tree_acc:.4f}\n\n")
        f.write(tree_report)

    print(f"Métricas salvas em: {path}")
