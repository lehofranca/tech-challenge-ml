# 🧠 Tech Challenge — Machine Learning Breast Cancer Classification

Projeto de Machine Learning para classificação de tumores mamários como **benigno** ou **maligno**, utilizando técnicas de pré-processamento, modelagem, avaliação e geração de métricas visuais.

Dataset utilizado: Breast Cancer Wisconsin Diagnostic.

---

## 🎯 Objetivo

Construir um pipeline completo de Machine Learning contendo:

- Leitura e tratamento de dados
- Pré-processamento e normalização
- Treinamento de modelos
- Avaliação com métricas
- Geração de gráficos automáticos
- Comparação entre modelos
- Organização profissional de projeto

---

## 🗂️ Estrutura do Projeto

tech-challenge-ml/
│
├── data/
│ └── breast_cancer.csv
│
├── docs/
│ └── relatorio_tecnico.docx
│
├── outputs/
│ ├── graphs/
│ └── metrics/
│
├── src/
│ ├── preprocessing.py
│ ├── model.py
│ ├── metrics_plot.py
│ ├── metrics_saver.py
│ ├── model_comparison.py
│ └── test_model.py
│
└── README.md

---

## ⚙️ Tecnologias Utilizadas

- Python 3.11
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

---

## ▶️ Como executar o projeto

### 1) Criar ambiente virtual

```bash
python -m venv .venv
2) Ativar ambiente
.venv\Scripts\activate
3) Instalar dependências
pip install pandas scikit-learn matplotlib seaborn
4) Executar o pipeline completo
python src/test_model.py
📊 Resultados Gerados Automaticamente

Ao executar o projeto, são gerados:

📈 Matrizes de confusão

Salvas em:

outputs/graphs/
logistic_confusion_matrix.png
tree_confusion_matrix.png

📝 Métricas dos modelos

Salvas em:

outputs/metrics/
metrics.txt
model_comparison.csv

🤖 Modelos Utilizados
Modelo	Acurácia
Logistic Regression	97%
Decision Tree	94%

🧪 Métricas avaliadas
Accuracy
Precision
Recall
F1-Score
Confusion Matrix
Feature Importance (Decision Tree)


📄 Relatório Técnico

O relatório detalhado do projeto está disponível em:

docs/relatorio_tecnico.docx
👨‍💻 Autor

Leonardo Mendes de França
QA Automation | Python | Machine Learning | Data Analysis
```
