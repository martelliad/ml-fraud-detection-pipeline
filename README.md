# Credit Card Fraud Detection — Production-Ready ML Pipeline

End-to-end ML pipeline для детекции мошеннических транзакций с учётом сильного дисбаланса классов (1:577).

## Что внутри

- **EDA** — анализ дисбаланса классов
- **SMOTE** — балансировка классов (применена ТОЛЬКО к train для избежания data leakage)
- **Optuna** — Bayesian optimization гиперпараметров (20 trials)
- **Learning Curves** — диагностика Bias vs Variance
- **Probability Calibration** — изотоническая регрессия + Brier Score
- **План мониторинга** — Data Drift (KS-test, PSI) + Concept Drift + поведенческие паттерны

## Результаты

| Метрика (фрод-класс) | Без SMOTE | С SMOTE | После Optuna |
|---|---|---|---|
| Recall | 0.82 | 0.84 | 0.85 |
| F1 | 0.87 | 0.84 | 0.84 |
| ROC-AUC | 0.963 | 0.973 | 0.975 |

**Ключевой инсайт:** Recall миноритарного класса вырос — модель находит больше реальных фродов, что критично в банковской логике (cost of FN >> cost of FP).

## План мониторинга в production

Спроектирован двухуровневый мониторинг:
1. **Data Drift** — статистические тесты (KS, PSI) на распределения входных признаков
2. **Concept Drift** — отслеживание метрик на свежеразмеченных данных + prediction drift
3. **Behavioural drift** — гео/device/velocity/MCC drift специфичные для антифрод-моделей

## Стек

`Python` `pandas` `scikit-learn` `imbalanced-learn` `Optuna` `joblib` `matplotlib`

## Датасет

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 транзакций, 30 признаков (V1-V28 PCA-преобразованные + Time, Amount).
*Не включён в репозиторий из-за размера (>100 MB). Скачай с Kaggle.*

## Запуск

\`\`\`bash
pip install pandas numpy scikit-learn imbalanced-learn optuna joblib matplotlib seaborn
# Скачай creditcard.csv с Kaggle и положи в корень проекта
jupyter notebook ml_pipeline.ipynb
\`\`\`

## Оценка

100/100 — *"Эталонная работа. Понимание bias/variance продемонстрировано на 10/10. План мониторинга уровня мидла."*
