# Приложение для прогноза свойств композитов

Streamlit-приложение, реализующее **п. 3 аттестационного задания ВКР** —
выдаёт прогнозы по моделям, обученным на рабочей подвыборке каталога (n = 23).
Покрывает все три целевых показателя проекта.

## Что внутри

| Вкладка | Модель | Выход |
|---|---|---|
| 📊 Модуль и прочность (регрессия) | `modulus_catalog_linear.pkl`, `strength_catalog_linear.pkl` | Модуль упругости при растяжении, ГПа; Прочность при растяжении, МПа |
| 🧠 Соотношение матрица-наполнитель (нейросеть) | `nn_ratio_catalog.pkl` (sklearn Pipeline: StandardScaler → MLPRegressor) | Соотношение матрица-наполнитель |
| ℹ️ О приложении | — | Краткая справка и метрики |

Все ползунки настроены по диапазону «min/max каталога ± 10 %».
Дискретный признак «Угол нашивки, град» — radio с двумя значениями {0°, 90°}.

## Зависимости

Требуется **Python 3.10–3.12**. Зависимости фиксированы в `app/requirements.txt`:

```
streamlit>=1.30,<2
pandas>=2.0,<3
numpy>=1.24,<3
scikit-learn>=1.3,<2
joblib>=1.3,<2
```

## Запуск

### Вариант А — Python уже установлен

Из корня репозитория:

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

Откроется браузер на `http://localhost:8501`. Для остановки — Ctrl+C в терминале.

### Вариант Б — создать изолированное conda-окружение

```bash
conda create -n composite-app python=3.10 -y
conda activate composite-app
pip install -r app/requirements.txt
streamlit run app/app.py
```

### Вариант В — создать venv

```bash
python -m venv app_env
# Windows:
app_env\Scripts\activate
# macOS/Linux:
source app_env/bin/activate

pip install -r app/requirements.txt
streamlit run app/app.py
```

## Необходимые артефакты

Приложение читает файлы по путям относительно корня репозитория:

```
models/modulus_catalog_linear.pkl   # LinearRegression, модуль упругости
models/strength_catalog_linear.pkl  # LinearRegression, прочность при растяжении
models/catalog_scaler.pkl           # StandardScaler для регрессионных моделей (11 признаков)
models/nn_ratio_catalog.pkl         # sklearn Pipeline (StandardScaler → MLPRegressor)
models/metrics.json                 # метрики всех моделей
data/processed/merged_filtered.csv  # рабочая выборка n=23 (диапазоны ползунков)
```

Все артефакты генерируются запуском ноутбуков `notebooks/catalog.ipynb` и
`notebooks/2. Исследование выборки А_2.ipynb`.

## Замечания по точности прогноза

- **Регрессия (модуль, прочность).** LOO R² = 1.000 — линейные модели точно
  восстанавливают целевые благодаря блочной структуре справочных данных (4 уровня
  целевой переменной, расположенных блоками).
- **Нейросеть (соотношение).** LOO R² ≈ +0.177 (95% ДИ [−0.241, +0.408]):
  при n = 23 и слабой корреляции признаков с целью (|ρ| ≤ 0.51) модель даёт
  статистически неустойчивую оценку. Прогноз носит иллюстративный характер.

Полные метрики (включая сравнение с синтетической подвыборкой, n = 1000) — в `models/metrics.json`.
