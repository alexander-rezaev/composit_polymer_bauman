"""Streamlit-приложение для прогнозирования свойств композиционных материалов.

Артефакты, обученные на рабочей выборке каталога (n=23):
  - models/catalog_scaler.pkl + modulus_catalog_linear.pkl + strength_catalog_linear.pkl
  - models/nn_ratio_catalog.pkl (sklearn Pipeline: StandardScaler → MLPRegressor, 5 входов)

ВКР МГТУ им. Н.Э. Баумана, Центр НТИ «Цифровое материаловедение».
"""
import base64
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data' / 'processed'
MODELS_DIR = ROOT / 'models'

TARGET_MOD = 'Модуль упругости при растяжении, ГПа'
TARGET_STR = 'Прочность при растяжении, МПа'
TARGET_RATIO = 'Соотношение матрица-наполнитель'
ANGLE_COL = 'Угол нашивки, град'

# Топ-5 признаков для нейросети (по ранговой корреляции Спирмена с целевой),
# зафиксированы в ноутбуке «2. Исследование выборки А_2.ipynb», раздел 4.1.
NN_TOP_FEATURES = [
    'Количество отвердителя, м.%',
    'Содержание эпоксидных групп,%_2',
    'Прочность при растяжении, МПа',
    'Шаг нашивки',
    'Температура вспышки, С_2',
]


@st.cache_resource
def load_artifacts():
    """Однократно подгружаем модели, скейлер и метрики."""
    return {
        'scaler_reg': joblib.load(MODELS_DIR / 'catalog_scaler.pkl'),
        'model_mod': joblib.load(MODELS_DIR / 'modulus_catalog_linear.pkl'),
        'model_str': joblib.load(MODELS_DIR / 'strength_catalog_linear.pkl'),
        # Pipeline (StandardScaler → MLPRegressor) — скейлер встроен
        'nn_ratio': joblib.load(MODELS_DIR / 'nn_ratio_catalog.pkl'),
        'metrics': json.loads((MODELS_DIR / 'metrics.json').read_text(encoding='utf-8')),
    }


@st.cache_data
def load_catalog():
    return pd.read_csv(DATA_DIR / 'merged_filtered.csv', index_col='id')


@st.cache_data
def compute_importances(_features_reg: list[str], _features_nn: list[str]) -> dict[str, dict[str, float]]:
    """Относительная важность признаков для регрессии и нейросети.

    Регрессия: max(|coef_modulus|, |coef_strength|) в z-пространстве.
    Нейросеть: размах предсказания при пробеге признака min→max каталога,
               остальные зафиксированы на медиане. Pipeline масштабирует сам.
    """
    art_ = load_artifacts()
    df_ = load_catalog()

    # Важность для регрессионных моделей
    def _coef_weights(model):
        if hasattr(model, 'coef_'):
            return np.abs(np.asarray(model.coef_).ravel())
        if hasattr(model, 'feature_importances_'):
            return np.asarray(model.feature_importances_).ravel()
        return np.ones(len(_features_reg))

    w_mod = _coef_weights(art_['model_mod'])
    w_str = _coef_weights(art_['model_str'])
    w_mod = w_mod / w_mod.max() if w_mod.max() > 0 else w_mod
    w_str = w_str / w_str.max() if w_str.max() > 0 else w_str
    reg_imp = {f: float(max(w_mod[i], w_str[i])) for i, f in enumerate(_features_reg)}

    # Важность для нейросети — анализ чувствительности по 5 входным признакам
    medians = df_[_features_nn].median().values.astype(float)
    grid_n = 11
    nn_sens = np.zeros(len(_features_nn))
    for i, feat in enumerate(_features_nn):
        lo, hi = float(df_[feat].min()), float(df_[feat].max())
        if hi <= lo:
            continue
        grid = np.linspace(lo, hi, grid_n)
        block = np.tile(medians, (grid_n, 1))
        block[:, i] = grid
        # Pipeline содержит StandardScaler — передаём в исходном масштабе
        preds = art_['nn_ratio'].predict(block)
        nn_sens[i] = float(preds.max() - preds.min())

    if nn_sens.max() > 0:
        nn_sens = nn_sens / nn_sens.max()
    nn_imp = {f: float(nn_sens[i]) for i, f in enumerate(_features_nn)}

    return {'reg': reg_imp, 'nn': nn_imp}


def slider_bounds(series: pd.Series, pad: float = 0.10) -> tuple[float, float]:
    """min/max каталога ±10%, с отсечкой по нулю."""
    lo, hi = float(series.min()), float(series.max())
    span = hi - lo if hi > lo else max(abs(hi), 1.0)
    return max(0.0, lo - pad * span), hi + pad * span


def pick_step(lo: float, hi: float) -> float:
    """Шаг ползунка: ~1% диапазона, округлённый к удобной сетке."""
    span = hi - lo
    if span <= 0:
        return 1.0
    raw = span / 100.0
    mag = 10 ** np.floor(np.log10(raw))
    for k in (1, 2, 5, 10):
        if k * mag >= raw:
            return float(k * mag)
    return float(mag)


def number_slider(label: str, series: pd.Series, default: float | None = None,
                  key: str = '', help_text: str = '') -> float:
    lo, hi = slider_bounds(series)
    step = pick_step(lo, hi)
    if default is None:
        default = float(series.median())
    default = float(np.clip(default, lo, hi))
    lo_r = float(np.floor(lo / step) * step)
    hi_r = float(np.ceil(hi / step) * step)
    return st.slider(label, min_value=lo_r, max_value=hi_r, value=default,
                     step=step, key=key, help=help_text or None)


INSIG_THRESHOLD = 0.01


def render_inputs(df: pd.DataFrame, features: list[str], key_prefix: str,
                  fixed: dict[str, float] | None = None,
                  importances: dict[str, float] | None = None,
                  hide_insig: bool = False) -> dict[str, float]:
    """Сетка ползунков 2×N + radio для угла нашивки.

    fixed — признаки, скрытые от пользователя (подставляются автоматически).
    importances — {feature: 0..1} относительная важность; добавляется к лейблу.
    hide_insig — скрыть признаки с важностью < INSIG_THRESHOLD.
    """
    fixed = fixed or {}
    importances = importances or {}
    values: dict[str, float] = {}
    candidates = [f for f in features if f not in fixed and f != ANGLE_COL]

    visible, hidden = [], []
    for f in candidates:
        if hide_insig and importances.get(f, 1.0) < INSIG_THRESHOLD:
            hidden.append(f)
        else:
            visible.append(f)

    cols = st.columns(2)
    for i, feat in enumerate(visible):
        with cols[i % 2]:
            label = feat
            if feat in importances:
                imp = importances[feat]
                label += f' · важность {imp:.0%}' if imp >= INSIG_THRESHOLD else ' · не используется моделью'
            values[feat] = number_slider(label, df[feat], key=f'{key_prefix}_{feat}')

    for feat in hidden:
        values[feat] = float(df[feat].median())

    if ANGLE_COL in features and ANGLE_COL not in fixed:
        ang_imp = importances.get(ANGLE_COL)
        ang_label = ANGLE_COL
        if ang_imp is not None:
            ang_label += (f' · важность {ang_imp:.0%}' if ang_imp >= INSIG_THRESHOLD
                          else ' · не используется моделью')
        if hide_insig and ang_imp is not None and ang_imp < INSIG_THRESHOLD:
            values[ANGLE_COL] = float(df[ANGLE_COL].median())
        else:
            with cols[len(visible) % 2]:
                ang = st.radio(ang_label, options=[0, 90], horizontal=True,
                               key=f'{key_prefix}_angle',
                               help='Дискретный признак: одна из двух ориентаций нашивки')
                values[ANGLE_COL] = float(ang)

    if hidden:
        st.caption(f'Скрыто как незначимое (важность < {INSIG_THRESHOLD:.0%}): ' + ', '.join(hidden)
                   + '. Подставлены медианные значения каталога.')

    values.update(fixed)
    return values


def predict_regression(art: dict, inputs: dict[str, float], features: list[str]) -> tuple[float, float]:
    X = np.array([[inputs[f] for f in features]], dtype=float)
    Xs = art['scaler_reg'].transform(X)
    return float(art['model_mod'].predict(Xs)[0]), float(art['model_str'].predict(Xs)[0])


def predict_ratio(art: dict, inputs: dict[str, float], features: list[str]) -> float:
    """Предсказание через sklearn Pipeline (StandardScaler внутри)."""
    X = np.array([[inputs[f] for f in features]], dtype=float)
    return float(art['nn_ratio'].predict(X)[0])


def fmt_r2(metric: dict) -> str:
    r2, lo, hi = metric.get('R2'), metric.get('R2_lo'), metric.get('R2_hi')
    if r2 is None:
        return '—'
    if lo is None or hi is None:
        return f'R² = {r2:.3f}'
    return f'R² = {r2:.3f}  (95% CI [{lo:+.3f}, {hi:+.3f}])'


# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title='Прогноз свойств композитов', page_icon='🧪', layout='wide')

WALLPAPER = Path(__file__).resolve().parent / 'img' / 'wallpaper.jpg'
if WALLPAPER.exists():
    b64 = base64.b64encode(WALLPAPER.read_bytes()).decode('ascii')
    st.markdown(
        f'<img src="data:image/jpeg;base64,{b64}" '
        'style="width:100%;height:200px;object-fit:cover;display:block;border-radius:4px;" />',
        unsafe_allow_html=True,
    )

st.title('Прогнозирование свойств композиционных материалов')
st.caption('ВКР МГТУ им. Н.Э. Баумана · Центр НТИ «Цифровое материаловедение». '
           'Модели обучены на рабочей подвыборке каталога (n=23).')

art = load_artifacts()
df = load_catalog()

# Признаки регрессионных моделей: все столбцы, кроме двух регрессионных целей
FEATURES_REG = [c for c in df.columns if c not in [TARGET_MOD, TARGET_STR]]
# Признаки нейросети: 5 отобранных по Спирману (зафиксированы при обучении)
FEATURES_NN = NN_TOP_FEATURES

IMPORTANCES = compute_importances(FEATURES_REG, FEATURES_NN)

mod_metric = art['metrics'].get('modulus', {}).get('catalog', {}).get('Linear', {})
str_metric = art['metrics'].get('strength', {}).get('catalog', {}).get('Linear', {})
nn_metric = art['metrics'].get('nn_ratio', {}).get('catalog', {}).get('loo', {})

tab_reg, tab_nn, tab_about = st.tabs([
    '📊 Модуль и прочность (регрессия)',
    '🧠 Соотношение матрица-наполнитель (нейросеть)',
    'ℹ️ О приложении',
])

with tab_reg:
    st.subheader('Прогноз модуля упругости и прочности при растяжении')
    st.markdown(
        f'Входы — {len(FEATURES_REG)} свойств компонентов и режима укладки. '
        'Модели: **Linear** для обеих целевых, обучены на каталоге (n=23). '
        f'LOO-метрики: модуль — {fmt_r2(mod_metric)}; прочность — {fmt_r2(str_metric)}.'
    )
    st.caption('Рядом с каждым ползунком — относительная важность признака: модуль '
               'коэффициента линейной модели в z-пространстве (эффект 1σ-изменения на выход), '
               'нормирован к максимуму. Берётся максимум по двум целевым.')

    left, right = st.columns([3, 2], gap='large')
    with left:
        hide_insig_reg = st.checkbox(
            'Скрыть незначимые параметры',
            value=False, key='reg_hide_insig',
            help=f'Скроет ползунки признаков с важностью < {INSIG_THRESHOLD:.0%}. '
                 'Для них при прогнозе подставляется медиана каталога.',
        )
        inputs_reg = render_inputs(df, FEATURES_REG, key_prefix='reg',
                                   importances=IMPORTANCES['reg'],
                                   hide_insig=hide_insig_reg)

    with right:
        st.markdown('### Прогноз')
        try:
            pred_mod, pred_str = predict_regression(art, inputs_reg, FEATURES_REG)
            st.metric(TARGET_MOD, f'{pred_mod:.2f}')
            st.metric(TARGET_STR, f'{pred_str:.1f}')
        except Exception as e:
            st.error(f'Ошибка предсказания: {e}')

        with st.expander('Сводка введённых значений'):
            st.dataframe(
                pd.DataFrame({'Признак': FEATURES_REG,
                              'Значение': [inputs_reg[f] for f in FEATURES_REG]}),
                hide_index=True, use_container_width=True,
            )

with tab_nn:
    st.subheader('Рекомендация соотношения матрица-наполнитель')
    st.markdown(
        f'Модель: **MLPRegressor** (sklearn Pipeline: StandardScaler → MLP), '
        f'{len(FEATURES_NN)} входных признака (отобраны по ранговой корреляции Спирмена). '
        f'LOO-метрика на каталоге: {fmt_r2(nn_metric)}.'
    )
    st.caption(
        'Важность каждого признака — размах предсказания при пробеге признака '
        'от min до max каталога при остальных, зафиксированных на медиане, нормирован к максимуму.'
    )

    left, right = st.columns([3, 2], gap='large')
    with left:
        # TARGET_STR входит в NN_TOP_FEATURES, поэтому предлагаем автозаполнение
        autofill = st.checkbox(
            f'Подставить «{TARGET_STR}» из вкладки «Регрессия»',
            value=False,
            help='Возьмёт текущий прогноз прочности из регрессионной вкладки.',
        )
        hide_insig_nn = st.checkbox(
            'Скрыть незначимые параметры',
            value=False, key='nn_hide_insig',
            help=f'Скроет ползунки признаков с важностью < {INSIG_THRESHOLD:.0%}. '
                 'Для них при прогнозе подставляется медиана каталога.',
        )

        fixed: dict[str, float] = {}
        if autofill:
            try:
                _, pred_str_auto = predict_regression(art, inputs_reg, FEATURES_REG)
                fixed = {TARGET_STR: pred_str_auto}
                st.caption(f'Подставлено: прочность = {pred_str_auto:.1f} МПа')
            except Exception:
                pass

        inputs_nn = render_inputs(df, FEATURES_NN, key_prefix='nn', fixed=fixed,
                                  importances=IMPORTANCES['nn'],
                                  hide_insig=hide_insig_nn)

    with right:
        st.markdown('### Прогноз')
        try:
            pred_ratio = predict_ratio(art, inputs_nn, FEATURES_NN)
            st.metric(TARGET_RATIO, f'{pred_ratio:.3f}')
            st.caption(f'Диапазон в каталоге: '
                       f'{df[TARGET_RATIO].min():.3f} — {df[TARGET_RATIO].max():.3f}')
        except Exception as e:
            st.error(f'Ошибка предсказания: {e}')

        with st.expander('Сводка введённых значений'):
            st.dataframe(
                pd.DataFrame({'Признак': FEATURES_NN,
                              'Значение': [inputs_nn[f] for f in FEATURES_NN]}),
                hide_index=True, use_container_width=True,
            )

with tab_about:
    st.subheader('Артефакты')
    st.markdown(
        f'- `models/modulus_catalog_linear.pkl` — LinearRegression, {TARGET_MOD} (LOO R² = 1.000)\n'
        f'- `models/strength_catalog_linear.pkl` — LinearRegression, {TARGET_STR} (LOO R² = 1.000)\n'
        f'- `models/catalog_scaler.pkl` — StandardScaler для регрессионных моделей (11 признаков)\n'
        f'- `models/nn_ratio_catalog.pkl` — sklearn Pipeline (StandardScaler → MLPRegressor relu (5,)), '
        f'{TARGET_RATIO} (LOO R² ≈ 0.177)\n'
        f'- `data/processed/merged_filtered.csv` — рабочая подвыборка n=23 (диапазоны ползунков)\n\n'
        f'**Входные признаки нейросети ({len(FEATURES_NN)} шт., топ по Спирману):**\n'
        + '\n'.join(f'  - {f}' for f in FEATURES_NN)
    )
    st.subheader('Замечания по обобщающей способности')
    st.markdown(
        'Линейные модели на каталоге обучены до R² = 1.000 (LOO) благодаря блочной структуре '
        'справочных данных (4 уникальных уровня целевых, идущих блоками). '
        'Нейросеть для соотношения матрица-наполнитель даёт LOO R² ≈ 0.177 (95% CI [-0.241, +0.408]): '
        'слабая корреляция признаков с целью (|ρ| ≤ 0.51) при n=23 не позволяет '
        'построить статистически устойчивую нелинейную модель. '
        'Полные обоснования и сравнение с синтетической подвыборкой — в `models/metrics.json`.'
    )
