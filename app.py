import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from sklearn.metrics import precision_score, recall_score, f1_score

# streamlit run app.py

# Настройка страницы
st.set_page_config(
    page_title="Антифрод-мониторинг | Поиск аномалий",
    page_icon="🛡",
    layout="wide"
)


# Загрузка обученной модели и скейлера
@st.cache_resource
def load_artifacts():
    return joblib.load('models/antifraud_if.joblib')


try:
    artifacts = load_artifacts()
    model = artifacts['model']
    scaler = artifacts['scaler']
    feature_cols = artifacts['features']
    default_threshold = artifacts['default_threshold']
except Exception as e:
    st.error(f"Не удалось загрузить модель из models/antifraud_if.joblib. Ошибка: {e}")
    st.stop()


# Функция базовых правил (Baseline) для сравнения
def baseline_rules(df):
    rule_high_amt = df['amt'] > 250
    rule_night_amt = (df['hour'].between(0, 4)) & (df['amt'] > 100)
    rule_fast_repeat = df['sec_since_last_tx'] < 60
    return (rule_high_amt | rule_night_amt | rule_fast_repeat).astype(int)


# Функция генерации объяснения причин срабатывания для аналитика
def explain_transaction(row):
    reasons = []
    if row['amt_ratio'] > 3.0:
        reasons.append(f"Сумма ({row['amt']:.1f}$) в {row['amt_ratio']:.1f}x выше среднего чека клиента")
    elif row['amt'] > 250:
        reasons.append(f"Крупная сумма операции ({row['amt']:.1f}$)")

    if row['hour'] >= 22 or row['hour'] <= 4:
        reasons.append(f"Нетипичное время операции ({int(row['hour'])}:00)")

    if row['sec_since_last_tx'] < 300:
        reasons.append(f"Быстрая повторная операция (через {int(row['sec_since_last_tx'])} сек.)")

    risk_cats = {'shopping_net': 'Онлайн-покупки', 'misc_net': 'Онлайн-сервисы', 'grocery_pos': 'Супермаркеты (POS)'}
    if row.get('category') in risk_cats:
        reasons.append(f"Категория повышенного риска: {risk_cats[row['category']]}")

    if not reasons:
        reasons.append("Комбинированное статистическое отклонение по совокупности признаков")
    return " • ".join(reasons)


# --- БОКОВАЯ ПАНЕЛЬ ---
st.sidebar.header("Панель управления")

uploaded_file = st.sidebar.file_uploader("Загрузить выгрузку транзакций (CSV)", type=["csv"])
use_demo = st.sidebar.checkbox("Использовать демо-набор (demo_sample.csv)", value=True)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
elif use_demo:
    df = pd.read_csv('data/demo_sample.csv')
else:
    st.info("Загрузите CSV-файл или включите демо-набор в боковой панели.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.subheader("Настройка чувствительности модели")
threshold = st.sidebar.slider(
    "Порог Anomaly Score",
    min_value=0.35,
    max_value=0.75,
    value=float(round(default_threshold, 3)),
    step=0.005,
    help="Чем ниже порог, тем больше операций помечается как аномалии (выше Recall, ниже Precision)."
)

# --- РАСЧЁТ ПРЕДСКАЗАНИЙ ---
X_scaled = scaler.transform(df[feature_cols])
df['anomaly_score'] = -model.score_samples(X_scaled)
df['is_anomaly_ml'] = (df['anomaly_score'] > threshold).astype(int)
df['is_anomaly_base'] = baseline_rules(df)

# --- ГЛАВНЫЙ ЭКРАН ---
st.title("Интеллектуальная система банковского антифрод-мониторинга")
st.markdown("Выявление подозрительных карточных транзакций на основе алгоритма поиска аномалий **Isolation Forest**.")
st.markdown("*Работу подготовили: Попова Анна, Гасанова Фируза*")


# Блок 1: KPI-карточки
total_tx = len(df)
ml_anomalies = int(df['is_anomaly_ml'].sum())
base_anomalies = int(df['is_anomaly_base'].sum())
risk_amount = df[df['is_anomaly_ml'] == 1]['amt'].sum()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Всего транзакций в пакете", f"{total_tx}")
col2.metric("Аномалий (Isolation Forest)", f"{ml_anomalies}", f"{ml_anomalies - base_anomalies} к Baseline",
            delta_color="inverse")
col3.metric("Сумма под риском (ML)", f"${risk_amount:,.2f}")
col4.metric("Срабатываний Baseline (Правила)", f"{base_anomalies}")

# Если в загруженном файле есть истинная разметка is_fraud — показываем сравнение метрик!
if 'is_fraud' in df.columns:
    st.markdown("### Сравнение качества на загруженной выборке (ML vs Baseline)")
    m_col1, m_col2, m_col3 = st.columns(3)

    p_ml, p_base = precision_score(df['is_fraud'], df['is_anomaly_ml'], zero_division=0), precision_score(
        df['is_fraud'], df['is_anomaly_base'], zero_division=0)
    r_ml, r_base = recall_score(df['is_fraud'], df['is_anomaly_ml'], zero_division=0), recall_score(df['is_fraud'], df[
        'is_anomaly_base'], zero_division=0)
    f1_ml, f1_base = f1_score(df['is_fraud'], df['is_anomaly_ml'], zero_division=0), f1_score(df['is_fraud'],
                                                                                              df['is_anomaly_base'],
                                                                                              zero_division=0)

    m_col1.metric("Precision (Точность ML)", f"{p_ml:.2%}", f"{(p_ml - p_base):+.2%} к Baseline")
    m_col2.metric("Recall (Полнота ML)", f"{r_ml:.2%}", f"{(r_ml - r_base):+.2%} к Baseline")
    m_col3.metric("F1-score (Баланс ML)", f"{f1_ml:.3f}", f"{(f1_ml - f1_base):+.3f} к Baseline")

st.markdown("---")

# Блок 2: Визуализация аномалий
st.subheader("Карта аномалий: Сумма операции vs Время суток")
df['Статус'] = np.where(df['is_anomaly_ml'] == 1, 'Аномалия (Риск)', 'Норма')

fig = px.scatter(
    df,
    x='hour',
    y='amt',
    color='Статус',
    color_discrete_map={'Норма': '#3b82f6', 'Аномалия (Риск)': '#ef4444'},
    hover_data=['category', 'amt_ratio', 'anomaly_score'],
    labels={'hour': 'Час суток (0–23)', 'amt': 'Сумма транзакции ($)'},
    opacity=0.75
)
fig.update_layout(height=400)
st.plotly_chart(fig, use_container_width=True)

# Блок 3: Рабочая очередь аналитика и объяснение причин
st.subheader("Очередь подозрительных транзакций на проверку")
suspects = df[df['is_anomaly_ml'] == 1].sort_values(by='anomaly_score', ascending=False).copy()

if len(suspects) == 0:
    st.success("При текущем пороге подозрительных транзакций не обнаружено.")
else:
    suspects['Причины срабатывания'] = suspects.apply(explain_transaction, axis=1)
    display_cols = ['amt', 'amt_ratio', 'hour', 'category', 'sec_since_last_tx', 'anomaly_score',
                    'Причины срабатывания']
    if 'is_fraud' in suspects.columns:
        display_cols.insert(0, 'is_fraud')

    st.dataframe(
        suspects[display_cols].style.format({
            'amt': '${:.2f}',
            'amt_ratio': '{:.2f}x',
            'anomaly_score': '{:.4f}',
            'sec_since_last_tx': '{:.0f} сек.'
        }),
        use_container_width=True
    )
