import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.base import is_classifier
from sklearn.inspection import permutation_importance

# ==========================================
# НАСТРОЙКИ (подставьте свои пути и имена)
# ==========================================
MODEL_PATH = "best_model.bin"        # путь к сохранённой модели
TRAIN_X_PATH = "X_train.csv"         # путь к тренировочным признакам (для обзора данных и важности признаков)
TRAIN_Y_PATH = "y_train.csv"         # путь к тренировочному таргету
CLASS_NAMES = {                      # словарь расшифровки классов (для классификации; если регрессия — оставьте {})
    0: "Вождение автомобиля",
    1: "Другой тип активности",
    2: "Спуск по лестнице",
    3: "Ходьба на свежем воздухе",
}
TARGET_NAME = "Профиль активности"   # название целевой переменной для отчётов
# ==========================================

st.set_page_config(page_title="ML Дашборд", layout="wide")

@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    X_tr = pd.read_csv(TRAIN_X_PATH)
    y_tr = pd.read_csv(TRAIN_Y_PATH).squeeze()
    return model, X_tr, y_tr

model, X_train, y_train = load_assets()
is_clf = is_classifier(model)

# Боковая панель навигации (2 страницы по заданию)
page = st.sidebar.radio(
    "Навигация по приложению",
    ["1. Прогнозирование по файлу", "2. О наборе данных и работе модели"]
)

# ---------------------------------------------------------
# СТРАНИЦА 1: Загрузка файла и формирование заключения
# ---------------------------------------------------------
if page == "1. Прогнозирование по файлу":
    st.title("Прогнозирование и формирование заключения")
    st.write("Загрузите CSV-файл с данными об объекте/человеке для получения прогноза.")

    uploaded_file = st.file_uploader("Выберите CSV-файл", type=["csv"])

    if uploaded_file is not None:
        df_input = pd.read_csv(uploaded_file)
        st.subheader("Загруженные данные")
        st.dataframe(df_input.head(10), use_container_width=True)

        # Оставляем только те колонки и в том порядке, на которых обучалась модель
        try:
            X_pred = df_input[X_train.columns]
        except KeyError as e:
            st.error(f"В загруженном файле не хватает нужных столбцов: {e}")
            st.stop()

        if st.button("Сформировать заключение", type="primary"):
            preds = model.predict(X_pred)
            result_df = df_input.copy()

            if is_clf:
                labels = [CLASS_NAMES.get(p, str(p)) for p in preds]
                result_df[f"Прогноз ({TARGET_NAME})"] = labels

                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(X_pred).max(axis=1)
                    result_df["Уверенность модели (%)"] = (probs * 100).round(1)

                st.success("Анализ завершён! Итоговое заключение сформировано.")
                st.subheader("Заключение по объектам")
                st.dataframe(result_df, use_container_width=True)

                # Сводная статистика по прогнозам
                st.subheader("Распределение спрогнозированных профилей")
                counts = pd.Series(labels).value_counts()
                st.bar_chart(counts)
            else:
                result_df[f"Прогноз ({TARGET_NAME})"] = preds.round(3)
                st.success("Расчёт завершён!")
                st.dataframe(result_df, use_container_width=True)

            # Кнопка скачивания готового отчёта
            csv_out = result_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Скачать заключение (CSV)",
                data=csv_out,
                file_name="prediction_report.csv",
                mime="text/csv"
            )

# ---------------------------------------------------------
# СТРАНИЦА 2: Информация о данных и механизме работы модели
# ---------------------------------------------------------
else:
    st.title("Информация об исходном наборе данных и модели")

    # Блок 1: Описание датасета
    st.header("1. Обзор обучающего набора данных")
    col1, col2, col3 = st.columns(3)
    col1.metric("Количество записей (строк)", X_train.shape[0])
    col2.metric("Количество признаков", X_train.shape[1])
    col3.metric("Тип задачи", "Классификация" if is_clf else "Регрессия")

    st.write("**Пример записей из обучающей выборки:**")
    st.dataframe(X_train.head(5), use_container_width=True)

    st.write("**Распределение целевой переменной в обучающей выборке:**")
    fig1, ax1 = plt.subplots(figsize=(7, 3.5))
    if is_clf:
        y_named = y_train.map(lambda x: CLASS_NAMES.get(x, str(x)))
        sns.countplot(x=y_named, ax=ax1, palette="viridis")
        ax1.set_xlabel("")
        ax1.set_ylabel("Количество")
    else:
        sns.histplot(y_train, kde=True, ax=ax1, color="steelblue")
    st.pyplot(fig1)

    # Блок 2: Механизм работы модели и важность признаков
    st.header("2. Механизм работы выбранной модели")
    st.info(
        f"**Алгоритм:** `{type(model).__name__}`\n\n"
        f"**Параметры модели:** `{model.get_params()}`"
    )
    st.write(
        "Модель строит ансамбль решающих деревьев (градиентный бустинг / случайный лес), "
        "анализируя нелинейные взаимосвязи между пространственными координатами и антропометрией человека. "
        "Ниже показан вклад каждого признака в итоговое решение модели (Permutation Importance):"
    )

    with st.spinner("Расчёт важности признаков..."):
        perm = permutation_importance(model, X_train.iloc[:500], y_train.iloc[:500], n_repeats=5, random_state=42, n_jobs=-1)
        imp_df = pd.DataFrame({
            "Признак": X_train.columns,
            "Важность": perm.importances_mean
        }).sort_values("Важность", ascending=False).head(15)

        fig2, ax2 = plt.subplots(figsize=(8, 4.5))
        sns.barplot(data=imp_df, x="Важность", y="Признак", ax=ax2, palette="Blues_r")
        ax2.set_title("Топ-15 наиболее значимых признаков для модели")
        st.pyplot(fig2)
