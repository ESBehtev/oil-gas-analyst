import logging
from dataclasses import asdict, is_dataclass

import streamlit as st

from analyst.demo import QUESTIONS, run_demo

@st.cache_resource
def shared_reports():
    # Только индекс и веса общие. Граф и диалог остаются в текущей сессии.
    from analyst.retrieval import LiveReports
    return LiveReports()


st.set_page_config(page_title="Нефтегазовый аналитик", page_icon="📊", layout="centered")
logging.getLogger("analyst.agent").setLevel(logging.INFO)

st.title("Нефтегазовый аналитик")
st.caption("Отраслевые отчёты, актуальные данные и расчёт прогноза Brent")

with st.sidebar:
    st.header("Настройки")
    mode = st.radio("Режим работы", ("Агент", "Демо"))
    if mode == "Демо":
        st.info("Демо использует учебные данные и не обращается к рынку.")
    else:
        st.caption("Для поиска по отчётам сначала загрузите корпус и постройте индекс.")
    st.divider()
    st.caption("Источники и дата наблюдения важны: прогноз носит оценочный характер.")

if mode == "Демо":
    question = st.selectbox("Выберите пример", QUESTIONS)
else:
    question = st.text_area(
        "Ваш вопрос", height=120, max_chars=2000,
        placeholder="Например: что говорится о спросе на нефть в последнем отчёте EIA?",
    )
    st.caption("Можно спросить об отчётах, новостях, понятиях отрасли или прогнозе Brent.")

if st.button("Получить ответ", type="primary", use_container_width=True):
    if not question.strip():
        st.warning("Введите вопрос.")
        st.stop()
    try:
        with st.spinner("Ищу данные и готовлю ответ…"):
            if mode == "Агент":
                from analyst.agent import build_agent, configured_model, run_agent
                from analyst.web import EnergyWebSearch

                if "agent" not in st.session_state:
                    model = configured_model()
                    st.session_state.agent = build_agent(shared_reports(), model, web=EnergyWebSearch())
                result = run_agent(question, st.session_state.agent, channel="streamlit")
            else:
                result = run_demo(question)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    except Exception as error:
        logging.getLogger(__name__).warning("Agent request failed (%s)", type(error).__name__)
        st.error("Не удалось получить ответ. Проверьте доступность сервисов и повторите запрос.")
        st.stop()

    st.subheader("Ответ")
    st.write(result.message)
    if result.forecast:
        forecast = asdict(result.forecast) if is_dataclass(result.forecast) else result.forecast
        points = forecast.get("points")
        st.subheader("Расчёт прогноза")
        if points:
            st.table([{"Месяц": p["month"][:7], "Оценка": p["value"],
                       "Нижняя граница": p["lower"], "Верхняя граница": p["upper"],
                       "Метод": p["method"]} for p in points])
            st.caption(f"{forecast.get('benchmark', 'Brent')} · {forecast.get('unit', 'USD/bbl')} · данные до {forecast.get('as_of', '—')} · исторический интервал 90%")
            if forecast.get("source"):
                st.caption(f"Источник данных: {forecast['source']}")
        else:
            st.write(f"{forecast['benchmark']}: {forecast['estimate']} {forecast['unit']} "
                     f"(интервал {forecast['lower']}–{forecast['upper']}, {forecast['method']}).")
    if result.evidence:
        st.subheader("Источники")
        for index, item in enumerate(result.evidence, 1):
            kind = "Отчёт" if item.kind == "report" else "Веб"
            with st.expander(f"[{index}] {kind} · {item.title} · {item.date}"):
                st.write(item.locator)
                st.write(item.excerpt)
    with st.expander("Как подготовлен ответ"):
        st.write("Шаги: " + (", ".join(result.steps) or "без вызова инструментов"))
        if mode == "Агент":
            st.write("Ответ модели" if result.response_mode == "model" else "Ответ инструментов")
