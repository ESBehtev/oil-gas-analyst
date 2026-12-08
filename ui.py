from dataclasses import asdict
import logging

import streamlit as st

from analyst.demo import QUESTIONS, run_demo

st.title("Нефтегазовый аналитик")
logging.getLogger("analyst.agent").setLevel(logging.INFO)
mode = st.radio("Режим", ("Демо", "Агент"), horizontal=True)
if mode == "Демо":
    st.caption("Синтетические источники и цены.")
    question = st.selectbox("Демонстрационный запрос", QUESTIONS)
else:
    question = st.text_area("Вопрос по нефтегазовому рынку", max_chars=2000)

if st.button("Выполнить"):
    try:
        if mode == "Агент":
            from analyst.agent import LiveReports, build_agent, configured_model, run_agent
            from analyst.web import EnergyWebSearch

            if "agent" not in st.session_state:
                model = configured_model()
                st.session_state.agent = build_agent(LiveReports(), model, web=EnergyWebSearch())
            result = run_agent(question, st.session_state.agent, channel="streamlit")
        else:
            result = run_demo(question)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    st.write(result.message)
    for index, item in enumerate(result.evidence, 1):
        st.caption(f"[{index}] {item.title} · {item.date} · {item.locator}")
        st.write(item.excerpt)
    if result.forecast:
        st.json(result.forecast if mode == "Агент" else asdict(result.forecast))
    st.caption("Инструменты: " + (", ".join(result.steps) or "не вызывались"))
    if mode == "Агент":
        st.caption("Ответ модели" if result.response_mode == "model" else "Ответ инструментов")
