from dataclasses import asdict

import streamlit as st

from analyst.demo import QUESTIONS, run_demo

st.title("Нефтегазовый аналитик")
st.caption("Учебный режим. Источники и цены синтетические.")
question = st.selectbox("Демонстрационный запрос", QUESTIONS)
if st.button("Выполнить"):
    result = run_demo(question)
    st.write(result.message)
    for item in result.evidence:
        st.write(item.excerpt)
        st.caption(f"{item.kind} · {item.title} · {item.date} · {item.locator}")
    if result.forecast:
        st.json(asdict(result.forecast))
    st.caption("Инструменты: " + (", ".join(result.steps) or "не вызывались"))
