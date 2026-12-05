import os
import streamlit as st
from harness_api import KardioCloudHarness

st.set_page_config(page_title="Cognitive Assistant Kardiovaskular", page_icon="❤️")
st.title("❤️ Cognitive Assistant Kardiovaskular")
st.caption("Asisten cerdas berbasis Instruction Fine-Tuning & Agent Harness (RAG + Kalkulator Klinis)")

@st.cache_resource
def init_agent():
    endpoint_url = st.secrets.get("ENDPOINT_URL", os.environ.get("ENDPOINT_URL", ""))
    hf_token = st.secrets.get("HF_TOKEN", os.environ.get("HF_TOKEN", ""))
    if not endpoint_url or not hf_token:
        st.error("Konfigurasi ENDPOINT_URL dan HF_TOKEN belum diatur pada Streamlit Secrets.")
        st.stop()
    return KardioCloudHarness(endpoint_url=endpoint_url, hf_token=hf_token, corpus_path="kardiovaskular.txt")

agent = init_agent()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

query = st.chat_input("Tanyakan keluhan, risiko jantung, atau masukkan data TD/nadi/BB/TB...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    st.chat_message("user").write(query)

    with st.spinner("Menganalisis..."):
        res = agent.ask(query)

    st.session_state.messages.append({"role": "assistant", "content": res["answer"]})
    st.chat_message("assistant").write(res["answer"])

    if res["calc"] or res["rag"]:
        with st.expander("🔍 Audit Trail Harness (RAG & Kalkulator)"):
            if res["calc"]:
                st.info(f"**Kalkulasi Klinis:** {res['calc']}")
            if res["rag"]:
                st.caption(f"**Sumber RAG:** {res['rag']}")