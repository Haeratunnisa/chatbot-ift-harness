import os
import streamlit as st
from harness_api import KardioCloudHarness

st.set_page_config(page_title="Cognitive Assistant Kardiovaskular")
st.title("Cognitive Assistant Kardiovaskular")
st.caption("Asisten cerdas berbasis Instruction Fine-Tuning & Agent Harness (RAG + Kalkulator Klinis)")

default_url = st.secrets.get("ENDPOINT_URL", os.environ.get("ENDPOINT_URL", ""))
default_token = st.secrets.get("HF_TOKEN", os.environ.get("HF_TOKEN", "free-tier"))

with st.sidebar:
    st.subheader("⚙️ Koneksi Backend LLM")
    endpoint_url = st.text_input(
        "Server API URL (TryCloudflare / Ollama)",
        value=default_url,
        placeholder="https://xxxx.trycloudflare.com",
    )

if not endpoint_url:
    st.info("Tempelkan URL API gratis dari Colab (atau http://localhost:11434 untuk Ollama) di sidebar kiri.")
    st.stop()

@st.cache_resource
def get_agent(url: str, token: str):
    return KardioCloudHarness(endpoint_url=url, hf_token=token, corpus_path="kardiovaskular.txt")

agent = get_agent(endpoint_url, default_token)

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
