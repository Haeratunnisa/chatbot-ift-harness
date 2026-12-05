import os
import re
import json
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SYSTEM_PROMPT = (
    "Anda adalah asisten kognitif ahli kardiovaskular berbasis bukti medis.\n"
    "ATURAN:\n"
    "1. Jawab hanya pertanyaan yang berkaitan dengan jantung, pembuluh darah, atau kesehatan kardiovaskular.\n"
    "2. Jika pertanyaan di luar topik tersebut, jawab persis: "
    "'Maaf, saya hanya dapat menjawab pertanyaan seputar kesehatan kardiovaskular.'\n"
    "3. Jika pengguna menyertakan data numerik klinis (tekanan darah, denyut nadi, berat/tinggi badan, lingkar perut), "
    "panggil alat kalkulator menggunakan format: "
    "<tool_call>{\"name\": \"hitung_profil_kardiovaskular\", \"arguments\": {\"sbp\": ..., \"dbp\": ..., \"hr\": ..., \"bb\": ..., \"tb_cm\": ..., \"lingkar_perut\": ..., \"gender\": \"...\"}}</tool_call>.\n"
    "4. Gunakan referensi klinis dan hasil observasi alat secara akurat tanpa mengarang fakta medis."
)


def hitung_profil_kardiovaskular(
    sbp=None, dbp=None, hr=None, bb=None, tb_cm=None, lingkar_perut=None, gender="Laki-laki"
):
    out = []
    if sbp and dbp:
        status = (
            "Hipertensi (>=140/90)"
            if (sbp >= 140 or dbp >= 90)
            else ("Pra-hipertensi" if (sbp >= 120 or dbp >= 80) else "Normal")
        )
        out.append(f"TD {sbp}/{dbp} mmHg ({status})")
    if hr and sbp:
        rpp = (hr * sbp) / 1000.0
        out.append(f"RPP {rpp:.2f} ({'Tinggi >10' if rpp > 10 else 'Aman 7-10'})")
    if bb and tb_cm:
        imt = bb / ((tb_cm / 100.0) ** 2)
        kat = "Obesitas (>=25)" if imt >= 25 else ("Overweight (23-24.9)" if imt >= 23 else "Normal")
        out.append(f"IMT {imt:.1f} kg/m² ({kat})")
    if lingkar_perut:
        batas = 90 if str(gender).lower().startswith("l") else 80
        out.append(f"Lingkar Perut {lingkar_perut} cm ({'Obesitas Sentral' if lingkar_perut > batas else 'Normal'})")
    return " | ".join(out) if out else "Data klinis belum lengkap."


class KardioCloudHarness:
    def __init__(self, endpoint_url: str, hf_token: str, corpus_path: str = "kardiovaskular.txt"):
        self.endpoint_url = endpoint_url.rstrip("/")
        if not self.endpoint_url.endswith("/chat/completions"):
            self.endpoint_url += "/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {hf_token}",
            "Content-Type": "application/json",
        }
        words = re.sub(r"\s+", " ", open(corpus_path, encoding="utf-8").read()).split()
        self.chunks = [" ".join(words[i : i + 150]) for i in range(0, len(words), 125)]
        self.vec = TfidfVectorizer()
        self.tfidf = self.vec.fit_transform(self.chunks)

    def _has_clinical_vitals(self, query: str) -> bool:
        patterns = [
            r"\b\d{2,3}\s*/\s*\d{2,3}\b",
            r"\b(sbp|dbp|nadi|hr|bpm|bb|berat badan|tb|tinggi badan|lingkar perut)\b",
        ]
        q_low = query.lower()
        return any(re.search(p, q_low) for p in patterns)

    def _rag(self, query: str, k: int = 2) -> str:
        scores = cosine_similarity(self.vec.transform([query]), self.tfidf).flatten()
        idx = scores.argsort()[-k:][::-1]
        return "\n".join(self.chunks[i] for i in idx) if scores[idx[0]] >= 0.08 else ""

    def _call_remote_llm(self, messages: list[dict]) -> str:
        payload = {"messages": messages, "max_tokens": 512, "temperature": 0.1}
        resp = requests.post(self.endpoint_url, headers=self.headers, json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def ask(self, query: str) -> dict:
        rag_text = "" if self._has_clinical_vitals(query) else self._rag(query)

        user_msg = f"Konteks Topik: Konsultasi Kardiovaskular\nPertanyaan: {query}"
        if rag_text:
            user_msg += f"\n\n[Referensi RAG]:\n{rag_text}"

        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
        reply = self._call_remote_llm(msgs)
        calc_log = None

        match = re.search(r"<tool_call>(.*?)</tool_call>", reply, re.DOTALL)
        if match:
            try:
                args = json.loads(match.group(1)).get("arguments", {})
                calc_log = hitung_profil_kardiovaskular(**args)
                msgs += [
                    {"role": "assistant", "content": reply},
                    {
                        "role": "user",
                        "content": f"[Hasil Kalkulator]: {calc_log}\nSusun penjelasan akhir yang jelas tanpa tag <tool_call>.",
                    },
                ]
                reply = self._call_remote_llm(msgs)
            except Exception:
                reply = re.sub(r"<tool_call>.*?</tool_call>", "", reply, flags=re.DOTALL).strip()

        return {"answer": reply, "rag": rag_text, "calc": calc_log}