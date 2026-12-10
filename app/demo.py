import os

import httpx
import pandas as pd
import streamlit as st

from app.csv_tools import make_results, read_reviews
from src.settings import MAX_BATCH, MAX_TEXT

API_URL = os.environ.get("SENTIMENT_API_URL", "http://127.0.0.1:8000").rstrip("/")
DISPLAY = {"NEGATIVE": "Olumsuz", "NEUTRAL": "Nötr", "POSITIVE": "Olumlu"}
COLORS = {"NEGATIVE": "#A73943", "NEUTRAL": "#4F596F", "POSITIVE": "#0C705C"}
EXAMPLES = {
    "Olumlu örnek": "Ürün beklediğimden daha kaliteli, kargo da çok hızlı geldi.",
    "Nötr örnek": "Ürün iş görüyor ama malzeme daha sağlam olabilirdi.",
    "Olumsuz örnek": "Kutu ezilmişti ve ürün ilk kullanımda bozuldu.",
}

INTRO = """
<style>
    .block-container {max-width: 1130px; padding-top: 3.1rem; padding-bottom: 3rem;}
    .intro {background: #15372f; color: #eff9f2; padding: clamp(1.4rem,4vw,2.7rem);
            border-radius: 1rem; margin-bottom: 1.4rem;}
    .intro h1 {color: inherit; padding: 0; font-size: clamp(1.85rem,5vw,3.6rem);
               margin-bottom: .45rem; letter-spacing: -.045em; line-height: 1.06;}
    .intro p {color: #c3ddcf; max-width: 34rem; margin: 0; font-size: 1.05rem;}
    .sentiment-label {font-size: 1.65rem; line-height: 1.2; font-weight: 750;}
    .sentiment-label span {font-variant-numeric: tabular-nums; margin-left: .35rem;}
    div[data-testid="stTabs"] button[role="tab"] p {font-weight: 650;}
    @media (max-width: 640px) {
        .block-container {padding-left: 1rem; padding-right: 1rem; padding-top: 2.6rem;}
        .intro {margin-bottom: .8rem;}
    }
</style>
<div class="intro">
<h1>Türkçe Duygu Analizi</h1>
<p>Bir ürün yorumu gir, duygu sınıfını ve modelin üç sınıfa verdiği puanları gör.</p>
</div>
"""


def call_api(path, payload=None):
    try:
        with httpx.Client(base_url=API_URL, timeout=60) as client:
            response = client.get(path) if payload is None else client.post(path, json=payload)
            response.raise_for_status()
            return response.json()
    except httpx.HTTPStatusError as error:
        messages = {422: "Metin sınırlarını kontrol et.", 503: "Seçtiğin model bu oturumda kullanılamıyor."}
        raise ValueError(messages.get(error.response.status_code, "API isteği tamamlanamadı.")) from error
    except httpx.RequestError as error:
        raise ValueError("API'ye erişilemiyor. Servisin açık olduğunu kontrol et.") from error


def use_example(text):
    st.session_state.review = text


def result_panel(result):
    st.markdown(
        f'<p class="sentiment-label" style="color:{COLORS[result["label"]]}">'
        f'{DISPLAY[result["label"]]} <span>{result["confidence"]:.1%}</span></p>',
        unsafe_allow_html=True,
    )
    for label in ("POSITIVE", "NEUTRAL", "NEGATIVE"):
        score = result["scores"][label]
        st.progress(score, text=f"{DISPLAY[label]} · {score:.1%}")
    st.caption(f'Model sürümü · {result["model_version"]}')


def render(call=call_api):
    st.set_page_config(page_title="Türkçe Duygu Analizi", page_icon="◉", layout="wide")
    st.markdown(INTRO, unsafe_allow_html=True)
    if "review" not in st.session_state:
        st.session_state.review = ""

    single, batch, comparison = st.tabs(["Metin analizi", "CSV analizi", "Model karşılaştırma"])
    with single:
        left, right = st.columns([1.5, 1], gap="medium")
        with left, st.container(border=True):
            st.subheader("Yorum")
            text = st.text_area("Analiz edilecek yorum", key="review", max_chars=MAX_TEXT, height=145,
                                placeholder="Örnek: Ürün beklediğimden çok daha kaliteli.")
            st.caption("Hazır yorum dene")
            for (label, example), column in zip(EXAMPLES.items(), st.columns(3), strict=True):
                column.button(label, on_click=use_example, args=(example,), width="stretch")
            if st.button("Analiz et", type="primary", disabled=not text.strip()):
                try:
                    with st.spinner("Yorum analiz ediliyor…"):
                        st.session_state.single_result = (text, call("/predict", {"text": text}))
                except ValueError as error:
                    st.session_state.pop("single_result", None)
                    st.error(str(error))
        with right, st.container(border=True):
            st.subheader("Analiz sonucu")
            stored_text, prediction = st.session_state.get("single_result", (None, None))
            if stored_text == text and prediction is not None:
                result_panel(prediction)
            else:
                st.caption("Bir yorumu analiz ettiğinde sınıf puanları burada görünür.")
    with batch:
        st.subheader("CSV ile toplu analiz")
        st.write("`text` sütunu içeren UTF-8 CSV yükle. Bir dosyada en fazla 500 yorum analiz edilir.")
        upload = st.file_uploader("Yorum dosyası", type=["csv"], accept_multiple_files=False)
        st.download_button("Örnek CSV indir", "text\nÜrün sorunsuz geldi.\n", "ornek-yorumlar.csv",
                           mime="text/csv")
        if upload is not None:
            payload = upload.getvalue()
            if st.button("Dosyayı analiz et", type="primary"):
                st.session_state.pop("csv_result", None)
                try:
                    texts = read_reviews(payload)
                    with st.spinner("Yorumlar analiz ediliyor…"):
                        predictions = [
                            result
                            for offset in range(0, len(texts), MAX_BATCH)
                            for result in call("/predict/batch", {"texts": texts[offset:offset + MAX_BATCH]})["results"]
                        ]
                    st.session_state.csv_result = (payload, texts, predictions)
                except ValueError as error:
                    st.error(str(error))
            previous = st.session_state.get("csv_result")
            if previous is not None and previous[0] == payload:
                _, texts, predictions = previous
                st.success(f"{len(predictions)} yorum analiz edildi.")
                st.dataframe(pd.DataFrame([
                    {"Yorum": text, "Duygu": DISPLAY[item["label"]], "Model puanı": f'{item["confidence"]:.1%}'}
                    for text, item in zip(texts, predictions, strict=True)
                ]), hide_index=True, width="stretch")
                st.download_button("Sonuçları indir", make_results(texts, predictions), "duygu-sonuclari.csv",
                                   mime="text/csv", on_click="ignore")
    with comparison:
        st.subheader("Aynı yorum, farklı modeller")
        compare_text = st.text_area("Karşılaştırılacak yorum", key="compare_review", max_chars=MAX_TEXT,
                                    placeholder="Örnek: Kötü değil ama fiyatı yüksek.")
        if st.button("Modelleri karşılaştır", type="primary", disabled=not compare_text.strip()):
            try:
                with st.spinner("Modeller yorum üzerinde çalışıyor…"):
                    available = {model["id"]: model["name"] for model in call("/model-info")["models"]}
                    if len(available) < 2:
                        raise ValueError("Karşılaştırma için en az iki model yükle.")
                    predictions = [
                        (title, call("/predict", {"text": compare_text, "model": name}))
                        for name, title in available.items()
                    ]
                    st.session_state.comparison = (compare_text, predictions)
            except ValueError as error:
                st.session_state.pop("comparison", None)
                st.error(str(error))
        saved = st.session_state.get("comparison")
        if saved is not None and saved[0] == compare_text:
            for (name, result), column in zip(saved[1], st.columns(len(saved[1])), strict=True):
                with column, st.container(border=True):
                    st.markdown(f"**{name}**")
                    result_panel(result)
    st.caption("Model puanları tahmindir. İroni, karışık yorumlar ve farklı metin türlerinde hata yapabilir.")


if __name__ == "__main__":
    render()
