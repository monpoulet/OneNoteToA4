"""Interface web : dépôt d'un PDF canevas, journal, téléchargement du A4."""

from __future__ import annotations

import io
import os
from contextlib import redirect_stdout
from pathlib import Path

import streamlit as st

# Streamlit relance le script : un rendu série évite les processus enfants.
os.environ.setdefault("ONENOTE_SERIAL", "1")

from decoupe_canevas_a4 import DecoupeError, convert_pdf_bytes


class LiveLog(io.TextIOBase):
    """Affiche les messages du script dans la page, au fur et à mesure."""

    def __init__(self, placeholder) -> None:
        self.placeholder = placeholder
        self.parts: list[str] = []

    def write(self, text: str) -> int:
        if not text:
            return 0
        self.parts.append(text)
        shown = "".join(self.parts).replace("\r\n", "\n").replace("\r", "\n")
        self.placeholder.code(shown[-12000:] or " ", language="text")
        return len(text)

    def flush(self) -> None:
        return None

    def text(self) -> str:
        return "".join(self.parts).replace("\r\n", "\n").replace("\r", "\n")


st.set_page_config(page_title="OneNote vers A4", page_icon="📄", layout="centered")
st.title("OneNote vers A4")
st.write(
    "Déposez un PDF canevas OneNote, souvent une page très longue. "
    "L'outil le découpe en feuilles A4 horizontales, puis propose le fichier "
    "au téléchargement. Le PDF n'est pas conservé après le traitement. "
    "Pour mes futurs collègues TPTS de la Prépa 2027 et notre Super-Prof Y.  \n"
    "Cela prend quelques minutes. 1 fichier à la fois, s'il vous plaît.  \n"
    "Made with love, by Marc P."
)

uploaded = st.file_uploader("PDF canevas", type=["pdf"])
start = st.button("Découper", type="primary", disabled=uploaded is None)

if uploaded is None:
    st.session_state.pop("result", None)
    st.session_state.pop("result_name", None)
    st.session_state.pop("log", None)
    st.session_state.pop("error", None)

if start and uploaded is not None:
    log_box = st.empty()
    logger = LiveLog(log_box)
    pdf_bytes = uploaded.getvalue()
    title = Path(uploaded.name).stem or "canevas"
    st.session_state.pop("result", None)
    st.session_state.pop("result_name", None)
    st.session_state.pop("error", None)
    try:
        with st.spinner("Découpage en cours…"):
            with redirect_stdout(logger):
                result = convert_pdf_bytes(pdf_bytes, title=title)
    except DecoupeError as exc:
        st.session_state["error"] = str(exc)
        st.session_state["log"] = logger.text()
    except Exception as exc:
        st.session_state["error"] = f"Le découpage a échoué ({type(exc).__name__})."
        st.session_state["log"] = logger.text()
    else:
        st.session_state["result"] = result
        st.session_state["result_name"] = f"{title} - A4.pdf"
        st.session_state["log"] = logger.text()
        st.session_state.pop("error", None)
    log_box.empty()

if st.session_state.get("log"):
    st.code(st.session_state["log"], language="text")
if st.session_state.get("error"):
    st.error(st.session_state["error"])
if st.session_state.get("result"):
    st.success("Le PDF A4 est prêt.")
    st.download_button(
        "Télécharger le PDF A4",
        data=st.session_state["result"],
        file_name=st.session_state["result_name"],
        mime="application/pdf",
    )
