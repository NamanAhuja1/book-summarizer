"""Streamlit interface for asking questions and summarizing PDF pages."""

import hashlib

import chromadb
import streamlit as st
from chromadb.config import Settings
from httpx import HTTPStatusError, RequestError, TimeoutException
from pypdf.errors import PdfReadError

from rag import (
    CHAT_MODEL,
    EMBEDDING_MODEL,
    answer_question,
    create_book_collection,
    index_book,
    read_pdf,
    summarize_pages,
)


def show_ollama_error(error):
    if isinstance(error, TimeoutException):
        st.error("The local model took too long. Try a shorter PDF or page range.")
    elif isinstance(error, HTTPStatusError) and error.response.status_code == 404:
        st.error(
            f"An Ollama model is missing. Run `ollama pull {EMBEDDING_MODEL}` "
            f"and `ollama pull {CHAT_MODEL}`, then try again."
        )
    elif isinstance(error, HTTPStatusError):
        st.error(f"Ollama could not run the model (HTTP {error.response.status_code}).")
        st.text(error.response.text)
    else:
        st.error("Could not reach Ollama. Start the Ollama desktop app and try again.")


def show_questions(book):
    with st.form("question_form"):
        question = st.text_input("Ask about the whole book", max_chars=2000)
        ask = st.form_submit_button("Ask")

    if ask and not question.strip():
        st.warning("Enter a question first.")

    if ask and question.strip():
        # Index on the first question so summary-only use needs no embeddings.
        try:
            if book["collection"] is None:
                book["chroma"] = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
                book["collection"] = create_book_collection(book["chroma"])
            if not book.get("index_ready"):
                with st.spinner("Indexing the PDF locally. This can take a moment…"):
                    index_book(book["collection"], book["pages"])
                book["index_ready"] = True
            with st.spinner("Finding passages and writing an answer…"):
                answer, passages = answer_question(book["collection"], question.strip())
            book["answer"] = (question.strip(), answer, passages)
        except (RequestError, HTTPStatusError) as error:
            show_ollama_error(error)
            if book["collection"] is not None and not book.get("index_ready"):
                indexed_count = book["collection"].count()
                if indexed_count:
                    st.caption(f"{indexed_count} passages indexed. Click Ask again to resume.")
        except ValueError as error:
            st.error(str(error))

    if book["answer"] is not None:
        last_question, answer, passages = book["answer"]
        st.subheader("Answer")
        st.text(last_question)
        st.markdown(answer)
        with st.expander("Retrieved passages"):
            for passage in passages:
                st.write(f"**PDF page {passage['page']}**")
                st.text(passage["text"])


def show_summaries(book):
    page_count = len(book["pages"])
    with st.form("summary_form"):
        first_column, last_column = st.columns(2)
        first_page = first_column.number_input(
            "First page", min_value=1, max_value=page_count, value=1, step=1,
            key=f"summary_first_{book['id']}",
        )
        last_page = last_column.number_input(
            "Last page", min_value=1, max_value=page_count, value=min(5, page_count), step=1,
            key=f"summary_last_{book['id']}",
        )
        summarize = st.form_submit_button("Generate summary")

    if summarize:
        try:
            with st.spinner("Summarizing the selected pages…"):
                summary = summarize_pages(book["pages"], first_page, last_page)
            book["summary"] = (first_page, last_page, summary)
        except (RequestError, HTTPStatusError) as error:
            show_ollama_error(error)
        except ValueError as error:
            st.error(str(error))

    if book["summary"] is not None:
        start, end, summary = book["summary"]
        page_label = f"PDF page {start}" if start == end else f"PDF pages {start}–{end}"
        st.subheader(f"Summary of {page_label}")
        st.markdown(summary)


def main():
    st.set_page_config(page_title="Book Summarizer", page_icon="📖")
    st.title("Book Summarizer")
    st.write("Ask questions about a book or summarize the pages you choose.")
    uploaded = st.file_uploader("Upload a text-based PDF", type=["pdf"])

    book = st.session_state.get("book")
    pdf_bytes = uploaded.getvalue() if uploaded else None
    book_id = hashlib.sha256(pdf_bytes).hexdigest() if pdf_bytes is not None else None

    if book is not None and (
        book["id"] != book_id or book.get("embedding_model") != EMBEDDING_MODEL
    ):
        if book["collection"] is not None:
            book["chroma"].delete_collection(book["collection"].name)
        del st.session_state["book"]
        book = None

    if uploaded is None:
        return

    if book is None:
        try:
            with st.spinner("Reading PDF pages…"):
                pages = read_pdf(pdf_bytes)
        except PdfReadError:
            st.error("The PDF could not be read. Try uploading a valid, unlocked copy.")
            return
        except ValueError as error:
            st.error(str(error))
            return

        book = {
            "id": book_id,
            "embedding_model": EMBEDDING_MODEL,
            "pages": pages,
            "chroma": None,
            "collection": None,
            "index_ready": False,
            "answer": None,
            "summary": None,
        }
        st.session_state["book"] = book

    text_pages = sum(bool(page) for page in book["pages"])
    st.caption(f"{uploaded.name} · {len(book['pages'])} PDF pages · {text_pages} pages with text")
    if text_pages < len(book["pages"]):
        st.caption("Pages without extractable text are skipped. Page numbers match PDF viewer positions.")

    qa_tab, summary_tab = st.tabs(["Ask a question", "Summarize pages"])
    with qa_tab:
        show_questions(book)
    with summary_tab:
        show_summaries(book)


if __name__ == "__main__":
    main()
