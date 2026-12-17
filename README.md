# Book Summarizer

A local Streamlit app for text-based PDFs. Ask questions about the whole book with page citations, or summarize a page range you choose. The PDF and model requests stay on the computer running the app.

| Job | Tool |
| --- | --- |
| Read PDF text and page numbers | pypdf |
| Turn chunks and questions into vectors | EmbeddingGemma through Ollama |
| Store and search vectors | ChromaDB |
| Write answers and summaries | Qwen3 4B through Ollama |
| Display the app | Streamlit |

## Run on Windows

1. Install [Ollama for Windows](https://ollama.com/download/windows) and open it. Open a new terminal so the `ollama` command is available.
2. Download the models once. The default downloads total about 3.1 GB in addition to Ollama itself.

   ```bat
   ollama pull embeddinggemma
   ollama pull qwen3:4b
   ```

3. Open Command Prompt in the project folder. If your existing virtual environment is active, skip the first two commands. Otherwise, use Python 3.12 to create it.

   ```bat
   py -3.12 -m venv .venv
   .venv\Scripts\activate.bat
   python -m pip install -r requirements.txt
   python -m streamlit run app.py
   ```

On macOS or Linux, install Ollama for your platform, pull the same models, and activate a new environment with `source .venv/bin/activate` after running `python3 -m venv .venv`. Run `ollama serve` if Ollama is installed as a CLI and its server is stopped.

The app connects to Ollama on `127.0.0.1:11434`. The previous OpenAI `.env` file is unnecessary for this version. Once the models and packages are downloaded, PDF processing works offline. On a laptop without a suitable GPU, model responses may be slower. If Qwen3 4B is too slow or uses too much memory, try `ollama pull qwen3:1.7b` and change `CHAT_MODEL` at the top of `rag.py` to `"qwen3:1.7b"`.

## How the code works

- `app.py` handles PDF uploads, the question and summary tabs, and the current PDF's state.
- `rag.py` extracts text, creates embeddings, searches ChromaDB, and calls the local text model.

**Q&A.** The first question splits the whole PDF into overlapping passages and indexes them in batches using EmbeddingGemma. ChromaDB stores each vector with its passage and PDF page number. When you ask a question, ChromaDB returns up to six similar passages and Qwen uses them to answer. Open **Retrieved passages** to check the citations. The in-memory index is reused while the same PDF is open. If indexing is interrupted, click **Ask** again to resume from the saved batches.

**Summaries.** The app sends short page ranges directly to Qwen. For long ranges, it summarizes consecutive sections and combines the results. This works without building an index.

Page numbers start at 1 and match the PDF viewer, including any cover pages. Scanned PDFs need an OCR text layer before the app can read them.
