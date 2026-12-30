# DocuQA

Local PDF question-answering CLI using PyMuPDF, `sentence-transformers` (`all-MiniLM-L6-v2`), NumPy cosine similarity, and a local Ollama LLM.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Make sure Ollama is running and the model is pulled:

```bash
ollama serve
ollama pull qwen2.5-coder:3b
```

## Usage

### 1. Index PDFs

Index a single PDF, multiple PDFs, or a directory of PDFs:

```bash
python indexer.py data/sample.pdf
python indexer.py data/ --index index --chunk-size 150 --overlap 30
```

### 2. Ask questions

Single question:

```bash
python qa.py "How long can I borrow a portable power meter?"
```

Interactive mode:

```bash
python qa.py
```

Common flags:
- `--index index` — path to the index directory
- `--llm-model qwen2.5-coder:3b` — Ollama model name
- `--top-k 3` — number of chunks to retrieve
- `--min-score 0.25` — minimum cosine similarity threshold
- `--no-sources` — hide source excerpts
- `--show-prompt` — print the grounded prompt sent to Ollama
