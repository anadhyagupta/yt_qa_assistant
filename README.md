# YouTube Q&A Assistant

Paste a YouTube URL, ask a question, get **evidence-based** answers with clickable timestamps.
Transcript first (captions), optional local Whisper fallback, hybrid retrieval (BM25 + Sentence
Transformers/FAISS + RRF), retrieval-only mode, optional Ollama RAG. No paid APIs, no GPU needed.

## Folder structure
```
yt_qa_assistant/
  app.py                      Streamlit UI
  requirements.txt  pytest.ini  .gitignore
  yt_qa/                      UI-independent core (reusable by a future Chrome-extension backend)
    config.py utils.py transcript.py chunking.py retrieval.py
    answering.py ollama_client.py pipeline.py metrics.py
  data/sample_transcripts/    gardening.json, python_basics.json, gardening_hindi.json  (SAMPLE, hand-written)
  data/eval/                  sample_eval_dataset.json, sample_eval_dataset_hindi.json  (SAMPLE, labelled as such)
  scripts/evaluate.py         BM25 vs semantic vs hybrid-RRF evaluation, CSV/JSON export
  tests/                      pytest suite
  results/                    evaluation output goes here
```

## Setup (Windows PowerShell, VS Code terminal)
Use Python 3.10-3.12 (check: `py --list`). 
```powershell
cd path\to\yt_qa_assistant
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If activation is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` then activate again.
In VS Code: Ctrl+Shift+P -> "Python: Select Interpreter" -> choose `.venv`.

## Run
```powershell
streamlit run app.py
```
Try it offline first: choose **Bundled sample transcript**, click **Load sample**, ask
"How often should I water the plants?" and then "How much does a greenhouse cost?" (should refuse).

## Caption language and Hindi videos
* **English first.** `en`, `en-US`, `en-GB`, `en-IN`... are all treated as English; manual captions are
  preferred over auto-generated ones. If no English captions exist, another track is used and the app
  says so (language name, code, manual/auto-generated).
* **English questions on Hindi transcripts** need a multilingual embedding model. The sidebar's
  *Embedding model* setting defaults to **Auto**: the English model (`all-MiniLM-L6-v2`, ~90 MB) for English
  transcripts, `paraphrase-multilingual-MiniLM-L12-v2` (~0.5 GB, one-time download) for everything else.
  You can force **Multilingual** for any video (e.g. Hindi questions on an English video).
* **BM25 cannot match across languages** (no shared words); in that case hybrid search effectively relies on
  the semantic side, and the app warns you. Hindi questions on Hindi transcripts also work with BM25.
* The evidence gate's *Minimum semantic similarity* (sidebar > Advanced) is an **untuned** default. Cross-language
  scores differ from same-language ones, so check it on your own videos and adjust.
* Optional: pre-download the multilingual model so the first question isn't slow:
  `python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"`

## Tests and evaluation
```powershell
python -m pytest -q
python scripts/evaluate.py --embedder hashing      # offline smoke test (NOT semantic)
python scripts/evaluate.py                         # real English model, needs one-time model download
python scripts/evaluate.py --embedding-model multilingual --dataset data\eval\sample_eval_dataset_hindi.json
python scripts/evaluate.py --dataset data\eval\my_dataset.json --k 1 3 5 10
```
Results are written to `results\` as `*_summary.csv`, `*_per_question.csv`, and `*.json`.
Metrics are defined in `yt_qa/metrics.py` (relevance = chunk time-interval overlaps a gold time span).
The bundled datasets are **sample data** (hand-written; the Hindi one has English and Hindi questions, and
the summary is split by question language): it checks that the pipeline works; it cannot support research claims. Build your own
annotated dataset of real videos for real conclusions.

## Optional: Ollama
```powershell
winget install Ollama.Ollama
ollama pull llama3.2
```
Then pick "Ollama RAG" in the sidebar. The model only sees retrieved passages, must cite timestamps,
and answers without a valid citation are discarded. If Ollama is missing the app shows passages instead.

## Optional: Whisper fallback
```powershell
winget install Gyan.FFmpeg       # then reopen the terminal
```
Tick the sidebar boxes (including the rights confirmation). Audio is downloaded with yt-dlp, transcribed
on CPU with faster-whisper, and cached in `.cache\`. Use only for videos you are allowed to download.

## Troubleshooting
| Problem | Fix |
|---|---|
| `streamlit` not recognised | Activate the venv; use `python -m streamlit run app.py` |
| `faiss-cpu` fails to install | Use Python 3.11/3.12. The app also works without FAISS (numpy fallback) |
| Model download fails / offline | App falls back to BM25 and shows a warning (English questions cannot match Hindi text with BM25) |
| Hindi shows as `???` in Excel | Open the CSV via Data > From Text/CSV (UTF-8); files are written as UTF-8 with BOM |
| "Captions are disabled" / "No captions" | Enable Whisper fallback (if permitted) or try another video |
| "YouTube blocked the request" | VPN/cloud/shared IP or rate limit; retry later or change network |
| Whisper download fails | Video may be private/age/region-restricted or blocked; update with `pip install -U yt-dlp` |
| Ollama "not running" | Open the Ollama app or run `ollama serve`; check the URL in the sidebar |
| Model not found | `ollama pull <model>` |
| Slow first run | torch + model downloads (hundreds of MB) happen once |
