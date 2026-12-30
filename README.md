# AI-Powered Sentiment Analyzer

A lightweight full-stack web application that analyzes text sentiment in real time using a pre-trained **DistilBERT** transformer model served through a **Flask** REST API.

---

## Project Overview

**AI-Powered Sentiment Analyzer** takes any user-entered sentence or paragraph, sends it asynchronously to a Python backend, and runs inference with Hugging Face's `distilbert-base-uncased-finetuned-sst-2-english` model. It returns a clean sentiment classification (`POSITIVE` or `NEGATIVE`) along with a percentage-based confidence score inside a minimal web interface.

---

## Key Features

- **Real-Time NLP Inference:** Uses a pre-trained transformer model (`distilbert-base-uncased-finetuned-sst-2-english`) for accurate binary sentiment classification.
- **RESTful JSON API (`POST /analyze`):** Decouples frontend display from backend model inference, returning structured JSON (`text`, `sentiment`, and `score`).
- **Confidence Scoring:** Converts raw model probability outputs into readable percentage scores rounded to two decimal places.
- **Graceful Error Handling & Logging:** Includes server-side request logging, empty-input validation (`400`), and safe fallback handling (`500`) if the model fails to load.
- **Clean, Minimal UI:** Centered single-page interface (`templates/index.html`) designed for quick testing and clear result readability.

---

## Technologies Used

- **Backend:** Python 3, Flask
- **AI / NLP:** Hugging Face `transformers` (`pipeline`), PyTorch (`torch`)
- **Pre-trained Model:** `distilbert-base-uncased-finetuned-sst-2-english`
- **Frontend:** HTML, CSS, JavaScript (`templates/index.html`)
- **Utilities:** Python `logging` module, virtual environment (`.venv`)

---

## How to Run Locally

### Prerequisites
- [Python 3](https://www.python.org/downloads/) installed on your system
- A modern web browser (Chrome, Safari, Brave, etc.)

### Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Ved484/AI-Sentiment-Analyzer.git](https://github.com/Ved484/AI-Sentiment-Analyzer.git)
   cd AI-Sentiment-Analyzer
   ```

2. **Create and activate a virtual environment:**
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
   - **Windows:**
     ```bash
     python -m venv .venv
     .venv\Scripts\activate
     ```

3. **Install dependencies:**
   ```bash
   pip install flask transformers torch
   ```

4. **Run the Flask server:**
   ```bash
   python app.py
   ```
   *(On the first run, Transformers automatically downloads the DistilBERT model—roughly 268 MB—and caches it locally.)*

5. **Open in browser:**
   Navigate to `http://127.0.0.1:5000`, enter your text, and click **Analyze Sentiment**.

---

## What I Learned & Challenges Faced

### What I Learned
- **Serving ML Models Behind a Web API:** Loading a Hugging Face `pipeline` once at server startup rather than per request, and exposing predictions cleanly through a Flask `POST /analyze` endpoint.
- **Backend-to-Frontend Data Flow:** Handling JSON payloads (`request.get_json()` / `jsonify()`) between an HTML interface and a Python server without full page reloads.
- **Structured Logging & Fault Tolerance:** Implementing Python's `logging` module to trace inference requests and returning meaningful HTTP status codes (`400`, `500`) instead of crashing silently.
- **Environment Isolation:** Using Python virtual environments (`.venv`) to keep heavy ML dependencies (`torch`, `transformers`) isolated per project and excluded from Git repositories.

### Technical Challenges & Resolutions
1. **Model Initialization Latency vs. Request Speed:**
   - *Challenge:* Loading a 268 MB transformer model on every incoming prediction request would make responses unacceptably slow and waste memory.
   - *Resolution:* Initialized the `classifier` pipeline globally at app startup with exception handling so each `/analyze` request reuses the already-loaded model in memory.
2. **Handling Missing Inputs & Failed Model Loads Safely:**
   - *Challenge:* Empty form submissions or failed network downloads during startup can trigger unhandled exceptions on the server.
   - *Resolution:* Added explicit guards returning `400` when no text is provided and `500` with a clear server log message when `classifier` is `None`.
3. **Interpreting Binary Model Output on Nuanced Text:**
   - *Challenge:* `distilbert-base-uncased-finetuned-sst-2-english` is fine-tuned for binary classification (`POSITIVE` / `NEGATIVE`), so neutral or mixed sentences can still be forced into one label.
   - *Resolution:* Surfaced the rounded confidence percentage alongside the label so users can gauge how decisive or uncertain each prediction is.
4. **Separating Heavy ML Artifacts from Source Control:**
   - *Challenge:* PyTorch and model cache files are far too large to commit directly to GitHub.
   - *Resolution:* Kept the repository focused strictly on source code (`app.py`, `templates/index.html`) and documented reproducible environment setup steps in the README.
