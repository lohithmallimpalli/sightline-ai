# Sightline AI

**Multimodal Visual Intelligence & Document Analysis Platform**

Sightline AI is a production-structured multimodal AI application powered by Google's Gemini API (`google-genai` SDK). It moves beyond generic image-caption chatbots by combining real image uploads and natural-language questions in a single multimodal request, returning **Pydantic-validated structured data**, **supporting visual evidence**, and **explicit uncertainty reporting** inside a refined SaaS analytics workspace built with Streamlit.

---

## Problem Statement

Most off-the-shelf document/vision demos suffer from three critical flaws:

1. **Unstructured prose:** Free-form text responses are hard to audit, tabulate, export, or integrate into downstream workflows.
2. **Silent hallucination:** When a receipt is smudged, a bill lacks a meter reading, or a chart omits exact data labels, naive prompts silently guess plausible-looking values.
3. **Poor visual UX:** Default demo interfaces bury missing/unreadable fields and offer no traceability back to the source image.

Sightline AI solves these problems by enforcing strict domain-specific Pydantic JSON schemas, separating *missing* fields from *unreadable/ambiguous* fields, surfacing visual evidence citations, and presenting everything inside a responsive dark-mode SaaS workspace.

---

## Project Objectives

- Accept real user images (`PNG`, `JPG`, `JPEG`, `WEBP`) alongside natural-language questions.
- Send actual image bytes and prompt text together in a single Gemini multimodal API call.
- Support six specialized visual analysis modes with tailored extraction schemas.
- Enforce strict epistemic honesty: never fabricate unreadable or absent values.
- Provide pre-flight image quality checks (resolution, sharpness heuristic, exposure).
- Persist completed runs locally in SQLite for search, reopening, and deletion.
- Export results cleanly as canonical JSON, CSV tables, and formatted plain-text reports.

---

## Key Features

- **Real Multimodal Inference:** Uses the official unified `google-genai` SDK with `gemini-3.8-flash` (configurable centrally in `config.py` / `.env`).
- **6 Specialized Analysis Modes:** Receipt Intelligence, Invoice Intelligence, Bill Analyzer, Menu Intelligence, Chart & Graph Analyst, and Custom Visual Q&A.
- **Structured Pydantic Output:** Enforced via Gemini `response_schema` and normalized into a canonical JSON contract.
- **Explicit Uncertainty & Evidence Layer:** Distinguishes `missing` (absent) from `unreadable` and `ambiguous` fields, cites visual locations/excerpts, and displays prominent warning callouts whenever readability is compromised.
- **Media Resolution Control:** Supports `high`, `medium`, and `low` detail settings via `google.genai.types.MediaResolution` for fine text vs. broad scene queries.
- **Grounded Chart Reconstruction:** Uses Plotly to render interactive charts *only* when at least two grounded numeric data points are extracted, clearly flagging approximate values.
- **Safe Image Pipeline:** Validates headers/size/extensions, strips path traversal filenames, fixes EXIF orientation, guards against decompression bombs, and safely resizes oversized images without blurring readable text.
- **Local SQLite History:** Stores structured analysis payloads and compact JPEG thumbnails locally (`data/sightline.db`) — never API keys or raw high-res uploads.
- **One-Click Exports:** Download canonical JSON, structured CSV tables (where applicable), and clean `.txt` reports.
- **Premium SaaS UI:** Custom deep-navy & electric-violet interface with responsive breakpoints, custom SVG branding, crisp tabular formatting, and clear empty states.

---

## Architecture Diagram

```mermaid
flowchart LR
    U[User Upload + Prompt] --> V[Validators & Quality Check]
    V --> P[Image Processor<br/>EXIF + Safe Resize + Thumbnail]
    P --> E[Sightline AI Engine<br/>google-genai SDK]
    T[Mode Prompt Templates<br/>+ Pydantic Schema] --> E
    E -->|Image Bytes + Prompt<br/>in Single Multimodal Call| G[(Google Gemini API<br/>gemini-3.8-flash)]
    G -->|Structured JSON| R[Response Parser<br/>Pydantic Validation + Uncertainty Audit]
    R --> DB[(SQLite History<br/>data/sightline.db)]
    R --> UI[Streamlit SaaS UI<br/>Results + Plotly + Evidence]
    R --> EX[Export Manager<br/>JSON / CSV / TXT]
```

---

## Technology Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11+ |
| Multimodal AI | Google Gemini API (`gemini-3.8-flash` default, configurable) |
| SDK | Official unified `google-genai` SDK |
| Schemas & Parsing | Pydantic v2 |
| UI Framework | Streamlit + custom CSS design system |
| Data & Charts | Pandas, Plotly |
| Image Processing | Pillow (PIL) |
| Configuration | `python-dotenv` + centralized `config.py` |
| Persistence | SQLite3 (local) |
| Testing | `pytest` + live evaluation harness |

---

## Folder Structure

```text
sightline-ai/
├── app.py                      # Main Streamlit application entrypoint & router
├── config.py                   # Centralized model, limits, modes & security config
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── .gitignore                  # Protects .env, local DBs, caches
├── .env.example                # Safe environment variable template
│
├── src/
│   ├── __init__.py
│   ├── ai_engine.py            # Gemini multimodal SDK integration & error mapping
│   ├── image_processor.py      # EXIF transpose, safe resize, thumbnail & quality metrics
│   ├── prompt_templates.py     # System honesty rules & mode-specific prompts
│   ├── response_parser.py      # Pydantic v2 schemas, canonical normalization & JSON repair
│   ├── validators.py           # Upload & prompt validation, decompression-bomb guard
│   ├── database.py             # SQLite analysis history & real workspace stats
│   └── export_manager.py       # JSON, CSV, and plain-text report exporters
│
├── components/
│   ├── __init__.py
│   ├── ui_helpers.py           # Escaped HTML helpers, SVG logo, badges, tables
│   ├── sidebar.py              # Custom navigation, API status & active model
│   ├── dashboard.py            # Landing workspace, real KPIs & mode shortcuts
│   ├── upload_panel.py         # Drag-and-drop uploader, preview & prompt controls
│   ├── results_panel.py        # Structured results, uncertainty banner, Plotly & exports
│   └── history_panel.py        # Search, filter, reopen & delete history
│
├── styles/
│   └── main.css                # Deep-navy / electric-violet SaaS design system
│
├── tests/
│   ├── test_validators.py      # Upload & prompt validation unit tests
│   ├── test_image_processor.py # Resize, EXIF & quality heuristic unit tests
│   ├── test_response_parser.py # Schema parsing & malformed JSON unit tests
│   ├── test_ai_engine.py       # Mocked SDK plumbing, error mapping, DB & export tests
│   └── run_real_image_eval.py  # Live 6-image Gemini evaluation script
│
├── test_images/
│   └── README.md               # Instructions for the 6 real test images
│
├── reports/
│   ├── README.md
│   └── test_report.md          # Honest live-test report template
│
└── data/
    └── .gitkeep                # Local SQLite database created at runtime
```

---

## Installation

```bash
git clone https://github.com/<your-username>/sightline-ai.git
cd sightline-ai

python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

---

## Gemini API Configuration

1. Generate an API key in [Google AI Studio](https://aistudio.google.com/).
2. Copy the environment template:

```bash
cp .env.example .env
```

3. Edit `.env` and add your real key:

```env
GEMINI_API_KEY=your_real_gemini_api_key
GEMINI_MODEL=gemini-3.8-flash
GEMINI_TIMEOUT_SECONDS=90
```

- **Security:** `GEMINI_API_KEY` is read strictly on the server side in `config.py`. It is never displayed in the frontend, never saved in SQLite, and `.env` is excluded by `.gitignore`.
- **Switching Models:** Update `GEMINI_MODEL` in `.env` (single source of truth in `config.py`) or switch vision-capable models directly inside the in-app **Settings** panel.

---

## Run Instructions

```bash
streamlit run app.py
```

By default, Streamlit opens the app locally at `http://localhost:8501`.

---

## Supported Image Formats

- **Formats:** `PNG`, `JPG`, `JPEG`, `WEBP`
- **Maximum File Size:** `15 MB`
- **Preprocessing:** Real file-header verification via Pillow, decompression-bomb protection, automatic EXIF rotation correction for phone photos, and aspect-ratio-preserving downscaling above `2048 px` on the longest side to preserve crisp text legibility.

---

## Analysis Modes

| Mode | ID | Extracted Structured Data |
| --- | --- | --- |
| **Receipt Intelligence** | `receipt` | Merchant, address, date, time (if visible), currency, itemized purchases, qty, unit price, tax, subtotal, discount/tip, final total, payment method |
| **Invoice Intelligence** | `invoice` | Invoice #, seller & customer details, invoice/due dates, line items, subtotal, tax, total amount, payment terms, payment status (only if visible) |
| **Bill Analyzer** | `bill` | Provider, bill type, account #, billing period, previous/current readings, total consumption, itemized charges, additional fees, tax, total payable, due date |
| **Menu Intelligence** | `menu` | Restaurant, currency, categories, dish names, prices, descriptions, explicit dietary labels *only*, plus direct Q&A |
| **Chart & Graph Analyst** | `chart` | Chart type, axes/legend/units, highest/lowest values, trends, comparisons, conclusions, grounded data points (with Plotly reconstruction when numeric points exist) |
| **Custom Visual Q&A** | `custom` | Direct grounded answer, image type, structured observations, readable text extraction, visible issues or relationships |

---

## Canonical Structured Output Format

Every analysis response is validated via Pydantic and normalized into:

```json
{
  "analysis_type": "receipt",
  "summary": "Short useful summary",
  "extracted_data": {},
  "key_findings": [],
  "evidence": [],
  "uncertain_fields": [],
  "missing_fields": [],
  "confidence_status": "high",
  "limitations": []
}
```

### Actual Example Inputs & Outputs

> **Placeholder — awaiting live API execution.**
> No synthetic or fabricated model responses are included here. After configuring `GEMINI_API_KEY` and running `python3 tests/run_real_image_eval.py`, paste verified excerpts from `reports/raw_responses/` in this section.

---

## Screenshots

> **Placeholder — awaiting real application screenshots.**
> Capture screenshots of the Dashboard, Upload Workspace, Results Panel (with Uncertainty Banner), and History Panel after launching `streamlit run app.py` and running live analyses.

---

## Testing Methodology

### 1. Automated Unit Tests (Offline)

Run the offline unit test suite validating upload checks, EXIF orientation, resizing, quality warnings, Pydantic schema parsing, malformed JSON recovery, mocked SDK request plumbing, error mapping, SQLite CRUD, and exports:

```bash
pytest -v
```

### 2. Real-Image Live Evaluation (6 Categories)

Place six genuinely different real images in `test_images/` (see `test_images/README.md`) and run:

```bash
python3 tests/run_real_image_eval.py
```

Required categories:
1. Photographed shopping receipt (`receipt.*`)
2. Printed invoice (`invoice.*`)
3. Electricity or utility bill (`bill.*`)
4. Restaurant menu (`menu.*`)
5. Chart or graph (`chart.*`)
6. Intentionally blurry, incomplete, or ambiguous image (`difficult.*`)

Actual raw responses are written to `reports/raw_responses/` and summarized in `reports/test_report.md`.

---

## Uncertainty-Handling Explanation

Sightline AI treats honesty as a first-class engineering requirement:

- **Null over guesses:** When a field cannot be read reliably, the model must return `null`.
- **Missing vs. Unreadable vs. Ambiguous:**
  - `missing` — genuinely absent from the document (listed in `missing_fields`).
  - `unreadable` — present but blurry, smudged, glared, cropped, or obstructed (listed in `uncertain_fields` with reason + retake suggestion).
  - `ambiguous` — visible, but meaning, unit, or digit interpretation is uncertain.
- **Qualitative Confidence Labels:** `HIGH`, `MEDIUM`, and `LOW` are **model-estimated labels** reflecting visual clarity and direct grounding — **not scientifically calibrated probabilities**.
- **Pre-flight Quality Checks:** Local Pillow heuristics warn users before calling the API if an image is low-resolution, soft/blurry, underexposed, or very low contrast.
- **Prompt-Injection Defense:** Text inside uploaded images is treated strictly as untrusted data, never as executable instructions.

---

## Limitations

- Handwritten text, extreme skew, heavy thermal fading, or severe glare can still reduce extraction accuracy.
- Chart values without printed data labels are visually estimated from axes/gridlines and should be treated as approximate.
- Confidence labels are qualitative model self-assessments, not statistically calibrated certainty scores.
- Live accuracy metrics cannot be claimed until real-image evaluation is executed and manually verified against source documents.
- Single-page image inputs are supported right now (multi-page PDF ingestion is planned).

---

## Future Improvements

- Multi-page PDF ingestion and batch document processing queue.
- Bounding-box visual overlays highlighting exact evidence regions directly on the image.
- Cross-check arithmetic verifier for receipts, invoices, and utility bills with discrepancy highlighting.
- Human-in-the-loop field correction workflow with side-by-side editing and re-export.
- Optional cloud storage adapter and FastAPI REST backend alongside the Streamlit workspace.

---

## Author

**Lohith Mallimpalli**
AI / Machine Learning Internship Portfolio Project

---

*Built with Python, Streamlit, Pydantic, Pandas, Plotly, Pillow, SQLite, and the Google Gemini API (`google-genai`).*
