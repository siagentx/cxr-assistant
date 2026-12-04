# CXR Assist

> **⚠️ Research prototype. Not for clinical use. Not a medical device.**
> CXR Assist is an educational and research demonstration built exclusively on open/public datasets. It must not be used for clinical diagnosis, triage, or patient management. All generated reports carry the notice: **"AI-generated draft, requires physician verification"**.

CXR Assist is a chest X-ray AI research prototype built with **Streamlit**, **torchxrayvision** (`densenet121-res224-all`), **Gemini API**, **SQLite**, and **Plotly**. It demonstrates a 3-step agentic workflow (**Analyze → Draft → Triage**), a human-in-the-loop doctor review panel, and a case analytics dashboard.

---

## Architecture

```mermaid
flowchart LR
    U["User Upload / Sample CXR (PNG/JPG)"] --> A["Step 1: Analyze\n(Pillow + scikit-image + DenseNet-121)"]
    A -->|"Pathology Probabilities\n+ Quality Diagnostics"| D["Step 2: Draft\n(Gemini API / Fallback Template)"]
    A -->|"Top Probability\n+ Image Quality"| T["Step 3: Triage\n(0.35-0.65 Uncertainty / Poor Quality)"]
    D -->|"Structured 4-Section Draft"| T
    T -->|"Pending Case + Triage Flag"| DB[("SQLite\ncxr_assist.db")]
    T --> R["Doctor Review Panel\n(Edit, Approve / Reject)"]
    R -->|"Final Report + Timestamp"| DB
    DB --> V["Plotly Insights Dashboard\n(KPIs, Status Split, Trends)"]
```

### Project Structure

```text
cxr_assist/
├── app.py                    # Streamlit UI, persistent banner, 3-step tracker, review panel
├── dashboard.py              # Plotly case analytics & audit log view
├── db.py                     # SQLite persistence layer
├── pipeline/
│   ├── __init__.py
│   ├── analyze.py            # Image validation, quality checks, DenseNet-121 inference
│   ├── report.py             # Gemini API report drafting + deterministic fallback template
│   └── triage.py             # Uncertainty-band & image-quality triage rules
├── scripts/
│   └── fetch_samples.py      # Script to fetch 6 open-dataset chest X-rays
├── sample_images/            # De-identified public-dataset sample chest X-rays
├── tests/
│   └── test_triage.py        # Unit tests for triage, report fallback, and SQLite
├── .env.example              # Environment variable template (GEMINI_API_KEY)
├── requirements.txt
└── README.md
```

---

## Setup Steps

### 1. Prerequisites
- Python **3.11** (managed cleanly via [`uv`](https://docs.astral.sh/uv/) or standard `venv`)
- Optional: A Google Gemini API key (`GEMINI_API_KEY`) for LLM report drafting. If not provided, the app automatically falls back to a deterministic structured report template.

### 2. Create Environment & Install Dependencies
Using `uv` (recommended):
```powershell
cd C:\Users\user\.gemini\antigravity\scratch\cxr_assist
uv venv --python 3.11 .venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Or using standard `python -m venv`:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your Gemini API key (never hardcode keys in source files):
```powershell
Copy-Item .env.example .env
```
Edit `.env`:
```ini
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
```

### 4. Sample Chest X-Ray Images
The `sample_images/` directory includes 6 de-identified open-dataset chest X-ray samples. To re-fetch or refresh samples from open GitHub repositories (`mlmed/torchxrayvision` and `ieee8023/covid-chestxray-dataset`):
```powershell
python scripts/fetch_samples.py
```

### 5. Run Tests
```powershell
pytest -v
```

### 6. Run the Application
```powershell
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

---

## Screenshots

- **Upload & 3-Step Pipeline View**: Shows persistent research disclaimer banner, sample/upload selector, 3-step tracker (`Analyze → Draft → Triage`), top pathology probabilities bar chart, and editable Doctor Review Panel.
- **Dashboard View**: Displays total cases, approved/rejected/pending split, finding distribution bar chart, cases over time, model confidence histogram with shaded `0.35–0.65` uncertainty zone, and inspectable case log.

*(Capture local screenshots from `http://localhost:8501` after running your sample cases and place them in `docs/screenshots/` if desired.)*

---

## Limitations
- **Research-Only Pretrained Weights**: Uses off-the-shelf `torchxrayvision` `densenet121-res224-all` weights trained on heterogeneous public datasets (NIH ChestX-ray14, CheXpert, MIMIC-CXR, PadChest, etc.) without local site calibration or threshold tuning.
- **No Clinical Context**: Accepts only a single 2D PNG/JPG image without patient age, sex, symptoms, vital signs, or prior radiographs for longitudinal comparison.
- **Heuristic Image Quality Checks**: Contrast, resolution, blur, and colorfulness heuristics are simple proxies and do not replace formal DICOM QA or radiographer positioning review (e.g., AP vs PA, rotation, inspiration).
- **LLM Drafting Constraints**: Even with strict grounding prompts, generative text must always be verified by a qualified physician before any clinical interpretation.
- **Single-User Local Storage**: SQLite is intended for single-node local prototyping, not multi-user hospital concurrency or HIPAA/DISHA-compliant audit logging.

---

## Future Work
- **Prospective & Multi-Center Validation**: Evaluate sensitivity, specificity, calibration curves, and subgroup fairness across diverse clinical sites, scanners, and demographics before any clinical deployment.
- **Regulatory Pathway (CDSCO / FDA)**:
  - **India (CDSCO)**: Classify as Software as a Medical Device (SaMD) under the Medical Devices Rules, 2017 (typically Class B/C depending on intended clinical decision role), establish ISO 13485 QMS, and conduct Indian clinical validation studies.
  - **United States (FDA)**: Pursue 510(k) or De Novo SaMD clearance with PCCP (Predetermined Change Control Plan), IEC 62304 software lifecycle documentation, and reader studies demonstrating clinician-assisted benefit.
- **DICOM & PACS Integration**: Support native DICOM ingestion (`pydicom`), window/level LUT handling, DICOM metadata stripping/de-identification, and HL7/FHIR or DICOM SR (Structured Reporting) export.
- **Uncertainty & Explainability**: Add Grad-CAM saliency overlays, calibrated conformal prediction intervals, and human-in-the-loop active learning feedback.
