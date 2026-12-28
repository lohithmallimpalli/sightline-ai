# Test Images Directory

Place **six genuinely different real images** here to execute live multimodal
evaluation against the Google Gemini API using `tests/run_real_image_eval.py`.

Accepted extensions: `.png`, `.jpg`, `.jpeg`, `.webp`

| Expected Filename | Test Category | Analysis Mode | What to Include |
| --- | --- | --- | --- |
| `receipt.<ext>` | Photographed shopping receipt | `receipt` | Real retail or cafe receipt photo |
| `invoice.<ext>` | Printed invoice | `invoice` | Different real business/service invoice |
| `bill.<ext>` | Electricity or utility bill | `bill` | Real utility statement (redact sensitive personal IDs before committing to public repos!) |
| `menu.<ext>` | Restaurant menu | `menu` | Real restaurant or cafe menu photo/scan |
| `chart.<ext>` | Chart or graph | `chart` | Real bar, line, or pie chart |
| `difficult.<ext>` | Intentionally blurry / incomplete / ambiguous image | `custom` | Low-light, blurred, cropped, or partially obstructed document |

> **Privacy Reminder:** Before pushing this repository to GitHub, blur or redact personal addresses, account numbers, payment card details, phone numbers, or customer names on any real documents you choose to commit.

## Running the Live Evaluation

```bash
cp .env.example .env
# Add your real GEMINI_API_KEY in .env
python3 tests/run_real_image_eval.py
```

Raw JSON outputs are written to `reports/raw_responses/` and a Markdown evaluation
report is generated at `reports/test_report.md`.
