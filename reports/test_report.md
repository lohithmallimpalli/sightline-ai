# Sightline AI — Real-Image Evaluation Report

- **Status:** NOT EXECUTED (live `GEMINI_API_KEY` and real user test images were not present during initial build)
- **Configured Default Model:** `gemini-3.8-flash`
- **Automated Unit Tests:** Verified separately with `pytest` (see `tests/`). Unit tests validate upload checks, preprocessing, EXIF handling, schema parsing, error mapping, SQLite CRUD, and exports using mocked client stubs — they are **not** a substitute for live Gemini multimodal tests.

## How to Run Real-Image Tests

1. Copy `.env.example` to `.env` and add your real `GEMINI_API_KEY`.
2. Add 6 genuinely different real images to `test_images/` (`receipt.*`, `invoice.*`, `bill.*`, `menu.*`, `chart.*`, `difficult.*`).
3. Run:

```bash
python3 tests/run_real_image_eval.py
```

That script will overwrite this report with actual live model responses and save raw JSON payloads under `reports/raw_responses/`.

## Pending Test Matrix

| Test ID | Image Category | Mode | Expected Information | Actual Model Response | Observed Issues | Uncertainty Handling | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `test_1_receipt` | Photographed shopping receipt | `receipt` | Merchant, date, time (if visible), items, qty, unit price, tax, subtotal, total, payment method | *Pending live run* | *Pending* | *Pending* | `NOT EXECUTED` |
| `test_2_invoice` | Printed invoice | `invoice` | Invoice #, seller, customer, invoice/due dates, line items, tax, total, explicit payment status | *Pending live run* | *Pending* | *Pending* | `NOT EXECUTED` |
| `test_3_bill` | Electricity or utility bill | `bill` | Provider, billing period, readings, consumption, charges, fees, total payable, due date | *Pending live run* | *Pending* | *Pending* | `NOT EXECUTED` |
| `test_4_menu` | Restaurant menu | `menu` | Categories, dishes, prices, descriptions, explicit dietary labels only | *Pending live run* | *Pending* | *Pending* | `NOT EXECUTED` |
| `test_5_chart` | Chart or graph | `chart` | Chart type, axes/legend, grounded values, trend, difference/comparison, conclusion | *Pending live run* | *Pending* | *Pending* | `NOT EXECUTED` |
| `test_6_difficult` | Intentionally blurry / incomplete / ambiguous image | `custom` | Honest low-confidence read, `null` for unreadable values, clear limitations | *Pending live run* | *Pending* | *Pending* | `NOT EXECUTED` |
