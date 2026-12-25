# Data for video 2.10

A copy of the RegRadar corpus (synthetic: fictional regulators BRA and CMBI, fictional banks Sahyadri and Konkan),
so this folder runs on its own. `rag.py` reads the PDFs.

| File | What |
|---|---|
| `circulars/<doc_id>.pdf` | All 36 documents as PDF (24 public circulars, 6 + 6 bank policies), rendered by `vector-2.0/data/regulatory-circulars/build.py` |
| `metadata.jsonl` | One row per document: tenant, issuer, ref_no, title, dates, supersedes, topic |
| `questions.jsonl` | The 63 evaluation questions with `source_doc_ids` and an exact `source_quote` |
