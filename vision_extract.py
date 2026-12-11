#!/usr/bin/env python3
"""
vision_extract.py - Read PDFs with a vision LLM (Claude) instead of classic OCR.

Two modes:
  1. Transcribe: get the full text of every page, layout-aware (tables come back
     as Markdown tables).
       python vision_extract.py scan.pdf -o scan.md

  2. Extract fields: pull out just the details you name, ready for a spreadsheet.
       python vision_extract.py invoices/*.pdf --fields "invoice number, supplier, date, total amount" -o invoices.csv

     A PDF that contains several documents (e.g. 10 invoices scanned together)
     produces one row per document.

Setup:
    pip install anthropic pypdf
    export ANTHROPIC_API_KEY=sk-ant-...      (Windows: set ANTHROPIC_API_KEY=...)

Claude reads the PDF directly: both its text layer and a picture of every page,
so scans, photos, rotated pages, tables and handwriting all work without any
OCR engine. Costs depend on page count; check https://claude.com/pricing.

Note: LLMs can occasionally misread or "fill in" a value. Each extracted field
comes with the page it was found on, so important numbers are easy to spot-check.
"""
from __future__ import annotations

import argparse
import base64
import csv
import glob
import io
import json
import os
import re
import sys
import time

import anthropic
from pypdf import PdfReader, PdfWriter

DEFAULT_MODEL = "claude-sonnet-5-5"
PAGES_PER_REQUEST = 50      # long PDFs are sent in chunks of this many pages
MAX_TOKENS = 16000

TRANSCRIBE_PROMPT = """Transcribe this PDF exactly as written.

Rules:
- Start each page with a line "===== Page N =====" (N = page number within this PDF chunk, starting at {start}).
- Copy the text word for word. Do not correct spelling, summarise, translate or add anything.
- Keep the reading order a person would use (columns left to right, then top to bottom).
- Render tables as Markdown tables. Render checkboxes as [x] or [ ].
- If something is illegible, write [illegible] rather than guessing.
- Describe non-text elements briefly in square brackets, e.g. [signature], [company logo], [stamp: PAID].
Output only the transcription."""

EXTRACT_PROMPT = """Extract the following fields from this PDF: {fields}.

Rules:
- If the PDF contains several separate documents (e.g. several invoices or forms), return one record per document. Otherwise return exactly one record.
- Copy values exactly as they appear. Do not guess. If a field is not present or not legible, use null.
- Dates: convert to YYYY-MM-DD when the date is unambiguous; otherwise copy it as written.
- Amounts: give the number only (e.g. 14250.00) in the field, and put the currency in the record's "currency" field if one is shown.
- "page" is the page number (within this PDF chunk, starting at {start}) where the record begins.
- Use "notes" for anything a human should double-check (e.g. two different totals, a smudged digit).
Call the record_documents tool with your answer."""


# ---------------------------------------------------------------- helpers

def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return s or "field"


def pdf_chunks(path: str, size: int):
    """Yield (first_page_number, base64_pdf) for chunks of `size` pages."""
    reader = PdfReader(path)
    if reader.is_encrypted:
        raise ValueError("PDF is password-protected; remove the password first.")
    n = len(reader.pages)
    if n <= size:
        with open(path, "rb") as f:
            yield 1, base64.standard_b64encode(f.read()).decode()
        return
    for start in range(0, n, size):
        w = PdfWriter()
        for p in reader.pages[start:start + size]:
            w.add_page(p)
        buf = io.BytesIO()
        w.write(buf)
        yield start + 1, base64.standard_b64encode(buf.getvalue()).decode()


def extraction_tool(fields: list[str]) -> dict:
    props = {slug(f): {"type": ["string", "null"], "description": f} for f in fields}
    props["currency"] = {"type": ["string", "null"], "description": "currency of any amounts, e.g. ZAR, USD"}
    props["page"] = {"type": "integer", "description": "page where this record starts"}
    props["notes"] = {"type": ["string", "null"], "description": "anything to double-check"}
    return {
        "name": "record_documents",
        "description": "Record the fields extracted from the PDF.",
        "input_schema": {
            "type": "object",
            "properties": {
                "records": {
                    "type": "array",
                    "items": {"type": "object", "properties": props,
                              "required": list(props.keys())},
                }
            },
            "required": ["records"],
        },
    }


def doc_block(b64: str) -> dict:
    return {"type": "document",
            "source": {"type": "base64", "media_type": "application/pdf", "data": b64}}


# ---------------------------------------------------------------- calls

def transcribe(client, model: str, path: str) -> tuple[str, dict]:
    parts, usage = [], {"input_tokens": 0, "output_tokens": 0}
    for start, b64 in pdf_chunks(path, PAGES_PER_REQUEST):
        msg = client.messages.create(
            model=model, max_tokens=MAX_TOKENS,
            messages=[{"role": "user", "content": [
                doc_block(b64),
                {"type": "text", "text": TRANSCRIBE_PROMPT.format(start=start)},
            ]}],
        )
        parts.append("".join(b.text for b in msg.content if b.type == "text"))
        add_usage(usage, msg)
        if msg.stop_reason == "max_tokens":
            print(f"  warning: output cut off in {path} (pages from {start}); "
                  f"lower PAGES_PER_REQUEST", file=sys.stderr)
    return "\n\n".join(parts), usage


def extract(client, model: str, path: str, fields: list[str]) -> tuple[list[dict], dict]:
    tool = extraction_tool(fields)
    records, usage = [], {"input_tokens": 0, "output_tokens": 0}
    for start, b64 in pdf_chunks(path, PAGES_PER_REQUEST):
        msg = client.messages.create(
            model=model, max_tokens=MAX_TOKENS,
            tools=[tool], tool_choice={"type": "tool", "name": "record_documents"},
            messages=[{"role": "user", "content": [
                doc_block(b64),
                {"type": "text", "text": EXTRACT_PROMPT.format(
                    fields=", ".join(fields), start=start)},
            ]}],
        )
        add_usage(usage, msg)
        for block in msg.content:
            if block.type == "tool_use":
                records.extend(block.input.get("records", []))
    return records, usage


def add_usage(total: dict, msg) -> None:
    total["input_tokens"] += msg.usage.input_tokens
    total["output_tokens"] += msg.usage.output_tokens


# ---------------------------------------------------------------- main

def expand_inputs(items: list[str]) -> list[str]:
    paths = []
    for item in items:
        if os.path.isdir(item):
            paths += sorted(glob.glob(os.path.join(item, "*.pdf")))
        else:
            paths += sorted(glob.glob(item)) or [item]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        sys.exit(f"File(s) not found: {', '.join(missing)}")
    if not paths:
        sys.exit("No PDFs found.")
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Read PDFs with Claude (vision LLM).")
    ap.add_argument("pdfs", nargs="+", help="PDF files, wildcards, or a folder")
    ap.add_argument("--fields", help='comma-separated fields to extract, e.g. "name, amount, date". '
                                     "Omit to transcribe the full text instead.")
    ap.add_argument("-o", "--output", help="output file: .csv or .json for fields; .md/.txt for text")
    ap.add_argument("-m", "--model", default=DEFAULT_MODEL,
                    help=f"Claude model (default {DEFAULT_MODEL}; claude-opus-5-5 for the hardest scans, "
                         "claude-haiku-5-5 for cheap bulk work)")
    a = ap.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY first (get one at https://console.anthropic.com).")
    client = anthropic.Anthropic(max_retries=4)
    paths = expand_inputs(a.pdfs)
    fields = [f.strip() for f in a.fields.split(",") if f.strip()] if a.fields else None

    totals = {"input_tokens": 0, "output_tokens": 0}
    rows, texts = [], []
    for path in paths:
        t0 = time.time()
        name = os.path.basename(path)
        try:
            if fields:
                recs, usage = extract(client, a.model, path, fields)
                for r in recs:
                    rows.append({"file": name, **r})
                info = f"{len(recs)} record(s)"
            else:
                text, usage = transcribe(client, a.model, path)
                texts.append((name, text))
                info = f"{len(text)} chars"
        except (anthropic.APIError, ValueError) as e:
            print(f"  {name}: FAILED - {e}", file=sys.stderr)
            continue
        for k in totals:
            totals[k] += usage[k]
        print(f"  {name}: {info} ({time.time() - t0:.1f}s, "
              f"{usage['input_tokens']:,} in / {usage['output_tokens']:,} out tokens)", file=sys.stderr)

    print(f"Total tokens: {totals['input_tokens']:,} in / {totals['output_tokens']:,} out",
          file=sys.stderr)

    if fields:
        cols = ["file", "page"] + [slug(f) for f in fields] + ["currency", "notes"]
        if a.output and a.output.lower().endswith(".csv"):
            with open(a.output, "w", newline="", encoding="utf-8-sig") as f:  # -sig: opens cleanly in Excel
                w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
        else:
            out = json.dumps(rows, ensure_ascii=False, indent=2)
            if a.output:
                with open(a.output, "w", encoding="utf-8") as f:
                    f.write(out)
            else:
                print(out)
    else:
        out = "\n\n".join(f"# {n}\n\n{t}" if len(texts) > 1 else t for n, t in texts)
        if a.output:
            with open(a.output, "w", encoding="utf-8") as f:
                f.write(out + "\n")
        else:
            print(out)
    if a.output:
        print(f"Written to {a.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
