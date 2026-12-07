import argparse
import json
import os
from pathlib import Path
import fitz  # PyMuPDF (run: pip install pymupdf)
from laya import Router

# ============================================================
# LAYA QUESTIONS
# ============================================================

LAYA_QUESTIONS = {
    "is_hearing_transcript": {
        "type": "noul",
        "instructions": (
            "Does this document represent a transcript of a hearing "
            "before the Board of Veterans' Appeals containing a judge "
            "and witness testimony?"
        ),
    },
    "is_character_of_discharge": {
        "type": "noul",
        "instructions": (
            "Does this document explicitly address Character of "
            "Discharge (COD), UCMJ violations, or eligibility "
            "under 38 CFR 3.12?"
        ),
    },
    "document_type": {
        "type": "choice",
        "instructions": (
            "What is the specific legal document type of this VA "
            "document? Classify based on the document content, "
            "not the filename."
        ),
        "criteria": {
            "BVA_Hearing_Transcript": (
                "Transcript of a hearing before the Board of "
                "Veterans' Appeals containing a Veterans Law Judge "
                "or Board member and witness testimony."
            ),
            "RO_Administrative_Decision": (
                "VA Regional Office Administrative Decision, "
                "especially one addressing Character of Discharge "
                "(COD), service eligibility, or 38 CFR 3.12."
            ),
            "RO_Rating_Decision": (
                "VA Regional Office Rating Decision that discusses "
                "service connection, disability evaluations, "
                "effective dates, or combined evaluations."
            ),
            "Other": (
                "A VA document that does not match the categories above."
            ),
        },
    },
}

# ============================================================
# TEXT EXTRACTION & TXT SAVING
# ============================================================

def extract_text_from_pdf(pdf_path: str, max_pages: int = 10) -> str:
    """Extracts text directly from PDF without requiring Poppler or Tesseract."""
    print(f"\n→ Extracting text from PDF: {os.path.basename(pdf_path)}")
    try:
        doc = fitz.open(pdf_path)
        extracted_pages = []
        num_pages = min(len(doc), max_pages)

        for page_num in range(num_pages):
            text = doc[page_num].get_text().strip()
            if text:
                extracted_pages.append(f"===== PAGE {page_num + 1} =====\n\n{text}")

        doc.close()
        return "\n\n".join(extracted_pages)
    except Exception as e:
        print(f"❌ Failed to read PDF: {e}")
        return ""

def save_text_file(pdf_path: str, document_text: str) -> str:
    """Saves extracted text to a .txt file alongside the source PDF."""
    output_path = str(Path(pdf_path).with_suffix(".txt"))
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(document_text)
        print(f"✓ Text saved to: {output_path}")
        return output_path
    except Exception as e:
        print(f"❌ Failed to save text file: {e}")
        return ""

def read_text_file(txt_path: str) -> str:
    """Reads OCR or otherwise extracted text from a UTF-8 .txt file."""
    print(f"\nReading text file: {os.path.basename(txt_path)}")
    try:
        with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except Exception as e:
        print(f"Failed to read text file: {e}")
        return ""

# ============================================================
# PIPELINE EXECUTION
# ============================================================

def process_document(input_path: str, router: Router) -> dict:
    print("\n" + "=" * 70)
    print(f"Processing: {os.path.basename(input_path)}")
    print("=" * 70)

    # 1. Extract Direct Text
    if Path(input_path).suffix.lower() == ".txt":
        document_text = read_text_file(input_path)
        txt_path = input_path
    else:
        document_text = extract_text_from_pdf(input_path)
        txt_path = save_text_file(input_path, document_text) if document_text else ""
    if not document_text:
        print("❌ No text could be extracted.")
        return {"file": input_path, "status": "no_text"}

    # 2. Save .txt File
    # Text files are already saved; PDFs were saved above after extraction.

    # 3. Laya Router Prediction
    print("\n→ Running Laya Classification...")
    try:
        state = {"text": document_text}
        laya_result = router.predict(state, LAYA_QUESTIONS)

        print("\nRAW LAYA RESULT:")
        print(json.dumps(laya_result, indent=2, default=str))
        
        answers = laya_result.get("answers", {})
        doc_type = answers.get("document_type", {}).get("choice")
        confidence = answers.get("document_type", {}).get("confidence")

        print(f"✓ Document Type: {doc_type} (Confidence: {confidence})")
        return {
            "file": input_path,
            "status": "success",
            "txt_file": txt_path,
            "document_type": doc_type,
            "confidence": confidence,
        }
    except Exception as e:
        print(f"❌ Laya error: {e}")
        return {"file": input_path, "status": "laya_error", "error": str(e)}

if __name__ == "__main__":
    print("Loading Laya Router...")
    router = Router()

    input_files = [
        r"D:\Prevail\laya\another\document.pdf",
    ]

    for input_file in input_files:
        if os.path.exists(input_file):
            process_document(input_file, router)
