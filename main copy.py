import os
import json
import pdfplumber
import requests
import laya
# from laya import Router

agent = laya.load("convaiinnovations/laya")

# ---------------------------------------------------------------------------
# 1. DEFINE LAYA QUESTIONS SCHEMA
# ---------------------------------------------------------------------------
LAYA_QUESTIONS = {
    "is_hearing_transcript": {
        "type": "nool",
        "instructions": "Does this document represent a verbatim transcript of a hearing containing 'JUDGE:', 'MR.', or witness testimony?"
    },
    "is_character_of_discharge": {
        "type": "nool",
        "instructions": "Does this document explicitly address Character of Discharge (COD), UCMJ violations, or eligibility under 38 CFR 3.12?"
    },
    "document_type": {
        "type": "choice",
        "instructions": "What is the specific legal document type of this file?",
        "criteria": {
            "BVA_Hearing_Transcript": "Transcripts of a hearing before the Board of Veterans' Appeals containing a judge and witness testimony.",
            "RO_Administrative_Decision": "An Administrative Decision letter regarding Character of Discharge (COD) or service eligibility under 38 CFR 3.12.",
            "RO_Rating_Decision": "A Regional Office Rating Decision detailing service-connected disability ratings, effective dates, and combined evaluations.",
            "Other": "Any document that does not fit into the primary categories."
        }
    }
}

# ---------------------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------------------------
def extract_text_from_pdf(pdf_path: str, max_pages: int = 10) -> str:
    """Extracts text from the first few pages of a PDF to keep payload concise."""
    extracted_text = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            # Analyze up to max_pages for efficient classification
            for i, page in enumerate(pdf.pages):
                if i >= max_pages:
                    break
                text = page.extract_text()
                if text:
                    # extracted_text += text + "\n"
                    extracted_text.append(text)
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
    # return extracted_text
    return "\n".join(extracted_text)

def query_laya_api(document_text: str, questions: dict, api_url: str, api_key: str = None) -> dict:
    """
    Sends extracted document text along with the questions schema to the LAYA API.
    """
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "state": {"text": document_text},
        "questions": questions
    }

    try:
        # Request classification from LAYA model endpoint
        response = requests.post(api_url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        # Fallback simulated response structure if offline or testing locally
        print(f"[API Warning] Request failed ({e}). Returning fallback response format.")
        return generate_mock_laya_response(document_text)

def generate_mock_laya_response(text: str) -> dict:
    """Mock LAYA API response fallback based on document keywords."""
    if "TRANSCRIPT OF HEARING" in text or "MEMBER OF BOARD" in text:
        doc_type, confidence = "BVA_Hearing_Transcript", 0.98
    elif "ADMINISTRATIVE DECISION" in text and "Character of discharge" in text:
        doc_type, confidence = "RO_Administrative_Decision", 0.95
    elif "Rating Decision" in text or "COMBINED EVALUATION" in text:
        doc_type, confidence = "RO_Rating_Decision", 0.94
    else:
        doc_type, confidence = "Other", 0.40

    return {
        "status": "success",
        "answers": {
            "document_type": {
                "value": doc_type,
                "confidence": confidence,
                "probabilities": {
                    "BVA_Hearing_Transcript": 0.98 if doc_type == "BVA_Hearing_Transcript" else 0.01,
                    "RO_Administrative_Decision": 0.95 if doc_type == "RO_Administrative_Decision" else 0.02,
                    "RO_Rating_Decision": 0.94 if doc_type == "RO_Rating_Decision" else 0.02,
                    "Other": 0.40 if doc_type == "Other" else 0.01
                }
            }
        }
    }

# ---------------------------------------------------------------------------
# 3. MAIN MULTI-PDF BATCH PROCESSOR
# ---------------------------------------------------------------------------
def process_multiple_pdfs(file_paths: list, api_url: str, api_key: str = None):
    """Iterates over a list of PDF file paths and runs LAYA classification."""
    results = {}

    print(f"\n--- Starting Batch LAYA Processing ({len(file_paths)} Files) ---\n")

    for pdf_path in file_paths:
        if not os.path.exists(pdf_path):
            print(f"❌ File not found: {pdf_path}")
            continue

        print(f"📄 Processing: {os.path.basename(pdf_path)}")
        
        # Step A: Extract Text
        extracted_text = extract_text_from_pdf(pdf_path)
        if not extracted_text.strip():
            print(f"⚠️ Warning: No readable text found in {pdf_path}")
            continue

        # Step B: Call LAYA with Text + Questions
        laya_response = query_laya_api(
            document_text=extracted_text, 
            questions=LAYA_QUESTIONS, 
            api_url=api_url, 
            api_key=api_key
        )

        # Step C: Parse & Store Results
        results[pdf_path] = laya_response
        
        # Extract quick answer summary
        doc_type = laya_response.get("answers", {}).get("document_type", {}).get("value")
        confidence = laya_response.get("answers", {}).get("document_type", {}).get("confidence")
        
        print(f"   ↳ Classification: {doc_type}")
        print(f"   ↳ Confidence:     {confidence * 100:.1f}%\n")

    return results

# ---------------------------------------------------------------------------
# 4. EXECUTION
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # List of PDF paths to classify
    pdf_list = [
        r"D:\Prevail\laya\testing docs\BVA-Hearing-Transcript.pdf",
        r"D:\Prevail\laya\testing docs\RO_-_Decision_dated_08.04.25.pdf",
        r"D:\Prevail\laya\testing docs\RO-Rating-Decision-dated-03092022.pdf"
    ]

    LAYA_ENDPOINT = "http://localhost:8080/v1/systemone"  # Replace with your LAYA API URL
    API_KEY = "your-api-key-here"                          # Replace with your API key if required

    # Process files
    batch_results = process_multiple_pdfs(pdf_list, LAYA_ENDPOINT, API_KEY)

    # Print full structured raw JSON responses returned by LAYA
    print("\n================ FULL LAYA RESPONSES JSON ================")
    print(json.dumps(batch_results, indent=2))