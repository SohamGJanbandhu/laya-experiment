import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import laya

# Load Laya's built-in router or direct model
router = laya.Router(preload=False)

# Sample OCR text from a document packet
ocr_text = """
===== PAGE 1 =====
"""

# Define classification rules matching your schema
questions = {
    "document_type": {
        "type": "choice",
        "instructions": "Classify the primary document type from the OCR text.",
        "criteria": {
            "RO - Rating Decision": "Contains RO cover letter announcing benefits/rating decision, rating narrative, or implementation of BVA decision.",
            "RO - Decision": "Generic RO decision letter or notice without a more specific subtype.",
            "BVA - Decision": "Substantive Board of Veterans' Appeals decision with VLJ signature and REMANDED/GRANTED/DENIED headers.",
            "RO - More Info Needed": "Development letter requesting evidence, forms, or claimant action.",
            "Unknown": "Packet does not match supported types or has unreadable text."
            # ... Pass your remaining target document types here
        }
    },
    "is_attorney_fee_related": {
        "type": "noul",
        "instructions": "Does this document discuss attorney fee allocation, 38 CFR 14.636, or fee agreement withholding?"
    }
}

# Run prediction in a single forward pass (~33ms)
result = router.predict(ocr_text, questions)

doc_type = result["answers"]["document_type"]["choice"]
confidence = result["answers"]["document_type"]["confidence"]
is_attorney_fee = result["answers"]["is_attorney_fee_related"]["noul"]

print(f"Predicted Type: {doc_type} (Confidence: {confidence:.2f})")