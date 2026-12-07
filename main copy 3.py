import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import laya
import pymupdf

# English checkpoint reads 512 tokens (192 of them for the question and options).
# The multilingual checkpoint can be stretched to a longer window for an A/B test.
USE_LONG_CONTEXT = False
LONG_CONTEXT_MAX_LEN = 4096
LONG_CONTEXT_HEAD_MAX_LEN = 256

YES_THRESHOLD = 0.65
MAX_CUE_CANDIDATES = 5
STRONG_CUE_SCORE = 3
# Final score per candidate = Laya probability + CUE_WEIGHT * (capped cue score / best capped cue score).
# The cap keeps long letters that repeat boilerplate phrases from drowning out Laya.
CUE_WEIGHT = 1.0
MAX_CUE_SCORE = 5
STRONG_CUE_WEIGHT = 3


# ============================================================
# DOCUMENT TYPE REGISTRY
# ============================================================
# `criteria` must stay short: with 6 options each option gets ~29 tokens including its alias.
# `cues` / `strong` are matched on the full normalized OCR text (lowercase, straight quotes).
# A cue starting with "re:" is a raw regex; anything else is matched as a whole phrase.


@dataclass(frozen=True)
class DocType:
    alias: str
    label: str
    family: str
    criteria: str
    cues: tuple = ()
    strong: tuple = ()


DOC_TYPES = [
    # ---------------- RO ----------------
    DocType("rating_decision", "RO - Rating Decision", "RO",
            "regional office rating decision: service connection, evaluations, effective dates",
            ("we made a decision on your va benefits", "made a decision about your benefits",
             "service connection for", "evaluation of", "effective date", "combined evaluation",
             "rating decision - narrative", "decision:", "reasons for decision"),
            ("rating decision", "we have implemented their decision", "implemented their decision")),
    DocType("ro_decision", "RO - Decision", "RO",
            "generic regional office decision notice, pension or DIC award or denial",
            ("we made a decision on your claim", "how did we make our decision",
             "notice of decision", "we denied your claim", "we granted your claim")),
    DocType("dro_decision", "RO - DRO Decision", "RO",
            "decision by a Decision Review Officer",
            ("dro",), ("decision review officer",)),
    DocType("pcafc_decision", "RO - PCAFC Decision", "RO",
            "caregiver program PCAFC eligibility granted, denied or ineligible",
            ("pcafc", "10-10cg", "family caregivers", "ineligible", "not eligible")),
    DocType("pcafc_letter", "RO - Letter RE: PCAFC", "RO",
            "caregiver PCAFC application received, evaluation process explained",
            ("pcafc", "10-10cg", "caregiver support program", "we will evaluate your application",
             "application for pcafc was received", "veteran and caregiver assessments")),
    DocType("pcafc_withdrawal", "RO - Letter RE: PCAFC - Withdrawal", "RO",
            "caregiver PCAFC application withdrawn by applicant",
            ("pcafc", "you may reapply for caregiver benefits"),
            ("withdrawn your application", "withdraw the application", "would like to withdraw")),
    DocType("cert_to_bva", "RO - Cert. to BVA", "RO",
            "regional office certified the appeal to the Board",
            ("va form 8",), ("certified to the board", "certification of appeal", "certified your appeal")),
    DocType("returned_to_bva", "RO - Returned to BVA", "RO",
            "regional office returning the appeal to the Board to decide",
            ("board will notify you as soon as the decision is made",),
            ("returning your appeal to the board", "return your appeal to the board")),
    DocType("hlr_premature", "RO - Higher-Level Review Not Accepted", "RO",
            "higher-level review rejected as premature, no prior decision",
            ("we received your request for a higher-level review", "decision review rights"),
            ("premature", "we have not made a decision on your claim")),
    DocType("hlr_late", "RO - HLR Not Accepted", "RO",
            "higher-level review rejected because the one-year deadline passed",
            ("we received your request for a higher-level review",),
            ("cannot accept your request for a higher-level review", "time limit to file",
             "no later than one year", "more than one year from the date")),
    DocType("reduction_discontinued", "RO - Proposed Reduction Action Discontinued", "RO",
            "earlier proposal to reduce benefits is cancelled",
            ("proposed reduction", "discontinued our proposed action"),
            ("proposal discontinued", "withdrawn proposal", "decided not to reduce", "no longer propose")),
    DocType("action_discontinued", "RO - Action Discontinued", "RO",
            "VA discontinued action on a claim after withdrawal",
            ("if you did not intend to withdraw", "resubmit your claim"),
            ("discontinued action on your claim",)),
    DocType("supp_claim_withdrawal", "RO - Supplemental Claim Withdrawal", "RO",
            "action discontinued on a Supplemental Claim after written withdrawal",
            ("written withdrawal request",),
            ("discontinued action on your supplemental claim",)),
    DocType("vre_granted", "RO - VR&E Benefits Granted", "RO",
            "Veteran Readiness and Employment benefits granted",
            ("vr&e", "vr&e intake center", "rehabilitation plan")),
    DocType("vre_adjustment", "RO - VR&E Benefits Adjustment", "RO",
            "existing VR&E subsistence or overpayment adjusted",
            ("vr&e", "vr&e intake center"),
            ("subsistence allowance",)),
    DocType("ch31_terminated", "RO - Chapter 31 Benefits Terminated", "RO",
            "Chapter 31 VR&E application or benefits terminated",
            ("vocational rehabilitation counselor", "28-1900", "initial evaluation appointment"),
            ("chapter 31 benefits have been terminated", "have been terminated")),
    DocType("audit_response", "RO - Response to Audit Request", "RO",
            "response to an audit or payment history request",
            ("accounting",), ("audit",)),
    DocType("crdp", "RO - Retroactive CRDP Compensation Entitlement", "RO",
            "retroactive CRDP or CRSC entitlement payment",
            ("dfas", "defense authorization act"), ("crdp", "crsc", "concurrent retirement and disability pay")),
    DocType("summary_of_benefits", "RO - Summary of Benefits", "RO",
            "summary or verification of current benefits, no new decision",
            ("personal claim information", "va benefits information", "commissary privileges",
             "current monthly award amount"),
            ("summary of benefits", "official record of your va entitlement", "verification of va benefits")),
    DocType("privacy_act", "RO - Privacy Act Req. Received", "RO",
            "FOIA or Privacy Act records request received",
            ("freedom of information act", "foia"),
            ("privacy act request", "foia/privacy act request")),
    DocType("no_action_needed", "RO - No Action Needed", "RO",
            "claim received, no action needed from claimant",
            ("we have received your claim", "we will contact you if we need"),
            ("no action needed", "no further action is required")),
    DocType("response_to_status", "RO - Response to Status", "RO",
            "status update on a pending claim, nothing requested",
            ("please allow additional time", "pending results"),
            ("pending results from the examiner", "response to status")),
    DocType("mrrc", "RO - More Info. Needed - MRRC", "RO",
            "private medical records retrieval center requesting medical records",
            ("private medical records", "medical treatment records", "send only medical records"),
            ("private medical records retrieval center", "mrrc", "pmr")),
    DocType("more_info_needed", "RO - More Info Needed", "RO",
            "development letter asking for evidence, forms or an exam",
            ("21-4142", "21-674", "we need additional evidence", "how soon should you send what we need",
             "what the evidence must show"),
            ("what do we still need from you", "how should you submit what we need", "what have we done")),
    DocType("incomplete_forms", "RO - Incomplete Sub Forms", "RO",
            "submitted form incomplete and returned with missing fields",
            ("21-0847", "returning your application"),
            ("is incomplete", "because it was incomplete", "being returned to you because",
             "following fields need to be completed", "application to substitute is incomplete")),
    DocType("form9_not_accepted", "RO - Form 9 Not Accepted", "RO",
            "regional office cannot accept VA Form 9 substantive appeal",
            ("substantive appeal",), ("re:va form 9[^0-9].{0,120}(not accept|cannot accept|unable to accept)",)),
    DocType("predetermination_hearing", "RO - Predetermination Hearing Notice", "RO",
            "regional office predetermination hearing notice",
            ("request a hearing",), ("predetermination hearing",)),
    DocType("soc", "RO - Statement of the Case (SOC)", "RO",
            "legacy Statement of the Case with Form 9 appeal rights",
            ("re:(?<!supplemental )statement of the case",),
            ("re:enclosed is (a|the) .?statement of the case", "you have filed a notice of disagreement")),
    DocType("ssoc", "RO - Supplemental Statement of the Case (SSOC)", "RO",
            "Supplemental Statement of the Case",
            ("ssoc",), ("supplemental statement of the case",)),
    DocType("fee_not_accepted", "RO - Fee Agreement Not Accepted", "RO",
            "direct-pay attorney fee agreement not accepted",
            ("direct-pay fee agreement",), ("re:fee agreement.{0,120}(not accept|cannot accept|unable to accept)",)),
    DocType("attorney_fee_letter", "RO - Attorney Fee Letter", "RO",
            "fee allocation notice withholding attorney fees from past-due benefits",
            ("past-due benefits", "5904", "direct payment", "attorney/agent fees"),
            ("fee allocation notice", "amount withheld for fees", "withheld for attorney fees",
             "re:failed to withhold fee", "entitled to fees from the rating decision")),
    DocType("rep_revoked", "RO - Form 21-22a Revoked", "RO",
            "VA Form 21-22a representation revoked",
            ("appointment of individual as claimant's representative",), ("no longer represent", "has been revoked", "representation has been revoked")),
    DocType("unable_to_comply", "RO - Unable to Comply", "RO",
            "VA unable to comply with representative's exclusive correspondence request",
            ("correspond exclusively",), ("unable to comply",)),
    DocType("enc_examiner_qual", "RO - Enc. Examiners Qualifications", "RO",
            "regional office enclosing examiner qualifications or CV",
            ("curriculum vitae", "credentials"), ("examiner qualifications", "examiner's qualifications")),
    DocType("ro_returned_corr", "RO - Returned Correspondence", "RO",
            "earlier VA letter returned undeliverable and remailed",
            ("undeliverable", "remailed", "address has since been discovered"),
            ("correspondence was returned", "postal service returned")),
    DocType("fiduciary_proposal", "RO - Proposal for Fiduciary", "RO",
            "proposal to rate incompetent and appoint a fiduciary",
            ("what we propose to do", "called a fiduciary"),
            ("propose to rate you incompetent", "re:we propose that you need the help of another person")),
    DocType("fiduciary_decision", "RO - Fiduciary Decision", "RO",
            "VA decided who will serve as fiduciary",
            ("fiduciary contact information",), ("will serve as fiduciary", "decided who will serve", "appointed as fiduciary")),
    DocType("cue_adjustment", "RO - CUE Effective Date Adjustment", "RO",
            "clear and unmistakable error, proposal to correct effective date",
            ("correct the effective date", "proposed effective date"),
            ("re:(there was|we found|we have found|identified) (a )?clear and unmistakable error",)),
    DocType("proposal_reduce", "RO - Proposal to Reduce", "RO",
            "proposal to reduce benefits with 60-day response window",
            ("proposed monthly rate", "proposed reduction", "what we propose to do"),
            ("propose to reduce", "we plan to adjust your", "the proposed adjustment becomes final",
             "re:adjust your va benefits.{0,2}as proposed")),
    DocType("already_on_appeal", "RO - Already on Appeal", "RO",
            "issue already on appeal, cannot be processed separately",
            ("part of that pending appeal",),
            ("already on appeal", "already on an appeal", "already processing a pending appeal",
             "duplicative of a pending")),
    # ---------------- BVA ----------------
    DocType("bva_decision", "BVA - Decision", "BVA",
            "Board decision by a Veterans Law Judge: findings, conclusions, order or remand",
            ("in the appeal of", "remanded", "a veterans law judge at the board"),
            ("findings of fact", "conclusions of law", "reasons and bases", "reasons for remand")),
    DocType("remand_issuance", "BVA - Issuance of Remand Decision", "BVA",
            "short Board notice that a remand was issued, no decision body",
            (), ("remand decision was issued", "issued a remand")),
    DocType("hearing_transcript", "BVA - Hearing Transcript", "BVA",
            "transcript of Board hearing with judge and witness testimony",
            ("member of board", "motion to correct the transcript", "presiding veterans law judge",
             "enclosed is a copy of"),
            ("transcript of hearing", "(oath administered)", "judge:", "re:hearing transcripts? before the board")),
    DocType("hearing_notice", "BVA - Hearing Notice", "BVA",
            "Board hearing scheduled with date, time and join instructions",
            ("bvavirtualhearing", "hearing division", "when to submit evidence", "before your hearing"),
            ("to join your hearing", "to postpone your hearing", "if you miss your hearing",
             "scheduled for a virtual hearing", "scheduled for a hearing")),
    DocType("additional_hearing", "BVA - Option for Additional Hearing", "BVA",
            "Board offers another hearing because the original judge is unavailable",
            ("no longer employed by the board",), ("additional hearing",)),
    DocType("hearing_docket", "BVA - Placed on Hearing Docket (Letter received)", "BVA",
            "appeal placed on Board hearing docket, no hearing date yet",
            ("hearing docket",), ("placed on the hearing docket", "placed your appeal on the hearing docket")),
    DocType("evidence_docket", "BVA - Placed on Evidence Submission Docket (Letter received)", "BVA",
            "appeal placed on evidence submission docket, 90-day window",
            (), ("evidence submission docket",)),
    DocType("direct_docket", "BVA - Placed on Direct Review Docket (Letter received)", "BVA",
            "appeal placed on Board direct review docket",
            (), ("direct review docket",)),
    DocType("returned_resumed", "BVA - Returned and Resumed on Docket", "BVA",
            "appeal returned to the Board and resumed its place on the docket",
            ("returned to the board",), ("resumed its place on the docket", "resumed place on the docket")),
    DocType("aod", "BVA - Advanced on Docket", "BVA",
            "Board advanced the appeal on the docket",
            ("aod",), ("motion to advance", "re:advanced? your appeal on the docket",
                       "re:(granted|denied) (your|the) (motion|request) (to|for) advance")),
    DocType("form10182_not_accepted", "BVA - Form 10182 Not Accepted", "BVA",
            "Board cannot accept VA Form 10182 notice of disagreement",
            ("received your board appeal",), ("re:10182.{0,200}(not accept|cannot accept|unable to accept|untimely)",
                         "re:(not accept|cannot accept|unable to accept).{0,200}10182")),
    DocType("motion_granted", "BVA - Motion Granted", "BVA",
            "Board motion granted",
            ("ruling on motion",), ("re:motion (?!to advance)(?!for advance).{0,100}\\bgranted\\b",)),
    DocType("motion_denied", "BVA - Motion Denied", "BVA",
            "Board motion denied",
            ("ruling on motion",), ("re:motion (?!to advance)(?!for advance).{0,100}\\bdenied\\b",)),
    DocType("motion_dismissed", "BVA - Motion Dismissed", "BVA",
            "Board motion dismissed",
            ("ruling on motion",), ("re:motion (?!to advance)(?!for advance).{0,100}\\bdismissed\\b",)),
    DocType("motion_withdraw_denied", "BVA - Motion to Withdraw Denied", "BVA",
            "motion to withdraw as representative denied",
            ("withdraw as representative",), ("re:motion to withdraw.{0,150}\\bdenied\\b",)),
    DocType("bva_14_day", "BVA - More Info Needed - 14 Day Letter", "BVA",
            "Board 14-day letter asking for information",
            ("14 days",), ("14-day", "within 14 days")),
    DocType("bva_examiner_qual", "BVA - Response to Examiner Qualification Request", "BVA",
            "Board reply to request for examiner CV or credentials",
            ("curriculum vitae", "credentials", "foia.vbaco"), ("board does not gather or maintain",)),
    DocType("rep_discrepancy", "BVA - Discrepancy on Representative", "BVA",
            "Board letter about a representative discrepancy",
            (), ("discrepancy",)),
    DocType("clarification", "BVA - Clarification on Appeal", "BVA",
            "Board asks to clarify which issues are appealed",
            ("clarify",), ("request for clarification", "clarification of your appeal")),
    DocType("aoj_waiver", "BVA - AOJ Waiver Request", "BVA",
            "Board asks whether to waive agency of original jurisdiction review",
            ("waiver of aoj consideration",), ("waiver of regional office review", "aoj waiver")),
    DocType("lane_change", "BVA - Response to Request Appeal Lane Change", "BVA",
            "Board response to request to change appeal docket lane",
            ("change dockets",), ("change the docket", "switch dockets", "request to switch")),
    DocType("unable_to_docket", "BVA - Unable to Docket", "BVA",
            "Board cannot docket the appeal",
            (), ("unable to docket", "cannot docket")),
    DocType("bva_returned_corr", "BVA - Returned Correspondence", "BVA",
            "Board letter remailing returned correspondence",
            ("undeliverable", "remailed"), ("returned by the postal service", "correspondence was returned")),
    DocType("bva_erroneous", "BVA - Erroneous Letter", "BVA",
            "Board says an earlier letter was sent in error",
            ("disregard",), ("administrative error", "erroneous letter",
                             "re:(sent|issued|scheduled|granted|mailed) in error")),
    DocType("bva_status", "BVA - Response to Status Letter", "BVA",
            "Board reply to an appeal status inquiry",
            ("appeal status", "we received your inquiry", "your appeal is currently")),
    # ---------------- fallback ----------------
    DocType("unknown", "Unknown", "Unknown",
            "not a VA letter, unreadable, or none of the listed types"),
]

TYPES_BY_ALIAS = {t.alias: t for t in DOC_TYPES}
TYPES_BY_LABEL = {t.label: t for t in DOC_TYPES}

# Most common types per family in past runs; used to backfill a thin candidate set.
FAMILY_DEFAULTS = {
    "RO": ["rating_decision", "more_info_needed", "mrrc", "ro_decision", "rep_revoked"],
    "BVA": ["bva_decision", "hearing_notice", "hearing_docket", "bva_status", "form10182_not_accepted"],
}


def cue_text(cue: str) -> str:
    return cue[3:] if cue.startswith("re:") else cue


def _compile_cue(cue: str) -> re.Pattern:
    if cue.startswith("re:"):
        return re.compile(cue[3:], re.DOTALL)
    return re.compile(r"(?<![a-z0-9])" + re.escape(cue) + r"(?![a-z0-9])")


COMPILED_CUES = {
    t.alias: [(c, _compile_cue(c), 1) for c in t.cues] + [(c, _compile_cue(c), STRONG_CUE_WEIGHT) for c in t.strong]
    for t in DOC_TYPES
}


# ============================================================
# TEXT: PAGES AND DIGEST
# ============================================================

PAGE_MARKER = re.compile(r"^=+\s*PAGE\s+\d+\s*=+\s*$", re.MULTILINE)


def extract_text(path: str, max_pages: int = 30) -> str:
    if Path(path).suffix.lower() == ".txt":
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    doc = pymupdf.open(path)
    pages = []
    for i in range(min(len(doc), max_pages)):
        text = doc[i].get_text().strip()
        if text:
            pages.append(f"===== PAGE {i + 1} =====\n\n{text}")
    doc.close()
    return "\n\n".join(pages)


def split_pages(text: str) -> list[str]:
    parts = [p.strip() for p in PAGE_MARKER.split(text)]
    return [p for p in parts if p]


def normalize(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


def _useful_lines(page: str) -> list[str]:
    """Drop OCR noise lines such as 'eer', 'Hy D', 'Za)' left over from seals and logos."""
    lines = []
    for line in page.splitlines():
        line = line.strip()
        if sum(ch.isalpha() for ch in line) >= 5 and re.search(r"[A-Za-z]{3,}", line):
            lines.append(line)
    return lines


BLANK_PAGE_MARKER = "[BLANK OR NEAR-BLANK PAGE]"


def content_pages(pages: list[str]) -> list[str]:
    return [p for p in pages if BLANK_PAGE_MARKER not in p]


# OCR mangles the letterhead ("Appeais", "Veterans� Appeals"), so match loosely.
BVA_LETTERHEAD = re.compile(r"board of veterans.{0,3}appea[il]s")
FORM_HEADER = re.compile(r"omb (approved|control)|respondent burden|do not write in this space")


def letterhead_family(pages: list[str]) -> str:
    """Family from the first real page's letterhead. Laya's own family call was right only ~35% of the time."""
    for page in content_pages(pages):
        head = normalize(" ".join(_useful_lines(page)))
        if len(head) < 40:
            continue
        top = head[:260]
        if BVA_LETTERHEAD.search(top):
            return "BVA"
        if FORM_HEADER.search(top):
            return "Unknown"
        return "RO"
    return "Unknown"


def build_digest(pages: list[str], first_page_chars: int = 650, per_page_chars: int = 170,
                 max_pages: int = 8, max_chars: int = 1500) -> str:
    parts = []
    for i, page in enumerate(content_pages(pages)[:max_pages]):
        clean = re.sub(r"\s+", " ", " ".join(_useful_lines(page))).strip()
        if len(clean) < 30:
            continue
        if not parts:
            # Skip the address block: keep the letterhead, then jump to the salutation.
            salutation = re.search(r"\bDear\b", clean)
            if salutation and salutation.start() > 160:
                clean = clean[:160] + " ... " + clean[salutation.start():]
            parts.append(f"p{i + 1}: {clean[:first_page_chars]}")
        else:
            parts.append(f"p{i + 1}: {clean[:per_page_chars]}")
    return " | ".join(parts)[:max_chars]


# ============================================================
# CUE SCORING (full text)
# ============================================================


def cue_scores(full_text_normalized: str) -> dict[str, dict]:
    scores = {}
    for alias, cues in COMPILED_CUES.items():
        matched, score = [], 0
        for cue, pattern, weight in cues:
            if pattern.search(full_text_normalized):
                matched.append(cue_text(cue))
                score += weight
        scores[alias] = {"score": score, "matched": matched}
    return scores


def cue_winner(scores: dict[str, dict]) -> tuple[str | None, int, int]:
    ranked = sorted(scores.items(), key=lambda kv: kv[1]["score"], reverse=True)
    top_alias, top = ranked[0]
    second = ranked[1][1]["score"] if len(ranked) > 1 else 0
    return (top_alias if top["score"] > 0 else None), top["score"], second


# ============================================================
# LAYA QUESTIONS
# ============================================================


def yes_no(instructions: str, yes: str, no: str) -> dict:
    # laya 0.3.7 has no noul `labels` override; a 2-option choice with neutral keys avoids
    # the English checkpoint latching onto the words true/false.
    return {"type": "choice", "instructions": instructions, "criteria": {"A": yes, "B": no}}


STAGE1_QUESTIONS = {
    "hearing_transcript": yes_no(
        "Is this a Board hearing transcript, or a letter enclosing one?",
        "yes, hearing transcript with judge and witness testimony, or its cover letter",
        "no, not a hearing transcript"),
    "rating_narrative": yes_no(
        "Does it contain a regional office Rating Decision?",
        "yes, rating decision with issues, service connection, evaluations or effective dates",
        "no rating decision"),
    "benefits_summary": yes_no(
        "Is it only a summary or verification of current benefits?",
        "yes, benefits summary letter with no new decision",
        "no, it decides, requests or notifies something"),
    "claim_development": yes_no(
        "Does VA ask the claimant to send evidence or forms, or attend an exam?",
        "yes, VA requests evidence, forms, records or an exam",
        "no request for claimant action"),
    "ro_implementing_bva": yes_no(
        "Is a regional office implementing a Board of Veterans' Appeals decision?",
        "yes, regional office letter implementing a Board decision",
        "no"),
    "attorney_fee": yes_no(
        "Is the main purpose attorney or agent fees?",
        "yes, fee agreement, fee allocation, or fees withheld from past-due benefits",
        "no, fees are not the main purpose"),
}

CHECK_NAMES = {
    "hearing_transcript": "hearing transcript",
    "rating_narrative": "rating decision present",
    "benefits_summary": "benefits summary only",
    "claim_development": "claimant action requested",
    "ro_implementing_bva": "RO implementing a Board decision",
    "attorney_fee": "attorney fee related",
}


def stage2_question(aliases: list[str]) -> dict:
    return {
        "document_type": {
            "type": "choice",
            "instructions": "Which VA document type is this mailing?",
            "criteria": {a: TYPES_BY_ALIAS[a].criteria for a in aliases},
        }
    }


# ============================================================
# CLASSIFIER
# ============================================================


def load_agent(long_context: bool = USE_LONG_CONTEXT):
    if long_context:
        agent = laya.load("convaiinnovations/laya", subfolder="multilingual")
        agent.cfg["max_len"] = LONG_CONTEXT_MAX_LEN
        agent.cfg["head_max_len"] = LONG_CONTEXT_HEAD_MAX_LEN
    else:
        agent = laya.load("convaiinnovations/laya")
    return agent


def ranked(probabilities: dict) -> list[tuple[str, float]]:
    return sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)


def pick_candidates(family: str, scores: dict[str, dict]) -> list[str]:
    gated = family in FAMILY_DEFAULTS
    pool = [t.alias for t in DOC_TYPES if t.alias != "unknown" and (not gated or t.family == family)]
    by_cue = sorted((a for a in pool if scores[a]["score"] > 0), key=lambda a: scores[a]["score"], reverse=True)
    candidates = by_cue[:MAX_CUE_CANDIDATES]

    backfill_families = [family] if gated else ["RO", "BVA"]
    for fam in backfill_families:
        for alias in FAMILY_DEFAULTS[fam]:
            if len(candidates) >= MAX_CUE_CANDIDATES:
                break
            if alias not in candidates:
                candidates.append(alias)

    if gated:
        # A strong cue winner from the other family still gets a seat, so a wrong family call
        # (e.g. an RO letter implementing a Board decision) cannot hide the right type.
        other = [t.alias for t in DOC_TYPES if t.family not in (family, "Unknown")]
        best_other = max(other, key=lambda a: scores[a]["score"])
        if scores[best_other]["score"] >= STRONG_CUE_SCORE and best_other not in candidates:
            candidates.append(best_other)

    candidates.append("unknown")
    return candidates


def combine(laya_probs: dict[str, float], scores: dict[str, dict], cue_weight: float = CUE_WEIGHT) -> dict[str, float]:
    capped = {a: min(scores[a]["score"], MAX_CUE_SCORE) for a in laya_probs}
    best_cue = max(capped.values(), default=0) or 1
    return {a: p + cue_weight * capped[a] / best_cue for a, p in laya_probs.items()}


def apply_overrides(pick: str, pick_prob: float, family: str, checks: dict[str, float],
                    scores: dict[str, dict], candidates: list[str]) -> tuple[str, list[str]]:
    path = []
    yes = {k: v >= YES_THRESHOLD for k, v in checks.items()}
    transcript_cue = any(cue_text(c) in scores["hearing_transcript"]["matched"]
                         for c in TYPES_BY_ALIAS["hearing_transcript"].strong)

    # Board decisions cite "hearing transcript before the Board", so transcript cues must at least match the pick's.
    transcript_dominant = scores["hearing_transcript"]["score"] >= scores[pick]["score"]
    if (family in ("BVA", "Unknown") and yes["hearing_transcript"] and transcript_cue and transcript_dominant
            and pick != "hearing_transcript"):
        path.append(f"hearing-transcript check {checks['hearing_transcript']:.2f} plus transcript headers "
                    f"-> BVA - Hearing Transcript (was {TYPES_BY_ALIAS[pick].label})")
        return "hearing_transcript", path

    if (family == "RO" and yes["ro_implementing_bva"] and yes["rating_narrative"]
            and pick in ("bva_decision", "ro_decision")):
        path.append(f"RO implementing a Board decision with a rating narrative -> RO - Rating Decision "
                    f"(was {TYPES_BY_ALIAS[pick].label})")
        return "rating_decision", path

    if (yes["benefits_summary"] and checks["rating_narrative"] < 0.5
            and scores["summary_of_benefits"]["matched"] and pick in ("rating_decision", "ro_decision")):
        path.append(f"benefits-summary check {checks['benefits_summary']:.2f} with no rating narrative "
                    f"-> RO - Summary of Benefits (was {TYPES_BY_ALIAS[pick].label})")
        return "summary_of_benefits", path

    return pick, path


def build_reason(result: dict) -> str:
    parts = [f"The first page letterhead reads as {result['family']}."]
    scores = result["combined_scores"]
    pick, second = result["combined_label"], result["second_label"]
    parts.append(
        f"Among {len(result['candidates'])} candidates chosen from keyword cues, '{pick}' scored highest "
        f"({scores[pick]:.2f}: Laya probability {result['top_probability']:.2f} plus keyword evidence) vs "
        f"'{second}' ({scores[second]:.2f}, Laya {result['second_probability']:.2f})."
    )
    if result["laya_label"] != pick:
        parts.append(f"Laya alone preferred '{result['laya_label']}' at "
                     f"{max(result['laya_probabilities'].values()):.2f}, but it had weaker keyword support.")
    if result["gap"] < 0.20:
        parts.append("The top two were close.")
    if result["matched_cues"]:
        parts.append("Matched cues for the final type: " + ", ".join(f"'{c}'" for c in result["matched_cues"][:5]) + ".")
    else:
        parts.append("No keyword cues matched the final type.")
    flags = [f"{CHECK_NAMES[k]} {v:.2f}" for k, v in result["checks"].items() if v >= YES_THRESHOLD]
    if flags:
        parts.append("Yes/no checks above threshold: " + "; ".join(flags) + ".")
    for step in result["decision_path"]:
        parts.append("Override: " + step + ".")
    return " ".join(parts)


def classify_document(agent, ocr_text: str) -> dict:
    pages = split_pages(ocr_text) or [ocr_text]
    digest = build_digest(pages)
    scores = cue_scores(normalize(ocr_text))

    family = letterhead_family(pages)
    stage1 = agent.predict(digest, STAGE1_QUESTIONS)["answers"]
    checks = {k: stage1[k]["probabilities"]["A"] for k in CHECK_NAMES}

    candidates = pick_candidates(family, scores)
    stage2 = agent.predict(digest, stage2_question(candidates))["answers"]["document_type"]
    laya_probs = stage2["probabilities"]
    laya_pick = ranked(laya_probs)[0][0]

    combined = combine(laya_probs, scores)
    order = ranked(combined)
    pick, second = order[0][0], order[1][0]

    final, decision_path = apply_overrides(pick, laya_probs[pick], family, checks, scores, candidates)
    final_type = TYPES_BY_ALIAS[final]

    result = {
        "family": family,
        "document_type": final_type.label,
        "confidence": stage2["confidence"],
        "laya_label": TYPES_BY_ALIAS[laya_pick].label,
        "combined_label": TYPES_BY_ALIAS[pick].label,
        "top_probability": laya_probs[pick],
        "second_label": TYPES_BY_ALIAS[second].label,
        "second_probability": laya_probs[second],
        "combined_scores": {TYPES_BY_ALIAS[a].label: round(s, 4) for a, s in order},
        "gap": round(combined[pick] - combined[second], 4),
        "laya_probabilities": laya_probs,
        "cue_by_candidate": {a: scores[a]["score"] for a in candidates},
        "candidates": [TYPES_BY_ALIAS[a].label for a in candidates],
        "matched_cues": scores[final]["matched"],
        "cue_label": TYPES_BY_ALIAS[cue_winner(scores)[0]].label if cue_winner(scores)[0] else "Unknown",
        "checks": checks,
        "is_attorney_fee_related": checks["attorney_fee"] >= YES_THRESHOLD
                                   or final in ("fee_not_accepted", "attorney_fee_letter"),
        "decision_path": decision_path,
    }
    result["reason"] = build_reason(result)
    return result


def print_result(name: str, r: dict) -> None:
    print(f"File: {name}")
    print(f"Family (letterhead): {r['family']}")
    print(f"Document type: {r['document_type']}")
    print(f"Laya confidence (model only): {r['confidence']:.2f}")
    scores = r["combined_scores"]
    print(f"Top: {r['combined_label']} ({scores[r['combined_label']]:.2f}) | "
          f"Second: {r['second_label']} ({scores[r['second_label']]:.2f}) | Gap: {r['gap']:.2f}")
    print(f"Laya alone: {r['laya_label']} ({max(r['laya_probabilities'].values()):.2f})")
    print(f"Matched cues: {', '.join(r['matched_cues'][:8]) or 'none'}")
    print(f"Overrides applied: {'; '.join(r['decision_path']) or 'none'}")
    print(f"Attorney fee related: {r['is_attorney_fee_related']}")
    print(f"Reason: {r['reason']}")
    print()


# ============================================================
# EVALUATION
# ============================================================

EVAL_CASES = [
    (r"D:\Prevail\laya\testing output\BVA-Hearing-Transcript__20260924_145821\split_0001\ocr_full.txt",
     "BVA - Hearing Transcript"),
    (r"D:\Prevail\laya\another\document.txt", "RO - Decision"),
]

EVAL_ROOTS = [
    r"D:\Prevail\pdf-automation",
    r"D:\Prevail\duplicate flow",
    r"D:\Prevail\laya\testing output",
]


def canonical_label(label: str) -> str:
    label = label.replace("\u2013", "-").replace("\u2014", "-").strip()
    if label.startswith("RO - Returned Correspondence"):
        return "RO - Returned Correspondence"
    return label


def discover_labeled_cases(roots: list[str]) -> list[tuple[str, str]]:
    cases, seen = [], set()
    for root in roots:
        for dirpath, _dirs, files in os.walk(root):
            if "result.json" not in files or "ocr_full.txt" not in files:
                continue
            try:
                with open(os.path.join(dirpath, "result.json"), encoding="utf-8") as f:
                    label = (json.load(f).get("llm_extraction") or {}).get("document_type")
                ocr_path = os.path.join(dirpath, "ocr_full.txt")
                digest = hashlib.sha1(Path(ocr_path).read_bytes()).hexdigest()
            except (OSError, ValueError):
                continue
            if label and digest not in seen:
                seen.add(digest)
                cases.append((ocr_path, canonical_label(label)))
    return cases


def sample_per_label(cases: list[tuple[str, str]], per_label: int, seed: int = 0) -> list[tuple[str, str]]:
    by_label = defaultdict(list)
    for path, label in cases:
        by_label[label].append((path, label))
    rng = random.Random(seed)
    picked = []
    for label in sorted(by_label):
        items = sorted(by_label[label])
        picked.extend(rng.sample(items, min(per_label, len(items))))
    return picked


def run_eval(agent, per_label: int, fixed_only: bool, seed: int = 0, dump: str | None = None) -> None:
    cases = [(p, l) for p, l in EVAL_CASES if os.path.exists(p)]
    if not fixed_only:
        print("Discovering labeled splits...", flush=True)
        discovered = discover_labeled_cases(EVAL_ROOTS)
        fixed_paths = {os.path.normcase(p) for p, _ in cases}
        cases += [c for c in sample_per_label(discovered, per_label, seed)
                  if os.path.normcase(c[0]) not in fixed_paths]
    print(f"Evaluating {len(cases)} documents\n", flush=True)

    dump_file = open(dump, "w", encoding="utf-8") if dump else None
    totals = Counter()
    misses = Counter()
    for i, (path, expected) in enumerate(cases, 1):
        r = classify_document(agent, extract_text(path))
        if dump_file:
            record = {"path": path, "expected": expected, **{k: r[k] for k in (
                "family", "document_type", "laya_label", "combined_label", "cue_label",
                "laya_probabilities", "cue_by_candidate", "checks", "decision_path")}}
            dump_file.write(json.dumps(record) + "\n")
            dump_file.flush()
        hits = {
            "final": r["document_type"] == expected,
            "laya": r["laya_label"] == expected,
            "combined": r["combined_label"] == expected,
            "cues": r["cue_label"] == expected,
            "family": expected == "Unknown" or TYPES_BY_LABEL.get(expected, DOC_TYPES[-1]).family == r["family"],
            "in_candidates": expected in r["candidates"],
        }
        totals.update(k for k, v in hits.items() if v)
        if not hits["final"]:
            misses[(expected, r["document_type"])] += 1
        status = "PASS" if hits["final"] else "FAIL"
        name = Path(path).parent.name if Path(path).name == "ocr_full.txt" else Path(path).name
        print(f"[{i:3}/{len(cases)}] {status}  expected={expected} | got={r['document_type']} "
              f"| laya={r['laya_label']} ({r['top_probability']:.2f}) | family={r['family']} "
              f"| override={'yes' if r['decision_path'] else 'no'} | {name}", flush=True)

    if dump_file:
        dump_file.close()
    n = max(len(cases), 1)
    print("\n=== Accuracy ===")
    print(f"Final (combined + overrides): {totals['final']}/{n} = {totals['final'] / n:.1%}")
    print(f"Laya + keyword combined:  {totals['combined']}/{n} = {totals['combined'] / n:.1%}")
    print(f"Laya stage-2 pick alone:  {totals['laya']}/{n} = {totals['laya'] / n:.1%}")
    print(f"Keyword cues alone:       {totals['cues']}/{n} = {totals['cues'] / n:.1%}")
    print(f"Family correct:           {totals['family']}/{n} = {totals['family'] / n:.1%}")
    print(f"Expected type in candidates: {totals['in_candidates']}/{n} = {totals['in_candidates'] / n:.1%}")
    if misses:
        print("\nMost common misses (expected -> got):")
        for (exp, got), count in misses.most_common(15):
            print(f"  {count:3}  {exp} -> {got}")


# ============================================================
# ENTRY POINT
# ============================================================

DEFAULT_INPUT = r"D:\Prevail\laya\testing output\BVA_-_Motion_Dismissed__20260925_133551\split_0001\ocr_full.txt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify VA mail document type with Laya.")
    parser.add_argument("paths", nargs="*", help="PDF or OCR .txt files to classify")
    parser.add_argument("--eval", action="store_true", help="evaluate against labeled past runs")
    parser.add_argument("--per-label", type=int, default=2, help="documents sampled per label in --eval")
    parser.add_argument("--fixed-only", action="store_true", help="--eval only on EVAL_CASES")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed for --eval")
    parser.add_argument("--dump", help="write per-document --eval records to this JSONL file")
    parser.add_argument("--long-context", action="store_true", default=USE_LONG_CONTEXT,
                        help="use the multilingual checkpoint with a longer window")
    args = parser.parse_args()

    agent = load_agent(args.long_context)

    if args.eval:
        run_eval(agent, args.per_label, args.fixed_only, args.seed, args.dump)
        return

    for path in args.paths or [DEFAULT_INPUT]:
        text = extract_text(path)
        if not text:
            print(f"File: {Path(path).name}\nNo text extracted (scanned PDF?). Pass the OCR .txt instead.\n")
            continue
        print_result(Path(path).name, classify_document(agent, text))


if __name__ == "__main__":
    sys.exit(main())
