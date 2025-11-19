"""
main_pipeline.py — Hybrid pipeline with safe response fallback

Changes from your version:
- Keeps the full pipeline (multi-task, NER, summarizer, semantic search, routing)
- Tries to generate a response with the fine-tuned Seq2Seq responder (if available)
- If generation fails or yields an empty/invalid output, returns a canned/template response
  based on the predicted intent (so pipelines and UI never see a missing suggested_response)
- Cleans up some duplicate calls and adds safe guards around missing models/files
"""

import torch
import spacy
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
import faiss
import sys
import os

# --- Patch for AdamW deprecation (keeps compatibility) ---
try:
    from transformers import AdamW
except Exception:
    import torch.optim as optim
    sys.modules['transformers'].AdamW = optim.AdamW
# -----------------------------------

# -------------------------------
# Paths / Config (adjust if needed)
# -------------------------------
MULTITASK_PATH = "models/multitask_ticket_model/best_model.pt"
NER_PATH = "models/ner_model/model-best"
SUM_PATH = "models/ticket_summarizer_model"
RESP_PATH = "models/ticket_response_generator_model"
SEM_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_PATH = "models/semantic_index/faiss_index.idx"
HISTORY_CSV = "customer_support_tickets_with_summary.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------
# Load Multi-Task Model (from your training script)
# -------------------------------
from train_multitask_ticket_model import MultiTaskClassifier  # your training file

if not os.path.exists(MULTITASK_PATH):
    raise FileNotFoundError(f"Multi-task checkpoint not found at {MULTITASK_PATH}")

ckpt = torch.load(MULTITASK_PATH, map_location=DEVICE)
mt_cfg = ckpt.get("config", {})
topic2id = ckpt["topic2id"]
sent2id = ckpt["sent2id"]
urg2id = ckpt["urg2id"]

id2topic = {v: k for k, v in topic2id.items()}
id2sent = {v: k for k, v in sent2id.items()}
id2urg = {v: k for k, v in urg2id.items()}

mt_tokenizer = AutoTokenizer.from_pretrained(mt_cfg.get("model_name", "distilbert-base-uncased"))
mt_model = MultiTaskClassifier(
    model_name=mt_cfg.get("model_name", "distilbert-base-uncased"),
    n_topic=len(topic2id),
    n_sent=len(sent2id),
    n_urg=len(urg2id)
)
mt_model.load_state_dict(ckpt["model_state_dict"])
mt_model.to(DEVICE).eval()

# -------------------------------
# Load spaCy NER (optional)
# -------------------------------
try:
    ner_nlp = spacy.load(NER_PATH) if os.path.exists(NER_PATH) else None
    if ner_nlp is None:
        print("[WARN] spaCy NER model not found; NER will be skipped.")
except Exception as e:
    ner_nlp = None
    print(f"[WARN] spaCy NER load failed: {e}. NER will be skipped.")

# -------------------------------
# Load summarizer (required)
# -------------------------------
try:
    summ_tokenizer = AutoTokenizer.from_pretrained(SUM_PATH)
    summ_model = AutoModelForSeq2SeqLM.from_pretrained(SUM_PATH).to(DEVICE).eval()
except Exception as e:
    summ_tokenizer = None
    summ_model = None
    print(f"[WARN] Summarizer model not loaded from {SUM_PATH}: {e}. Summarization will use text fallback.")

# -------------------------------
# Load response generator (optional)
# -------------------------------
try:
    resp_tokenizer = AutoTokenizer.from_pretrained(RESP_PATH)
    resp_model = AutoModelForSeq2SeqLM.from_pretrained(RESP_PATH).to(DEVICE).eval()
except Exception as e:
    resp_tokenizer = None
    resp_model = None
    print(f"[WARN] Response generator not loaded from {RESP_PATH}: {e}. Will use canned responses.")

# -------------------------------
# Load Sentence-BERT + FAISS index for semantic search (optional)
# -------------------------------
try:
    sem_model = SentenceTransformer(SEM_MODEL_NAME)
except Exception as e:
    sem_model = None
    print(f"[WARN] SentenceTransformer load failed: {e}. Semantic search will be skipped.")

if os.path.exists(INDEX_PATH):
    try:
        index = faiss.read_index(INDEX_PATH)
    except Exception as e:
        index = None
        print(f"[WARN] Faiss index read failed: {e}. Semantic search disabled.")
else:
    index = None
    print("[WARN] Faiss index not found; semantic search disabled.")

# -------------------------------
# Load historical tickets CSV (optional)
# -------------------------------
if os.path.exists(HISTORY_CSV):
    history_df = pd.read_csv(HISTORY_CSV)
else:
    history_df = pd.DataFrame(columns=["Ticket ID", "Ticket Text", "summary", "Resolution"])
    print(f"[WARN] History CSV {HISTORY_CSV} not found; semantic retrieval will return empty list.")

# Normalize history_df columns
if "text" in history_df.columns:
    history_df["Ticket Text"] = history_df["text"]
elif "Ticket Description" in history_df.columns:
    history_df["Ticket Text"] = history_df["Ticket Description"]

if "summary" not in history_df.columns:
    history_df["summary"] = ""

if "Resolution" not in history_df.columns:
    history_df["Resolution"] = ""

# ==================================================
# Helper functions (classification, NER, summary)
# ==================================================
def classify_ticket(text: str):
    enc = mt_tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=mt_cfg.get("max_len", 256),
        return_tensors="pt"
    ).to(DEVICE)
    with torch.no_grad():
        t_logits, s_logits, u_logits = mt_model(enc["input_ids"], enc["attention_mask"])
    topic_idx = int(torch.argmax(t_logits, dim=-1).cpu().item())
    sent_idx = int(torch.argmax(s_logits, dim=-1).cpu().item())
    urg_idx = int(torch.argmax(u_logits, dim=-1).cpu().item())
    return id2topic.get(topic_idx, "other"), id2sent.get(sent_idx, "neutral"), id2urg.get(urg_idx, "low")

def extract_entities(text: str):
    if ner_nlp is None:
        return {}
    doc = ner_nlp(text)
    return {ent.label_: ent.text for ent in doc.ents}

def summarize_ticket(text: str, max_len: int = 60):
    # If summarizer available, use it with safe try/except
    if summ_model is None or summ_tokenizer is None:
        # fallback: first sentence or truncated text
        s = text.strip().split("\n")[0]
        if len(s) > 140:
            s = s[:140].rsplit(" ", 1)[0] + "..."
        return s
    try:
        inputs = summ_tokenizer("summarize: " + text, return_tensors="pt", truncation=True, padding=True, max_length=512).to(DEVICE)
        with torch.no_grad():
            out_ids = summ_model.generate(
                **inputs,
                max_length=max_len,
                min_length=8,
                num_beams=4,
                length_penalty=2.0,
                early_stopping=True,
            )
        summary = summ_tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
        if not summary:
            # fallback to first sentence
            return text.strip().split(".")[0]
        return summary
    except Exception as e:
        # On generation error, fallback to first sentence/truncated text
        print(f"[WARN] Summarizer generation failed: {e}")
        s = text.strip().split("\n")[0]
        if len(s) > 140:
            s = s[:140].rsplit(" ", 1)[0] + "..."
        return s

# ==================================================
# Response generation + robust canned fallback
# ==================================================
def generate_response_model(intent: str, text: str):
    """
    Attempt to generate an AI response using the Seq2Seq model.
    Returns None on failure or if output is empty/invalid.
    """
    if resp_model is None or resp_tokenizer is None:
        return None

    prompt = f"intent: {intent}\ninput: {text}\nresponse:"
    try:
        encoding = resp_tokenizer(prompt, return_tensors="pt", truncation=True, padding=True, max_length=512).to(DEVICE)
        with torch.no_grad():
            out_ids = resp_model.generate(
                **encoding,
                max_length=180,
                num_beams=4,
                length_penalty=1.0,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
        out = resp_tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
        # Basic cleaning: remove accidental echo of prompt
        if out.lower().startswith("intent:") or out.lower().startswith("response:"):
            # try to split out actual response
            if "response:" in out.lower():
                out = out.split("response:", 1)[-1].strip()
            else:
                # remove the first line if it looks like prompt echo
                out_lines = out.splitlines()
                if len(out_lines) > 1:
                    out = "\n".join(out_lines[1:]).strip()
        # If output is too short or obviously garbage, treat as failure
        if len(out) < 5:
            return None
        return out
    except Exception as e:
        print(f"[WARN] Response generation failed: {e}")
        return None

def canned_response(intent: str, text: str, entities: dict):
    """
    Template-based fallback responses for common intents.
    You can expand templates or make them parametric (inserting username, invoice ID etc).
    """
    intent_lower = str(intent).lower()
    # Try to pick up some entities for personalization
    username = entities.get("USERNAME") or entities.get("user") or ""
    invoice = entities.get("INVOICE_NUMBER") or entities.get("ORDER_ID") or ""
    amount = entities.get("AMOUNT") or ""
    # Basic personalization
    name_part = f"Hi {username}," if username else "Hi there,"
    if "password" in intent_lower or "technical" in intent_lower or "login" in intent_lower:
        return (
            f"{name_part} we're sorry you're having trouble logging in. "
            "Please try resetting your password using the link in your account settings. "
            "If that doesn't work, reply and we'll escalate to technical support."
        )
    if "refund" in intent_lower or "billing" in intent_lower or "invoice" in intent_lower:
        amt_part = f" for {amount}" if amount else ""
        inv_part = f" (Invoice {invoice})" if invoice else ""
        return (
            f"{name_part} thanks for contacting billing{inv_part}. "
            f"We're looking into your charge{amt_part} and will update you shortly. "
            "If the charge is confirmed as duplicate, we'll issue a refund as soon as possible."
        )
    if "cancel" in intent_lower or "cancellation" in intent_lower:
        return (
            f"{name_part} we're sorry to hear you'd like to cancel. "
            "Please confirm the account or order you'd like cancelled and we'll process the request and confirm next steps."
        )
    if "product" in intent_lower or "sales" in intent_lower:
        return (
            f"{name_part} thanks for your interest! Our sales team will reach out with product details and availability. "
            "If you'd like, include preferred shipping region and any questions you have about the product."
        )
    # Generic fallback
    return (
        f"{name_part} thanks for reaching out. We've received your message and will respond shortly. "
        "If this is urgent, please mark as urgent and we'll prioritize it."
    )

def get_suggested_response(intent: str, text: str, entities: dict):
    """
    Try model generation first; if unavailable / empty / error -> use canned_response.
    """
    # 1) Try seq2seq model
    generated = generate_response_model(intent, text)
    if generated:
        return generated
    # 2) Fallback to canned/template
    return canned_response(intent, text, entities)

# ==================================================
# Semantic search helper
# ==================================================
def find_similar_tickets(query_text: str, top_k: int = 3):
    if index is None or sem_model is None or history_df.empty:
        return []
    try:
        q_emb = sem_model.encode(query_text, convert_to_numpy=True).astype("float32")
        D, I = index.search(np.array([q_emb]), top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(history_df):
                continue
            row = history_df.iloc[idx]
            results.append({
                "ticket_id": row.get("Ticket ID", ""),
                "similar_text": row.get("Ticket Text", ""),
                "summary": row.get("summary", ""),
                "resolution": row.get("Resolution", ""),
                "similarity": float(score)
            })
        return results
    except Exception as e:
        print(f"[WARN] Semantic search failed: {e}")
        return []

# ==================================================
# Priority scoring & routing
# ==================================================
def compute_priority(topic, sentiment, urgency, customer_value="standard"):
    base_score = {"low": 1, "medium": 2, "high": 3}.get(urgency, 1)
    sent_boost = 1 if sentiment == "angry" else 0
    cust_boost = 1 if str(customer_value).lower() in ["vip", "gold", "premium"] else 0
    return base_score + sent_boost + cust_boost

def route_ticket(topic, priority):
    t = str(topic).lower()
    if "billing" in t or "refund" in t:
        return "Finance Team" if priority >= 3 else "Finance (Standard)"
    if "technical" in t or "password" in t or "login" in t:
        return "Tech Escalations" if priority >= 3 else "Technical Support"
    if "sales" in t or "product" in t:
        return "Sales Priority" if priority >= 3 else "Sales Department"
    return "General Support"

# ==================================================
# Intent mapping (for nicer templates)
# ==================================================
intent_map = {
    "Technical Issue": "Technical Support Issue",
    "Billing Inquiry": "Billing Question",
    "Refund Request": "Refund Request",
    "Cancellation Request": "Cancellation Request",
    "Product Inquiry": "Product Inquiry"
}

# ==================================================
# Unified pipeline entrypoint
# ==================================================
def process_ticket(text: str, customer_value: str = "standard"):
    # 1) Model predictions
    topic, sentiment, urgency = classify_ticket(text)

    # 2) Rule-based adjustments
    # (these functions are defined previously in your code or you can adapt them here)
    try:
        # Use simple keyword-driven refine; if functions not defined elsewhere adapt as needed
        # For brevity, assume adjust_topic/adjust_sentiment/adjust_urgency exist in global scope
        # If they don't, skip them (keep the model predictions)
        topic = adjust_topic(text, topic)  # you have this function in your code base
        sentiment = adjust_sentiment(text, sentiment)
        urgency = adjust_urgency(text, urgency)
    except Exception:
        # If your adjust_* functions are not present, continue with model outputs
        pass

    # 3) Entities, summary, similar tickets
    entities = extract_entities(text)
    summary = summarize_ticket(text)
    similar = find_similar_tickets(text, top_k=3)

    # 4) Suggested response: try model, fallback to canned
    # Map topic to intent string for generation/templates
    intent = intent_map.get(topic, topic)
    suggested_response = get_suggested_response(intent, text, entities)

    # 5) Priority + routing
    priority = compute_priority(topic, sentiment, urgency, customer_value)
    assigned_team = route_ticket(topic, priority)

    # 6) Return unified result
    return {
        "topic": topic,
        "sentiment": sentiment,
        "urgency": urgency,
        "priority_score": priority,
        "assigned_team": assigned_team,
        "entities": entities,
        "summary": summary,
        "suggested_response": suggested_response,
        "similar_tickets": similar
    }

# ==================================================
# CLI demo
# ==================================================
if __name__ == "__main__":
    demo_text = (
        "Hi, I’ve been charged twice for invoice INV-1290. "
        "Please refund the extra $199.99 immediately. "
        "My username is 'alex_m' and I’m really frustrated."
    )
    out = process_ticket(demo_text, customer_value="gold")
    import json
    print(json.dumps(out, indent=2))

