"""
main_pipeline.py — Updated with Smart Rule-based Adjustments

Unified Customer Support AI Pipeline
------------------------------------
1️⃣ Multi-task Classification → Topic, Sentiment, Urgency  
2️⃣ Rule-based correction for Topic, Sentiment, Urgency  
3️⃣ Key Information Extraction (NER)  
4️⃣ Ticket Summarization  
5️⃣ Automated Response Generation  
6️⃣ Ticket Similarity Search (Semantic Search)  
7️⃣ Priority Ranking & Smart Routing
"""

import torch
import spacy
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
import faiss
import sys
import types

# --- Patch for AdamW deprecation ---
try:
    from transformers import AdamW
except ImportError:
    import torch.optim as optim
    sys.modules['transformers'].AdamW = optim.AdamW
# -----------------------------------

# -------------------------------
# Step 1: Load Multi-Task Model
# -------------------------------
from train_multitask_ticket_model import MultiTaskClassifier

MULTITASK_PATH = "models/multitask_ticket_model/best_model.pt"
ckpt = torch.load(MULTITASK_PATH, map_location="cpu")

mt_cfg = ckpt["config"]
topic2id = ckpt["topic2id"]
sent2id = ckpt["sent2id"]
urg2id = ckpt["urg2id"]

id2topic = {v: k for k, v in topic2id.items()}
id2sent = {v: k for k, v in sent2id.items()}
id2urg = {v: k for k, v in urg2id.items()}

mt_tokenizer = AutoTokenizer.from_pretrained(mt_cfg["model_name"])
mt_model = MultiTaskClassifier(
    mt_cfg["model_name"],
    len(topic2id),
    len(sent2id),
    len(urg2id)
)
mt_model.load_state_dict(ckpt["model_state_dict"])
mt_model.eval()

# -------------------------------
# Step 2: Load NER Model (spaCy)
# -------------------------------
NER_PATH = "models/ner_model/model-best"
try:
    ner_nlp = spacy.load(NER_PATH)
except:
    ner_nlp = None
    print("⚠ spaCy NER model not found. NER will be skipped.")

# -------------------------------
# Step 3: Load Summarizer (T5/BART)
# -------------------------------
SUM_PATH = "models/ticket_summarizer_model"
summ_tokenizer = AutoTokenizer.from_pretrained(SUM_PATH)
summ_model = AutoModelForSeq2SeqLM.from_pretrained(SUM_PATH)

# -------------------------------
# Step 4: Load Response Generator (T5)
# -------------------------------
RESP_MODEL_PATH = "models/ticket_response_generator_model"
resp_tokenizer = AutoTokenizer.from_pretrained(RESP_MODEL_PATH)
resp_model = AutoModelForSeq2SeqLM.from_pretrained(RESP_MODEL_PATH)

# -------------------------------
# Step 5: Semantic Search (FAISS + Sentence-BERT)
# -------------------------------
SEM_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
sem_model = SentenceTransformer(SEM_MODEL_NAME)

INDEX_PATH = "models/semantic_index/faiss_index.idx"
index = faiss.read_index(INDEX_PATH)

# ------------------------------------
# Load Historical Ticket Data
# ------------------------------------
DATA_PATH = "customer_support_tickets_with_summary.csv"
history_df = pd.read_csv(DATA_PATH)

if "text" in history_df.columns:
    history_df["Ticket Text"] = history_df["text"]
elif "Ticket Description" in history_df.columns:
    history_df["Ticket Text"] = history_df["Ticket Description"]
else:
    raise ValueError("Dataset must include a 'text' or 'Ticket Description' column.")

if "Resolution" not in history_df.columns:
    history_df["Resolution"] = ""

if "summary" not in history_df.columns:
    history_df["summary"] = ""

# ==================================================
# 🔧 Helper Functions
# ==================================================
def classify_ticket(text: str):
    """Predict topic, sentiment, urgency"""
    enc = mt_tokenizer(
        text, truncation=True, padding="max_length",
        max_length=mt_cfg.get("max_len", 256), return_tensors="pt"
    )
    with torch.no_grad():
        t_logits, s_logits, u_logits = mt_model(enc["input_ids"], enc["attention_mask"])
        topic_pred = torch.argmax(t_logits, dim=-1).item()
        sent_pred = torch.argmax(s_logits, dim=-1).item()
        urg_pred = torch.argmax(u_logits, dim=-1).item()
    return id2topic[topic_pred], id2sent[sent_pred], id2urg[urg_pred]

# -------------------------------
# 🧠 Rule-based Adjustments
# -------------------------------
import re

# -------------------------------
# 🔧 COMPILED REGEX PATTERNS
# -------------------------------
PAT_TECH = re.compile(r'\b(error|issue|bug|crash|technical|problem|not working|unable to|can\'t|cannot|password reset|token expired|system down|fail|failed|broken|stopped working|crashing)\b', re.I)

PAT_CANCEL = re.compile(r'\b(cancel|cancellation|terminate|end subscription|stop service|discontinue|close my account)\b', re.I)

PAT_REFUND = re.compile(r'\b(refund|return my money|charged twice|double charged|unauthorized charge|money back|overcharged)\b', re.I)

PAT_SALES = re.compile(
    r'\b(available|availability|price|pricing|buy|purchase|order|stock|in stock|out of stock|shipping|ship|delivery|deliver|preorder|pre-order|store|catalog|where to buy|how to buy|product)\b',
    re.I
)

PAT_BILLING = re.compile(
    r'\b(invoice|billing|payment|charge|charged|bill|due date|amount|fees|credit card|overdue)\b',
    re.I
)

# -------------------------------
# 🚀 FIXED TOPIC ADJUSTMENT
# -------------------------------
def adjust_topic(text: str, predicted_topic: str) -> str:
    """
    Improved rule-based override for topic classification.
    PRIORITY:
      1. Technical
      2. Cancellation
      3. Refund
      4. Sales/Product Inquiry
      5. Billing
      6. Fallback → Model prediction
    """

    t = text.lower()

    # 1) TECHNICAL — highest priority
    if PAT_TECH.search(t):
        return "Technical Issue"

    # 2) CANCELLATION
    if PAT_CANCEL.search(t):
        return "Cancellation Request"

    # 3) REFUND
    if PAT_REFUND.search(t):
        return "Refund Request"

    # 4) SALES / PRODUCT
    if PAT_SALES.search(t):
        return "Product Inquiry"

    # 5) BILLING
    if PAT_BILLING.search(t):
        return "Billing Inquiry"

    # 6) FALLBACK
    return predicted_topic


def adjust_sentiment(text, predicted_sent):
    """Detect rich sentiment cues from real-world customer language."""
    t = text.lower()

    # -----------------------------
    # STRONG ANGER / NEGATIVE
    # -----------------------------
    angry_keywords = [
        "angry", "frustrated", "furious", "upset", "annoyed",
        "ridiculous", "unacceptable", "disappointed", "this is a joke",
        "not happy", "terrible", "worst", "immediately", "fix this now",
        "can't believe", "why is this happening", "tired of this", "again?"
    ]
    if any(w in t for w in angry_keywords):
        return "angry"

    # -----------------------------
    # MILD NEGATIVE / FRUSTRATION
    # -----------------------------
    frustration_cues = [
        "concern", "issue", "problem", "this is causing trouble",
        "inconvenient", "delayed", "delay", "still waiting", "not working"
    ]
    if any(w in t for w in frustration_cues):
        return "neutral" if predicted_sent != "angry" else "angry"

    # -----------------------------
    # POLITE / POSITIVE
    # -----------------------------
    polite_keywords = [
        "please", "thank you", "thanks", "appreciate", "kindly",
        "would be helpful", "great", "awesome", "help me with"
    ]
    if any(w in t for w in polite_keywords):
        # If text is both polite + urgent, keep neutral
        if predicted_sent == "angry":
            return "neutral"
        return "positive"

    # -----------------------------
    # CUSTOMER APOLOGIZING (neutral/positive)
    # -----------------------------
    apologetic_cues = [
        "sorry", "apologies", "my bad", "i may be wrong"
    ]
    if any(w in t for w in apologetic_cues):
        return "positive"

    # -----------------------------
    # NEUTRAL INFORMATIVE
    # -----------------------------
    neutral_keywords = [
        "info", "information", "request", "status", "update",
        "follow up", "checking", "just want to know", "inquiry"
    ]
    if any(w in t for w in neutral_keywords):
        return "neutral"

    # Default
    return predicted_sent


def adjust_urgency(text, predicted_urg):
    """Detect urgency level (high / medium / low) from text expressions"""
    t = text.lower()

    # High urgency: critical or immediate action required
    if any(w in t for w in [
        "urgent", "immediately", "asap", "critical", "now", "right away",
        "emergency", "cannot access", "stopped working", "down"
    ]):
        return "high"

    # Medium urgency: needs attention soon, but not emergency
    if any(w in t for w in [
        "soon", "quick", "priority", "as early as possible", "whenever possible", "please look"
    ]):
        return "medium"

    # Low urgency: informational, feedback, or non-blocking requests
    if any(w in t for w in [
        "just checking", "no rush", "whenever you can", "for your information",
        "fyi", "not urgent", "take your time", "minor"
    ]):
        return "low"

    # Default to model prediction if no explicit cues found
    return predicted_urg

# -------------------------------
# Summarization / Response / NER
# -------------------------------
def extract_entities(text: str):
    if ner_nlp is None:
        return {}
    doc = ner_nlp(text)
    return {ent.label_: ent.text for ent in doc.ents}

def summarize_ticket(text: str, max_len: int = 60):
    inputs = summ_tokenizer(text, truncation=True, return_tensors="pt", padding=True)
    with torch.no_grad():
        summary_ids = summ_model.generate(inputs["input_ids"],
                                          max_length=max_len,
                                          num_beams=4,
                                          early_stopping=True)
    return summ_tokenizer.decode(summary_ids[0], skip_special_tokens=True)

# -------------------------------
# Rule-Based Suggested Responses (Option 2)
# -------------------------------
def generate_response(intent: str, text: str):
    """
    Replaces ML model generation with clean rule-based templates.
    Always returns a professional response.
    """

    intent = intent.lower()

    if "technical" in intent:
        return (
            "Hi there,\n\n"
            "Thanks for reaching out. It looks like you're experiencing a technical issue. "
            "Our technical support team is currently reviewing this and will get back to you shortly. "
            "In the meantime, please try restarting the application and ensuring your network connection is stable.\n\n"
            "We're here to help!"
        )

    if "billing" in intent:
        return (
            "Hello,\n\n"
            "Thank you for contacting us regarding your billing inquiry. "
            "We've received your request and our finance team is currently reviewing the details. "
            "We will update you once your billing information has been verified.\n\n"
            "Let us know if you have any additional questions."
        )

    if "refund" in intent:
        return (
            "Hi,\n\n"
            "We’ve received your refund request and understand the urgency. "
            "Our team is now reviewing the transaction and will notify you as soon as the refund is processed. "
            "Refunds typically take 3–5 business days depending on your payment method.\n\n"
            "Thanks for your patience."
        )

    if "cancellation" in intent:
        return (
            "Hello,\n\n"
            "We understand that you'd like to cancel your service. "
            "Please confirm your account details so we can proceed with the cancellation request. "
            "Once confirmed, we’ll finalize the process immediately.\n\n"
            "Let us know if you need any assistance."
        )

    if "product inquiry" in intent:
        return (
            "Hi,\n\n"
            "Thanks for your interest! We'd be happy to provide more information about the product. "
            "Could you share more details about what you're looking for? "
            "This will help us provide you with the most accurate information.\n\n"
            "Looking forward to assisting you!"
        )

    # Default fallback response
    return (
        "Hello,\n\n"
        "Thank you for reaching out. We have received your request and will get back to you shortly. "
        "Please let us know if you have any additional details that might help us assist you better.\n\n"
        "Regards,\nSupport Team"
    )

# -------------------------------
# Semantic Search
# -------------------------------
def find_similar_tickets(query_text: str, top_k: int = 3):
    query_emb = sem_model.encode(query_text, convert_to_numpy=True).astype("float32")
    D, I = index.search(np.array([query_emb]), top_k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < len(history_df):
            row = history_df.iloc[idx]
            results.append({
                "ticket_id": row.get("Ticket ID", ""),
                "similar_text": row.get("Ticket Text", ""),
                "summary": row.get("summary", ""),
                "resolution": row.get("Resolution", ""),
                "similarity": float(score)
            })
    return results

# -------------------------------
# Priority and Routing
# -------------------------------
def compute_priority(topic, sentiment, urgency, customer_value="standard"):
    base_score = {"low": 1, "medium": 2, "high": 3}.get(urgency, 1)
    sent_boost = 1 if sentiment == "angry" else 0
    cust_boost = 1 if customer_value.lower() in ["vip", "gold", "premium"] else 0
    return base_score + sent_boost + cust_boost

def route_ticket(topic, priority):
    topic = topic.lower()
    if topic == "billing":
        return "Finance Team" if priority >= 3 else "Finance (Standard)"
    elif topic == "technical":
        return "Tech Escalations" if priority >= 3 else "Technical Support"
    elif topic == "sales":
        return "Sales Priority" if priority >= 3 else "Sales Department"
    else:
        return "General Support"

# ==================================================
# 🎯 Unified Pipeline
# ==================================================
def process_ticket(text: str, customer_value="standard"):
    """Full AI pipeline with hybrid logic"""
    # Step 1: Model predictions
    topic, sentiment, urgency = classify_ticket(text)

    # Step 2: Adjust based on keywords
    topic = adjust_topic(text, topic)
    sentiment = adjust_sentiment(text, sentiment)
    urgency = adjust_urgency(text, urgency)
    
    intent_map = {
        "Technical Issue": "Technical Support Issue",
        "Billing Inquiry": "Billing Question",
        "Refund Request": "Refund Request",
        "Cancellation Request": "Cancellation Request",
        "Product Inquiry": "Product Inquiry"
    }

    # Use mapped intent for generating response
    intent = intent_map.get(topic, topic)

    # Generate suggested response (ONLY ONCE)
    suggested_response = generate_response(intent, text)

    # Step 3: NER + Summary
    entities = extract_entities(text)
    summary = summarize_ticket(text)
    similar_tickets = find_similar_tickets(text, top_k=3)

    # Step 4: Priority + routing
    priority_score = compute_priority(topic, sentiment, urgency, customer_value)
    assigned_team = route_ticket(topic, priority_score)

    return {
        "topic": topic,
        "sentiment": sentiment,
        "urgency": urgency,
        "priority_score": priority_score,
        "assigned_team": assigned_team,
        "entities": entities,
        "summary": summary,
        "suggested_response": suggested_response,
        "similar_tickets": similar_tickets,
    }



