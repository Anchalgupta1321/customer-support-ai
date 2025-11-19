"""
ticket_routing.py

Priority Ranking & Smart Routing
Uses outputs from:
 - Step 1: Multi-task classifier (topic, sentiment, urgency)
 - Step 2: NER (spaCy)
 - Step 3: Summarizer (T5/BART)
 - Step 4: Response generator (FLAN-T5)
 - Step 5: Semantic search (FAISS)  [optional]

Produces:
 - priority_score (float)
 - rule-based routing decision (team/queue)
 - optional ML routing model (train if historical labels provided)
 - extracted entities, one-line summary, suggested reply

Usage:
    python ticket_routing.py
"""

import os
import json
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import faiss
import pickle
import spacy
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer

# -----------------------------
# Config: paths (adjust if needed)
# -----------------------------
MULTITASK_DIR = "models/multitask_ticket_model"           # contains best_model.pt and tokenizer files
NER_MODEL_DIR = "models/ner_model/model-best"           # spaCy NER artifact
SUMMARIZER_DIR = "models/ticket_summarizer_model"         # saved HF seq2seq summarizer
RESPONDER_DIR = "models/ticket_response_generator_model"  # saved HF response generator
FAISS_INDEX_FILE = "models/semantic_index/faiss_index.idx"    # optional
FAISS_META_FILE = "models/semantic_index/metadata.pkl"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

# -----------------------------
# Recreate MultiTaskClassifier (same definition as training)
# -----------------------------
from transformers import AutoModel

import torch.nn as nn

class MultiTaskClassifier(nn.Module):
    def __init__(self, model_name: str, n_topic: int, n_sent: int, n_urg: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.topic_head = nn.Linear(hidden_size, n_topic)
        self.sent_head = nn.Linear(hidden_size, n_sent)
        self.urg_head = nn.Linear(hidden_size, n_urg)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            pooled = out.pooler_output
        else:
            last_hidden = out.last_hidden_state
            mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            pooled = (last_hidden * mask).sum(1) / (mask.sum(1).clamp(min=1e-9))
        pooled = self.dropout(pooled)
        return self.topic_head(pooled), self.sent_head(pooled), self.urg_head(pooled)

# -----------------------------
# Utilities: load multitask model + tokenizer + mappings
# -----------------------------
def load_multitask_model(model_dir: str = MULTITASK_DIR, device: str = DEVICE):
    ckpt_path = os.path.join(model_dir, "best_model.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Multi-task checkpoint not found at {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    conf = ckpt.get("config", {})
    model_name = conf.get("model_name", "distilbert-base-uncased")
    topic2id = ckpt["topic2id"]
    sent2id = ckpt["sent2id"]
    urg2id = ckpt["urg2id"]
    # create model instance
    model = MultiTaskClassifier(model_name=model_name, n_topic=len(topic2id), n_sent=len(sent2id), n_urg=len(urg2id))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    # load tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    # invert maps
    id2topic = {v:k for k,v in topic2id.items()}
    id2sent = {v:k for k,v in sent2id.items()}
    id2urg = {v:k for k,v in urg2id.items()}
    return model, tokenizer, id2topic, id2sent, id2urg

# -----------------------------
# Load other artifacts (spaCy NER, summarizer, responder, faiss)
# -----------------------------
def load_spacy_ner(ner_dir: str = NER_MODEL_DIR):
    if os.path.exists(ner_dir):
        nlp = spacy.load(ner_dir)
        return nlp
    else:
        print(f"[WARN] spaCy NER model not found at {ner_dir} — NER will be skipped.")
        return None

def load_summarizer(summarizer_dir: str = SUMMARIZER_DIR, device: str = DEVICE):
    if os.path.exists(summarizer_dir):
        tokenizer = AutoTokenizer.from_pretrained(summarizer_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(summarizer_dir).to(device)
        model.eval()
        return tokenizer, model
    else:
        print(f"[WARN] Summarizer model not found at {summarizer_dir} — summarization will be skipped.")
        return None, None

def load_responder(responder_dir: str = RESPONDER_DIR, device: str = DEVICE):
    if os.path.exists(responder_dir):
        tokenizer = AutoTokenizer.from_pretrained(responder_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(responder_dir).to(device)
        model.eval()
        return tokenizer, model
    else:
        print(f"[WARN] Response generator model not found at {responder_dir} — response suggestion will be skipped.")
        return None, None

def load_faiss_index(index_file: str = FAISS_INDEX_FILE, meta_file: str = FAISS_META_FILE):
    if os.path.exists(index_file) and os.path.exists(meta_file):
        idx = faiss.read_index(index_file)
        with open(meta_file, "rb") as f:
            meta = pickle.load(f)
        return idx, meta
    else:
        print(f"[WARN] FAISS index or metadata not found. Semantic search will be skipped.")
        return None, None

# -----------------------------
# Inference helpers
# -----------------------------
def predict_multitask(text: str, model, tokenizer, id2topic, id2sent, id2urg, device: str = DEVICE) -> Dict[str, Any]:
    enc = tokenizer(text, truncation=True, padding="longest", return_tensors="pt", max_length=256).to(device)
    with torch.no_grad():
        t_logits, s_logits, u_logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        t_pred = int(torch.argmax(t_logits, dim=-1).cpu().item())
        s_pred = int(torch.argmax(s_logits, dim=-1).cpu().item())
        u_pred = int(torch.argmax(u_logits, dim=-1).cpu().item())
    return {
        "topic": id2topic[t_pred],
        "sentiment": id2sent[s_pred],
        "urgency": id2urg[u_pred],
        "topic_id": t_pred,
        "sent_id": s_pred,
        "urg_id": u_pred,
        "raw_logits": {
            "topic": t_logits.cpu().numpy().tolist(),
            "sent": s_logits.cpu().numpy().tolist(),
            "urg": u_logits.cpu().numpy().tolist()
        }
    }

def extract_entities(text: str, nlp) -> Dict[str, str]:
    if nlp is None:
        return {}
    doc = nlp(text)
    out = {}
    for ent in doc.ents:
        # Aggregate entities by label (concatenate if multiple)
        out.setdefault(ent.label_, []).append(ent.text)
    # convert lists -> comma string
    return {k: ", ".join(v) for k, v in out.items()}

def summarize_text(text: str, tokenizer, model, device: str = DEVICE, max_len: int = 64) -> str:
    if model is None:
        # fallback: first sentence
        s = text.split(".")[0].strip()
        return s if s else text[:140]
    inputs = tokenizer("summarize: " + text, return_tensors="pt", truncation=True, padding="longest", max_length=512).to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_length=max_len, num_beams=4, length_penalty=2.0, early_stopping=True)
    return tokenizer.decode(out[0], skip_special_tokens=True)

def generate_response(intent: str, text: str, tokenizer, model, device: str = DEVICE, max_len: int = 128) -> str:
    if model is None:
        return ""  # no suggestion
    prompt = f"intent: {intent}\ninput: {text}\nresponse:"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, padding="longest", max_length=512).to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_length=max_len, num_beams=4, length_penalty=1.5, early_stopping=True)
    return tokenizer.decode(out[0], skip_special_tokens=True)

def semantic_search(query: str, idx, meta, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", top_k: int = 5):
    if idx is None or meta is None:
        return []
    sbert = SentenceTransformer(model_name)
    q_emb = sbert.encode([query], convert_to_numpy=True)
    q_emb = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)
    D, I = idx.search(q_emb.astype("float32"), top_k)
    results = []
    for score, i in zip(D[0].tolist(), I[0].tolist()):
        if i < 0 or i >= len(meta): continue
        rec = meta[i].copy()
        rec["score"] = float(score)
        results.append(rec)
    return results

# -----------------------------
# Priority scoring & routing rules
# -----------------------------
URGENCY_SCORE = {"low": 0.1, "medium": 0.5, "high": 1.0}
SENTIMENT_SCORE = {"positive": -0.1, "neutral": 0.0, "angry": 0.6}  # angry increases priority
TOPIC_BASE_PRIORITY = {"billing": 0.6, "technical": 0.5, "sales": 0.2}

def compute_priority_score(topic: str, sentiment: str, urgency: str, customer_value: Optional[float] = None) -> float:
    score = 0.0
    score += TOPIC_BASE_PRIORITY.get(topic.lower(), 0.3)
    score += URGENCY_SCORE.get(urgency.lower(), 0.0)
    score += SENTIMENT_SCORE.get(sentiment.lower(), 0.0)
    if customer_value is not None:
        # scale customer value into 0..1 (assume customer_value is numeric like MRR or tier)
        # If value appears to be tier strings, handle separately outside.
        try:
            # simple sigmoid-style scaling for large numbers
            cv = float(customer_value)
            score += min(1.0, np.log1p(cv) / 10.0)
        except Exception:
            # if customer_value is tier string (gold,silver), map:
            tier_map = {"platinum": 1.0, "gold": 0.6, "silver": 0.3, "bronze": 0.1}
            score += tier_map.get(str(customer_value).lower(), 0.0)
    # clamp
    return float(max(0.0, min(3.0, score)))

def rule_based_routing(topic: str, sentiment: str, urgency: str, priority_score: float) -> str:
    """
    Example routing rules - customize to company queues.
    Returns queue/team name.
    """
    t = topic.lower()
    s = sentiment.lower()
    u = urgency.lower()

    # High-level rules
    if t == "billing":
        if priority_score >= 1.5:
            return "Finance_Priority_Team"
        return "Finance_Team"

    if t == "technical":
        if s == "angry" or u == "high" or priority_score >= 1.6:
            return "Tech_Escalations"
        return "Technical_Support"

    if t == "sales":
        if priority_score >= 1.0:
            return "Sales_High_Value"
        return "Sales_Team"

    # Fallback / default
    if priority_score >= 1.8:
        return "Executive_Escalation"
    return "General_Support"

# -----------------------------
# Optional ML router: train on historical assignments
# -----------------------------
def train_ml_router(csv_path: str, features: List[str] = None, test_size: float = 0.15, random_state: int = SEED):
    """
    Expects a CSV with columns: text, topic, sentiment, urgency, customer_value (optional), routed_team (target)
    Trains a RandomForest to predict routed_team from simple encoded features.
    """
    df = pd.read_csv(csv_path)
    # minimal checks
    required = []
    if "routed_team" not in df.columns:
        raise ValueError("CSV must contain 'routed_team' column (historical assignment).")
    # Ensure topic/sent/urg exist
    for col in ["topic", "sentiment", "urgency"]:
        if col not in df.columns:
            raise ValueError(f"CSV must contain '{col}' column for training ML router.")

    # Encode categorical to numeric features
    X = df[["topic", "sentiment", "urgency"]].astype(str).apply(lambda col: col.factorize()[0])
    # add customer_value if present
    if "customer_value" in df.columns:
        X["customer_value"] = pd.to_numeric(df["customer_value"].fillna(0), errors="coerce").fillna(0)
    y, uniques = pd.factorize(df["routed_team"].astype(str))
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y if len(np.unique(y))>1 else None)
    clf = RandomForestClassifier(n_estimators=200, random_state=random_state)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    print("ML Router classification report:\n", classification_report(y_test, preds, target_names=list(uniques)))
    return clf, uniques

def ml_route_decision(clf: RandomForestClassifier, uniques: np.ndarray, topic: str, sentiment: str, urgency: str, customer_value: Optional[float] = None):
    # encode features consistent with training (here we use simple factorization - in prod use saved encoders)
    feat = []
    for val in [topic, sentiment, urgency]:
        try:
            # unknown -> new category index 0
            feat.append(int(pd.Series([val]).astype(str).factorize()[0][0]))
        except:
            feat.append(0)
    if customer_value is not None:
        try:
            feat.append(float(customer_value))
        except:
            feat.append(0.0)
    pred = clf.predict([feat])[0]
    return uniques[pred]

# -----------------------------
# Pipeline: process a single ticket
# -----------------------------
def process_ticket(text: str, customer_value: Optional[Any] = None, use_semantic_topk: int = 3,
                   ml_router: Optional[RandomForestClassifier] = None, ml_uniques: Optional[np.ndarray] = None) -> Dict[str, Any]:
    # load or reuse global models (cached)
    global _MT_MODEL, _MT_TOKENIZER, _ID2TOPIC, _ID2SENT, _ID2URG
    global _SPACY_NLP, _SUM_TOKENIZER, _SUM_MODEL, _RESP_TOKENIZER, _RESP_MODEL
    global _FAISS_IDX, _FAISS_META

    # lazy load on first call
    if "_MT_MODEL" not in globals():
        _MT_MODEL, _MT_TOKENIZER, _ID2TOPIC, _ID2SENT, _ID2URG = load_multitask_model()
        _SPACY_NLP = load_spacy_ner()
        _SUM_TOKENIZER, _SUM_MODEL = load_summarizer()
        _RESP_TOKENIZER, _RESP_MODEL = load_responder()
        _FAISS_IDX, _FAISS_META = load_faiss_index()

    # 1) run multi-task classifier
    mt_out = predict_multitask(text, _MT_MODEL, _MT_TOKENIZER, _ID2TOPIC, _ID2SENT, _ID2URG)

    # 2) extract entities
    ents = extract_entities(text, _SPACY_NLP)

    # 3) summarization
    summary = summarize_text(text, _SUM_TOKENIZER, _SUM_MODEL)

    # 4) suggested reply (use the predicted intent mapping to a coarse "intent")
    # map topic+summary to an intent string; for now simple mapping
    intent = None
    t = mt_out["topic"].lower()
    if "password" in text.lower() or "reset" in text.lower() or "login" in text.lower():
        intent = "Password Reset Request"
    elif t == "billing":
        intent = "Billing Inquiry"
    elif t == "technical":
        intent = "Technical Issue"
    elif t == "sales":
        intent = "Sales Inquiry"
    else:
        intent = t.title()

    suggested_reply = generate_response(intent, text, _RESP_TOKENIZER, _RESP_MODEL)

    # 5) semantic search (optional) - return top similar historical tickets (and their responses)
    similar = semantic_search(text, _FAISS_IDX, _FAISS_META, top_k=use_semantic_topk) if use_semantic_topk and _FAISS_IDX is not None else []

    # 6) compute priority score
    priority = compute_priority_score(mt_out["topic"], mt_out["sentiment"], mt_out["urgency"], customer_value)

    # 7) routing decision: use ML router if provided else rule-based
    if ml_router is not None and ml_uniques is not None:
        try:
            route = ml_route_decision(ml_router, ml_uniques, mt_out["topic"], mt_out["sentiment"], mt_out["urgency"], customer_value)
        except Exception:
            route = rule_based_routing(mt_out["topic"], mt_out["sentiment"], mt_out["urgency"], priority)
    else:
        route = rule_based_routing(mt_out["topic"], mt_out["sentiment"], mt_out["urgency"], priority)

    out = {
        "text": text,
        "topic": mt_out["topic"],
        "sentiment": mt_out["sentiment"],
        "urgency": mt_out["urgency"],
        "priority_score": priority,
        "route_to": route,
        "entities": ents,
        "summary": summary,
        "suggested_reply": suggested_reply,
        "similar_tickets": similar
    }
    return out

# -----------------------------
# Demo / Example
# -----------------------------
if __name__ == "__main__":
    # example ticket
    ticket_text = (
        "Hi, I've been trying to log in for 3 days and my password reset link keeps saying 'token expired'. "
        "This is blocking me from completing my work. My username is dave_88. Please fix ASAP!"
    )
    # optionally load/train an ML router if you have historical routing CSV
    ml_clf = None
    ml_uniques = None
    HIST_ROUTING_CSV = "historical_routing.csv"  # optional, must contain 'topic','sentiment','urgency','routed_team'
    if os.path.exists(HIST_ROUTING_CSV):
        try:
            ml_clf, ml_uniques = train_ml_router(HIST_ROUTING_CSV)
        except Exception as e:
            print("[WARN] ML router training failed:", e)

    result = process_ticket(ticket_text, customer_value="gold", ml_router=ml_clf, ml_uniques=ml_uniques)
    print("\n=== Routing Result ===")
    print("Topic:", result["topic"])
    print("Sentiment:", result["sentiment"])
    print("Urgency:", result["urgency"])
    print("Priority score:", result["priority_score"])
    print("Route to:", result["route_to"])
    print("Extracted entities:", result["entities"])
    print("Summary:", result["summary"])
    print("Suggested reply:\n", result["suggested_reply"])
    if result["similar_tickets"]:
        print("\nSimilar tickets (top 3):")
        for r in result["similar_tickets"][:3]:
            print(f"- id={r.get('ticket_id')} score={r.get('score'):.3f} summary={r.get('summary')}")

