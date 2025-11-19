"""
train_multitask_ticket_model.py
Multi-task ticket classifier: Topic, Sentiment, Urgency
Uses a shared transformer encoder + 3 classification heads.
"""

import os
import random
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.utils.multiclass import unique_labels
from tqdm.auto import tqdm

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

# ✅ Patch for AdamW (works with both old and new Transformers versions)
try:
    from transformers import AdamW  # older Transformers (<5.0)
except ImportError:
    from torch.optim import AdamW    # new Transformers (>=5.0)


# --------------------------
# Config
# --------------------------
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 256
BATCH_SIZE = 16
EPOCHS = 10
LR = 2e-5
WEIGHT_DECAY = 0.01
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
TASK_WEIGHTS = {"topic": 1.0, "sentiment": 1.0, "urgency": 1.0}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# --------------------------
# Dataset Class
# --------------------------
class TicketDataset(torch.utils.data.Dataset):
    def __init__(self, texts, topics, sents, urg, tokenizer, max_len):
        self.texts = texts
        self.topics = topics
        self.sents = sents
        self.urg = urg
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "topic": torch.tensor(self.topics[idx], dtype=torch.long),
            "sent": torch.tensor(self.sents[idx], dtype=torch.long),
            "urg": torch.tensor(self.urg[idx], dtype=torch.long),
        }


# --------------------------
# Model Definition
# --------------------------
class MultiTaskClassifier(nn.Module):
    def __init__(self, model_name, n_topic, n_sent, n_urg, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.topic_head = nn.Linear(hidden, n_topic)
        self.sent_head = nn.Linear(hidden, n_sent)
        self.urg_head = nn.Linear(hidden, n_urg)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        last_hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
        pooled = (last_hidden * mask).sum(1) / (mask.sum(1).clamp(min=1e-9))
        pooled = self.dropout(pooled)
        return self.topic_head(pooled), self.sent_head(pooled), self.urg_head(pooled)


# --------------------------
# Training Function (only runs when called directly)
# --------------------------
def train_model():
    print("🚀 Starting multi-task model training...")

    DATA_CSV = "customer_support_tickets.csv"
    df = pd.read_csv(DATA_CSV)
    print("Dataset loaded:", df.shape)
    print(df.columns)

    if "Ticket Subject" in df.columns and "Ticket Description" in df.columns:
        df["input_text"] = (
            df["Ticket Subject"].fillna("") + ". " + df["Ticket Description"].fillna("")
        )
    elif "Ticket Description" in df.columns:
        df["input_text"] = df["Ticket Description"].fillna("")
    else:
        raise ValueError("Dataset must have 'Ticket Subject' or 'Ticket Description'.")

    if "Ticket Type" in df.columns:
        df["topic"] = df["Ticket Type"].astype(str).str.lower()
    else:
        raise ValueError("CSV must include a 'Ticket Type' column.")

    def normalize_topic(x: str) -> str:
        x = x.lower().strip()
        if "technical" in x or "issue" in x:
            return "technical"
        if "billing" in x or "refund" in x or "account" in x or "payment" in x:
            return "billing"
        if "product" in x or "sale" in x or "order" in x or "cancellation" in x:
            return "sales"
        return "other"

    df["topic_norm"] = df["topic"].apply(normalize_topic)

    # Sentiment + urgency heuristics
    angry_words = ["angry", "furious", "upset", "unacceptable", "terrible", "disappointed"]
    urgent_words = ["urgent", "immediately", "asap", "critical", "stopping", "blocked"]

    def heuristic_sentiment(t):
        t = str(t).lower()
        if any(w in t for w in angry_words):
            return "angry"
        if "thank" in t or "great" in t or "good" in t:
            return "positive"
        return "neutral"

    def heuristic_urgency(t):
        t = str(t).lower()
        if any(w in t for w in urgent_words):
            return "high"
        if "soon" in t or "please" in t:
            return "medium"
        return "low"

    df["sentiment_norm"] = df["input_text"].apply(heuristic_sentiment)
    df["urgency_norm"] = df["input_text"].apply(heuristic_urgency)

    df = df[["input_text", "topic_norm", "sentiment_norm", "urgency_norm"]].dropna().reset_index(drop=True)

    topic_labels = sorted(df["topic_norm"].unique())
    sentiment_labels = sorted(df["sentiment_norm"].unique())
    urgency_labels = sorted(df["urgency_norm"].unique())

    topic2id = {l: i for i, l in enumerate(topic_labels)}
    sent2id = {l: i for i, l in enumerate(sentiment_labels)}
    urg2id = {l: i for i, l in enumerate(urgency_labels)}

    df["topic_id"] = df["topic_norm"].map(topic2id)
    df["sent_id"] = df["sentiment_norm"].map(sent2id)
    df["urg_id"] = df["urgency_norm"].map(urg2id)

    train_df, val_df = train_test_split(df, test_size=0.1, random_state=SEED, stratify=df["topic_id"])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader = DataLoader(
        TicketDataset(train_df["input_text"].tolist(), train_df["topic_id"].tolist(),
                      train_df["sent_id"].tolist(), train_df["urg_id"].tolist(), tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        TicketDataset(val_df["input_text"].tolist(), val_df["topic_id"].tolist(),
                      val_df["sent_id"].tolist(), val_df["urg_id"].tolist(), tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE, shuffle=False
    )

    model = MultiTaskClassifier(MODEL_NAME, len(topic2id), len(sent2id), len(urg2id)).to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=100, num_training_steps=len(train_loader) * EPOCHS
    )

    def train_epoch(model, loader):
        model.train()
        total_loss = 0.0
        for batch in tqdm(loader, desc="train"):
            optimizer.zero_grad()
            input_ids, mask = batch["input_ids"].to(DEVICE), batch["attention_mask"].to(DEVICE)
            t, s, u = batch["topic"].to(DEVICE), batch["sent"].to(DEVICE), batch["urg"].to(DEVICE)
            t_logits, s_logits, u_logits = model(input_ids, mask)
            loss = (loss_fn(t_logits, t) + loss_fn(s_logits, s) + loss_fn(u_logits, u)) / 3
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        return total_loss / len(loader)

    def evaluate(model, loader):
        model.eval()
        all_t_preds, all_t_labels = [], []
        with torch.no_grad():
            for batch in tqdm(loader, desc="eval"):
                input_ids, mask = batch["input_ids"].to(DEVICE), batch["attention_mask"].to(DEVICE)
                t = batch["topic"].to(DEVICE)
                t_logits, _, _ = model(input_ids, mask)
                all_t_preds.extend(torch.argmax(t_logits, -1).cpu().numpy())
                all_t_labels.extend(t.cpu().numpy())
        f1 = f1_score(all_t_labels, all_t_preds, average="macro")
        return f1

    best_f1 = -1
    SAVE_DIR = "multitask_ticket_model"
    os.makedirs(SAVE_DIR, exist_ok=True)

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        train_loss = train_epoch(model, train_loader)
        print(f"Train loss: {train_loss:.4f}")
        val_f1 = evaluate(model, val_loader)
        print(f"Val Topic F1: {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                "model_state_dict": model.state_dict(),
                "topic2id": topic2id,
                "sent2id": sent2id,
                "urg2id": urg2id,
                "config": {"model_name": MODEL_NAME, "max_len": MAX_LEN}
            }, os.path.join(SAVE_DIR, "best_model.pt"))
            tokenizer.save_pretrained(SAVE_DIR)
            print("✅ Saved best model to", SAVE_DIR)

    print("Training complete. Best Topic F1:", best_f1)


# --------------------------
# Only train when script is executed directly
# --------------------------
if __name__ == "__main__":
    train_model()

