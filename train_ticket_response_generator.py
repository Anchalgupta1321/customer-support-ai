"""
train_ticket_response_generator.py

Automated Response Generation for Customer Support Tickets
-----------------------------------------------------------
Generates polite, context-aware draft replies based on the ticket's intent and message.

Example:
Intent: "Password Reset Request"
Input:  "Hi, I've been trying to log in for 3 days..."
Output: "Hi [Customer Name], we're sorry to hear you're having trouble logging in.
         You can reset your password using this link: [URL]. Let us know if that doesn't work."
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)
from datasets import Dataset
import evaluate
import numpy as np

# --------------------------------------------------
# Config
# --------------------------------------------------
MODEL_NAME = "google/flan-t5-base"  # alternatives: 't5-base', 'google/flan-t5-small'
MAX_INPUT_LEN = 512
MAX_TARGET_LEN = 128
BATCH_SIZE = 8
EPOCHS = 3
LR = 3e-5
SEED = 42
SAVE_DIR = "ticket_response_generator_model"

os.makedirs(SAVE_DIR, exist_ok=True)

# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------
DATA_CSV = "customer_support_tickets.csv"

if not os.path.exists(DATA_CSV):
    raise FileNotFoundError(f"Dataset not found at {DATA_CSV}. Please provide your CSV file.")

df = pd.read_csv(DATA_CSV)
print("Dataset loaded:", df.shape)

# Expect dataset to have these or similar columns:
# 'intent', 'ticket_text', 'response'
# Try to find suitable intent and text columns
possible_intent_cols = [c for c in df.columns if "intent" in c.lower() or "type" in c.lower()]
possible_text_cols = [c for c in df.columns if "text" in c.lower() or "description" in c.lower() or "subject" in c.lower()]
possible_resp_cols = [c for c in df.columns if "response" in c.lower() or "reply" in c.lower()]

if not possible_intent_cols or not possible_text_cols:
    raise ValueError("Dataset must have at least an intent column and a ticket text column.")
print(f"Using '{possible_intent_cols[0]}' as intent column and '{possible_text_cols[0]}' as ticket text.")

intent_col = possible_intent_cols[0]
text_col = possible_text_cols[0]
response_col = possible_resp_cols[0] if possible_resp_cols else None

# If no ground-truth responses, generate weakly-labeled canned replies (bootstrapping)
if response_col is None:
    print("No response column found — creating weakly-labeled template responses...")
    def heuristic_reply(intent):
        intent = str(intent).lower()
        if "password" in intent or "login" in intent:
            return "Hi [Customer Name], we’re sorry you’re having login trouble. Please try resetting your password using the link provided. Let us know if you still face issues."
        elif "billing" in intent or "invoice" in intent:
            return "Hi [Customer Name], thanks for reaching out about your billing concern. Our finance team will review your invoice and update you shortly."
        elif "technical" in intent or "error" in intent:
            return "Hi [Customer Name], thank you for reporting this issue. Our technical support team is investigating the error and will respond soon."
        elif "sales" in intent or "order" in intent:
            return "Hi [Customer Name], thank you for your interest. Our sales team will follow up with product and pricing details."
        return "Hi [Customer Name], thank you for contacting support. We'll get back to you shortly."
    df["response"] = df[intent_col].apply(heuristic_reply)
else:
    df["response"] = df[response_col].fillna("")

df = df[[intent_col, text_col, "response"]].dropna().reset_index(drop=True)
print("Processed dataset:", df.shape)

# --------------------------------------------------
# 2. Prepare Input → Output Pairs
# --------------------------------------------------
def make_prompt(intent, text):
    return f"intent: {intent}\ninput: {text}\nresponse:"

df["input_text"] = df.apply(lambda r: make_prompt(r[intent_col], r[text_col]), axis=1)
df["target_text"] = df["response"]

# --------------------------------------------------
# 3. Train/Validation Split
# --------------------------------------------------
train_df, val_df = train_test_split(df, test_size=0.1, random_state=SEED)

train_ds = Dataset.from_pandas(train_df[["input_text", "target_text"]])
val_ds = Dataset.from_pandas(val_df[["input_text", "target_text"]])

# --------------------------------------------------
# 4. Tokenization
# --------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def preprocess(batch):
    model_inputs = tokenizer(
        batch["input_text"],
        max_length=MAX_INPUT_LEN,
        truncation=True,
        padding="max_length"
    )
    labels = tokenizer(
        batch["target_text"],
        max_length=MAX_TARGET_LEN,
        truncation=True,
        padding="max_length"
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

train_ds = train_ds.map(preprocess, batched=True, remove_columns=["input_text", "target_text"])
val_ds = val_ds.map(preprocess, batched=True, remove_columns=["input_text", "target_text"])

# --------------------------------------------------
# 5. Load Model
# --------------------------------------------------
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# --------------------------------------------------
# 6. Training Setup
# --------------------------------------------------
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
metric = evaluate.load("bleu")

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    result = metric.compute(predictions=decoded_preds, references=decoded_labels)
    result = {"bleu": round(result["bleu"] * 100, 2)}
    return result

# Check if newer argument names are supported
from packaging import version
import transformers

transformers_version = version.parse(transformers.__version__)
print(f"Using transformers version: {transformers.__version__}")

# Handle differences in TrainingArguments API
from transformers import TrainingArguments

print("⚙️  Using old-style TrainingArguments (no evaluation_strategy support)")

training_args = TrainingArguments(
    output_dir=SAVE_DIR,
    do_train=True,
    do_eval=True,
    learning_rate=LR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=100,
    seed=SEED,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# --------------------------------------------------
# 7. Train
# --------------------------------------------------
trainer.train()
trainer.save_model(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
print(f"✅ Model and tokenizer saved to {SAVE_DIR}")

# --------------------------------------------------
# 8. Inference / Example Response Generation
# --------------------------------------------------
def generate_response(intent: str, text: str, max_length: int = 128):
    prompt = f"intent: {intent}\ninput: {text}\nresponse:"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, padding="longest").to(model.device)
    outputs = model.generate(
        **inputs,
        max_length=max_length,
        num_beams=4,
        length_penalty=1.5,
        early_stopping=True,
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Example test
example_intent = "Password Reset Request"
example_text = "Hi, I've been trying to log in for 3 days, but the password reset link keeps saying 'token expired'."
reply = generate_response(example_intent, example_text)
print("\nExample generated reply:\n", reply)

