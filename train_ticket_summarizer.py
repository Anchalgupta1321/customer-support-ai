"""
train_ticket_summarizer.py

Abstractive Summarization for Customer Support Tickets
------------------------------------------------------
If dataset has no 'summary' column, this script auto-generates
pseudo-summaries using a pre-trained model (facebook/bart-large-cnn),
then fine-tunes a smaller model (t5-small) for summarization.

Example:
Input: "Hi, I’ve been trying to log in for 3 days, and my reset link says ‘token expired’..."
Output: "User cannot log in; password reset link expires prematurely."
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
    pipeline,
)
from datasets import Dataset
import evaluate
import numpy as np

# ------------------------------
# Config
# ------------------------------
MODEL_NAME = "google/flan-t5-base"  # model to fine-tune
PSEUDO_MODEL = "facebook/bart-large-cnn"  # model to generate pseudo summaries
MAX_INPUT_LEN = 512
MAX_TARGET_LEN = 64
BATCH_SIZE = 8
EPOCHS = 10
LR = 3e-5
SEED = 42
SAVE_DIR = "ticket_summarizer_model"

os.makedirs(SAVE_DIR, exist_ok=True)

# ------------------------------
# 1. Load Dataset
# ------------------------------
DATA_CSV = "customer_support_tickets.csv"

if not os.path.exists(DATA_CSV):
    raise FileNotFoundError(f"Dataset not found at {DATA_CSV}. Please provide ticket dataset.")

df = pd.read_csv(DATA_CSV)
print("Dataset loaded:", df.shape)

# ------------------------------
# 2. Extract Text
# ------------------------------
if "Ticket Description" in df.columns:
    df["text"] = df["Ticket Description"].fillna("")
elif "text" in df.columns:
    df["text"] = df["text"].fillna("")
else:
    raise ValueError("No text column found — please ensure dataset has 'Ticket Description' or 'text'.")

df = df[df["text"].str.strip() != ""].reset_index(drop=True)
print("Samples after cleaning:", len(df))

# ------------------------------
# 3. Generate Pseudo Summaries if Missing
# ------------------------------
if "summary" not in df.columns:
    print("⚙️  No 'summary' column found — generating pseudo summaries with BART...")
    summarizer = pipeline("summarization", model=PSEUDO_MODEL, device_map="auto")
    
    def generate_summary(text):
        if not isinstance(text, str) or len(text.strip()) == 0:
            return ""
        text = text[:1000]  # limit very long descriptions
        result = summarizer(text, max_length=60, min_length=15, do_sample=False)[0]["summary_text"]
        return result

    df["summary"] = df["text"].apply(generate_summary)
    df.to_csv("customer_support_tickets_with_summary.csv", index=False)
    print("✅ Pseudo summaries generated and saved to customer_support_tickets_with_summary.csv")

# ------------------------------
# 4. Split Dataset
# ------------------------------
train_df, val_df = train_test_split(df, test_size=0.1, random_state=SEED)
train_ds = Dataset.from_pandas(train_df[["text", "summary"]])
val_ds = Dataset.from_pandas(val_df[["text", "summary"]])

# ------------------------------
# 5. Tokenization
# ------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def preprocess(batch):
    inputs = ["summarize: " + text for text in batch["text"]]
    model_inputs = tokenizer(
        inputs,
        max_length=MAX_INPUT_LEN,
        truncation=True,
        padding="max_length"
    )
    labels = tokenizer(
        batch["summary"],
        max_length=MAX_TARGET_LEN,
        truncation=True,
        padding="max_length"
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

train_ds = train_ds.map(preprocess, batched=True, remove_columns=["text", "summary"])
val_ds = val_ds.map(preprocess, batched=True, remove_columns=["text", "summary"])

# ------------------------------
# 6. Load Model
# ------------------------------
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# ------------------------------
# 7. Training Setup
# ------------------------------
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
metric = evaluate.load("rouge")

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    result = metric.compute(predictions=decoded_preds, references=decoded_labels)
    return {k: round(v * 100, 2) for k, v in result.items()}

training_args = TrainingArguments(
    output_dir=SAVE_DIR,
    learning_rate=LR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    weight_decay=0.01,
    num_train_epochs=EPOCHS,
    logging_dir="./logs",
    logging_steps=50,
    seed=SEED,
    save_total_limit=2,
)

# ------------------------------
# 8. Train Model
# ------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()

# Save final model
trainer.save_model(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
print(f"✅ Model and tokenizer saved to {SAVE_DIR}")

# ------------------------------
# 9. Inference / Testing
# ------------------------------
def summarize_text(text: str, max_length: int = 64):
    input_text = "summarize: " + text
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, padding="longest").to(model.device)
    outputs = model.generate(
        **inputs,
        max_length=max_length,
        num_beams=4,
        length_penalty=2.0,
        early_stopping=True,
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Example usage
test_text = """Hi, I've been trying to log in for 3 days and my password reset link keeps saying 'token expired' even though it's new."""
summary = summarize_text(test_text)
print("\nExample summary:\n", summary)

