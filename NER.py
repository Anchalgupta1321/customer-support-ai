# ============================================
#  Key Information Extraction (NER)
#  Billing: INVOICE_NUMBER, AMOUNT, DUE_DATE
#  Technical: ERROR_CODE, USERNAME, PRODUCT_VERSION
#  Sales: PRODUCT_NAME, ORDER_ID, DELIVERY_DATE
# ============================================

import pandas as pd
import random
import re
import spacy
from spacy.tokens import DocBin
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# -------------------------------------------
# 1. Load Dataset
# -------------------------------------------
df = pd.read_csv("customer_support_tickets.csv")

# Combine text fields for richer training data
df["text"] = df["Ticket Subject"].fillna('') + " " + df["Ticket Description"].fillna('')

# -------------------------------------------
# 2. Define Regex Patterns for Pre-Annotation (Improved)
# -------------------------------------------
patterns = {
    "INVOICE_NUMBER": r"(?:invoice|inv)[\s\-#:]*([A-Za-z0-9\-]{3,15})",
    "AMOUNT": r"\$\s?(\d+(?:\.\d{2})?)",
    "DUE_DATE": r"(?:due\s(?:on|date)\s)?\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\w+\s\d{1,2},\s\d{4})\b",
    "ERROR_CODE": r"(?:error|err)[\s#:]*([A-Za-z0-9\-]+)",
    "USERNAME": r"(?:user(?:name)?|account)(?:\s*(?:is|:)?\s*)['\"]?([A-Za-z0-9_\-\.]+)['\"]?",
    "PRODUCT_VERSION": r"v(?:ersion)?\s?(\d+(?:\.\d+)*)",
    "PRODUCT_NAME": r"(?:product|item|package)[\s:]*([A-Za-z0-9_\-\s]+)",
    "ORDER_ID": r"(?:order|ord)[\s#:]*([A-Za-z0-9\-]{3,15})",
    "DELIVERY_DATE": r"(?:delivery|ship(?:ping)?\sdate)[\s:]*\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\w+\s\d{1,2},\s\d{4})\b"
}


# -------------------------------------------
# 3. Create Training Examples (Weak Supervision)
# -------------------------------------------
train_data = []

for _, row in tqdm(df.iterrows(), total=len(df)):
    text = str(row["text"])
    ents = []

    for label, pattern in patterns.items():
        for match in re.finditer(pattern, text, re.IGNORECASE):
            if match.groups():
                start, end = match.span(1)
            else:
                start, end = match.span()
            ents.append((start, end, label))

    # only keep examples that contain at least one entity
    if ents:
        train_data.append((text, {"entities": ents}))

print(f"Total weakly labeled samples: {len(train_data)}")

# -------------------------------------------
# 4. Split Data
# -------------------------------------------
train_examples, val_examples = train_test_split(train_data, test_size=0.1, random_state=42)

# -------------------------------------------
# 5. Save to spaCy DocBin (for training)
# -------------------------------------------
def create_docbin(examples, nlp):
    doc_bin = DocBin()
    for text, annotations in tqdm(examples):
        doc = nlp.make_doc(text)
        ents = []
        seen_tokens = set()

        for start, end, label in annotations["entities"]:
            try:
                span = doc.char_span(start, end, label=label)
                if span:
                    # Check overlap
                    if any(t.i in seen_tokens for t in span):
                        continue  # skip overlapping
                    ents.append(span)
                    for t in span:
                        seen_tokens.add(t.i)
            except Exception:
                continue

        # Only set ents if non-empty
        if ents:
            doc.ents = ents
            doc_bin.add(doc)
    return doc_bin


nlp = spacy.blank("en")

train_docbin = create_docbin(train_examples, nlp)
val_docbin = create_docbin(val_examples, nlp)

train_docbin.to_disk("train.spacy")
val_docbin.to_disk("val.spacy")

# -------------------------------------------
# 6. Train spaCy Transformer NER Model
# -------------------------------------------
import subprocess
import os

# -------------------------------------------
# 6. Train spaCy Transformer NER Model
# -------------------------------------------
# Step 1: Create a base config for the 'ner' pipeline
print("\n🔧 Initializing base config...")
subprocess.run([
    "python3", "-m", "spacy", "init", "config",
    "config.cfg", "--pipeline", "ner", "--optimize", "efficiency", "--force"
])

# Step 2: Train the model
print("\n🚀 Starting training...")
os.makedirs("./ner_model", exist_ok=True)

subprocess.run([
    "python3", "-m", "spacy", "train", "config.cfg",
    "--output", "./ner_model",
    "--paths.train", "./train.spacy",
    "--paths.dev", "./val.spacy"
])

# -------------------------------------------
# 7. Load Trained Model and Test
# -------------------------------------------
import spacy

nlp_trained = spacy.load("./ner_model/model-best")

test_text = """
Hi, I received invoice #INV2389 showing $299.99 due on 10/22/2025.
Please check, as I already paid. My username is 'dave_88'.
"""

doc = nlp_trained(test_text)
print("Extracted Entities:")
for ent in doc.ents:
    print(f"{ent.text:<25} | {ent.label_}")

