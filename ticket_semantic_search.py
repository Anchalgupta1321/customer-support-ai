"""
ticket_semantic_search.py

Ticket Similarity & Retrieval (Semantic Search)
- Uses Sentence-BERT to embed tickets
- Builds a FAISS index for fast retrieval (cosine similarity)
- Stores metadata mapping for retrieved hits (text, summary, response/resolution)
- Example usage included

Requirements:
pip install sentence-transformers faiss-cpu pandas tqdm
# or for GPU:
# pip install faiss-gpu
"""

import os
import pickle
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer

try:
    import faiss
except Exception as e:
    raise ImportError("faiss is required. Install with `pip install faiss-cpu` (or `faiss-gpu`).") from e

# -----------------------------
# Config
# -----------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small & fast; swap for 'all-mpnet-base-v2' for higher quality
EMBED_DIM = 384  # dimension for all-MiniLM-L6-v2; if you change model, update automatically after encode
BATCH_SIZE = 64
INDEX_DIR = "semantic_index"
INDEX_FILE = os.path.join(INDEX_DIR, "faiss_index.idx")
META_FILE = os.path.join(INDEX_DIR, "metadata.pkl")
NPY_EMB_FILE = os.path.join(INDEX_DIR, "embeddings.npy")

os.makedirs(INDEX_DIR, exist_ok=True)

# -----------------------------
# Helper: load historical tickets
# -----------------------------
def load_ticket_corpus(csv_path: str) -> pd.DataFrame:
    """
    Load tickets and required metadata columns. Expected or recommended columns:
    - ticket_id (optional)
    - text (ticket body)
    - summary (optional, from step 3)
    - response/resolution (optional, resolved reply from historical data or generated from step 4)
    If summary/response don't exist, they will be created as empty strings.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_path} not found.")
    df = pd.read_csv(csv_path)
    # normalize column names (case-insensitive search)
    cols_lower = {c.lower(): c for c in df.columns}
    # Try to find likely columns
    text_col = None
    for cand in ["ticket description", "ticket", "text", "ticket_text", "description"]:
        if cand in cols_lower:
            text_col = cols_lower[cand]
            break
    if text_col is None:
        # fallback: first long text-like column
        for c in df.columns:
            if df[c].dtype == object and df[c].str.len().mean() > 10:
                text_col = c
                break
    if text_col is None:
        raise ValueError("Could not find a text column. Please ensure dataset has a ticket text column.")
    df = df.rename(columns={text_col: "text"})
    if "summary" not in df.columns:
        df["summary"] = ""  # could be filled from step3 output
    # Use an existing response/resolution column if present
    resp_col = None
    for cand in ["response", "reply", "resolution", "resolved_reply"]:
        if cand in cols_lower:
            resp_col = cols_lower[cand]
            break
    if resp_col:
        df = df.rename(columns={resp_col: "response"})
    else:
        if "response" not in df.columns:
            df["response"] = ""
    # Ensure ticket_id exists
    if "ticket_id" not in df.columns:
        df["ticket_id"] = df.index.astype(str)
    # Keep only relevant columns
    df = df[["ticket_id", "text", "summary", "response"]]
    return df.reset_index(drop=True)

# -----------------------------
# Build embeddings
# -----------------------------
def embed_corpus(texts: List[str], model_name: str = EMBED_MODEL, batch_size: int = BATCH_SIZE) -> np.ndarray:
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
    # Normalize for cosine similarity if using inner product index
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embeddings = embeddings / norms
    return embeddings

# -----------------------------
# Build FAISS index (cosine via IP on normalized vectors)
# -----------------------------
def build_faiss_index(embeddings: np.ndarray, index_path: str = INDEX_FILE, use_gpu: bool = False) -> faiss.Index:
    d = embeddings.shape[1]
    # Use IndexFlatIP (inner product). Since vectors are normalized, IP == cosine similarity.
    index = faiss.IndexFlatIP(d)
    # Optionally move to GPU (if faiss-gpu installed)
    if use_gpu:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)
    index.add(embeddings)
    faiss.write_index(faiss.index_cpu_to_all_gpus(index) if use_gpu else index, index_path)
    return index

# -----------------------------
# Persist / Load metadata & embeddings
# -----------------------------
def save_metadata(df: pd.DataFrame, meta_path: str = META_FILE, emb_path: str = NPY_EMB_FILE):
    # Save metadata as list of dicts for retrieval mapping
    meta = df[["ticket_id", "text", "summary", "response"]].to_dict(orient="records")
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    # Optionally save embeddings separately (if generated)
    print(f"Saved metadata ({len(meta)} items) to {meta_path}")

def load_metadata(meta_path: str = META_FILE) -> List[Dict]:
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return meta

def load_faiss_index(index_path: str = INDEX_FILE) -> faiss.Index:
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"Index file not found at {index_path}")
    index = faiss.read_index(index_path)
    return index

# -----------------------------
# Search function
# -----------------------------
def search_similar_tickets(query: str, top_k: int = 5, model_name: str = EMBED_MODEL, index_path: str = INDEX_FILE, meta_path: str = META_FILE) -> List[Dict]:
    # Load index & metadata
    index = load_faiss_index(index_path)
    meta = load_metadata(meta_path)
    # Embed query
    model = SentenceTransformer(model_name)
    q_emb = model.encode([query], convert_to_numpy=True)
    q_emb = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)
    # run search
    D, I = index.search(q_emb.astype("float32"), top_k)
    results = []
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx < 0 or idx >= len(meta):
            continue
        item = meta[idx].copy()
        item["score"] = float(score)  # similarity (cosine since normalized)
        results.append(item)
    return results

# -----------------------------
# Incremental update: add new tickets to index
# -----------------------------
def add_to_index(new_df: pd.DataFrame, model_name: str = EMBED_MODEL, index_path: str = INDEX_FILE, meta_path: str = META_FILE):
    # Load existing index & metadata if exist, otherwise create new
    if os.path.exists(index_path) and os.path.exists(meta_path):
        index = load_faiss_index(index_path)
        meta = load_metadata(meta_path)
    else:
        index = None
        meta = []

    texts = new_df["text"].tolist()
    embeddings = embed_corpus(texts, model_name=model_name)
    # if index None -> create
    if index is None:
        # build new index
        index = faiss.IndexFlatIP(embeddings.shape[1])
    # add vectors and extend metadata
    index.add(embeddings.astype("float32"))
    # update meta list (append records)
    meta.extend(new_df[["ticket_id", "text", "summary", "response"]].to_dict(orient="records"))
    # Save
    faiss.write_index(index, INDEX_FILE)
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    print(f"Added {len(new_df)} items to index. New size: {index.ntotal}")

# -----------------------------
# Main: Build index from CSV (example)
# -----------------------------
def build_index_from_csv(csv_path: str, rebuild: bool = True):
    df = load_ticket_corpus(csv_path)
    print("Loaded tickets:", df.shape)
    texts = df["text"].tolist()
    embeddings = embed_corpus(texts)
    # ensure embedding dim agreement
    global EMBED_DIM
    EMBED_DIM = embeddings.shape[1]
    print("Embedding dim:", EMBED_DIM)

    # Build FAISS index
    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(embeddings.astype("float32"))
    faiss.write_index(index, INDEX_FILE)
    # Save metadata & optionally embeddings
    save_metadata(df)
    np.save(NPY_EMB_FILE, embeddings)
    print(f"Built index with {index.ntotal} vectors and saved to {INDEX_FILE}")

# -----------------------------
# Example usage / quick demo
# -----------------------------
if __name__ == "__main__":
    CSV = "customer_support_tickets.csv"  # same dataset used in steps 1-4
    # Build index (only run once or when rebuilding)
    print("Building index from CSV...")
    build_index_from_csv(CSV)

    # Example query
    query_text = "I can't login — password reset link says token expired. Need this fixed ASAP."
    print("\nQuery:", query_text)
    results = search_similar_tickets(query_text, top_k=5)
    print("\nTop similar tickets:")
    for i, r in enumerate(results, 1):
        print(f"\n#{i}  ticket_id: {r['ticket_id']}  score: {r['score']:.4f}")
        print("text:", (r['text'][:250] + "...") if len(r['text']) > 250 else r['text'])
        if r.get("summary"):
            print("summary:", r["summary"])
        resp = r.get("response", "")
        if isinstance(resp, str) and resp.strip():
            print("response/resolution:", resp[:250])
        else:
            print("response/resolution: [No response available]")

    # Demonstrate incremental add (uncomment to use)
    # new_rows = pd.DataFrame([{
    #     "ticket_id": "new_1001",
    #     "text": "My invoice INV999 isn't correct and it shows $100. Please correct.",
    #     "summary": "Incorrect invoice INV999 showing $100",
    #     "response": "We received your billing query about INV999; finance will review and refund if needed."
    # }])
    # add_to_index(new_rows)

