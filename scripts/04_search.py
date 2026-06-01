"""
Скрипт семантичного пошуку: чистий пошук, фільтрація, порівняння метрик.

Використання:
    python scripts/04_search.py
"""

import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")  # для отримання повного abstract


def encode_query(query: str) -> list:
    """Кодує текстовий запит у ембеддинг."""
    embedding = model.encode(query, normalize_embeddings=True)
    return embedding.tolist()


def print_results(results, title="Результати"):
    """Виводить результати пошуку у читабельному форматі."""
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")
    for i, match in enumerate(results["matches"], 1):
        meta = match["metadata"]
        print(f"\n  #{i} | Score: {match['score']:.4f}")
        print(f"  Title: {meta.get('title', 'N/A')}")
        print(f"  Category: {meta.get('category', 'N/A')} | Year: {meta.get('year', 'N/A')}")
        print(f"  Abstract: {meta.get('abstract', 'N/A')[:150]}...")
    print()


# ============================================================
# 1. Чистий семантичний пошук
# ============================================================
print("\n" + "=" * 70)
print("  ЧАСТИНА 1: Чистий семантичний пошук")
print("=" * 70)

query = "teaching machines to recognize objects in pictures"
query_emb = encode_query(query)
results = index.query(vector=query_emb, top_k=TOP_K, include_metadata=True)
print_results(results, f"Запит: '{query}'")


# ============================================================
# 2. Пошук з фільтрацією
# ============================================================
print("\n" + "=" * 70)
print("  ЧАСТИНА 2: Пошук з фільтрацією")
print("=" * 70)

# Приклад A: reinforcement learning за останні 5 років, категорія cs.LG
query_rl = "reinforcement learning for game playing"
query_rl_emb = encode_query(query_rl)

results_a = index.query(
    vector=query_rl_emb,
    top_k=TOP_K,
    include_metadata=True,
    filter={
        "year": {"$gte": 2020},
        "category": {"$eq": "cs.LG"},
    },
)
print_results(results_a, "Приклад A: reinforcement learning (cs.LG, 2020+)")

# Приклад B: старіші статті (до 2015 року), будь-яка категорія
results_b = index.query(
    vector=query_rl_emb,
    top_k=TOP_K,
    include_metadata=True,
    filter={
        "year": {"$lt": 2015},
    },
)
print_results(results_b, "Приклад B: reinforcement learning (до 2015)")

# Порівняння
print("--- Порівняння A vs B ---")
print("Приклад A (2020+, cs.LG): новіші статті, вужча тематика ML/DL.")
print("Приклад B (до 2015): класичні роботи, ширший спектр категорій.")
print("Фільтрація дозволяє звузити пошук до релевантного часового періоду")
print("або предметної області, зберігаючи семантичну релевантність.")


# ============================================================
# 3. Порівняння метрик схожості (локально)
# ============================================================
print("\n" + "=" * 70)
print("  ЧАСТИНА 3: Порівняння метрик схожості")
print("=" * 70)

# Завантаження всіх ембеддингів
all_embeddings = np.load("embeddings/embeddings.npy")
query_vec = np.array(encode_query(query))

# Cosine similarity (для нормалізованих = dot product)
cosine_scores = all_embeddings @ query_vec
cosine_top_idx = np.argsort(cosine_scores)[::-1][:TOP_K]

# Dot product
dot_scores = all_embeddings @ query_vec
dot_top_idx = np.argsort(dot_scores)[::-1][:TOP_K]

# L2 distance (менше = ближче)
l2_distances = np.linalg.norm(all_embeddings - query_vec, axis=1)
l2_top_idx = np.argsort(l2_distances)[:TOP_K]

print(f"\nЗапит: '{query}'\n")

print("--- Топ-5 за Cosine Similarity ---")
for rank, idx in enumerate(cosine_top_idx, 1):
    print(f"  #{rank} | Score: {cosine_scores[idx]:.4f} | {df.iloc[idx]['title'][:80]}")

print("\n--- Топ-5 за Dot Product ---")
for rank, idx in enumerate(dot_top_idx, 1):
    print(f"  #{rank} | Score: {dot_scores[idx]:.4f} | {df.iloc[idx]['title'][:80]}")

print("\n--- Топ-5 за L2 Distance (менше = краще) ---")
for rank, idx in enumerate(l2_top_idx, 1):
    print(f"  #{rank} | Distance: {l2_distances[idx]:.4f} | {df.iloc[idx]['title'][:80]}")

# Порівняння
print("\n--- Порівняння результатів ---")
cosine_set = set(cosine_top_idx)
dot_set = set(dot_top_idx)
l2_set = set(l2_top_idx)

print(f"Cosine та Dot Product збігаються: {cosine_set == dot_set}")
print(f"Cosine та L2 збігаються: {cosine_set == l2_set}")
print(f"Спільні між усіма трьома: {len(cosine_set & dot_set & l2_set)}/{TOP_K}")
