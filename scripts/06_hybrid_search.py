"""
Скрипт гібридного пошуку: BM25 + векторний пошук з Reciprocal Rank Fusion.

Використання:
    python scripts/06_hybrid_search.py
"""

import os
import math
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10  # беремо ширше, щоб RRF міг переранжувати
FINAL_K = 5  # фінальний топ для виводу

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


# ============================================================
# 1. Побудова BM25-індексу
# ============================================================
print("Побудова BM25-індексу...")
corpus = (df["title"] + " " + df["abstract"]).tolist()
tokenized_corpus = [doc.lower().split() for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)
print(f"BM25-індекс побудовано на {len(corpus)} документах")


# ============================================================
# 2. Функції пошуку
# ============================================================
def bm25_search(query: str, top_k: int = TOP_K) -> list:
    """BM25-пошук: повертає список (idx, score)."""
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]


def vector_search(query: str, top_k: int = TOP_K) -> list:
    """Векторний пошук через Pinecone: повертає список (idx, score)."""
    query_emb = model.encode(query, normalize_embeddings=True).tolist()
    results = index.query(vector=query_emb, top_k=top_k, include_metadata=True)
    result_list = []
    for match in results["matches"]:
        # Конвертуємо paper_ID → індекс у DataFrame
        paper_idx = int(match["id"].replace("paper_", ""))
        result_list.append((paper_idx, float(match["score"])))
    return result_list


def reciprocal_rank_fusion(ranked_lists: list, k: int = 60) -> list:
    """
    Reciprocal Rank Fusion (RRF).
    Формула: RRF_score(d) = Σ 1 / (k + rank_i(d))
    де rank_i — ранг документа d у i-му списку.
    """
    rrf_scores = {}
    for ranked_list in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked_list, 1):
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = 0.0
            rrf_scores[doc_id] += 1.0 / (k + rank)

    # Сортуємо за RRF-скором
    sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_docs


def hybrid_search(query: str, top_k: int = TOP_K, rrf_k: int = 60) -> list:
    """Гібридний пошук: BM25 + векторний через RRF."""
    bm25_results = bm25_search(query, top_k)
    vector_results = vector_search(query, top_k)
    fused = reciprocal_rank_fusion([bm25_results, vector_results], k=rrf_k)
    return fused


# ============================================================
# 3. Функції виводу
# ============================================================
def print_bm25_results(results, title="BM25"):
    """Виводить результати BM25."""
    print(f"\n  {title}")
    print(f"  {'-' * 60}")
    for rank, (idx, score) in enumerate(results[:FINAL_K], 1):
        row = df.iloc[idx]
        print(f"  #{rank} | BM25 Score: {score:.4f}")
        print(f"  Title: {row['title'][:80]}")
        print(f"  Category: {row['category']} | Year: {row['year']}")
        print()


def print_vector_results(results, title="Vector Search"):
    """Виводить результати векторного пошуку."""
    print(f"\n  {title}")
    print(f"  {'-' * 60}")
    for rank, (idx, score) in enumerate(results[:FINAL_K], 1):
        row = df.iloc[idx]
        print(f"  #{rank} | Cosine Score: {score:.4f}")
        print(f"  Title: {row['title'][:80]}")
        print(f"  Category: {row['category']} | Year: {row['year']}")
        print()


def print_hybrid_results(results, title="Hybrid (RRF)"):
    """Виводить результати гібридного пошуку."""
    print(f"\n  {title}")
    print(f"  {'-' * 60}")
    for rank, (idx, rrf_score) in enumerate(results[:FINAL_K], 1):
        row = df.iloc[idx]
        print(f"  #{rank} | RRF Score: {rrf_score:.6f}")
        print(f"  Title: {row['title'][:80]}")
        print(f"  Category: {row['category']} | Year: {row['year']}")
        print()


# ============================================================
# 4. Три демонстраційні запити
# ============================================================
test_queries = [
    "BERT fine-tuning",  # точний термін
    "Yann LeCun convolutional networks",  # ім'я автора
    "making computers understand human emotions from text",  # перефразування
]

for query in test_queries:
    print("\n" + "=" * 70)
    print(f"  Запит: '{query}'")
    print("=" * 70)

    bm25_res = bm25_search(query)
    vec_res = vector_search(query)
    hybrid_res = hybrid_search(query)

    print_bm25_results(bm25_res, "BM25")
    print_vector_results(vec_res, "Vector Search (Pinecone)")
    print_hybrid_results(hybrid_res, "Hybrid Search (RRF, k=60)")

    # Порівняння
    bm25_ids = set(idx for idx, _ in bm25_res[:FINAL_K])
    vec_ids = set(idx for idx, _ in vec_res[:FINAL_K])
    hybrid_ids = set(idx for idx, _ in hybrid_res[:FINAL_K])

    only_in_hybrid = hybrid_ids - (bm25_ids | vec_ids)
    print(f"  --- Порівняння ---")
    print(f"  Спільні BM25 і Vector: {len(bm25_ids & vec_ids)}")
    print(f"  Тільки в Hybrid (не в жодному окремому топ-5): {len(only_in_hybrid)}")
    print()
