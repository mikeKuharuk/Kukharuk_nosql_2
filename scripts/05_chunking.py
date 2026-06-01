"""
Скрипт chunking: fixed-size та semantic chunking з окремими індексами Pinecone.

Використання:
    python scripts/05_chunking.py
"""

import os
import re
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
BATCH_SIZE = 200

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")

# Вибираємо 30 статей з найдовшими анотаціями
df["abstract_len"] = df["abstract"].str.split().str.len()
long_papers = df.nlargest(30, "abstract_len").reset_index(drop=True)
print(f"Вибрано {len(long_papers)} статей з найдовшими анотаціями")
print(f"Діапазон довжин: {long_papers['abstract_len'].min()} — {long_papers['abstract_len'].max()} слів")


# ============================================================
# Стратегія 1: Fixed-size chunking
# ============================================================
def fixed_size_chunking(text: str, chunk_size: int = 100, overlap: int = 20) -> list:
    """Розбиває текст на чанки фіксованого розміру з перекриттям."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# ============================================================
# Стратегія 2: Semantic chunking
# ============================================================
def semantic_chunking(text: str, max_words: int = 100) -> list:
    """Розбиває текст на чанки по реченнях, зберігаючи семантичну цілісність."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = []
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence.split())
        if current_len + sentence_len > max_words and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_len = sentence_len
        else:
            current_chunk.append(sentence)
            current_len += sentence_len

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# ============================================================
# Створення чанків
# ============================================================
print("\n--- Створення чанків ---")

fixed_chunks = []
semantic_chunks = []

for _, row in long_papers.iterrows():
    text = f"{row['title']} [SEP] {row['abstract']}"

    # Fixed-size
    f_chunks = fixed_size_chunking(text, chunk_size=100, overlap=20)
    for j, chunk in enumerate(f_chunks):
        fixed_chunks.append({
            "arxiv_id": row["id"],
            "title": row["title"],
            "chunk_text": chunk,
            "chunk_idx": j,
            "year": row["year"],
            "category": row["category"],
        })

    # Semantic
    s_chunks = semantic_chunking(text, max_words=100)
    for j, chunk in enumerate(s_chunks):
        semantic_chunks.append({
            "arxiv_id": row["id"],
            "title": row["title"],
            "chunk_text": chunk,
            "chunk_idx": j,
            "year": row["year"],
            "category": row["category"],
        })

print(f"Fixed-size чанків: {len(fixed_chunks)}")
print(f"Semantic чанків: {len(semantic_chunks)}")


# ============================================================
# Генерація ембеддингів для чанків
# ============================================================
print("\n--- Генерація ембеддингів ---")

fixed_texts = [c["chunk_text"] for c in fixed_chunks]
semantic_texts = [c["chunk_text"] for c in semantic_chunks]

print("Ембеддинги для fixed-size чанків...")
fixed_embeddings = model.encode(fixed_texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

print("Ембеддинги для semantic чанків...")
semantic_embeddings = model.encode(semantic_texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)


# ============================================================
# Створення індексів і завантаження в Pinecone
# ============================================================
def create_and_load_index(index_name, chunks_data, embeddings_data):
    """Створює індекс і завантажує чанки в Pinecone."""
    existing_indexes = [idx.name for idx in pc.list_indexes()]

    if index_name in existing_indexes:
        pc.delete_index(index_name)
        print(f"Видалено старий індекс '{index_name}'")
        time.sleep(5)

    print(f"Створюємо індекс '{index_name}'...")
    pc.create_index(
        name=index_name,
        dimension=VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

    while not pc.describe_index(index_name).status["ready"]:
        print("Чекаємо готовності індексу...")
        time.sleep(5)

    idx = pc.Index(index_name)

    # Завантаження батчами
    for i in tqdm(range(0, len(chunks_data), BATCH_SIZE), desc=f"Завантаження {index_name}"):
        batch = chunks_data[i : i + BATCH_SIZE]
        batch_emb = embeddings_data[i : i + BATCH_SIZE]

        vectors = []
        for j, chunk in enumerate(batch):
            vectors.append({
                "id": f"chunk_{i + j}",
                "values": batch_emb[j].tolist(),
                "metadata": {
                    "arxiv_id": str(chunk["arxiv_id"]),
                    "title": str(chunk["title"])[:200],
                    "chunk_text": str(chunk["chunk_text"])[:500],
                    "chunk_idx": int(chunk["chunk_idx"]),
                    "year": int(chunk["year"]),
                    "category": str(chunk["category"]),
                },
            })
        idx.upsert(vectors=vectors)

    time.sleep(5)
    stats = idx.describe_index_stats()
    print(f"Індекс '{index_name}': {stats.total_vector_count} векторів")
    return idx


print("\n--- Завантаження в Pinecone ---")
fixed_index = create_and_load_index("arxiv-chunks-fixed", fixed_chunks, fixed_embeddings)
semantic_index = create_and_load_index("arxiv-chunks-semantic", semantic_chunks, semantic_embeddings)


# ============================================================
# Пошук по чанках
# ============================================================
def search_chunks(idx, query: str, top_k: int = 5):
    """Пошук по чанках."""
    query_emb = model.encode(query, normalize_embeddings=True).tolist()
    results = idx.query(vector=query_emb, top_k=top_k, include_metadata=True)
    return results


def print_chunk_results(results, title="Результати"):
    """Виводить результати пошуку по чанках."""
    print(f"\n  {title}")
    print(f"  {'-' * 60}")
    for i, match in enumerate(results["matches"], 1):
        meta = match["metadata"]
        print(f"  #{i} | Score: {match['score']:.4f}")
        print(f"  Title: {meta.get('title', 'N/A')}")
        print(f"  Chunk #{meta.get('chunk_idx', 'N/A')}: {meta.get('chunk_text', 'N/A')[:120]}...")
        print()


# Тестові запити
test_queries = [
    "neural network optimization techniques",
    "quantum computing algorithms",
    "natural language processing transformers",
]

print("\n" + "=" * 70)
print("  ПОРІВНЯННЯ ПОШУКУ ПО ЧАНКАХ")
print("=" * 70)

for query in test_queries:
    print(f"\n{'=' * 70}")
    print(f"  Запит: '{query}'")

    results_fixed = search_chunks(fixed_index, query)
    print_chunk_results(results_fixed, "Fixed-size chunking")

    results_semantic = search_chunks(semantic_index, query)
    print_chunk_results(results_semantic, "Semantic chunking")
