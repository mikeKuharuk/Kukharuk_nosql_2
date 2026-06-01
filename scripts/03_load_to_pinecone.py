"""
Скрипт завантаження ембеддингів і метаданих в Pinecone.

Використання:
    python scripts/03_load_to_pinecone.py
"""

import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200  # Pinecone рекомендує батчі до 200 векторів

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Створюємо індекс (якщо не існує)
existing_indexes = [idx.name for idx in pc.list_indexes()]

if INDEX_NAME not in existing_indexes:
    print(f"Створюємо індекс '{INDEX_NAME}'...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1",
        ),
    )
    # Чекаємо, поки індекс буде готовий
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        print("Чекаємо готовності індексу...")
        time.sleep(5)
    print("Індекс готовий!")
else:
    print(f"Індекс '{INDEX_NAME}' вже існує.")

index = pc.Index(INDEX_NAME)

# Завантажуємо дані
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)
print(f"Завантажено {len(df)} статей і {len(embeddings)} ембеддингів")

# Завантаження в Pinecone батчами
print("Завантаження в Pinecone...")
for i in tqdm(range(0, len(df), BATCH_SIZE)):
    batch_df = df.iloc[i : i + BATCH_SIZE]
    batch_emb = embeddings[i : i + BATCH_SIZE]

    vectors = []
    for j, (_, row) in enumerate(batch_df.iterrows()):
        vectors.append({
            "id": f"paper_{i + j}",
            "values": batch_emb[j].tolist(),
            "metadata": {
                "arxiv_id": str(row["id"]),
                "title": str(row["title"])[:500],
                "abstract": str(row["abstract"])[:500],
                "authors": str(row["authors"])[:200],
                "year": int(row["year"]),
                "category": str(row["category"]),
            },
        })

    index.upsert(vectors=vectors)

# Перевірка
time.sleep(5)  # Даємо час на індексацію
stats = index.describe_index_stats()
print(f"\nЗагальна кількість векторів в індексі: {stats.total_vector_count}")
