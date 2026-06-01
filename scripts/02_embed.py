"""
Скрипт генерації ембеддингів за допомогою моделі allenai/specter2_base.

Використання:
    python scripts/02_embed.py
"""

import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_FILE = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "embeddings.npy")
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64

# 1. Завантажити датасет
df = pd.read_parquet(INPUT_FILE)
print(f"Завантажено {len(df)} статей з {INPUT_FILE}")

# 2. Підготовка текстів: title + [SEP] + abstract
texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()
print(f"Підготовлено {len(texts)} текстів для кодування")

# 3. Завантаження моделі
print(f"Завантаження моделі {MODEL_NAME}...")
model = SentenceTransformer(MODEL_NAME)

# 4. Генерація ембеддингів
print("Генерація ембеддингів...")
embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
)

# 5. Перевірка результатів
print(f"\nКількість оброблених текстів: {len(embeddings)}")
print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.6f}")

# 6. Збереження ембеддингів
os.makedirs(OUTPUT_DIR, exist_ok=True)
np.save(OUTPUT_FILE, embeddings)
print(f"\nЕмбеддинги збережено в {OUTPUT_FILE}")
print(f"Розмір файлу: {os.path.getsize(OUTPUT_FILE) / 1024 / 1024:.1f} MB")
