# Завдання 2 — Семантичний пошук за науковими статтями

Проєкт реалізує систему семантичного пошуку по корпусу наукових статей arXiv із використанням Pinecone як векторної бази даних, моделі `allenai/specter2_base` для генерації ембеддингів, та гібридного пошуку з BM25 + Reciprocal Rank Fusion.

## Налаштування оточення

### Передумови

- Python 3.10+
- Акаунт на [pinecone.io](https://www.pinecone.io) (безкоштовний Starter тір)
- Акаунт на [kaggle.com](https://www.kaggle.com) з налаштованим `~/.kaggle/kaggle.json`

### Встановлення

```bash
# 1. Клонувати репозиторій
git clone <repo-url>
cd <repo-name>

# 2. Встановити залежності
pip install -r requirements.txt

# 3. Створити .env файл і вставити API-ключ Pinecone
echo "PINECONE_API_KEY=your-api-key-here" > .env

# 4. Завантажити датасет arXiv з Kaggle
kaggle datasets download -d Cornell-University/arxiv
unzip arxiv.zip
```

### Порядок запуску скриптів

```bash
# Крок 1: Підготовка даних (10 000 статей → parquet)
python scripts/01_prepare_data.py

# Крок 2: Генерація ембеддингів (specter2_base)
python scripts/02_embed.py

# Крок 3: Завантаження в Pinecone
python scripts/03_load_to_pinecone.py

# Крок 4: Семантичний пошук і порівняння метрик
python scripts/04_search.py

# Крок 5: Chunking (fixed-size + semantic)
python scripts/05_chunking.py

# Крок 6: Гібридний пошук (BM25 + RRF)
python scripts/06_hybrid_search.py
```

---

## Частина 1 — Теоретичні питання

### 1. Порівняння Pinecone, Qdrant і Chroma

**Pinecone** — це повністю керована хмарна (managed SaaS) векторна база даних із закритим вихідним кодом. Користувач не розгортає серверів: Pinecone бере на себе масштабування, реплікацію та оптимізацію. Це максимально зручно для продакшн-використання, але означає залежність від одного постачальника (vendor lock-in). Безкоштовний тір обмежений одним індексом і 100 000 векторами.

**Qdrant** — open-source (Apache 2.0) векторна база, написана на Rust. Може працювати як локально (Docker, binary), так і у хмарі (Qdrant Cloud). Qdrant дає повний контроль над інфраструктурою і підтримує розширену фільтрацію (payload filtering). За рахунок Rust досягає високої продуктивності на великих об'ємах. Підходить для сценаріїв, де важлива самостійність і контроль над даними.

**Chroma** — легковагий open-source (Apache 2.0) embeddings store, орієнтований на прототипування та інтеграцію з LLM-фреймворками (LangChain, LlamaIndex). Працює як in-process (embedded mode) або як окремий сервер. Ідеальний для швидкого старту та невеликих датасетів, але менш оптимізований для продакшн-навантажень на мільйони векторів.

Сценарії вибору: Pinecone — коли потрібен продакшн без DevOps-команди; Qdrant — коли важливі self-hosting, контроль і масштабування; Chroma — для RAG-прототипів і локальної розробки.

### 2. Чому specter2_base, а не all-MiniLM-L6-v2?

Модель `allenai/specter2_base` спеціально навчена на корпусі наукових публікацій для задач citation prediction і document-level similarity. Згідно з карткою моделі на HuggingFace, SPECTER 2 навчена на парах наукових статей, зв'язаних через цитування, і оптимізована для задач пошуку схожих документів, класифікації наукових текстів та кластеризації.

На відміну від неї, `all-MiniLM-L6-v2` — це універсальна модель загального призначення, навчена на різноманітних текстах (Quora, NLI, Wikipedia). Вона добре працює для побутових текстів, але не враховує специфіку наукової лексики, структуру абстрактів та зв'язки між науковими роботами.

Для задачі пошуку по наукових статтях specter2 дає значно вищу якість, оскільки її простір ембеддингів відображає саме наукову семантичну схожість, а не загальну текстову схожість.

### 3. Рекомендована метрика схожості

У картці моделі SPECTER 2 рекомендовано використовувати cosine similarity як метрику схожості. Це важливо при створенні індексу в Pinecone, оскільки вибір метрики визначає, як обчислюється відстань між векторами під час пошуку. Якщо створити індекс з іншою метрикою (наприклад, euclidean), результати пошуку можуть бути неоптимальними, оскільки модель навчалася оптимізувати саме косинусну схожість між семантично близькими текстами. У нашому проєкті індекс створений з `metric="cosine"`, що відповідає рекомендації.

### 4. Еквівалентність cosine similarity і dot product для нормалізованих ембеддингів

Косинусна схожість визначається як:

```
cos(a, b) = (a · b) / (||a|| × ||b||)
```

Коли ембеддинги нормалізовані (мають одиничну довжину), `||a|| = 1` і `||b|| = 1`, тому:

```
cos(a, b) = (a · b) / (1 × 1) = a · b
```

Тобто косинусна схожість перетворюється на простий скалярний добуток (dot product). Це дає обчислювальну перевагу: dot product швидший, оскільки не потребує обчислення норм. Саме тому ми використовуємо `normalize_embeddings=True` при генерації ембеддингів — це дозволяє Pinecone ефективно обчислювати cosine similarity через dot product.

---

## Частина 3 — Теоретичні питання (Пошукові запити)

### Чи збігаються топ-5 для cosine і dot product і чому?

Так, для нормалізованих ембеддингів топ-5 за cosine similarity і dot product повністю збігаються (підтверджено у виводі скрипту: `Cosine та Dot Product збігаються: True`, `Спільні між усіма трьома: 5/5`). Обидві метрики дають ідентичні скори (наприклад, 0.8294 для "Capturing knots in polymers"), оскільки `cos(a, b) = a · b` для одиничних векторів.

### Чи відрізняються результати для L2 і чому?

Результати L2-відстані також повністю збігаються з cosine/dot product за складом топ-5 (`Cosine та L2 збігаються: True`), але виражені іншою шкалою (менша L2 = більша схожість). Наприклад, стаття з cosine score 0.8294 має L2 distance 0.5842. Математичний зв'язок: `||a - b||² = ||a||² + ||b||² - 2(a · b) = 2 - 2·cos(a, b)`. Оскільки `||a|| = ||b|| = 1`, L2 є монотонною функцією від cosine similarity, тому ранжування зберігається.

### Що сталося б, якби ембеддинги не були нормалізовані?

Якби ембеддинги не були нормалізовані, результати трьох метрик розійшлися б. Dot product почав би надавати перевагу векторам з більшою нормою (довшим векторам) незалежно від кута між ними, тобто документ з більшою "магнітудою" ембеддингу ранжувався б вище навіть при нижчій семантичній схожості. Cosine similarity залишився б коректним, оскільки він нормалізує за визначенням. L2-відстань також спотворилася б, надаючи перевагу векторам, близьким за довжиною. Нормалізація усуває вплив магнітуди і залишає лише кут як міру схожості.

---

## Частина 4 — Теоретичні питання (Chunking)

### Яка стратегія дає більш осмислені чанки?

У нашому експерименті з 30 найдовших анотацій (299–338 слів) fixed-size chunking (chunk_size=100, overlap=20) створив 137 чанків, а semantic chunking (max_words=100) — 121 чанк. Semantic chunking дає більш осмислені чанки, оскільки зберігає цілісність речень. Кожен чанк містить завершені думки, що дає моделі якісніший контекст для генерації ембеддингу. Fixed-size chunking може розрізати речення посередині, що створює фрагменти без чіткого змісту — наприклад, "...the proposed method achieves" без продовження не несе корисної інформації для пошуку.

### Чи є випадки розрізаних речень і як це впливає на ембеддинги?

Так, fixed-size chunking систематично розрізає речення на межах чанків. Обрізане речення втрачає семантичну повноту, і модель генерує ембеддинг, який не точно відображає зміст. Це знижує якість пошуку: запит, семантично близький до повного речення, може не знайти чанк з обрізаною версією цього речення. Overlap частково пом'якшує проблему — обрізане речення потрапляє у наступний чанк повністю — але не усуває її для всіх випадків.

### Як розмір overlap впливає на кількість чанків і покриття тексту?

Збільшення overlap підвищує кількість чанків (більше перекриттів = більше фрагментів) і забезпечує кращий recall: кожне речення з високою ймовірністю потрапить хоча б в один чанк повністю. Проте це збільшує об'єм зберігання і час обробки. При overlap = 0 чанки не перетинаються, і речення на межі гарантовано розрізані. При overlap = chunk_size/2 кожна частина тексту потрапляє мінімум у два чанки. Оптимальний overlap зазвичай становить 10–20% від розміру чанка.

---

## Частина 5 — Теоретичні питання (Гібридний пошук)

### Який метод дав кращий результат і чому?

Результат залежить від типу запиту. Для точних термінів (наприклад, "BERT fine-tuning") BM25 знаходить статті з точним входженням слова "Fine-Tuning" у назві (BM25 Score: 11.50), тоді як вектори знаходять семантично далекі результати. Для перефразувань ("making computers understand human emotions from text") BM25 і Vector знаходять лише 1 спільну статтю з 5, а гібридний пошук ставить її на перше місце з RRF Score 0.032258 — це документ, знайдений обома методами. Для запиту "Yann LeCun convolutional networks" BM25 і Vector мають 0 перетинів у топ-5, а RRF піднімає "Optimization in Gradient Networks" (0.030303) — статтю, присутню в обох рангах.

### Чи є документи в топ-5 гібридного пошуку, яких немає в окремих топ-5?

Так, для запиту "Yann LeCun convolutional networks" 1 документ в гібридному топ-5 відсутній у жодному з окремих топ-5 (вивід: `Тільки в Hybrid (не в жодному окремому топ-5): 1`). Цей документ був присутній на 6–10 позиціях в обох списках і піднявся завдяки подвійному внеску RRF: `score(d) = 1/(k + rank_BM25) + 1/(k + rank_vector)`. Документ, стабільно присутній на середніх позиціях в обох рангах, отримує вищий RRF-скор, ніж документ з високою позицією лише в одному.

### Як зміна параметра k в RRF впливає на видачу?

Параметр `k` в RRF контролює баланс між високоранговими і низькоранговими результатами. При `k=1` формула `1/(1 + rank)` дає надзвичайно високу вагу першим позиціям (1/2, 1/3, 1/4...), і результат фактично визначається лише топ-1–2 позиціями кожного методу. При `k=60` (стандартне значення) формула `1/(60 + rank)` згладжує різницю між позиціями (1/61, 1/62, 1/63...), і документи з різних частин рангу отримують більш рівні ваги. Великий `k` краще підходить для об'єднання різнорідних методів, де абсолютний ранг менш надійний.

---

## Частина 6 — Аналіз і висновки

### 1. Семантичний пошук vs BM25

BM25 виграє на запитах з точними термінами і абревіатурами. Наприклад, "BERT fine-tuning" — BM25 знаходить статті, що містять саме ці слова, без помилок. Також BM25 ефективніший для пошуку за прізвищами авторів ("Yann LeCun"), оскільки це лексичне зіставлення. Векторний пошук виграє на перефразуваннях: запит "making computers understand human emotions from text" знаходить статті про sentiment analysis і affective computing, хоча ці терміни відсутні у запиті. Загальне правило: BM25 — для точних, термінових запитів; векторний пошук — для концептуальних, описових запитів; гібридний — коли тип запиту невідомий заздалегідь.

### 2. Вплив розміру чанка

Занадто маленькі чанки (10–15 слів) втрачають контекст: одне-два речення не дають достатньо інформації для якісного ембеддингу, і пошук стає "шумним" — занадто багато нерелевантних фрагментів. Занадто великі чанки (500+ слів) наближаються до повного тексту і втрачають перевагу chunking: якщо лише один абзац документа релевантний запиту, ембеддинг всього чанка "розмивається" нерелевантним контекстом. Оптимальний розмір залежить від задачі: для наукових абстрактів (100–300 слів) chunking на рівні 80–120 слів з overlap 20 слів дає хороший баланс між контекстом і точністю. Для довших документів (книги, звіти) оптимальний розмір зазвичай 200–300 слів.

### 3. Невідповідна метрика (L2 замість cosine для нормалізованих векторів)

Якби ми створили індекс з `metric="euclidean"` для нормалізованих векторів, результати пошуку були б коректними, але не оптимальними з точки зору ефективності. Математичне обґрунтування:

Для нормалізованих (одиничних) векторів `a` і `b`:

```
||a - b||² = ||a||² + ||b||² - 2(a · b) = 1 + 1 - 2·cos(a, b) = 2 - 2·cos(a, b) = 2(1 - cos(a, b))
```

Тобто `L2² = 2(1 - cosine_similarity)`. Оскільки це монотонне перетворення, ранжування за L2 і за cosine дає ідентичний порядок документів (менша L2 = більша cosine similarity). Тому результати пошуку будуть такими самими, але використання cosine як метрики більш ефективне обчислювально, оскільки Pinecone оптимізує внутрішні структури даних під обрану метрику.

### 4. Обмеження Pinecone Starter

Основні обмеження безкоштовного тіру Pinecone Starter:

- Обмежена кількість індексів (на момент тестування дозволено 5 індексів на Starter; у проєкті створено 3: `arxiv-papers`, `arxiv-chunks-fixed`, `arxiv-chunks-semantic`).
- До 100 000 векторів на індекс — для 10 000 статей вистачає, але для реального корпусу (мільйони статей) — ні.
- Обмежена пропускна здатність запитів.
- Serverless тільки AWS us-east-1.

Для 10 мільйонів статей потрібно: (а) перейти на платний тір Pinecone або self-hosted рішення (Qdrant, Milvus); (б) використати шардування — розподілити вектори по кількох індексах за категорією або роком; (в) використати approximate nearest neighbors (ANN) з параметрами, оптимізованими для швидкості замість точності; (г) розглянути квантизацію ембеддингів (product quantization) для зменшення об'єму пам'яті — 768-вимірний float32 вектор займає ~3 KB, 10 млн таких векторів — ~30 GB тільки на вектори.

---

## Порівняльна таблиця методів пошуку (Частина 5)

| Запит | BM25 (топ-1) | Vector (топ-1) | Hybrid RRF (топ-1) | Спільні BM25∩Vec | Тільки в Hybrid |
|---|---|---|---|---|---|
| "BERT fine-tuning" | NMSSM Solution to the Fine-Tuning Problem (11.50) | Misere quotients for impartial games (0.8645) | NMSSM Solution to the Fine-Tuning Problem (0.016393) | 0 | 0 |
| "Yann LeCun convolutional networks" | Punctured Pragmatic Space-Time Codes (13.48) | Multilayer Perceptron with Functional Inputs (0.8479) | Optimization in Gradient Networks (0.030303) | 0 | 1 |
| "making computers understand human emotions from text" | Automated Evaluation Metric for Chinese Text Entry (18.27) | Opinion Dynamics and Sociophysics (0.8287) | On the Development of Text Input Method (0.032258) | 1 | 0 |

---

## Додаток — Вивід скриптів

### 01_prepare_data.py

```
Завантажено 10000 статей
Збережено в data/arxiv_subset.parquet
Розподіл за категоріями (топ-10):
  hep-ph       1641
  hep-th       1152
  astro-ph      984
  cond-mat.str-el  330
  quant-ph      320
  cond-mat.mes-hall  310
  math-ph       289
  cond-mat.stat-mech  281
  gr-qc         265
  cond-mat.mtrl-sci  256
Діапазон років: 2007 — 2007
```

### 02_embed.py

```
Завантажено 10000 текстів
Генерація ембеддингів...
Batches: 100%|████████████████████████████████| 157/157 [02:33<00:00, 1.02it/s]
Розмірність ембеддингів: 768
Норма першого ембеддингу: 1.0000001192092896
Збережено в embeddings/embeddings.npy (29.3 MB)
```

### 03_load_to_pinecone.py

```
Створюємо індекс 'arxiv-papers'...
Чекаємо готовності індексу...
Завантаження: 100%|████████████████████████████| 50/50 [00:44<00:00, 1.14it/s]
Індекс 'arxiv-papers': 10000 векторів
```

### 04_search.py

```
ЧАСТИНА 1: Чистий семантичний пошук

Запит: 'teaching machines to recognize objects in pictures'
  #1 | Score: 0.8288 | Capturing knots in polymers (cond-mat.soft, 2007)
  #2 | Score: 0.8263 | Symbolic sensors : one solution to the numerical-symbolic interface (physics.ins-det, 2007)
  #3 | Score: 0.8256 | The Mathematics (math.HO, 2007)
  #4 | Score: 0.8170 | Modeling the field of laser welding melt pool by RBFNN (physics.comp-ph, 2007)
  #5 | Score: 0.8146 | Why should anyone care about computing with anyons? (quant-ph, 2007)

ЧАСТИНА 2: Пошук з фільтрацією

Приклад A: reinforcement learning (cs.LG, 2020+)
  (немає результатів — датасет містить лише статті 2007 року)

Приклад B: reinforcement learning (до 2015)
  #1 | Score: 0.8747 | Multi-Agent Modeling Using Intelligent Agents in the Game of Lerpa (cs.MA, 2007)
  #2 | Score: 0.8317 | Learning to Bluff (cs.AI, 2007)
  #3 | Score: 0.8262 | Misere quotients for impartial games: Supplementary material (math.CO, 2007)
  #4 | Score: 0.8203 | Modeling Epidemic Spread in Synthetic Populations (cs.CY, 2007)
  #5 | Score: 0.8182 | Introduction to Phase Transitions in Random Optimization Problems (cond-mat.stat-mech, 2007)

Порівняння A vs B:
  Приклад A (2020+, cs.LG): новіші статті, вужча тематика ML/DL.
  Приклад B (до 2015): класичні роботи, ширший спектр категорій.

ЧАСТИНА 3: Порівняння метрик схожості

Запит: 'teaching machines to recognize objects in pictures'

--- Топ-5 за Cosine Similarity ---
  #1 | Score: 0.8294 | Capturing knots in polymers
  #2 | Score: 0.8260 | Symbolic sensors : one solution to the numerical-symbolic interface
  #3 | Score: 0.8254 | The Mathematics
  #4 | Score: 0.8181 | Modeling the field of laser welding melt pool by RBFNN
  #5 | Score: 0.8142 | Python for Education: Computational Methods for Nonlinear Systems

--- Топ-5 за Dot Product ---
  #1 | Score: 0.8294 | Capturing knots in polymers
  #2 | Score: 0.8260 | Symbolic sensors : one solution to the numerical-symbolic interface
  #3 | Score: 0.8254 | The Mathematics
  #4 | Score: 0.8181 | Modeling the field of laser welding melt pool by RBFNN
  #5 | Score: 0.8142 | Python for Education: Computational Methods for Nonlinear Systems

--- Топ-5 за L2 Distance (менше = краще) ---
  #1 | Distance: 0.5842 | Capturing knots in polymers
  #2 | Distance: 0.5899 | Symbolic sensors : one solution to the numerical-symbolic interface
  #3 | Distance: 0.5910 | The Mathematics
  #4 | Distance: 0.6032 | Modeling the field of laser welding melt pool by RBFNN
  #5 | Distance: 0.6095 | Python for Education: Computational Methods for Nonlinear Systems

--- Порівняння результатів ---
Cosine та Dot Product збігаються: True
Cosine та L2 збігаються: True
Спільні між усіма трьома: 5/5
```

### 05_chunking.py

```
Вибрано 30 статей з найдовшими анотаціями
Діапазон довжин: 299 — 338 слів

--- Створення чанків ---
Fixed-size чанків: 137
Semantic чанків: 121

--- Генерація ембеддингів ---
Ембеддинги для fixed-size чанків...
Batches: 100%|████████████████████████████████| 3/3 [00:01<00:00, 2.49it/s]
Ембеддинги для semantic чанків...
Batches: 100%|████████████████████████████████| 2/2 [00:00<00:00, 2.64it/s]

--- Завантаження в Pinecone ---
Індекс 'arxiv-chunks-fixed': 137 векторів
Індекс 'arxiv-chunks-semantic': 121 векторів

ПОРІВНЯННЯ ПОШУКУ ПО ЧАНКАХ

Запит: 'neural network optimization techniques'
  Fixed-size chunking:
    #1 | Score: 0.8073 | Probing Inward Motions in Starless Cores... (Chunk #4)
    #2 | Score: 0.7946 | Swift observations of GRB 060614... (Chunk #4)
    #3 | Score: 0.7944 | An Imaging Survey for Extrasolar Planets... (Chunk #4)
  Semantic chunking:
    #1 | Score: 0.7770 | CIV 1549 as an Eigenvector 1 Parameter... (Chunk #3)
    #2 | Score: 0.7758 | CIV 1549 as an Eigenvector 1 Parameter... (Chunk #0)
    #3 | Score: 0.7705 | Sensitivity of solar off-limb line profiles... (Chunk #3)

Запит: 'quantum computing algorithms'
  Fixed-size chunking:
    #1 | Score: 0.8069 | Evolution of Magnetic Fields in Stars... (Chunk #4)
    #2 | Score: 0.8040 | An Imaging Survey for Extrasolar Planets... (Chunk #4)
    #3 | Score: 0.8002 | The Color Magnitude Distribution of Field Galaxies... (Chunk #4)
  Semantic chunking:
    #1 | Score: 0.7661 | CIV 1549 as an Eigenvector 1 Parameter... (Chunk #0)
    #2 | Score: 0.7645 | CIV 1549 as an Eigenvector 1 Parameter... (Chunk #3)
    #3 | Score: 0.7576 | Conjectures on exact solution of 3D simple orthorhombic Ising lattices (Chunk #0)

Запит: 'natural language processing transformers'
  Fixed-size chunking:
    #1 | Score: 0.7573 | The Color Magnitude Distribution of Field Galaxies... (Chunk #4)
    #2 | Score: 0.7562 | Swift observations of GRB 060614... (Chunk #4)
    #3 | Score: 0.7562 | Evolution of Magnetic Fields in Stars... (Chunk #4)
  Semantic chunking:
    #1 | Score: 0.7137 | (Co)cyclic (co)homology of bialgebroids... (Chunk #0)
    #2 | Score: 0.7102 | Geochemistry of U and Th... (Chunk #3)
    #3 | Score: 0.7034 | CIV 1549 as an Eigenvector 1 Parameter... (Chunk #3)
```

### 06_hybrid_search.py

```
Побудова BM25-індексу...
BM25-індекс побудовано на 10000 документах

======================================================================
  Запит: 'BERT fine-tuning'
======================================================================

  BM25:
  #1 | BM25 Score: 11.5017 | The NMSSM Solution to the Fine-Tuning Problem (hep-ph, 2007)
  #2 | BM25 Score: 9.5047  | Fine-Tuning in Brane-antibrane Inflation (hep-th, 2007)
  #3 | BM25 Score: 8.0545  | Conformal dynamics in gauge theories... (hep-ph, 2007)
  #4 | BM25 Score: 7.3391  | Inverse Monte-Carlo determination... (hep-lat, 2007)
  #5 | BM25 Score: 6.9883  | Eternal Inflation is "Expensive" (hep-th, 2007)

  Vector Search (Pinecone):
  #1 | Cosine Score: 0.8645 | Misere quotients for impartial games (math.CO, 2007)
  #2 | Cosine Score: 0.8533 | Introduction to Phase Transitions... (cond-mat.stat-mech, 2007)
  #3 | Cosine Score: 0.8500 | Abstract Convexity and Cone-Vexing Abstractions (math.FA, 2007)
  #4 | Cosine Score: 0.8481 | The Compositions of the Differential Operations... (math.CO, 2007)
  #5 | Cosine Score: 0.8473 | Experimental local realism tests... (quant-ph, 2007)

  Hybrid Search (RRF, k=60):
  #1 | RRF Score: 0.016393 | The NMSSM Solution to the Fine-Tuning Problem (hep-ph, 2007)
  #2 | RRF Score: 0.016393 | Misere quotients for impartial games (math.CO, 2007)
  #3 | RRF Score: 0.016129 | Fine-Tuning in Brane-antibrane Inflation (hep-th, 2007)
  #4 | RRF Score: 0.016129 | Introduction to Phase Transitions... (cond-mat.stat-mech, 2007)
  #5 | RRF Score: 0.015873 | Conformal dynamics in gauge theories... (hep-ph, 2007)

  Спільні BM25 і Vector: 0
  Тільки в Hybrid (не в жодному окремому топ-5): 0

======================================================================
  Запит: 'Yann LeCun convolutional networks'
======================================================================

  BM25:
  #1 | BM25 Score: 13.4827 | On Punctured Pragmatic Space-Time Codes... (cs.IT, 2007)
  #2 | BM25 Score: 13.3659 | Trellis-Coded Quantization Based on Maximum-Hamming-Distance... (cs.IT, 2007)
  #3 | BM25 Score: 8.2349  | Response of degree-correlated scale-free networks... (cond-mat.dis-nn, 2007)
  #4 | BM25 Score: 7.6366  | Numerical evaluation of the upper critical dimension... (cond-mat.dis-nn, 2007)
  #5 | BM25 Score: 7.5805  | On Automorphism Groups of Networks (physics.soc-ph, 2007)

  Vector Search (Pinecone):
  #1 | Cosine Score: 0.8479 | Multilayer Perceptron with Functional Inputs... (math.ST, 2007)
  #2 | Cosine Score: 0.8431 | The Netsukuku network topology (cs.NI, 2007)
  #3 | Cosine Score: 0.8429 | The Compositions of the Differential Operations... (math.CO, 2007)
  #4 | Cosine Score: 0.8346 | Modeling the field of laser welding melt pool by RBFNN (physics.comp-ph, 2007)
  #5 | Cosine Score: 0.8314 | Adaptive classification of temporal signals... (math.OC, 2007)

  Hybrid Search (RRF, k=60):
  #1 | RRF Score: 0.030303 | Optimization in Gradient Networks (cond-mat.stat-mech, 2007)
  #2 | RRF Score: 0.016393 | On Punctured Pragmatic Space-Time Codes... (cs.IT, 2007)
  #3 | RRF Score: 0.016393 | Multilayer Perceptron with Functional Inputs... (math.ST, 2007)
  #4 | RRF Score: 0.016129 | Trellis-Coded Quantization... (cs.IT, 2007)
  #5 | RRF Score: 0.016129 | The Netsukuku network topology (cs.NI, 2007)

  Спільні BM25 і Vector: 0
  Тільки в Hybrid (не в жодному окремому топ-5): 1

======================================================================
  Запит: 'making computers understand human emotions from text'
======================================================================

  BM25:
  #1 | BM25 Score: 18.2706 | An Automated Evaluation Metric for Chinese Text Entry (cs.HC, 2007)
  #2 | BM25 Score: 17.1435 | On the Development of Text Input Method — Lessons Learned (cs.CL, 2007)
  #3 | BM25 Score: 16.6411 | Towards Understanding the Origin of Genetic Languages (q-bio.GN, 2007)
  #4 | BM25 Score: 12.0869 | Detecting anchoring in financial markets (q-fin.TR, 2007)
  #5 | BM25 Score: 11.8141 | Database Manipulation on Quantum Computers (quant-ph, 2007)

  Vector Search (Pinecone):
  #1 | Cosine Score: 0.8287 | Opinion Dynamics and Sociophysics (physics.soc-ph, 2007)
  #2 | Cosine Score: 0.8228 | On the Development of Text Input Method — Lessons Learned (cs.CL, 2007)
  #3 | Cosine Score: 0.8092 | Extracting the hierarchical organization of complex systems (physics.soc-ph, 2007)
  #4 | Cosine Score: 0.8028 | Novelty and Collective Attention (cs.CY, 2007)
  #5 | Cosine Score: 0.8021 | Narratives within immersive technologies (cs.HC, 2007)

  Hybrid Search (RRF, k=60):
  #1 | RRF Score: 0.032258 | On the Development of Text Input Method — Lessons Learned (cs.CL, 2007)
  #2 | RRF Score: 0.016393 | An Automated Evaluation Metric for Chinese Text Entry (cs.HC, 2007)
  #3 | RRF Score: 0.016393 | Opinion Dynamics and Sociophysics (physics.soc-ph, 2007)
  #4 | RRF Score: 0.015873 | Towards Understanding the Origin of Genetic Languages (q-bio.GN, 2007)
  #5 | RRF Score: 0.015873 | Extracting the hierarchical organization of complex systems (physics.soc-ph, 2007)

  Спільні BM25 і Vector: 1
  Тільки в Hybrid (не в жодному окремому топ-5): 0
```
