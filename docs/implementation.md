# Как переиспользовать RAG-код в приложении на LangChain

Для первого запуска на файлах из репозитория пройдите [путь от вопроса до ответа модели с цитатой](first-answer.md). Для постоянного индекса есть [рецепт подключения OpenSearch к той же цепочке](opensearch.md). Ниже — точки подключения для приложения, у которого уже есть свои компоненты LangChain.

Если поиск уже работает, начните с функции для проблемного этапа. Например, `pack_sentences` принимает текст и лимит символов. Диапазоны можно использовать при создании LangChain `Document`. Если уже есть retriever, `build_rag` связывает его с чат-моделью. Для нового сервиса `build_file_rag` собирает весь путь от файлов до ответа. [Упаковка предложений](../ragkit/sentences.py) · [Цепочка](../ragkit/pipeline.py)

## Подключение целиком

Для этого варианта скопируйте каталог `ragkit/` рядом с Python-модулем своего приложения. Он содержит код и список сторонних зависимостей. Внутренние импорты относительные, поэтому каталог можно переименовать. Python 3.10+.

```bash
# Из корня целевого проекта. Укажите путь к этому хранилищу знаний.
cp -R /path/to/rag_best_practics/ragkit ./rag_sources
python -m pip install -r rag_sources/requirements.txt
```

Если каталог назначения уже существует, перенесите изменения выборочно. Для локальных моделей E5 и CrossEncoder дополнительно установите `python -m pip install 'sentence-transformers>=5.2,<6'`. Клиент выбранной чат-модели подключается в приложении.

## Собрать цепочку из компонентов проекта

Вызовите `build_file_rag` при инициализации сервиса. По умолчанию код локально упаковывает предложения в пределах раздела Word, Markdown или текста TXT. В PDF он группирует строки внутри физической страницы, в таблицах Word и Excel сохраняет строки с подписями. LangChain `Embeddings` нужны для индекса и поиска. Чат-модель вызывается на этапе ответа.

```python
from rag_sources.pipeline import build_file_rag

# encoder и chat_model — настроенные LangChain-компоненты вашего проекта.
# Ключ словаря — идентификатор файла с редакцией в вашем каталоге.
chain = build_file_rag(
    {"кадры/поездки-v3.docx": "положение.docx", "финансы/лимиты-v2.xlsx": "лимиты.xlsx"},
    embeddings=encoder,
    chat_model=chat_model,
)
answer = chain.invoke("Какой лимит проживания установлен в действующей редакции?")
print(answer.text)
for label, chunk in answer.citations.items():
    print(label, chunk.source, chunk.locator)
```

**Точки адаптации.** Для работающего индекса передайте его LangChain retriever сразу в `build_rag`. Он должен возвращать `Document` с текстом и метаданными `source`, `locator`. При использовании общего индекса примените права доступа и редакцию в запросе хранилища. На этапе загрузки можно заменить политику разбиения или выбрать собственные шапки таблиц через `chunk_docx` и `chunk_xlsx` с последующим `to_document`. Прямые проверки ссылок выявляют неизвестные адреса. Содержательную подтверждённость утверждений проверяйте по протоколу качества. [Контракт цепочки](../ragkit/pipeline.py) · [Протокол](quality.md)

**Обновление индекса.** При переходе со старых границ на упаковку предложений перестройте индекс затронутых документов. Идентификаторы зависят от адресов фрагментов. Для совместимости с прежними ссылками передайте `split_prose=None` в `load_documents` или `build_file_rag`. В CLI этому соответствует `--chunking legacy`.

Для отчёта Excel с названием и единицей в строке 1, периодом в строке 3 и шапкой в строке 4 подготовьте документы так. Номера строк подбираются по оригиналу и применяются ко всем листам книги.

```python
from rag_sources import chunk_xlsx
from rag_sources.langchain import to_document

documents = [
    to_document(chunk)
    for chunk in chunk_xlsx("отчёт.xlsx", source="финансы/отчёт",
                            header_row=4, context_rows=(1, 3))
]
```

Чанкер повторяет выбранные строки контекста в каждой части длинной строки данных. Если контекст и подпись колонки занимают весь бюджет, вызов сообщает об этом. Увеличьте `max_chars` или выберите меньше строк контекста. Для очень широкой таблицы проверьте, остался ли ключ записи рядом с искомым полем после разбиения.

## Запустить инструменты в этом репозитории

Следующие команды используют исходный каталог с именем `ragkit`. Из корня репозитория активируйте окружение проекта.

## Структурный поиск

Из корня репозитория, с Python 3.10 или новее:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r ragkit/requirements.txt
python -m examples.search examples/documents 'Какой лимит проживания?' --k 1
```

Команда вернёт **4800 рублей за ночь** и адрес `командировки.md · chars:31-159`. Это вымышленное правило из примера. Такой запуск работает локально без весов, базы и ключей API. На вход можно передать файл или каталог. При поиске в каталоге `source` содержит относительный путь к файлу, включая подпапки.

## Подготовка локального E5

Пример использует LangChain `InMemoryVectorStore`, нормализованные векторы E5 и точное косинусное сходство. `--mode dense` включает векторный поиск, `--mode hybrid` объединяет его выдачу с BM25 методом reciprocal rank fusion (RRF). `--candidate-k` задаёт глубину каждого первого поиска и максимальный размер объединённого списка. `--k` определяет, сколько фрагментов может попасть в контекст.

```bash
python -m pip install 'sentence-transformers>=5.2,<6'
hf download intfloat/multilingual-e5-small \
  config.json model.safetensors sentence_bert_config.json modules.json 1_Pooling/config.json \
  sentencepiece.bpe.model special_tokens_map.json tokenizer.json tokenizer_config.json \
  --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 --local-dir .venv/models/e5
python -m examples.search examples/documents 'Сколько допускается потратить на гостиницу за ночь?' \
  --mode hybrid --e5 .venv/models/e5 --k 1
```

Загрузка весов нужна один раз. В адаптере E5 запрос получает префикс `query: `, документ — `passage: `. Для постоянного хранилища используйте `ragkit.langchain.to_document` и `from_document`: они сохраняют текст, источник и адрес. При записи передавайте `chunk.id` как внешний ID, если движок допускает строковые ключи. Для внутренних документов применяйте права доступа и фильтр действующей редакции на каждой ветке поиска до объединения кандидатов. [Карточка E5](https://huggingface.co/intfloat/multilingual-e5-small)

## Семантический чанкинг в проекте

Параметр `semantic` управляет границами фрагментов независимо от метода поиска. Один экземпляр энкодера можно использовать для всех файлов. Установите зависимости и загрузите локальный E5 по командам выше.

```python
from ragkit import SemanticPolicy, chunk_file
from ragkit.langchain import E5Embeddings

encoder = E5Embeddings(".venv/models/e5")
policy = SemanticPolicy(embed=encoder.embed_documents, min_chars=160, threshold=0.78)
chunks = list(chunk_file("положение.docx", source="кадры/положение-v3.docx",
                         semantic=policy, max_chars=1200))
```

Команда ниже использует эмбеддинги только для выбора границ. Выдачу строит BM25. Чтобы включить также поиск по эмбеддингам, добавьте `--mode dense` или `--mode hybrid`.

```bash
python -m examples.search examples/documents 'Какой лимит проживания?' --k 1 \
  --chunking semantic --e5 .venv/models/e5 --min-chars 160 --threshold 0.78
```

## Парная оценка выдачи

Начните с [двух вопросов к реальному файлу учебного примера](quality.md#первая-проверка-на-учебном-положении). Команды ниже используют другой вход программы — готовый корпус чанков и разметку в JSONL. Такой формат подходит для сравнения реранкеров на заранее зафиксированных кандидатах.

```bash
python -m examples.compare examples/data/corpus.jsonl examples/data/queries.jsonl --candidate-k 5 --k 2
# После загрузки модели по инструкции эксперимента:
python -m examples.compare examples/data/corpus.jsonl examples/data/queries.jsonl \
  --candidate-k 5 --k 2 --model .venv/models/mmarco
```

## Происхождение реализаций и тесты

Структурные единицы, перенос заголовков и адреса строк опираются на локальные реализации `dashbords_host/backend/smart_storage/format_chunking.py`, `VV_knowledge/src/knowledge/indexing/chunks.py` и `rags/backend/app/documents/chunking.py`. Здесь у них единый контракт `Chunk(text, source, locator)`. Учебные документы созданы для этого репозитория. Сводка эмбеддеров ссылается на зафиксированную ревизию закрытого `models_comparison`; его исходные файлы нужны только для повтора полного эксперимента с реранкерами.

```bash
python -m pip install -r ragkit/requirements.txt 'pytest>=8,<10'
python -m pytest -q
```
