# Первый RAG с OpenSearch

На корпусе [учебных документов](../examples/documents/) проверьте, как заменить поиск в памяти одним локальным индексом OpenSearch. Вопрос тот же: «Какой лимит проживания в Северном городе?». Ожидаемое доказательство — **4800 рублей за ночь** и адрес `командировки.md · chars:31-159`. Эти правила вымышлены.

## Подготовить окружение и сервер

Выполните из корня репозитория с Python 3.12. Если окружение уже подготовлено для первого ответа, активируйте его и добавьте зависимости поиска.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r ragkit/requirements.txt
python -m pip install 'sentence-transformers>=5.2,<6' 'opensearch-py==2.8.0'
```

Скачайте `intfloat/multilingual-e5-small` по [команде подготовки локального E5](implementation.md#подготовка-локального-e5). Для другого пути к этому снимку передайте `--e5 /путь/к/e5`.

Запустите Docker Desktop или Docker Engine. Учебный узел доступен только на `127.0.0.1:19200`. Для этого изолированного примера аутентификация отключена. [Руководство OpenSearch по запуску Docker](https://docs.opensearch.org/2.19/install-and-configure/install-opensearch/docker/)

```bash
docker pull opensearchproject/opensearch:2.19.4
docker run -d --name ragkit-demo-opensearch \
  -p 127.0.0.1:19200:9200 \
  -e 'cluster.name=ragkit-demo' -e 'discovery.type=single-node' \
  -e DISABLE_INSTALL_DEMO_CONFIG=true -e DISABLE_SECURITY_PLUGIN=true \
  -e 'OPENSEARCH_JAVA_OPTS=-Xms512m -Xmx512m' \
  opensearchproject/opensearch:2.19.4
curl --fail --retry 20 --retry-all-errors --retry-delay 2 \
  'http://127.0.0.1:19200/_cluster/health?wait_for_status=yellow&timeout=5s'
```

Перед поиском проверьте, что `cluster_name` равен `ragkit-demo`, `status` равен `green` или `yellow`, а `timed_out` равен `false`. При повторном запуске остановленного контейнера используйте `docker start ragkit-demo-opensearch` и снова проверьте готовность.

## Найти доказательство и получить ответ

```bash
python -m examples.opensearch_rag --index
python -m examples.opensearch_rag
```

Первая команда загружает 6 фрагментов в индекс `ragkit-demo-v1`. Вторая кодирует вопрос, читает готовый индекс и печатает первый результат RRF. Найдите в выводе фрагмент о 4800 рублях за ночь. Откройте [командировки.md](../examples/documents/командировки.md#проживание) и сверьте предложение. После повторной загрузки проверьте ту же цитату и `"count":6`. Идентификатор записи вычисляется из источника и адреса фрагмента, поэтому повторная загрузка обновляет те же записи.

```bash
curl --fail 'http://127.0.0.1:19200/ragkit-demo-v1/_count'
```

Подготовьте локальную чат-модель по [руководству первого ответа](first-answer.md), затем выполните:

```bash
python -m examples.opensearch_rag --answer
```

Ожидайте ответ «4800 рублей за ночь» со ссылкой вида `[S1]` и текст процитированного фрагмента. Вопрос можно передать позиционным аргументом. Для просмотра следующих результатов задайте `--k 3`. Параметр `--candidate-k` задаёт глубину каждого из двух поисков.

## Что переносить в свой проект

[Код рецепта](../examples/opensearch_rag.py) выполняет запрос `match` с BM25 и анализатором `russian` и запрос k-NN по нормализованным 384-мерным векторам E5. OpenSearch использует Lucene HNSW и косинусное сходство. `reciprocal_rank_fusion` в приложении объединяет списки по позициям. Затем `to_document` восстанавливает LangChain `Document` с полями `source` и `locator`. `RunnableLambda` передаёт документы существующей цепочке `build_rag`. [Анализатор Russian](https://docs.opensearch.org/latest/analyzers/language-analyzers/russian/), [параметры векторного индекса](https://docs.opensearch.org/2.19/field-types/supported-field-types/knn-vector/)

Для внутренних документов применяйте одинаковые фильтры прав доступа и действующей редакции в обеих ветках поиска до RRF. На своих документах сравните BM25, k-NN и RRF на одинаковых чанках и с одинаковым бюджетом контекста. Отметьте запросы, где верхние фрагменты содержат похожее правило для другого города или другой редакции. Проверяйте адрес и все условия ответа по [протоколу качества](quality.md).

## Если команда завершилась ошибкой

| Симптом | Что проверить |
| --- | --- |
| `Connection refused` / нет здорового узла | Проверьте Docker, готовность узла и `docker logs ragkit-demo-opensearch`. На Linux при ошибке `vm.max_map_count` используйте настройки хоста из руководства OpenSearch выше. |
| Имя контейнера занято | Проверьте `docker ps -a --filter name=ragkit-demo-opensearch`. Если это контейнер упражнения, запустите его через `docker start`. |
| Индекс не найден | Выполните `python -m examples.opensearch_rag --index`, затем повторите поиск. |
| Сообщение о кластере или схеме индекса | Проверьте контейнер и адрес. Индекс с другой контрольной суммой корпуса или без метки рецепта остаётся под управлением его владельца. Для изменённого корпуса начните с отдельного чистого учебного экземпляра. |
| E5 не найден или не загружается | Повторите загрузку файлов фиксированной ревизии по ссылке выше и проверьте путь `--e5`. |
| Поиск работает, генерация завершается ошибкой | Проверьте готовность Ollama и имя загруженной модели по руководству первого ответа. |

После упражнения контейнер можно остановить командой `docker stop ragkit-demo-opensearch`. При следующем запуске его индекс будет доступен снова.
