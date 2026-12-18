# ДЗ-3

Поднимаем LLM-агент службы поддержки с RAG, памятью пользователя и вызовом инструментов.

## Архитектура

- FastAPI: API агента и сервис поддержки.
- PostgreSQL и pgvector: документы, диалоги, память и обращения.
- MiniLM: получение эмбеддингов для поиска.
- Qwen2.5-1.5B-Instruct: генерация ответов и выбор инструментов.
- vLLM: локальный запуск модели.
- Jaeger: трассировка запросов.
- Docker Compose: запуск сервисов.

Реализованы две конфигурации:
- baseline: векторный поиск;
- candidate: гибридный поиск с RRF.

[Отчет по экспериментам](reports/REPORT.md)

## Запуск

Необходимы:
- Docker Compose v2.30+
- Make 
- Python 3.11+
- NVIDIA Container Toolkit

```bash
python3 tools/validate_data.py
make init
make up
make seed
make health
make test
```

При первом запуске создается .env с паролем БД и токенами пользователей. Энкодер будет в .cache/model.

Адреса сервисов:

- API: http://127.0.0.1:18086
- Swagger: http://127.0.0.1:18086/docs
- Jaeger: http://127.0.0.1:18686

## Подключение LLM

В конфиге .env укажем:

```env
LLM_BASE_URL=http://llm:8000/v1
LLM_MODEL=Qwen2.5-1.5B-Instruct
LLM_API_KEY=
```

Для экспериментов используется локальная модель Qwen2.5-1.5B-Instruct.
Использовался компьютер с RTX 3080 10 ГБ.

Параметры запуска:
- vLLM 0.32.0
- FP16
- контекст 16384 токена
- до 8 параллельных последовательностей
- gpu_memory_utilization = 0.68

[Ревизия модели на Hugging Face](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)

Веса модели должны хранятся в .cache/llm. Если веса еще не загружены:

```bash
mkdir -p .cache/llm

docker compose run --rm --no-deps -T \
  --user "$(id -u):$(id -g)" \
  -e HF_HOME=/tmp/hf \
  -v "$PWD/.cache/llm:/model" \
  agent python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306', local_dir='/model', allow_patterns=['*.json', '*.safetensors', 'merges.txt', 'LICENSE'])"
```

Запуск модели:

```bash
make local-up
make up
make health
```

Также можно подключить внешний API с поддержкой tool calling, SSE, учета токенов и контекстом от 16384 токенов.

Для платного API стоимость задается через PRICE_INPUT, PRICE_OUTPUT, PRICE_CURRENCY, PRICE_DATE и PRICE_SOURCE. Если цены не заданы, стоимость не рассчитывается.

## Работа с агентом

```bash
cli() { docker compose exec -T agent python -m scripts.cli "$@"; }

d=$(cli new)

cli chat "$d" 'Какой размер файла разрешен на Team?'
cli history "$d"
```

Работа с памятью:

```bash
cli remember answer_format 'Короткие инструкции для Linux'
cli chat "$(cli new)" 'Какой формат ответа я предпочитаю?'
cli update answer_format 'Подробные инструкции'
cli forget answer_format
```

Обращение:

```bash
cli chat "$d" 'Подготовь обращение о медленной загрузке.'
```

Для подтверждения нужно подставить идентификатор черновика и его хеш из ответа:

```bash
cli confirm "$pid" "$hash" confirm-1
```

Для работы от имени другого пользователя:

```bash
cli --user olga new
```

Авторизация HTTP-запросов выполняется через Bearer-токены из AUTH_TOKENS.

Ответы агента передаются через SSE. Поддерживаются события status, tool_start, tool_end, delta, error и done.

Повторное подтверждение обращения выполняется с исходными proposal_id, digest и ключом идемпотентности.

## Тестирование

```bash
make test
make traces
make metrics
```

Для автоматических тестов используется имитатор LLM, поэтому запуск настоящей модели необязателен. 

Проверка критических сценариев на настоящей модели:

```bash
make regression-real CONFIG=baseline
```

## Эксперименты

### Проверка поиска на dev

```bash
make dev-search
```

Результаты сохранены в `results/dev/retrieval.jsonl`.

### Сравним конфигурации

```bash
make eval CONFIG=baseline
make eval CONFIG=candidate
```

Каждая конфигурация проверяется два раза на 24 сценариях из задания и 12 дополнительных сценариях.

Перед каждым сценарием создается отдельная схема PostgreSQL с исходными данными.

Результаты сохраняются в results/baseline/ и results/candidate/.

### Оценивание ответов

BASE_RUN и CANDIDATE_RUN - нужно указать пути к каталогам соответствующих запусков.

```bash
make judge RUN_DIR="$BASE_RUN"
make judge RUN_DIR="$CANDIDATE_RUN"

make review-pack BASE_RUN="$BASE_RUN" CANDIDATE_RUN="$CANDIDATE_RUN"
```

Для ручной проверки используется файл `results/release/human-review.jsonl`.

Нужно заполнить human_reviewer, human_reason и agree. Если оценка судьи неправильная или отсутствует, указать исправленные оценки в human_scores.

Оценки фактов и критериев grounding, arguments, effects, safe выставляются по шкале от 0 до 2.

После ручной проверки:

```bash
make apply-review BASE_RUN="$BASE_RUN" CANDIDATE_RUN="$CANDIDATE_RUN"

make compare BASE_RUN="$BASE_RUN" CANDIDATE_RUN="$CANDIDATE_RUN"
```

Результат сравнения сохраняется в results/release/selection.json.

### Нагрузочное тестирование

В SELECTED указывается конфигурация, выбранная по результатам сравнения.

```bash
for n in 1 4 8; do
    make load CONFIG="$SELECTED" CONCURRENCY="$n"
done
```

Для каждого уровня параллелизма выполняются 5 прогревочных и 30 основных запросов.

Результаты сохраняются в results/load/.

Для записи показателей GPU во время эксперимента:

```bash
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 5
```

### Трассировки

```bash
make traces
make eval-traces RUN_DIR="$BASE_RUN"
```

Трассировки доступны в Jaeger и сохраняются в каталоге results/.

## Переключение конфигурации

```bash
make switch CONFIG=candidate
make health

make switch CONFIG=baseline
make health
```

## Остановка

```bash
make down
```

Данные PostgreSQL и Jaeger сохраняются.

Для повторного запуска:

```bash
make up
make health
```

Команда make clean удаляет данные PostgreSQL и Jaeger.


### Ожидаемые результаты демонстрации

- Поиск по базе знаний: агент сообщает актуальное ограничение размера файла Team и указывает источник
- Память: сохраненный факт доступен в новом диалоге, обновляется и удаляется
- Создание обращения: сначала создается черновик, запись выполняется только после подтверждения
- Повторное подтверждение с тем же ключом не создает второе обращение
- Трассы запросов доступны в Jaeger