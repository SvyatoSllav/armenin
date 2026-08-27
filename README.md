# Հայերեն Engine

Локальная школа восточноармянского для русскоязычного: курс с объяснениями
грамматики, частотная лексика на FSRS, пофонемный разбор произношения
с замером придыхания и голосовой диалог с ИИ.

Реализация по ТЗ «Հayeren Engine» v2.0 (конвейер lattice:
`requirement-forge` → `design-blueprint` → `code-forge`) и приложению
«ОПТ · Оптимизация стоимости при неснижаемом качестве».
Требования разложены в [`.lattice/requirements/`](.lattice/requirements/index.md),
решения — в [`.lattice/context/hayeren-engine.md`](.lattice/context/hayeren-engine.md).

## Что уже работает

| Область | Состояние |
|---|---|
| Курс, уроки, семь типов упражнений | работает; 8 уроков написаны целиком |
| Лексика на py-fsrs, четыре вида повторения | работает |
| Конвейер разбора: качество → G2P → фонемы → вердикты → тайминги → VOT | работает целиком, включая CLI |
| Экран «Фраза»: подсветка по буквам, карточки ошибок, шкала VOT | работает |
| ABX-тренажёр | код готов; нужен датасет клипов носителей (`scripts/build_abx.py`) |
| Диалог: ASR → LLM → TTS, фоновый анализ, сводка | код готов; нужен endpoint LLM в `config.yaml` |
| Калибровка порогов, эталонные VOT, гейт ОПТ-0 | скрипты готовы; нужен корпус Common Voice hy-AM |
| Дообучение трека 2 (ОПТ-1) | **не выполнялось**: рецепт и подготовка данных в `scripts/finetune_w2v2.py` |

Гейты ТЗ на сегодня: **Ф0 и Ф3 не пройдены** — нет корпуса носителей, пороги
работают на умолчаниях пакета. Пока `GET /api/health` отвечает
`"thresholds": "default"`, вердикты о произношении считать нельзя: интерфейс
об этом честно предупреждает.

## Установка

Системные зависимости: **ffmpeg** и **espeak-ng** (голос `hy`).

```bash
# Linux
sudo apt install ffmpeg espeak-ng

# Windows 11
winget install ffmpeg
winget install eSpeak-NG.eSpeak-NG
setx PHONEMIZER_ESPEAK_LIBRARY "C:\Program Files\eSpeak NG\libespeak-ng.dll"
```

```bash
python3.12 -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install transformers faster-whisper silero-vad

npm --prefix web install && npm --prefix web run build
```

MFA нужен только офлайн-скриптам (нарезка ABX, калибровка) и живёт в отдельном
conda-окружении — онлайн-путь его не использует (ОПТ-10):

```bash
conda create -n mfa -c conda-forge montreal-forced-aligner
conda activate mfa && mfa model download acoustic armenian_cv && mfa model download dictionary armenian_cv
```

## Запуск

```bash
cp config.example.yaml config.yaml     # необязательно: умолчания лежат в config.default.yaml
.venv/bin/uvicorn server.app:get_app --factory --host 127.0.0.1 --port 8017
```

Открыть <http://127.0.0.1:8017>. Разбор одной записи без сервера:

```bash
python -m core.analysis запись.wav "Ես թեյ եմ ուզում"
```

## Структура

```
core/         ядро: контракты, пакет языка, курс, SRS, статистика, analysis/ — конвейер
packs/        языковые пакеты — данные, не код (инвентарь, правила графем, 17 контрастов, фразы, темы)
content/      слой 1 (функции CEFR) и слой 2 (курс языка: юниты, уроки, словарь, аудио)
server/       FastAPI, диалоговый движок, SQLite, фоновая очередь
web/          Vue 3 SPA (семь экранов)
scripts/      офлайн-конвейеры: лексикон, ABX, калибровка, контент, гейты
tests/        pytest
```

Ядро не содержит ни одного символа армянского письма и ни одного названия
языка — это проверяется тестом `tests/test_core_purity.py` в CI. Всё языковое
живёт в `packs/` и `content/`.

## Скрипты

```bash
python -m scripts.build_lexicon --top 5000        # EANC -> data/lexicon.sqlite
python -m scripts.f0_probe --clips 30 --save      # Ф0: PER, задержки, базовая линия ОПТ-0
python -m scripts.calibrate --clips 2000          # пороги + отчёт FPR (гейт Ф3)
python -m scripts.measure_native_vot              # зоны VOT по носителям
python -m scripts.build_abx --clips 4000          # датасет тренажёра слуха
python -m scripts.make_synthetic                  # синтетические подмены (чувствительность)
python -m scripts.check_pairs                     # ОПТ-7: различимость минимальных пар
python -m scripts.build_audio                     # озвучка контента по приоритету источников
python -m scripts.draft_lesson u03-daily l01-x    # черновик урока от LLM со схемной петлёй
python -m scripts.opt_gate --limit 500            # гейт ОПТ-0 перед любой заменой компонента
python -m scripts.finetune_w2v2                   # рецепт дообучения (обучение не запускается)
```

Скрипты, которым нужны корпуса, при их отсутствии отказываются работать
с указанием, чего не хватает, а не притворяются, что отработали.

## Тесты

```bash
python -m pytest              # без обращения к сети и без загрузки ML-моделей
```

Покрыто: золотой набор орфографии для G2P (фонемы и спаны букв), таблица
решений вердиктов, точность VOT на синтетических стимулах (±10 мс), поведение
FSRS, проверка всех семи типов упражнений, отказ импорта битого урока
с указанием файла, валидатор пакета, ABX-окно и гейт произнесения,
HTTP-контракт и конверт ошибок, чистота ядра от языковых констант,
направление зависимостей между компонентами, свойства оптимизаций.

## Отличия от буквы ТЗ

Каждое записано с причиной в журнале решений
[`.lattice/context/hayeren-engine.md`](.lattice/context/hayeren-engine.md):

- **I-02** правила нормализации ответов (в том числе «ё→е») вынесены в манифест
  пакета: в ядре языковых констант быть не может;
- **I-03** G2P берёт фонемы у eSpeak, а спаны букв — у таблицы правил, сшивая
  их выравниванием; иначе вставной `ə` и диграф `ու` ломают разметку;
- **I-04** в `reviews` добавлены `state` и `step` — без них состояние py-fsrs 6.x
  не восстанавливается;
- **I-09** поля упражнений называются `text` и `prompt_l1` (старые `text_hy`
  и `prompt_ru` принимаются как псевдонимы): имя поля с кодом языка сделало бы
  добавление второго языка правкой кода;
- **I-10** побочные эффекты завершения урока выполняет Gateway, а не Course
  Engine напрямую — движки не знают друг друга;
- **I-13** eSpeak передаёт `ռ` и `ր` одним символом, хотя на их различии стоит
  контраст; для таких букв фонему даёт таблица правил (`manifest.g2p.trust_rules`);
- **ОПТ-10** онлайн-выравнивание идёт по эмиссии собственного трека 2, а не
  через MMS_FA: словарь MMS_FA латинский и требует романизации, а собственная
  эмиссия уже посчитана и в нужном алфавите.

## Данные и лицензии

Каталог `data/` не хранится в git: корпуса, записи, БД и лексикон локальны.
Скилы lattice лежат в `.claude/skills/` (MIT, techygarg/lattice).
