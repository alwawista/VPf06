# Telegram Bot with Combined Memory

Один Telegram-бот, который объединяет:
- **короткую память** (последние сообщения диалога),
- **долгую память** (поиск по загруженным документам через векторную базу).

## Что умеет бот

- Принимает документы `PDF`, `TXT`, `DOCX`.
- Извлекает текст и разбивает его на чанки.
- Сохраняет эмбеддинги чанков в `ChromaDB` (`./memory`).
- На вопрос пользователя:
  - достает релевантный контекст из долгой памяти,
  - учитывает последние 10 сообщений из короткой памяти,
  - генерирует ответ через OpenAI Chat Completions.

## Архитектура памяти

- **Короткая память (RAM)**  
  `dict[user_id] -> deque(maxlen=10)`  
  Хранит последние реплики `user/assistant`.

- **Долгая память (persistent)**  
  ChromaDB в папке `./memory`  
  Хранит эмбеддинги и тексты чанков документов.

## Стек

- `aiogram 3.x`
- `openai`
- `chromadb`
- `python-dotenv`
- `pypdf`
- `python-docx`

## Переменные окружения

Создайте `.env` (или используйте `EnvExample` как шаблон):

```env
BOT_TOKEN=your-telegram-bot-token
PROXY_API_KEY=your-proxy-api-key

# Optional
EMBED_MODEL=text-embedding-3-small
CHAT_MODEL=gpt-5-mini-2025-08-07
```

> В проекте используется `load_dotenv()`, поэтому переменные автоматически подхватываются из `.env`.

## Установка

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск

```bash
python bot_combined_memory.py
```

## Структура проекта

- `bot_combined_memory.py` — основной код бота (короткая + длинная память)
- `EnvExample` — пример переменных окружения
- `memory/` — локальная векторная база ChromaDB (создается автоматически)
- `uploads/` — загруженные пользователями файлы (создается автоматически)

