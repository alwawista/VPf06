"""
Telegram bot with combined memory:
- short memory in RAM (last 10 messages per user)
- long memory in ChromaDB (document chunks + embeddings)

Stack:
- aiogram 3.x
- OpenAI Embeddings + Chat Completions
- ChromaDB (persistent storage: ./memory)
"""

import asyncio
import logging
import os
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, List

import chromadb
from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import CommandStart
from aiogram.types import Document, Message
from dotenv import load_dotenv
from openai import AsyncOpenAI, BadRequestError

try:
    from pypdf import PdfReader  # type: ignore
except Exception:
    PdfReader = None

try:
    import docx  # type: ignore
except Exception:
    docx = None


load_dotenv()

PERSIST_DIR = Path("./memory")
UPLOADS_DIR = Path("./uploads")
COLLECTION_NAME = "long_memory"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 5
HISTORY_LIMIT = 10

EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-5-mini-2025-08-07")

router = Router()

# user_id -> short history buffer
short_memory: Dict[int, Deque[Dict[str, str]]] = defaultdict(lambda: deque(maxlen=HISTORY_LIMIT))


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Требуется переменная окружения: {name}")
    return value


def ensure_dirs() -> None:
    PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks."""
    if not text.strip():
        return []
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def load_document(file_path: str) -> List[str]:
    """Load PDF/TXT/DOCX, extract text and return chunks."""
    path = Path(file_path)
    ext = path.suffix.lower()
    text = ""

    if ext == ".txt":
        text = path.read_text(encoding="utf-8", errors="ignore")
    elif ext == ".pdf":
        if PdfReader is None:
            raise RuntimeError("Для PDF установите pypdf: pip install pypdf")
        reader = PdfReader(str(path))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
    elif ext in (".docx", ".doc"):
        if docx is None:
            raise RuntimeError("Для DOCX установите python-docx: pip install python-docx")
        document = docx.Document(str(path))
        text = "\n".join(p.text for p in document.paragraphs)
    else:
        raise RuntimeError("Поддерживаются только PDF/TXT/DOCX")

    return chunk_text(text)


def get_collection() -> "chromadb.api.models.Collection.Collection":
    client = chromadb.PersistentClient(path=str(PERSIST_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


async def embed_texts(client: AsyncOpenAI, texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    response = await client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


async def embed_chunks(client: AsyncOpenAI, user_id: int, doc_id: str, chunks: List[str]) -> int:
    """Embed chunks and save in Chroma."""
    if not chunks:
        return 0
    collection = get_collection()
    embeddings = await embed_texts(client, chunks)

    ids = [f"{user_id}:{doc_id}:{i}:{uuid.uuid4().hex}" for i in range(len(chunks))]
    metadatas = [{"user_id": str(user_id), "doc_id": doc_id, "chunk_index": i} for i in range(len(chunks))]
    collection.upsert(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
    return len(chunks)


async def retrieve_context(client: AsyncOpenAI, user_id: int, question: str, top_k: int = TOP_K) -> List[str]:
    """Find relevant chunks from Chroma for this user."""
    collection = get_collection()
    q_emb = (await embed_texts(client, [question]))[0]
    result = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        where={"user_id": str(user_id)},
    )
    docs = result.get("documents") or []
    return docs[0] if docs else []


async def answer_question(
    client: AsyncOpenAI, context_chunks: List[str], question: str, history: List[Dict[str, str]]
) -> str:
    """Generate answer using long memory context (if exists) and short history."""
    system_prompt = (
        "Ты помощник по документам. Отвечай строго по контексту документа. "
        "Если данных недостаточно, ответь: 'Не нашёл ответа в документе.'"
    )
    context_text = "\n\n".join(f"Фрагмент {i + 1}:\n{chunk}" for i, chunk in enumerate(context_chunks))
    user_payload = (
        f"Контекст:\n{context_text}\n\nВопрос пользователя: {question}"
        if context_chunks
        else f"Вопрос пользователя: {question}"
    )

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append(
        {
            "role": "user",
            "content": user_payload,
        }
    )

    # Some modern models can reject temperature/max_tokens.
    # First try with controls; if rejected, retry with minimal payload.
    try:
        completion = await client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=700,
        )
    except BadRequestError:
        completion = await client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
        )
    return (completion.choices[0].message.content or "").strip() or "Не нашёл ответа в документе."


@router.message(CommandStart())
async def on_start(message: Message) -> None:
    await message.answer(
        "Привет! Отправьте PDF/TXT/DOCX, я сохраню его в долгую память.\n"
        f"Также у меня есть короткая память: последние {HISTORY_LIMIT} сообщений.\n"
        "Если контекст из документа не найден, я продолжу диалог по истории беседы."
    )


@router.message(F.document)
async def on_document(message: Message, bot: Bot, openai_client: AsyncOpenAI) -> None:
    """Save uploaded document and index it in Chroma."""
    user_id = message.from_user.id if message.from_user else 0
    doc: Document = message.document

    ensure_dirs()
    user_dir = UPLOADS_DIR / str(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)

    file_name = doc.file_name or f"file_{uuid.uuid4().hex}"
    file_path = user_dir / file_name

    try:
        file_info = await bot.get_file(doc.file_id)
        await bot.download_file(file_info.file_path, destination=file_path)
        chunks = load_document(str(file_path))
        if not chunks:
            await message.answer("Не удалось извлечь текст из документа.")
            return
        count = await embed_chunks(openai_client, user_id, uuid.uuid4().hex, chunks)
    except Exception:
        logging.exception("Document processing failed")
        await message.answer("Ошибка обработки документа. Проверьте формат файла и попробуйте снова.")
        return

    await message.answer(f"Документ сохранён и проиндексирован. Чанков: {count}.")


@router.message(F.text & ~F.via_bot)
async def on_question(message: Message, openai_client: AsyncOpenAI) -> None:
    """Answer questions from long + short memory."""
    user_id = message.from_user.id if message.from_user else 0
    question = (message.text or "").strip()
    if not question:
        await message.answer("Отправьте текстовый вопрос.")
        return

    try:
        context_chunks = await retrieve_context(openai_client, user_id, question, top_k=TOP_K)
    except Exception:
        logging.exception("Context retrieval failed")
        await message.answer("Ошибка поиска в базе памяти.")
        return

    history = list(short_memory[user_id])
    try:
        reply = await answer_question(openai_client, context_chunks, question, history)
    except Exception:
        logging.exception("Model answer failed")
        await message.answer("Ошибка генерации ответа.")
        return

    short_memory[user_id].append({"role": "user", "content": question})
    short_memory[user_id].append({"role": "assistant", "content": reply})
    await message.answer(reply)


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ensure_dirs()

    bot_token = require_env("BOT_TOKEN")
    proxy_api_key = require_env("PROXY_API_KEY")

    bot = Bot(token=bot_token)
    dp = Dispatcher()
    dp["openai_client"] = AsyncOpenAI(api_key=proxy_api_key)
    dp.include_router(router)

    logging.info("Bot started (long + short memory)")
    await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logging.info("Bot stopped.")
