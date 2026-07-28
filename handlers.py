"""
Обработчики команд и сообщений Telegram бота.
"""

import logging
from typing import Dict, List

from telegram import Update
from telegram.ext import ContextTypes

from rag_pipeline import RAGPipeline
from session_manager import SessionManager

logger = logging.getLogger(__name__)

TELEGRAM_MESSAGE_LIMIT = 4096


class BotHandlers:
    """Обработчики команд и сообщений бота."""

    def __init__(self, pipeline: RAGPipeline, session_manager: SessionManager):
        self.pipeline = pipeline
        self.session_manager = session_manager
        logger.info("BotHandlers инициализированы")

    @staticmethod
    def _format_result(result: Dict) -> str:
        lines = []

        if result["from_cache"]:
            lines.append("💾 Ответ из кеша")
            if result.get("cached_at"):
                lines.append(f"Сохранено: {result['cached_at']}")
        else:
            lines.append(f"🌐 ProxyAPI ({result.get('model', 'LLM')})")
            lines.append(f"Документов: {len(result.get('context_docs', []))}")

        lines.append("")
        lines.append(result["answer"])

        if not result["from_cache"] and result.get("context_docs"):
            lines.append("")
            lines.append("📚 Контекст:")
            for i, doc in enumerate(result["context_docs"][:2], 1):
                preview = doc["text"][:150] + "..." if len(doc["text"]) > 150 else doc["text"]
                lines.append(f"{i}. {preview}")

        return "\n".join(lines)

    @staticmethod
    def _split_message(text: str, limit: int = TELEGRAM_MESSAGE_LIMIT) -> List[str]:
        if len(text) <= limit:
            return [text]

        parts = []
        remaining = text
        while remaining:
            parts.append(remaining[:limit])
            remaining = remaining[limit:]
        return parts

    async def _reply_long(self, update: Update, text: str):
        for part in self._split_message(text):
            await update.message.reply_text(part)

    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик команды /start."""
        user_id = update.effective_user.id
        user_name = update.effective_user.first_name

        self.session_manager.get_or_create_session(user_id)

        welcome_message = """👋 Привет! Я RAG-ассистент с доступом к базе знаний.

Я отвечаю на вопросы на основе документов из векторной базы данных через ProxyAPI.

📝 Просто отправьте свой вопрос текстом.

Команды:
/help - справка
/stats - статистика системы
/clear - очистить историю диалога

Пример: "Что такое машинное обучение?"
"""
        await update.message.reply_text(welcome_message)
        logger.info("Пользователь %s (%s) начал работу с ботом", user_id, user_name)

    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик команды /help."""
        help_message = """📖 Справка по использованию бота:

🔹 Как задать вопрос:
Напишите вопрос обычным текстом. Например:
- "Что такое машинное обучение?"
- "Как работает RAG?"
- "Что такое нейронная сеть?"

🔹 Команды:
/start - приветствие
/help - эта справка
/stats - статистика векторной базы и кеша
/clear - очистить историю текущего диалога

🔹 Как работает бот:
1. Ищет релевантные документы в векторной базе
2. Формирует ответ через ProxyAPI на основе найденного контекста
3. Сохраняет повторяющиеся запросы в кеш

❗ Бот отвечает только на основе загруженных документов.
"""
        await update.message.reply_text(help_message)

    async def stats_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик команды /stats."""
        try:
            stats = self.pipeline.get_stats()
            active_sessions = self.session_manager.get_active_session_count()

            stats_message = f"""📊 Статистика системы:

🗄️ Векторное хранилище:
  • Коллекция: {stats['vector_store']['name']}
  • Документов: {stats['vector_store']['count']}
  • Директория: {stats['vector_store']['persist_directory']}

💾 Кеш:
  • Записей: {stats['cache']['total_entries']}
  • Размер БД: {stats['cache']['db_size_mb']:.2f} MB

👥 Сессии:
  • Активных диалогов: {active_sessions}

🤖 Модель: {stats['model']}
🌐 Режим: {stats['mode']}
"""
            await update.message.reply_text(stats_message)
        except Exception as e:
            logger.error("Ошибка получения статистики: %s", e)
            await update.message.reply_text(f"❌ Ошибка получения статистики: {e}")

    async def clear_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик команды /clear - очистка истории диалога."""
        user_id = update.effective_user.id
        session = self.session_manager.get_session(user_id)

        if session:
            session.clear_conversation_history()
            await update.message.reply_text("✅ История диалога очищена!")
        else:
            await update.message.reply_text("ℹ️ История диалога пуста.")

        logger.info("Пользователь %s очистил историю", user_id)

    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик текстовых сообщений."""
        user_id = update.effective_user.id
        user_name = update.effective_user.first_name
        user_query = update.message.text

        logger.info("Получен вопрос от %s (ID: %s): %s", user_name, user_id, user_query)
        await update.message.chat.send_action(action="typing")

        try:
            session = self.session_manager.get_or_create_session(user_id)
            session.add_message("user", user_query)

            result = self.pipeline.query(user_query, session_id=str(user_id))
            session.add_message("assistant", result["answer"])

            response_text = self._format_result(result)
            await self._reply_long(update, response_text)

            logger.info("Ответ отправлен пользователю %s", user_id)
        except Exception as e:
            logger.error("Ошибка обработки сообщения: %s", e, exc_info=True)
            await update.message.reply_text(
                "❌ Извините, произошла ошибка при обработке вашего вопроса. Попробуйте еще раз."
            )
