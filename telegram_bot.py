"""
Telegram бот для RAG-ассистента.
"""

import logging
import os
import sys
from typing import Optional

from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters

from handlers import BotHandlers
from openai_client import configure_proxy_api_env
from rag_pipeline import RAGPipeline
from session_manager import SessionManager

logger = logging.getLogger(__name__)


def get_telegram_token() -> str:
    configure_proxy_api_env()
    return os.getenv("TELEGRAM_BOT_TOKEN", "").strip()


class TelegramBot:
    """Telegram бот с RAG функциональностью."""

    def __init__(
        self,
        token: str,
        pipeline: RAGPipeline,
        session_manager: Optional[SessionManager] = None,
    ):
        self.token = token
        self.pipeline = pipeline
        self.session_manager = session_manager or SessionManager()
        self.handlers = BotHandlers(pipeline, self.session_manager)
        self.application = Application.builder().token(self.token).build()
        self._register_handlers()
        logger.info("Telegram бот инициализирован")

    def _register_handlers(self):
        """Регистрирует обработчики команд и сообщений."""
        self.application.add_handler(
            CommandHandler("start", self.handlers.start_command)
        )
        self.application.add_handler(
            CommandHandler("help", self.handlers.help_command)
        )
        self.application.add_handler(
            CommandHandler("stats", self.handlers.stats_command)
        )
        self.application.add_handler(
            CommandHandler("clear", self.handlers.clear_command)
        )
        self.application.add_handler(
            MessageHandler(
                filters.TEXT & ~filters.COMMAND,
                self.handlers.handle_message,
            )
        )
        logger.info("Обработчики зарегистрированы")

    def run(self):
        """Запускает бота в режиме polling."""
        logger.info("Запуск Telegram бота...")
        logger.info("Бот готов к работе. Нажмите Ctrl+C для остановки.")
        self.application.run_polling(allowed_updates=Update.ALL_TYPES)


def run_telegram_bot(pipeline: RAGPipeline):
    """Запуск Telegram бота с уже инициализированным RAG pipeline."""
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )

    token = get_telegram_token()
    if not token:
        print("❌ Ошибка: переменная окружения TELEGRAM_BOT_TOKEN не установлена")
        print("\nДобавьте в файл .env:")
        print("  TELEGRAM_BOT_TOKEN=your-bot-token")
        sys.exit(1)

    bot = TelegramBot(token=token, pipeline=pipeline)
    pipeline.session_manager = bot.session_manager
    bot.run()
