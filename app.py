"""
Консольное приложение для взаимодействия с RAG ассистентом (API mode).
"""

import argparse
import sys

from openai_client import configure_proxy_api_env, get_api_key
from rag_pipeline import RAGPipeline


def print_banner():
    """Вывод приветственного баннера."""
    banner = """
╔══════════════════════════════════════════════════════════╗
║         RAG Ассистент (API Mode)                        ║
║  Retrieval-Augmented Generation через ProxyAPI          ║
╚══════════════════════════════════════════════════════════╝
    """
    print(banner)
    print("Введите 'exit' или 'quit' для выхода")
    print("Введите 'stats' для просмотра статистики")
    print("Введите 'clear' для очистки кеша\n")


def print_response(result: dict):
    """
    Форматированный вывод ответа.
    
    Args:
        result: словарь с результатом запроса
    """
    print(f"\n{'─'*60}")
    print(f"📝 Вопрос: {result['query']}")
    print(f"{'─'*60}")
    
    # Индикатор источника ответа
    if result['from_cache']:
        print("💾 Источник: КЕШ")
        if 'cached_at' in result:
            print(f"   Сохранено: {result['cached_at']}")
    else:
        print(f"🌐 Источник: ProxyAPI ({result.get('model', 'LLM')})")
        print(f"   Использовано документов: {len(result.get('context_docs', []))}")
    
    print(f"\n💬 Ответ:\n{result['answer']}")
    
    # Показать контекст (опционально)
    if not result['from_cache'] and result.get('context_docs'):
        print(f"\n📚 Использованный контекст:")
        for i, doc in enumerate(result['context_docs'][:2], 1):  # Показываем только 2 первых
            preview = doc['text'][:150] + "..." if len(doc['text']) > 150 else doc['text']
            print(f"   {i}. {preview}")
    
    print(f"{'─'*60}\n")


def print_stats(pipeline: RAGPipeline):
    """
    Вывод статистики системы.
    
    Args:
        pipeline: экземпляр RAG pipeline
    """
    stats = pipeline.get_stats()
    
    print(f"\n{'═'*60}")
    print("📊 СТАТИСТИКА СИСТЕМЫ")
    print(f"{'═'*60}")
    
    print("\n🗄️  Векторное хранилище:")
    print(f"   Коллекция: {stats['vector_store']['name']}")
    print(f"   Документов: {stats['vector_store']['count']}")
    print(f"   Директория: {stats['vector_store']['persist_directory']}")
    
    print("\n💾 Кеш:")
    print(f"   Записей: {stats['cache']['total_entries']}")
    print(f"   Размер БД: {stats['cache']['db_size_mb']:.2f} MB")
    if stats['cache']['oldest_entry']:
        print(f"   Первая запись: {stats['cache']['oldest_entry']}")
    if stats['cache']['newest_entry']:
        print(f"   Последняя запись: {stats['cache']['newest_entry']}")
    
    print(f"\n🤖 Модель: {stats['model']}")
    print(f"🌐 Режим: {stats['mode']}")
    print(f"{'═'*60}\n")


def _normalize_argv(argv):
    """Поддержка формата -param:<значение> наряду с -param <значение>."""
    normalized = []
    for arg in argv:
        if arg.startswith("-query:"):
            normalized.extend(["-query", arg[len("-query:"):]])
        elif arg.startswith("-load:"):
            normalized.extend(["-load", arg[len("-load:"):]])
        else:
            normalized.append(arg)
    return normalized


def parse_args():
    """Разбор аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="RAG Ассистент (API Mode)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Примеры:\n"
            "  python app.py                              # интерактивный режим\n"
            "  python app.py -stats                       # вывод статистики\n"
            "  python app.py -clear                       # очистка кеша\n"
            '  python app.py -query:"Что такое RAG?"      # один запрос\n'
            "  python app.py -query:Что такое RAG?        # один запрос\n"
            "  python app.py -load:files.txt              # загрузка документов\n"
            "  python app.py -telegram                    # запуск Telegram бота"
        ),
    )
    parser.add_argument(
        "-stats",
        action="store_true",
        help="вывод статистики системы",
    )
    parser.add_argument(
        "-clear",
        action="store_true",
        help="очистить кеш",
    )
    parser.add_argument(
        "-query",
        dest="query",
        metavar="QUESTION",
        help="запрос пользователя к базе данных",
    )
    parser.add_argument(
        "-load",
        dest="load",
        metavar="MANIFEST",
        help="путь к файлу со списком документов для загрузки (по одному пути в строке)",
    )
    parser.add_argument(
        "-telegram",
        action="store_true",
        help="запуск Telegram бота",
    )
    return parser.parse_args(_normalize_argv(sys.argv[1:]))


def init_pipeline() -> RAGPipeline:
    """Инициализация RAG pipeline с проверкой API ключа."""
    configure_proxy_api_env()

    if not get_api_key():
        print("❌ Ошибка: переменная окружения PROXY_API_KEY или OPENAI_API_KEY не установлена")
        print("\nУстановите её следующим образом:")
        print("  Windows (PowerShell): $env:PROXY_API_KEY='your-key'")
        print("  Windows (CMD): set PROXY_API_KEY=your-key")
        print("  Linux/Mac: export PROXY_API_KEY='your-key'")
        print("\nИли создайте файл .env с содержимым:")
        print("  PROXY_API_KEY=your-key-here")
        print("  OPENAI_BASE_URL=https://api.proxyapi.ru/openai/v1")
        sys.exit(1)

    try:
        print("🚀 Инициализация системы...\n")
        pipeline = RAGPipeline(
            collection_name="api_rag_collection",
            cache_db_path="api_rag_cache.db",
            data_file="data/docs.txt",
            model="gpt-4o-mini",
        )
        print("\n✅ Система готова к работе!\n")
        return pipeline
    except Exception as e:
        print(f"❌ Ошибка инициализации: {e}")
        sys.exit(1)


def run_interactive(pipeline: RAGPipeline):
    """Интерактивный режим работы с ассистентом."""
    print_banner()

    while True:
        try:
            user_input = input("💭 Ваш вопрос: ").strip()

            if user_input.lower() in ["exit", "quit", "q"]:
                print("\n👋 До свидания!")
                break

            if user_input.lower() == "stats":
                print_stats(pipeline)
                continue

            if user_input.lower() == "clear":
                confirm = input("⚠️  Вы уверены, что хотите очистить кеш? (yes/no): ")
                if confirm.lower() in ["yes", "y", "да"]:
                    pipeline.cache.clear()
                    print("✅ Кеш очищен")
                continue

            if not user_input:
                print("⚠️  Пожалуйста, введите вопрос\n")
                continue

            result = pipeline.query(user_input)
            print_response(result)

        except KeyboardInterrupt:
            print("\n\n👋 Прервано пользователем. До свидания!")
            break
        except Exception as e:
            print(f"\n❌ Ошибка: {e}\n")


def main():
    """Главная функция приложения."""
    args = parse_args()
    pipeline = init_pipeline()

    fl_noargs = True

    if args.stats:
        print_stats(pipeline)
        fl_noargs = False

    if args.clear:
        pipeline.cache.clear()
        print("✅ Кеш очищен")
        fl_noargs = False

    if args.query:
        query = args.query.strip()
        if not query:
            print("❌ Ошибка: укажите текст вопроса после -query")
            sys.exit(1)
        result = pipeline.query(query)
        print_response(result)
        fl_noargs = False

    if args.load:
        manifest_path = args.load.strip()
        if not manifest_path:
            print("❌ Ошибка: укажите путь к файлу манифеста после -load")
            sys.exit(1)
        try:
            pipeline.load_documents_from_manifest(manifest_path)
            print("✅ Документы загружены в векторную базу")
        except FileNotFoundError as e:
            print(f"❌ Ошибка: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"❌ Ошибка загрузки документов: {e}")
            sys.exit(1)
        fl_noargs = False

    if args.telegram:
        from telegram_bot import run_telegram_bot

        run_telegram_bot(pipeline)
        return
    
    if fl_noargs:
        run_interactive(pipeline)


if __name__ == "__main__":
    main()

