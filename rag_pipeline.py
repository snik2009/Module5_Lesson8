"""
Основной RAG pipeline для API режима.
Управляет потоком: запрос -> кеш -> vector search -> LLM -> ответ -> кеш.
"""

from typing import Dict, Any, List, Optional

from openai_client import create_openai_client, get_api_key
from vector_store import VectorStore
from cache import RAGCache
from session_manager import SessionManager


class RAGPipeline:
    """Основной pipeline для RAG системы в API режиме."""
    
    def __init__(self, 
                 collection_name: str = "rag_collection",
                 cache_db_path: str = "rag_cache.db",
                 data_file: str = "data/docs.txt",
                 model: str = "gpt-4o-mini",
                 session_manager: Optional[SessionManager] = None):
        """
        Инициализация RAG pipeline.
        
        Args:
            collection_name: имя коллекции в ChromaDB
            cache_db_path: путь к базе данных кеша
            data_file: путь к файлу с документами
            model: модель OpenAI для генерации ответов через ProxyAPI
            session_manager: менеджер сессий для истории диалогов
        """
        if not get_api_key():
            raise ValueError("PROXY_API_KEY или OPENAI_API_KEY не установлен")

        self.model = model
        self.openai_client = create_openai_client()
        self.session_manager = session_manager
        
        # Инициализация компонентов
        print("Инициализация векторного хранилища...")
        self.vector_store = VectorStore(collection_name=collection_name)
        
        # Загрузка документов, если коллекция пустая
        if self.vector_store.collection.count() == 0:
            print(f"Загрузка документов из {data_file}...")
            self.vector_store.load_documents(data_file)
        
        print("Инициализация кеша...")
        self.cache = RAGCache(db_path=cache_db_path)
        
        print("RAG Pipeline инициализирован (API mode)")

    def load_documents_from_manifest(self, manifest_path: str) -> Dict[str, int]:
        """
        Загрузка документов из манифеста в векторное хранилище.

        Args:
            manifest_path: путь к файлу со списком документов

        Returns:
            словарь {путь_к_файлу: количество_добавленных_чанков}
        """
        return self.vector_store.add_documents_from_manifest(manifest_path)

    def _get_conversation_history(self, session_id: str, user_query: str) -> List[Dict[str, str]]:
        """
        Получение истории диалога по идентификатору сессии.

        Args:
            session_id: идентификатор сессии пользователя
            user_query: текущий запрос (исключается из истории, если уже добавлен)

        Returns:
            история предыдущих сообщений диалога
        """
        if not self.session_manager:
            return []

        session = self.session_manager.get_session(str(session_id))
        if not session:
            return []

        history = session.get_conversation_history(max_messages=10, include_timestamps=False)

        if history and history[-1]["role"] == "user" and history[-1]["content"] == user_query:
            history = history[:-1]

        return history
    
    def _create_prompt(
        self,
        query: str,
        context_docs: List[Dict[str, Any]],
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """
        Создание промпта для LLM с контекстом.
        
        Args:
            query: вопрос пользователя
            context_docs: релевантные документы из векторного хранилища
            conversation_history: история предыдущих сообщений диалога
            
        Returns:
            сформированный промпт
        """
        context_parts = []
        for i, doc in enumerate(context_docs, 1):
            context_parts.append(f"Документ {i}:\n{doc['text']}\n")
        
        context = "\n".join(context_parts)

        history_section = ""
        if conversation_history:
            history_parts = []
            for msg in conversation_history:
                role_label = "Пользователь" if msg["role"] == "user" else "Ассистент"
                history_parts.append(f"{role_label}: {msg['content']}")
            history_section = "История диалога:\n" + "\n".join(history_parts) + "\n\n"
        
        prompt = f"""Ты - полезный AI ассистент. Ответь на вопрос пользователя на основе предоставленного контекста.

{history_section}Контекст из базы знаний:
{context}

Вопрос: {query}

Инструкции:
- Учитывай историю диалога при формулировке ответа
- Отвечай только на основе предоставленного контекста
- Если в контексте нет информации для ответа, скажи об этом
- Будь точным и кратким
- Отвечай на русском языке

Ответ:"""
        
        return prompt
    
    def _generate_answer(self, prompt: str) -> str:
        """
        Генерация ответа через ProxyAPI.
        
        Args:
            prompt: промпт для модели
            
        Returns:
            сгенерированный ответ
        """
        response = self.openai_client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "Ты - полезный AI ассистент, который отвечает на вопросы на основе предоставленного контекста."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,  # Низкая температура для более точных ответов
            max_tokens=500
        )
        
        return response.choices[0].message.content.strip()
    
    def query(
        self,
        user_query: str,
        use_cache: bool = True,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Основной метод для обработки запроса пользователя через API.
        
        Поток:
        1. Проверка кеша
        2. Если в кеше нет - поиск в векторном хранилище
        3. Формирование промпта с контекстом и историей диалога
        4. Генерация ответа через LLM API
        5. Сохранение в кеш
        
        Args:
            user_query: запрос пользователя
            use_cache: использовать ли кеш
            session_id: идентификатор сессии для получения истории диалога
            
        Returns:
            словарь с ответом и метаданными
        """
        conversation_history = []
        if session_id:
            conversation_history = self._get_conversation_history(session_id, user_query)
            if conversation_history:
                use_cache = False

        print(f"\n{'='*60}")
        print(f"Запрос: {user_query}")
        if session_id:
            print(f"Сессия: {session_id}")
        print(f"{'='*60}")
        
        # Шаг 1: Проверка кеша
        if use_cache:
            print("[*] Проверка кеша...")
            cached_result = self.cache.get(user_query)
            
            if cached_result:
                print("[+] Ответ найден в кеше")
                return {
                    "query": user_query,
                    "answer": cached_result["answer"],
                    "from_cache": True,
                    "context_docs": cached_result.get("context"),
                    "cached_at": cached_result.get("created_at")
                }
            else:
                print("[-] Ответ не найден в кеше")
        
        # Шаг 2: Поиск релевантных документов
        print("[*] Поиск релевантных документов через API...")
        context_docs = self.vector_store.search(user_query, top_k=3)
        print(f"[+] Найдено {len(context_docs)} релевантных документов")
        
        # Шаг 3: Формирование промпта
        print("[*] Формирование промпта...")
        if conversation_history:
            print(f"[+] Учтено сообщений из истории диалога: {len(conversation_history)}")
        prompt = self._create_prompt(user_query, context_docs, conversation_history)
        
        # Шаг 4: Генерация ответа через API
        print(f"[*] Генерация ответа через ProxyAPI ({self.model})...")
        answer = self._generate_answer(prompt)
        print("[+] Ответ получен от API")
        
        # Шаг 5: Сохранение в кеш
        if use_cache:
            print("[*] Сохранение в кеш...")
            context_for_cache = [doc['text'] for doc in context_docs]
            self.cache.set(user_query, answer, context_for_cache)
            print("[+] Сохранено в кеш")
        
        return {
            "query": user_query,
            "answer": answer,
            "from_cache": False,
            "context_docs": context_docs,
            "model": self.model,
            "mode": "API"
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Получение статистики системы.
        
        Returns:
            словарь со статистикой
        """
        return {
            "vector_store": self.vector_store.get_collection_stats(),
            "cache": self.cache.get_stats(),
            "model": self.model,
            "mode": "API"
        }


if __name__ == "__main__":
    # Тестирование RAG pipeline в API режиме
    import sys
    
    try:
        pipeline = RAGPipeline()
        
        # Тестовые запросы
        test_queries = [
            "Что такое машинное обучение?",
            "Что такое RAG?",
            "Как работают трансформеры?"
        ]
        
        for query in test_queries:
            result = pipeline.query(query)
            print(f"\n{'='*60}")
            print(f"Вопрос: {result['query']}")
            print(f"Из кеша: {result['from_cache']}")
            print(f"Ответ: {result['answer']}")
            print(f"{'='*60}\n")
        
        # Повторный запрос (должен быть из кеша)
        print("\n--- Повторный запрос ---")
        result = pipeline.query(test_queries[0])
        print(f"Из кеша: {result['from_cache']}")
        
        # Статистика
        stats = pipeline.get_stats()
        print(f"\nСтатистика системы:")
        print(f"Векторное хранилище: {stats['vector_store']}")
        print(f"Кеш: {stats['cache']}")
        print(f"Режим: {stats['mode']}")
        
    except Exception as e:
        print(f"Ошибка: {e}")
        sys.exit(1)

