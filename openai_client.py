"""
Общая конфигурация клиента OpenAI через ProxyAPI.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

DEFAULT_PROXYAPI_BASE_URL = "https://api.proxyapi.ru/openai/v1"

_env_loaded = False


def _load_env() -> None:
    global _env_loaded
    if _env_loaded:
        return

    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)
    else:
        load_dotenv()

    _env_loaded = True


def get_api_key() -> str:
    _load_env()
    return os.getenv("PROXY_API_KEY") or os.getenv("OPENAI_API_KEY") or ""


def get_base_url() -> str:
    _load_env()
    return os.getenv("OPENAI_BASE_URL") or DEFAULT_PROXYAPI_BASE_URL


def configure_proxy_api_env() -> None:
    """Настройка переменных окружения для RAGAS, langchain и других библиотек."""
    _load_env()

    api_key = get_api_key()
    base_url = get_base_url()

    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
        os.environ["PROXY_API_KEY"] = api_key

    os.environ["OPENAI_BASE_URL"] = base_url
    os.environ["OPENAI_API_BASE"] = base_url


def create_openai_client() -> OpenAI:
    configure_proxy_api_env()

    api_key = get_api_key()
    if not api_key:
        raise ValueError("PROXY_API_KEY или OPENAI_API_KEY не установлен")

    return OpenAI(api_key=api_key, base_url=get_base_url())
