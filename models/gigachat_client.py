import os
import ssl
from pathlib import Path

from dotenv import load_dotenv
from gigachat import GigaChat
from gigachat.exceptions import GigaChatException, ResponseError
from gigachat.models import ChatCompletionRequest
from httpx import HTTPError

ROOT = Path(__file__).resolve().parents[1]


class ClientError(RuntimeError):
    """Безопасное сообщение без заголовков и содержимого ответа об ошибке."""


def configured_model(model: str | None) -> str:
    """Загружает конфигурацию только при явном запуске эксперимента."""
    load_dotenv(ROOT / ".env", override=False)
    return model or os.getenv("GIGACHAT_MODEL") or "GigaChat-2"


def ask_gigachat(question: str, *, live: bool = False, model: str | None = None,
                 temperature: float | None = None, max_tokens: int | None = None) -> tuple[str, dict]:
    """Возвращает текст ассистента и структурированный ответ SDK без HTTP-заголовков."""
    if not live:
        raise ClientError("Для обращения к GigaChat нужен --live")
    model = configured_model(model)
    credentials = os.getenv("GIGACHAT_CREDENTIALS")
    if not credentials or credentials == "replace_me":
        raise ClientError("Не заданы GIGACHAT_CREDENTIALS")
    ca = os.getenv("GEOBENCH_CA_BUNDLE_FILE") or "models/russian_trusted_root_ca_pem.crt"
    try:
        request = ChatCompletionRequest(
            model=model,
            messages=[{"role": "user", "content": [{"text": question}]}],
            model_options={"temperature": temperature, "max_tokens": max_tokens},
        )
        with GigaChat(
            credentials=credentials,
            scope=os.getenv("GIGACHAT_SCOPE") or "GIGACHAT_API_PERS",
            model=model,
            ssl_context=ssl.create_default_context(cafile=str(ROOT / ca)),
            verify_ssl_certs=True,
            timeout=60,
            max_retries=0,
        ) as client:
            response = client.chat.create(request)
    except ResponseError as exc:
        raise ClientError(f"GigaChat HTTP {exc.status_code}") from None
    except (GigaChatException, HTTPError, OSError, ValueError) as exc:
        raise ClientError(f"Ошибка GigaChat: {type(exc).__name__}") from None

    text = "\n".join(
        "".join(part.text or "" for part in message.content or [])
        for message in response.messages if message.role == "assistant"
    )
    return text, response.model_dump(mode="json", by_alias=True, exclude={"x_headers"}, exclude_unset=True)
