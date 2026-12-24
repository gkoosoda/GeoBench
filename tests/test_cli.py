import json
from unittest.mock import MagicMock

import httpx
import pytest
from gigachat import GigaChat
from gigachat.exceptions import ResponseError
from gigachat.models import ChatCompletionResponse

import main
from models import gigachat_client as api


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setattr(api, "load_dotenv", MagicMock())
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "fake-test-value")
    monkeypatch.setattr(api, "GigaChat", MagicMock())


def test_offline(tmp_path):
    assert main.main(["--results-dir", str(tmp_path)]) == 0
    with pytest.raises(api.ClientError):
        api.ask_gigachat("test")
    with pytest.raises(SystemExit):
        main.main(["--liv"])
    api.load_dotenv.assert_not_called()
    api.GigaChat.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_pipeline(tmp_path):
    client = api.GigaChat.return_value.__enter__.return_value
    client.chat.create.return_value = ChatCompletionResponse(
        messages=[{"role": "assistant", "content": [
            {"text": "Решение\n"}, {"text": "FINAL_ANSWER: 0.2"}]}],
        usage={"total_tokens": 35}, x_headers={"private": "omit-me"},
    )
    assert main.main(["--live", "--limit", "1", "--model", "mock", "--temperature", "0.3",
                      "--max-tokens", "500", "--results-dir", str(tmp_path)]) == 0
    client.chat.create.assert_called_once()
    assert api.GigaChat.call_args.kwargs["verify_ssl_certs"] is True
    request = client.chat.create.call_args.args[0]
    assert request.model_options.temperature == 0.3 and request.model_options.max_tokens == 500
    assert "FINAL_ANSWER:" in request.messages[0].content[0].text
    text = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
    assert "omit-me" not in text and "fake-test-value" not in text
    data = json.loads(text)
    assert data["statistics"]["accuracy"] == 100 and data["model"] == "mock"
    row = data["results"][0]
    assert data["statistics"]["api_coverage"] == 100
    for key in ("reference_formula", "solution_steps", "assumptions", "source"):
        values = row[key] if isinstance(row[key], list) else [row[key]]
        assert all(value not in request.messages[0].content[0].text for value in values)
    assert row["raw_response"] == "Решение\nFINAL_ANSWER: 0.2"
    assert row["sdk_response"]["usage"]["total_tokens"] == 35


def test_api_failure(tmp_path, capsys):
    client = api.GigaChat.return_value.__enter__.return_value
    client.chat.create.side_effect = ResponseError("url", 401, b"sensitive", None)
    assert main.main(["--live", "--limit", "1", "--results-dir", str(tmp_path)]) == 1
    text = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
    assert "sensitive" not in text + capsys.readouterr().out
    data = json.loads(text)
    assert data["statistics"]["total"] == 0 and data["statistics"]["accuracy"] is None
    assert "401" in data["api_errors"][0]["error"]
    assert data["statistics"]["api_coverage"] == 0
    assert data["statistics"]["api_failures"] == 1
    assert data["statistics"]["by_category"]["petrophysics"]["api_coverage"] == 0


def test_sdk_serialization(monkeypatch):
    """Реальный SDK, локальная подмена транспорта до отправки HTTP."""
    monkeypatch.setattr(api, "GigaChat", GigaChat)
    monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", "dummy-token")

    def fake_send(self, request, **kwargs):
        payload = json.loads(request.content)
        assert payload["messages"][0]["content"] == [{"text": "Вопрос"}]
        assert payload["model_options"] == {"max_tokens": 100}
        return httpx.Response(200, request=request, json={
            "messages": [{"role": "assistant", "content": [{"text": "FINAL_ANSWER: -3"}]}],
            "model": "mock",
        })

    monkeypatch.setattr(httpx.Client, "send", fake_send)
    text, response = api.ask_gigachat("Вопрос", live=True, model="mock", max_tokens=100)
    assert text == "FINAL_ANSWER: -3" and response["model"] == "mock"
