import asyncio
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.core.config import settings
from app.services import llm_service as llm_module


def test_clean_environment_requires_only_api_key():
    env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LLM_")}
    env["LLM_API_KEY"] = "deployment-test-key"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from unittest.mock import patch\n"
            "with patch('dotenv.load_dotenv'):\n"
            "    from app.core.config import settings\n"
            "from app.services.llm_service import llm_service, uses_deepseek_api\n"
            "assert str(llm_service.client.base_url).rstrip('/') == 'https://api.deepseek.com'\n"
            "assert llm_service.model == 'deepseek-flash'\n"
            "assert llm_service.client.api_key == 'deployment-test-key'\n"
            "assert uses_deepseek_api()\n",
        ],
        cwd=settings.BASE_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("base_url", "mode", "expected"),
    [
        ("https://api.deepseek.com/v1", "auto", True),
        ("https://api.deepseek.com.example.test/v1", "auto", False),
        ("https://gateway.example.test/v1", "deepseek", True),
        ("http://127.0.0.1:8000/v1", "auto", False),
        ("https://api.deepseek.com", "forestmind", False),
    ],
)
def test_tool_call_mode(monkeypatch, base_url, mode, expected):
    monkeypatch.setattr(settings, "LLM_BASE_URL", base_url)
    monkeypatch.setattr(settings, "LLM_TOOL_CALL_MODE", mode, raising=False)
    assert llm_module.uses_deepseek_api() is expected


def test_unknown_tool_call_mode_fails_with_configuration_error(monkeypatch):
    monkeypatch.setattr(settings, "LLM_TOOL_CALL_MODE", "typo", raising=False)
    with pytest.raises(ValueError, match="LLM_TOOL_CALL_MODE"):
        llm_module.uses_deepseek_api()


@pytest.mark.parametrize(
    ("base_url", "extra_body"),
    [
        ("https://api.deepseek.com", {"thinking": {"type": "disabled"}}),
        ("https://gateway.example.test/v1", None),
    ],
)
def test_tool_turn_sends_provider_specific_options_only_to_official_api(monkeypatch, base_url, extra_body):
    monkeypatch.setattr(settings, "LLM_BASE_URL", base_url)
    monkeypatch.setattr(settings, "LLM_TOOL_CALL_MODE", "deepseek")
    service = llm_module.LLMService()
    message = object()
    create = AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=message)]))
    monkeypatch.setattr(service.client.chat.completions, "create", create)

    async def run_tool_turn():
        async with service.client:
            return await service.deepseek_tool_turn([], [])

    assert asyncio.run(run_tool_turn()) is message
    assert create.call_args.kwargs.get("extra_body") == extra_body
