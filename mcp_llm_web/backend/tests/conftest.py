import os
from unittest.mock import patch

import pytest

OFFLINE_LLM_SETTINGS = {
    "LLM_BASE_URL": "http://127.0.0.1:8000/v1",
    "LLM_MODEL": "forestmind",
    "LLM_API_KEY": "offline-regression",
    "LLM_TOOL_CALL_MODE": "auto",
}

with patch.dict(os.environ, OFFLINE_LLM_SETTINGS):
    from app.core.config import settings
    from app.services.llm_service import llm_service


@pytest.fixture(autouse=True)
def _isolate_offline_llm_settings(monkeypatch):
    """Ensure local .env DeepSeek settings never leak into offline backend tests."""
    for setting, value in OFFLINE_LLM_SETTINGS.items():
        monkeypatch.setattr(settings, setting, value)
    monkeypatch.setattr(llm_service, "model", OFFLINE_LLM_SETTINGS["LLM_MODEL"])
