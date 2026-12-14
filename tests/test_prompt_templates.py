import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from models.schemas import QueryRequest
from rag.prompt_templates import SYSTEM_DEFAULT, SYSTEM_LEGAL, TEMPLATES, get_system_prompt
from rag.retriever import answer_with_anthropic


@pytest.mark.parametrize("template,expected", [("legal", SYSTEM_LEGAL), ("default", SYSTEM_DEFAULT)])
def test_selected_template_reaches_anthropic(monkeypatch, template, expected):
    calls = []

    class Client:
        def __init__(self, **kwargs):
            self.messages = self

        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(content=[SimpleNamespace(text="answer")])

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=Client))
    answer_with_anthropic("question", [{"text": "text", "source": "doc"}], template, rerank=False)
    assert calls[0]["system"] == expected


def test_unknown_template_is_not_silently_replaced():
    with pytest.raises(ValueError, match="missing"):
        get_system_prompt("missing")


def test_request_schema_lists_the_available_templates():
    choices = QueryRequest.model_json_schema()["properties"]["template"]["enum"]
    assert set(choices) == set(TEMPLATES)
