"""API wrappers must survive SDK versions / models that reject `temperature`."""
import pytest

from llm import call_deterministic


def test_typeerror_on_temperature_is_retried_without_it():
    def create(**kw):
        if "temperature" in kw:
            raise TypeError("create() got an unexpected keyword argument 'temperature'")
        return kw
    assert call_deterministic(create, model="m") == {"model": "m"}


def test_server_side_rejection_of_temperature_is_retried_without_it():
    def create(**kw):
        if "temperature" in kw:
            raise RuntimeError("`temperature` is deprecated for this model")
        return kw
    assert call_deterministic(create, model="m") == {"model": "m"}


def test_other_errors_still_propagate_and_temperature_is_used_when_accepted():
    def boom(**kw):
        raise RuntimeError("401 invalid x-api-key")
    with pytest.raises(RuntimeError):
        call_deterministic(boom, model="m")
    assert call_deterministic(lambda **kw: kw, model="m") == {"temperature": 0, "model": "m"}


# ---- LLM judge picks the same provider as the generator -----------------------------------------
import sys
import types

import config
sys.path.insert(0, str(config.ROOT / "evals"))
import run_evals  # noqa: E402


def _fake_openai(reply):
    class _Msg:  # noqa: D401
        content = reply
    class _Choice:
        message = _Msg()
    class _Completions:
        def create(self, **kw):
            assert "messages" in kw and kw["model"]
            return types.SimpleNamespace(choices=[_Choice()])
    class _Client:
        chat = types.SimpleNamespace(completions=_Completions())
    return types.SimpleNamespace(OpenAI=lambda: _Client())


def test_judge_uses_openai_compatible_client_when_configured(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setitem(sys.modules, "openai", _fake_openai("1"))
    assert run_evals.llm_faithful("A [1].", ["text"]) == 1.0
    monkeypatch.setitem(sys.modules, "openai", _fake_openai("0"))
    assert run_evals.llm_faithful("A [1].", ["text"]) == 0.0


def test_judge_fails_loudly_on_empty_verdict(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setitem(sys.modules, "openai", _fake_openai(""))
    with pytest.raises(RuntimeError):
        run_evals.llm_faithful("A [1].", ["text"])
