"""Tests for NVIDIA NIM agent tool execution, mocked tool-calling loop, and fallback."""

from __future__ import annotations

import json
from types import SimpleNamespace

from src.agent import (
    SpamExplanationAgent,
    tool_classify_email,
    tool_explain_prediction,
)
from src.schemas import AgentAnalysisResponse, FollowUpResponse


def test_agent_tools_classify_and_explain():
    sample = "FREE MONEY!! Win $1000 cash now! Remove your email."
    cls_out = tool_classify_email(sample)
    assert cls_out["label"] in {"spam", "ham"}
    assert 0.0 <= cls_out["spam_probability"] <= 1.0

    exp_out = tool_explain_prediction(sample, top_k=5)
    assert len(exp_out["top_contributing_features"]) == 5
    assert "email_value" in exp_out["top_contributing_features"][0]


def test_agent_offline_fallback_returns_validated_pydantic_output():
    agent = SpamExplanationAgent(api_key="")
    pred, analysis = agent.analyze_email("FREE $1000 CASH PRIZE!! Click now to remove!")
    assert isinstance(analysis, AgentAnalysisResponse)
    assert analysis.used_fallback is True
    assert analysis.ml_label == pred.label
    assert 0.0 <= analysis.llm_second_opinion_confidence <= 1.0

    followup = agent.answer_followup(
        email_text="FREE $1000 CASH PRIZE!!",
        question="Why was this flagged?",
        prediction=pred,
        analysis=analysis,
    )
    assert isinstance(followup, FollowUpResponse)
    assert len(followup.answer) > 10


def test_agent_mocked_nvidia_nim_tool_calling_loop():
    """Verify full 2-step tool-calling loop (classify_email + explain_prediction -> JSON)."""
    sample = "FREE cash prize! Call now to claim $5000 credit!"

    class FakeCompletions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                tc1 = SimpleNamespace(
                    id="call_1",
                    function=SimpleNamespace(
                        name="classify_email",
                        arguments=json.dumps({"email_text": sample}),
                    ),
                )
                tc2 = SimpleNamespace(
                    id="call_2",
                    function=SimpleNamespace(
                        name="explain_prediction",
                        arguments=json.dumps({"email_text": sample, "top_k": 5}),
                    ),
                )
                msg = SimpleNamespace(content="", tool_calls=[tc1, tc2])
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

            if self.calls == 2:
                final_json = {
                    "verdict": "spam",
                    "ml_label": "spam",
                    "ml_spam_probability": 0.95,
                    "plain_english_verdict": (
                        "Flagged as spam mainly due to '$', '!', and promotional words 'free' and 'credit'."
                    ),
                    "key_signals": ["char_freq_$", "word_freq_free", "word_freq_credit"],
                    "llm_second_opinion_label": "spam",
                    "llm_second_opinion_confidence": 0.97,
                    "llm_second_opinion_reasoning": "Classic unsolicited prize claim phishing pattern.",
                    "agrees_with_ml": True,
                }
                msg = SimpleNamespace(content=json.dumps(final_json), tool_calls=None)
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

            fu_json = {
                "answer": "The '$' symbol and the words 'free' and 'credit' strongly indicate spam.",
                "referenced_features": ["char_freq_$", "word_freq_free", "word_freq_credit"],
            }
            msg = SimpleNamespace(content=json.dumps(fu_json), tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    agent = SpamExplanationAgent(api_key="nvapi-mock-test", client=fake_client)

    pred, analysis = agent.analyze_email(sample)
    assert isinstance(analysis, AgentAnalysisResponse)
    assert analysis.used_fallback is False
    assert analysis.llm_second_opinion_label == "spam"
    assert analysis.agrees_with_ml == (pred.label == "spam")

    followup = agent.answer_followup(
        email_text=sample,
        question="Which words triggered this?",
        prediction=pred,
        analysis=analysis,
    )
    assert isinstance(followup, FollowUpResponse)
    assert followup.used_fallback is False
    assert "char_freq_$" in followup.referenced_features
