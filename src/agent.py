"""Agentic spam analysis and explanation via NVIDIA NIM tool calling."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from src.predict import load_model_bundle, predict_email
from src.schemas import AgentAnalysisResponse, FollowUpResponse, PredictionResult
from src.train import BEST_MODEL_PATH

load_dotenv()

DEFAULT_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NIM_MODEL = "meta/llama-3.1-8b-instruct"

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "classify_email",
            "description": (
                "Run the trained classical ML spam classifier on raw email text. "
                "Returns spam/ham label, spam probability, confidence, and model name."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "email_text": {
                        "type": "string",
                        "description": "The full raw email text to classify.",
                    }
                },
                "required": ["email_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_prediction",
            "description": (
                "Inspect the top contributing Spambase features for an email prediction, "
                "including extracted feature values, dataset ham/spam means, and signed contributions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "email_text": {
                        "type": "string",
                        "description": "The full raw email text to analyze.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of top contributing features to return (default 6).",
                        "default": 6,
                    },
                },
                "required": ["email_text"],
            },
        },
    },
]


def tool_classify_email(email_text: str, model_path: str | Path = BEST_MODEL_PATH) -> dict[str, Any]:
    """Tool 1: Classify raw email text using the trained ML model."""
    pred = predict_email(email_text, model_path=model_path)
    return {
        "label": pred.label,
        "is_spam": pred.is_spam,
        "spam_probability": pred.spam_probability,
        "ham_probability": pred.ham_probability,
        "confidence": pred.confidence,
        "model_name": pred.model_name,
    }


def tool_explain_prediction(
    email_text: str,
    top_k: int = 6,
    model_path: str | Path = BEST_MODEL_PATH,
) -> dict[str, Any]:
    """Tool 2: Return top contributing Spambase features and class benchmarks."""
    pred = predict_email(email_text, model_path=model_path, top_k=top_k)
    bundle = load_model_bundle(str(model_path))
    ham_means = bundle.get("ham_means", {})
    spam_means = bundle.get("spam_means", {})

    signals = []
    for c in pred.top_contributing_features:
        signals.append(
            {
                "feature": c.feature,
                "display_name": c.display_name,
                "email_value": c.value,
                "ham_mean": round(float(ham_means.get(c.feature, 0.0)), 4),
                "spam_mean": round(float(spam_means.get(c.feature, 0.0)), 4),
                "contribution": c.contribution,
                "direction": c.direction,
            }
        )
    return {
        "ml_label": pred.label,
        "spam_probability": pred.spam_probability,
        "top_contributing_features": signals,
    }


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse JSON from raw or markdown-fenced LLM output."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


class SpamExplanationAgent:
    """Agent powered by NVIDIA NIM with ML tool-calling and Pydantic validation."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        model_path: str | Path = BEST_MODEL_PATH,
        client: Any | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("NVIDIA_API_KEY", "")).strip()
        self.model = model or os.getenv("NVIDIA_NIM_MODEL", DEFAULT_NIM_MODEL)
        self.base_url = base_url or os.getenv("NVIDIA_NIM_BASE_URL", DEFAULT_NIM_BASE_URL)
        self.model_path = Path(model_path)
        self._client = client

    def _get_client(self) -> OpenAI | None:
        if self._client is not None:
            return self._client
        if not self.api_key or self.api_key == "nvapi-your-key-here":
            return None
        return OpenAI(base_url=self.base_url, api_key=self.api_key)

    def _dispatch_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "classify_email":
            res = tool_classify_email(
                email_text=arguments["email_text"],
                model_path=self.model_path,
            )
            return json.dumps(res)
        if name == "explain_prediction":
            res = tool_explain_prediction(
                email_text=arguments["email_text"],
                top_k=int(arguments.get("top_k", 6)),
                model_path=self.model_path,
            )
            return json.dumps(res)
        return json.dumps({"error": f"Unknown tool: {name}"})

    def _fallback_analysis(self, email_text: str, prediction: PredictionResult, reason: str) -> AgentAnalysisResponse:
        """Deterministic structured fallback when NVIDIA NIM API key is not configured."""
        pct = round(prediction.spam_probability * 100)
        spam_sigs = [c for c in prediction.top_contributing_features if c.direction == "spam" and c.value > 0]
        ham_sigs = [c for c in prediction.top_contributing_features if c.direction == "ham" and c.value > 0]

        if prediction.is_spam:
            chosen = spam_sigs[:3] or prediction.top_contributing_features[:3]
            sig_names = ", ".join(c.display_name for c in chosen)
            verdict_text = f"Flagged as spam ({pct}% spam probability) mainly due to elevated {sig_names}."
        else:
            chosen = ham_sigs[:3] or prediction.top_contributing_features[:3]
            sig_names = ", ".join(c.display_name for c in chosen)
            verdict_text = f"Classified as ham ({100 - pct}% ham confidence); strongest indicators include {sig_names}."

        # Independent lightweight lexical second opinion for offline fallback
        lower = email_text.lower()
        llm_cues = [
            kw for kw in ("free", "winner", "urgent", "claim", "cash", "credit", "click", "prize", "remove", "$", "!")
            if kw in lower
        ]
        second_is_spam = len(llm_cues) >= 2
        second_label = "spam" if second_is_spam else "ham"
        second_conf = min(0.95, 0.55 + 0.1 * len(llm_cues)) if second_is_spam else max(0.55, 0.85 - 0.1 * len(llm_cues))
        formatted_cues = ", ".join(f"'{cue}'" for cue in llm_cues)
        second_reason = (
            f"Rule-based heuristic check detected promotional or urgency indicators ({formatted_cues})."
            if llm_cues
            else "Rule-based heuristic check found no typical promotional or urgency spam cues."
        )

        return AgentAnalysisResponse(
            verdict=prediction.label,
            ml_label=prediction.label,
            ml_spam_probability=prediction.spam_probability,
            plain_english_verdict=verdict_text,
            key_signals=[f"{c.display_name}: {c.value:.2f} ({c.direction})" for c in prediction.top_contributing_features[:5]],
            llm_second_opinion_label=second_label,
            llm_second_opinion_confidence=round(float(second_conf), 2),
            llm_second_opinion_reasoning=second_reason,
            agrees_with_ml=(second_label == prediction.label),
            model_used=f"{self.model} (offline-fallback)",
            used_fallback=True,
        )

    def analyze_email(self, email_text: str) -> tuple[PredictionResult, AgentAnalysisResponse]:
        """Run ML prediction and NVIDIA NIM tool-calling agent analysis."""
        prediction = predict_email(email_text, model_path=self.model_path)
        client = self._get_client()
        if client is None:
            return prediction, self._fallback_analysis(email_text, prediction, "NVIDIA_API_KEY not set")

        system_prompt = (
            "You are an AI security analyst agent for an email spam detection system. "
            "You MUST call both `classify_email` and `explain_prediction` tools before giving your final answer. "
            "After reviewing the tool outputs AND reading the raw email text yourself, produce a JSON object ONLY "
            "(no extra prose) matching these exact keys:\n"
            "{\n"
            '  "verdict": "spam" or "ham",\n'
            '  "ml_label": "spam" or "ham",\n'
            '  "ml_spam_probability": float between 0 and 1,\n'
            '  "plain_english_verdict": concise 1-2 sentence explanation citing the probability and top features,\n'
            '  "key_signals": list of 3-5 short strings describing the main feature signals,\n'
            '  "llm_second_opinion_label": your own independent "spam" or "ham" judgment from reading the email,\n'
            '  "llm_second_opinion_confidence": float between 0 and 1,\n'
            '  "llm_second_opinion_reasoning": concise 1-2 sentence semantic justification,\n'
            '  "agrees_with_ml": boolean\n'
            "}"
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Analyze this email:\n\n{email_text}"},
        ]

        try:
            for _ in range(5):
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=TOOL_DEFINITIONS,
                    tool_choice="auto",
                    temperature=0.1,
                    max_tokens=700,
                )
                msg = response.choices[0].message
                tool_calls = getattr(msg, "tool_calls", None)

                if tool_calls:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg.content or "",
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                                for tc in tool_calls
                            ],
                        }
                    )
                    for tc in tool_calls:
                        args = json.loads(tc.function.arguments or "{}")
                        if "email_text" not in args:
                            args["email_text"] = email_text
                        tool_output = self._dispatch_tool(tc.function.name, args)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": tool_output,
                            }
                        )
                    continue

                raw_content = msg.content or ""
                parsed = _extract_json_object(raw_content)
                # Anchor ML ground truth fields directly from the verified ML tool output
                parsed["ml_label"] = prediction.label
                parsed["ml_spam_probability"] = prediction.spam_probability
                parsed["verdict"] = parsed.get("verdict", prediction.label)
                parsed["agrees_with_ml"] = (
                    parsed.get("llm_second_opinion_label") == prediction.label
                )
                parsed["model_used"] = self.model
                parsed["used_fallback"] = False
                return prediction, AgentAnalysisResponse.model_validate(parsed)

            return prediction, self._fallback_analysis(
                email_text, prediction, "max tool-calling steps reached"
            )
        except Exception as exc:
            return prediction, self._fallback_analysis(
                email_text, prediction, f"NIM API error: {type(exc).__name__}"
            )

    def answer_followup(
        self,
        email_text: str,
        question: str,
        prediction: PredictionResult,
        analysis: AgentAnalysisResponse,
        chat_history: list[dict[str, str]] | None = None,
    ) -> FollowUpResponse:
        """Answer follow-up user questions grounded in ML features and agent analysis."""
        client = self._get_client()
        top_feats = [f"{c.feature}={c.value} ({c.direction})" for c in prediction.top_contributing_features[:6]]

        if client is None:
            answer = (
                f"Based on the {prediction.model_name} prediction ({prediction.label.upper()}, "
                f"{prediction.spam_probability:.1%} spam probability), the top signals in this email are: "
                f"{', '.join(top_feats)}. {analysis.llm_second_opinion_reasoning}"
            )
            return FollowUpResponse(
                answer=answer,
                referenced_features=[c.feature for c in prediction.top_contributing_features[:4]],
                model_used=f"{self.model} (offline-fallback)",
                used_fallback=True,
            )

        context_prompt = (
            "You are answering a user's follow-up question about an analyzed email. "
            "Respond as JSON ONLY with keys: `answer` (string) and `referenced_features` (list of feature name strings).\n"
            f"ML Prediction: {prediction.label} (spam_prob={prediction.spam_probability:.4f}, model={prediction.model_name})\n"
            f"Top Features: {top_feats}\n"
            f"Agent Verdict: {analysis.plain_english_verdict}\n"
            f"LLM Second Opinion: {analysis.llm_second_opinion_label} ({analysis.llm_second_opinion_reasoning})"
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": context_prompt},
            {"role": "user", "content": f"Email text:\n{email_text[:4000]}"},
        ]
        if chat_history:
            for turn in chat_history[-6:]:
                if turn.get("role") in {"user", "assistant"} and turn.get("content"):
                    messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": question})

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.2,
                max_tokens=450,
            )
            raw = response.choices[0].message.content or ""
            try:
                parsed = _extract_json_object(raw)
                return FollowUpResponse(
                    answer=str(parsed.get("answer", raw)).strip(),
                    referenced_features=[str(x) for x in parsed.get("referenced_features", [])],
                    model_used=self.model,
                    used_fallback=False,
                )
            except Exception:
                return FollowUpResponse(
                    answer=raw.strip() or analysis.plain_english_verdict,
                    referenced_features=[c.feature for c in prediction.top_contributing_features[:3]],
                    model_used=self.model,
                    used_fallback=False,
                )
        except Exception:
            return FollowUpResponse(
                answer=(
                    f"Based on the {prediction.model_name} analysis, this email is classified as "
                    f"{prediction.label.upper()} ({prediction.spam_probability:.1%} spam probability), "
                    f"driven by {', '.join(top_feats[:3])}."
                ),
                referenced_features=[c.feature for c in prediction.top_contributing_features[:3]],
                model_used=f"{self.model} (offline-fallback)",
                used_fallback=True,
            )
