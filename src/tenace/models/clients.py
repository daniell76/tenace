from __future__ import annotations

from collections.abc import Iterator, Mapping
import json
import logging
import math
import os
import re
import sys
import threading
from typing import Any, Literal, Protocol, TypeVar, cast, runtime_checkable

from google import genai
from google.cloud import aiplatform
from google.genai import types as genai_types
from pydantic import BaseModel, Field, ValidationError

from tenace.domain.types import BIDDING_ACTION_BASE, CandidateOption, TacticalDecision

T = TypeVar("T", bound=BaseModel)

_THOUGHT_BLOCK_RE = re.compile(r"<thought>.*?</thought>", flags=re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```json\b\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*(.*?)\s*```", flags=re.DOTALL)
_CANDIDATE_LINE_RE = re.compile(
    r"^\s*-\s*(?P<label>.+?):\s*baseline_ev=(?P<ev>[-+]?\d+(?:\.\d+)?),"
    r"\s*make_prob=(?P<mp>N/A|[-+]?\d+(?:\.\d+)?)\s*$",
    flags=re.MULTILINE,
)
_NO_ASSUMPTIONS_LINE_RE = re.compile(
    r"^Assumptions:\s*\(none\)\s*$",
    flags=re.MULTILINE,
)

_DECISION_SCORE_CRITERIA: tuple[str, ...] = (
    "0 - Severe tactical blunder that sacrifices expected value or contract make probability.",
    "1 - Suboptimal play or bid with inferior risk-reward or misaligned with strategy.",
    "2 - Reasonable neutral alternative with acceptable expected value.",
    "3 - Strong tactical choice aligned with both DDS expected value and strategic plan.",
    "4 - Optimal tactical play or bid maximizing strategic execution and contract safety.",
)

_AUCTION_SCORE_CRITERIA: tuple[str, ...] = (
    "0 - Reckless/terrible call (massive overbid, unverified blind slam jump without Ace/keycard check, or undisciplined double).",
    "1 - Poor call violating bidding-system strength or shape range, passing a forcing/Blackwood response, or misleading partner.",
    "2 - Marginal or borderline alternative call.",
    "3 - Good standard call consistent with hand strength, partnership system, and auction.",
    "4 - Optimal textbook call under the partnership bidding system and live auction (including Active Strategy's live recommendation).",
)

__all__ = [
    "DiffusionGemmaClient",
    "DiffusionSamplingConfig",
    "GLOBAL_USAGE_TRACKER",
    "GeminiDecisionsClient",
    "ModelUsageTracker",
    "StructuredModelClient",
    "VertexGeminiClient",
    "estimate_gemini_call_usd",
    "extract_json_object",
]

_COST_LOGGER = logging.getLogger("tenace.cost")
_COST_LOGGER.setLevel(logging.INFO)
if not _COST_LOGGER.handlers:
    _cost_handler = logging.StreamHandler(sys.stdout)
    _cost_handler.setLevel(logging.INFO)
    _cost_handler.setFormatter(logging.Formatter("%(message)s"))
    _COST_LOGGER.addHandler(_cost_handler)
    _COST_LOGGER.propagate = False

# Standard USD per 1M tokens: (uncached_input, cached_input, output_and_thoughts)
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    "gemini-4-neon": (3.00, 0.15, 15.00),
    "gemini-4-hydrogen": (0.50, 0.05, 3.00),
    "gemini-4-carbon": (4.00, 0.20, 20.00),
    "gemini-3.8-flash": (0.50, 0.05, 3.00),
}
_DEFAULT_PRICING_PER_1M: tuple[float, float, float] = (3.00, 0.15, 15.00)


def estimate_gemini_call_usd(
    model: str,
    prompt_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    thought_tokens: int = 0,
) -> float:
    """Estimate USD cost for a single Vertex Gemini call using cached vs uncached input rates."""
    key = model.strip().lower()
    in_rate, cached_rate, out_rate = _DEFAULT_PRICING_PER_1M
    for prefix, rates in _MODEL_PRICING_PER_1M.items():
        if key.startswith(prefix):
            in_rate, cached_rate, out_rate = rates
            break
    safe_prompt = max(0, int(prompt_tokens))
    safe_cached = min(safe_prompt, max(0, int(cached_tokens)))
    uncached = safe_prompt - safe_cached
    total_out = max(0, int(output_tokens)) + max(0, int(thought_tokens))
    return (
        (uncached * in_rate + safe_cached * cached_rate + total_out * out_rate)
        / 1_000_000.0
    )


class ModelUsageTracker:
    """Thread-safe cumulative token and estimated-USD tracker for live observability."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.l1_calls = 0
        self.l1_prompt_tokens = 0
        self.l1_cached_tokens = 0
        self.l1_output_tokens = 0
        self.l1_thought_tokens = 0
        self.l2_calls = 0
        self.estimated_usd = 0.0

    def record_l1(
        self,
        *,
        model: str,
        prompt_tokens: int,
        cached_tokens: int,
        output_tokens: int,
        thought_tokens: int = 0,
    ) -> float:
        usd = estimate_gemini_call_usd(
            model, prompt_tokens, cached_tokens, output_tokens, thought_tokens
        )
        with self._lock:
            self.l1_calls += 1
            self.l1_prompt_tokens += max(0, int(prompt_tokens))
            self.l1_cached_tokens += max(0, int(cached_tokens))
            self.l1_output_tokens += max(0, int(output_tokens))
            self.l1_thought_tokens += max(0, int(thought_tokens))
            self.estimated_usd += usd
            cum_usd = self.estimated_usd
        _COST_LOGGER.info(
            "TENACE_COST model=%s prompt_tok=%d cached_tok=%d out_tok=%d thought_tok=%d call_usd=%.6f cum_usd=%.6f",
            model,
            prompt_tokens,
            cached_tokens,
            output_tokens,
            thought_tokens,
            usd,
            cum_usd,
        )
        return usd

    def record_l2(self) -> None:
        with self._lock:
            self.l2_calls += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            cache_hit_pct = (
                round(100.0 * self.l1_cached_tokens / self.l1_prompt_tokens, 1)
                if self.l1_prompt_tokens > 0
                else 0.0
            )
            return {
                "l1_calls": self.l1_calls,
                "l1_prompt_tokens": self.l1_prompt_tokens,
                "l1_cached_tokens": self.l1_cached_tokens,
                "l1_cache_hit_pct": cache_hit_pct,
                "l1_output_tokens": self.l1_output_tokens,
                "l1_thought_tokens": self.l1_thought_tokens,
                "l2_calls": self.l2_calls,
                "estimated_usd": round(self.estimated_usd, 6),
            }


GLOBAL_USAGE_TRACKER = ModelUsageTracker()


@runtime_checkable
class StructuredModelClient(Protocol):
    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T: ...


def _iter_json_object_slices(text: str) -> Iterator[str]:
    decoder = json.JSONDecoder()
    search_from = 0
    while True:
        brace_idx = text.find("{", search_from)
        if brace_idx == -1:
            return
        try:
            obj, end_idx = decoder.raw_decode(text, brace_idx)
        except json.JSONDecodeError:
            search_from = brace_idx + 1
            continue
        if isinstance(obj, dict):
            yield text[brace_idx:end_idx]
            search_from = end_idx
        else:
            search_from = brace_idx + 1


def extract_json_object(raw_text: str, schema: type[T]) -> T:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Empty model response text")

    cleaned = _THOUGHT_BLOCK_RE.sub("", raw_text).strip()
    if not cleaned:
        raise ValueError("Empty model response after stripping <thought> blocks")

    candidates: list[str] = [m.group(1).strip() for m in _JSON_FENCE_RE.finditer(cleaned)]
    candidates.extend(m.group(1).strip() for m in _ANY_FENCE_RE.finditer(cleaned))
    candidates.append(cleaned)

    last_validation_error: ValidationError | None = None
    for candidate in candidates:
        for json_slice in _iter_json_object_slices(candidate):
            try:
                return schema.model_validate_json(json_slice)
            except ValidationError as exc:
                last_validation_error = exc

    if last_validation_error is not None:
        raise last_validation_error

    raise ValueError("No valid JSON object found in model response")


def _clean_required_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-blank string")
    return value.strip()


def _clean_optional_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must not be blank when provided")
    return value.strip()


_VALID_THINKING_LEVELS = frozenset({"MINIMAL", "LOW", "MEDIUM", "HIGH"})


class VertexGeminiClient:
    def __init__(
        self,
        project: str | None = None,
        location: str = "global",
        model: str = "gemini-4-neon",
        temperature: float = 0.0,
        seed: int | None = 42,
        thinking_level: Literal["MINIMAL", "LOW", "MEDIUM", "HIGH"] | None = None,
        thinking_budget: int | None = None,
        max_parse_retries: int = 2,
        request_timeout_s: float | None = None,
        fallback_client: StructuredModelClient | None = None,
        genai_client: Any | None = None,
        usage_tracker: ModelUsageTracker | None = None,
    ) -> None:
        cleaned_project = _clean_optional_str(project, "project")
        cleaned_location = _clean_required_str(location, "location")
        cleaned_model = _clean_required_str(model, "model")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not (0.0 <= temperature <= 2.0)
        ):
            raise ValueError(f"temperature must be between 0.0 and 2.0, got {temperature!r}")
        if thinking_level is not None and thinking_budget is not None:
            raise ValueError("Pass at most one of thinking_level or thinking_budget")
        if thinking_level is not None:
            if not isinstance(thinking_level, str) or thinking_level not in _VALID_THINKING_LEVELS:
                raise ValueError(
                    f"thinking_level must be one of {sorted(_VALID_THINKING_LEVELS)}, got {thinking_level!r}"
                )
        if thinking_budget is not None:
            if isinstance(thinking_budget, bool) or not isinstance(thinking_budget, int) or thinking_budget < 0:
                raise ValueError(f"thinking_budget must be an integer >= 0, got {thinking_budget!r}")
        if (
            isinstance(max_parse_retries, bool)
            or not isinstance(max_parse_retries, int)
            or max_parse_retries < 0
        ):
            raise ValueError(
                f"max_parse_retries must be an integer >= 0, got {max_parse_retries!r}"
            )
        if request_timeout_s is not None:
            if (
                isinstance(request_timeout_s, bool)
                or not isinstance(request_timeout_s, (int, float))
                or not math.isfinite(request_timeout_s)
                or request_timeout_s <= 0.0
            ):
                raise ValueError(
                    f"request_timeout_s must be a positive finite number, got {request_timeout_s!r}"
                )

        self.project = cleaned_project
        self.location = cleaned_location
        self.model = cleaned_model
        self.temperature = float(temperature)
        self.seed = seed
        self.thinking_level = thinking_level
        self.thinking_budget = thinking_budget
        self.max_parse_retries = max_parse_retries
        self.request_timeout_s = (
            float(request_timeout_s) if request_timeout_s is not None else None
        )
        self.fallback_client = fallback_client
        self._usage_tracker = (
            usage_tracker if usage_tracker is not None else GLOBAL_USAGE_TRACKER
        )
        if genai_client is not None:
            self._client = genai_client
        elif self.request_timeout_s is not None:
            timeout_ms = max(1000, int(round(self.request_timeout_s * 1000)))
            self._client = genai.Client(
                vertexai=True,
                project=self.project,
                location=self.location,
                http_options=genai_types.HttpOptions(
                    timeout=timeout_ms,
                    retry_options=genai_types.HttpRetryOptions(attempts=1),
                ),
            )
        else:
            self._client = genai.Client(
                vertexai=True,
                project=self.project,
                location=self.location,
            )

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        thinking_cfg: genai_types.ThinkingConfig | None = None
        if self.thinking_level is not None:
            thinking_cfg = genai_types.ThinkingConfig(thinking_level=self.thinking_level)
        elif self.thinking_budget is not None:
            thinking_cfg = genai_types.ThinkingConfig(thinking_budget=self.thinking_budget)

        # Place the static JSON schema inside `system_instruction` rather than at the
        # end of the dynamic `user_prompt` so the entire static prefix (~2.8k-3.2k tokens)
        # stays 100% byte-identical across boards for Vertex AI implicit context caching.
        full_system_instruction = (
            f"{system_prompt.strip()}\n\n{_format_schema_instruction(schema)}"
        )
        base_prompt = user_prompt.strip()
        current_prompt = base_prompt
        last_error: Exception | None = None
        try:
            for attempt in range(self.max_parse_retries + 1):
                resp = self._client.models.generate_content(
                    model=self.model,
                    contents=current_prompt,
                    config=genai_types.GenerateContentConfig(
                        system_instruction=full_system_instruction,
                        temperature=self.temperature,
                        seed=self.seed,
                        thinking_config=thinking_cfg,
                        response_mime_type="application/json",
                    ),
                )
                usage = getattr(resp, "usage_metadata", None)
                if usage is not None:
                    self._usage_tracker.record_l1(
                        model=self.model,
                        prompt_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
                        cached_tokens=int(getattr(usage, "cached_content_token_count", 0) or 0),
                        output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
                        thought_tokens=int(getattr(usage, "thoughts_token_count", 0) or 0),
                    )
                text = getattr(resp, "text", None)
                try:
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("Empty response from Vertex Gemini model")
                    return extract_json_object(text, schema)
                except (ValueError, ValidationError) as exc:
                    last_error = exc
                    if attempt >= self.max_parse_retries:
                        raise
                    err_brief = " | ".join(
                        line.strip() for line in str(exc).splitlines() if line.strip()
                    )[:240]
                    current_prompt = (
                        f"{base_prompt}\n\n"
                        f"IMPORTANT CORRECTION: Your previous output could not be parsed ({err_brief}). "
                        "Return ONLY a single complete, valid JSON object matching the schema with "
                        "no markdown prose or truncated fields."
                    )
            assert last_error is not None
            raise last_error
        except Exception as exc:
            if self.fallback_client is not None:
                _COST_LOGGER.warning(
                    "TENACE_L1_FALLBACK primary=%s timeout_s=%s err=%s: %s",
                    self.model,
                    self.request_timeout_s,
                    type(exc).__name__,
                    exc,
                )
                return self.fallback_client.generate_structured(
                    system_prompt, user_prompt, schema
                )
            raise


class DiffusionSamplingConfig(BaseModel):
    max_denoising_steps: int = Field(default=48, ge=1, le=512)
    max_tokens: int = Field(default=256, ge=1, le=8192)
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    entropy_threshold: float = Field(default=0.005, ge=0.0, le=1.0)
    entropy_bound: float = Field(default=0.1, ge=0.0, le=1.0)


_STRATEGY_STATE_COMPACT_TEMPLATE = (
    "Respond ONLY with a single valid JSON object matching this JSON Schema:\n"
    '{"phase":"auction"|"play","plan_summary":"<1 terse sentence <=20 words starting with exact call/card>",'
    '"target_or_threat":"<2-4 words>","assumptions":[{"claim":"<=8 words","confidence":0.8}],'
    '"seat_constraints":{"NORTH":{"seat":"NORTH","min_hcp":12,"max_hcp":15,'
    '"min_suit_lengths":{"SPADES":5},"max_suit_lengths":{},"likely_cards":[]}},"revision":1}\n'
    "Brevity rules: keep `plan_summary` <=20 words, include <=2 assumptions, and in "
    "`seat_constraints` include ONLY hidden seats with meaningful bounds (omit own/dummy "
    "seats and omit unconstrained default fields)."
)


def _format_schema_instruction(schema: type[BaseModel]) -> str:
    if schema.__name__ == "StrategyState":
        return _STRATEGY_STATE_COMPACT_TEMPLATE
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    return (
        "Respond ONLY with a single valid JSON object matching this JSON Schema:\n"
        f"{schema_json}"
    )


class DiffusionGemmaClient:
    def __init__(
        self,
        project: str | None = None,
        location: str = "us-central1",
        endpoint_id: str | None = None,
        maas_model_name: str = "publishers/google/models/diffusiongemma-26b-a4b-it",
        sampling: DiffusionSamplingConfig | None = None,
        endpoint: Any | None = None,
        genai_maas_client: Any | None = None,
    ) -> None:
        cleaned_project = _clean_optional_str(project, "project")
        cleaned_location = _clean_required_str(location, "location")
        cleaned_endpoint_id = _clean_optional_str(endpoint_id, "endpoint_id")
        cleaned_maas_model = _clean_required_str(maas_model_name, "maas_model_name")
        if endpoint is not None and cleaned_endpoint_id is not None:
            raise ValueError("Pass at most one of endpoint or endpoint_id")
        if genai_maas_client is not None and (
            endpoint is not None or cleaned_endpoint_id is not None
        ):
            raise ValueError(
                "Cannot configure both Vertex Endpoint (endpoint/endpoint_id) and genai_maas_client"
            )

        self.project = cleaned_project
        self.location = cleaned_location
        self.endpoint_id = cleaned_endpoint_id
        self.maas_model_name = cleaned_maas_model
        self.sampling = sampling if sampling is not None else DiffusionSamplingConfig()

        if endpoint is not None:
            self._endpoint: Any | None = endpoint
            self._genai_maas: Any | None = None
        elif self.endpoint_id is not None:
            self._endpoint = aiplatform.Endpoint(
                endpoint_name=self.endpoint_id,
                project=self.project,
                location=self.location,
            )
            self._genai_maas = None
        elif genai_maas_client is not None:
            self._endpoint = None
            self._genai_maas = genai_maas_client
        else:
            self._endpoint = None
            self._genai_maas = genai.Client(
                vertexai=True,
                project=self.project,
                location=self.location,
            )

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        schema_instruction = _format_schema_instruction(schema)

        if self._endpoint is not None:
            combined_prompt = (
                f"{system_prompt.strip()}\n\n"
                f"{user_prompt.strip()}\n\n"
                f"{schema_instruction}"
            )
            parameters = {
                "max_tokens": self.sampling.max_tokens,
                "temperature": self.sampling.temperature,
                "max_denoising_steps": self.sampling.max_denoising_steps,
                "entropy_threshold": self.sampling.entropy_threshold,
                "entropy_bound": self.sampling.entropy_bound,
            }
            prediction = self._endpoint.predict(
                instances=[{"prompt": combined_prompt}],
                parameters=parameters,
            )
            predictions = getattr(prediction, "predictions", None)
            if not predictions:
                raise ValueError("Empty predictions from DiffusionGemma endpoint")

            first = predictions[0]
            if isinstance(first, dict):
                raw_text: str | None = None
                for key in ("output", "text", "generated_text", "content"):
                    if key in first:
                        val = first[key]
                        raw_text = "" if val is None else str(val)
                        break
                if raw_text is None:
                    raw_text = json.dumps(first)
            else:
                raw_text = "" if first is None else str(first)

            if not raw_text.strip():
                raise ValueError("Empty response from DiffusionGemma endpoint")
            return extract_json_object(raw_text, schema)

        if self._genai_maas is not None:
            prompt_with_schema = f"{user_prompt.strip()}\n\n{schema_instruction}"
            resp = self._genai_maas.models.generate_content(
                model=self.maas_model_name,
                contents=prompt_with_schema,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=self.sampling.temperature,
                    max_output_tokens=self.sampling.max_tokens,
                    response_mime_type="application/json",
                ),
            )
            text = getattr(resp, "text", None)
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Empty response from DiffusionGemma MaaS model")
            return extract_json_object(text, schema)

        raise RuntimeError("DiffusionGemmaClient has neither endpoint nor MaaS client configured")


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


class GeminiDecisionsClient:
    """Zero-output-token closed-set Layer-2 evaluator backed by Gemini Decisions API."""

    def __init__(
        self,
        project: str | None = None,
        location: str = "global",
        model: str = "gemini-decision-1",
        api_key: str | None = None,
        vertexai: bool = True,
        violation_threshold: float = 0.70,
        genai_client: Any | None = None,
    ) -> None:
        cleaned_model = _clean_required_str(model, "model")
        cleaned_location = _clean_required_str(location, "location")
        cleaned_project = _clean_optional_str(project, "project")
        explicit_api_key = _clean_optional_str(api_key, "api_key")
        if not isinstance(vertexai, bool):
            raise ValueError("vertexai must be a bool")
        if not _is_finite_number(violation_threshold) or not (0.0 < violation_threshold < 1.0):
            raise ValueError(
                "violation_threshold must be strictly between 0.0 and 1.0, "
                f"got {violation_threshold!r}"
            )
        if vertexai and explicit_api_key is not None:
            raise ValueError("Set vertexai=False when authenticating with api_key")
        if not vertexai and cleaned_project is not None:
            raise ValueError("Set vertexai=True when specifying project")

        self.project = cleaned_project
        self.location = cleaned_location
        self.model = cleaned_model
        self.vertexai = vertexai
        self.violation_threshold = float(violation_threshold)

        if genai_client is not None:
            self._client = genai_client
        elif vertexai:
            self._client = genai.Client(
                vertexai=True,
                project=self.project,
                location=self.location,
            )
        else:
            resolved_key = (
                explicit_api_key
                or (os.environ.get("GEMINI_API_KEY") or "").strip()
                or (os.environ.get("GOOGLE_API_KEY") or "").strip()
                or None
            )
            if resolved_key is None:
                raise ValueError(
                    "API key required when vertexai=False: pass api_key or set "
                    "GEMINI_API_KEY / GOOGLE_API_KEY"
                )
            self._client = genai.Client(
                vertexai=False,
                api_key=resolved_key,
                http_options={"api_version": "v1beta"},
            )

    def evaluate_options(
        self,
        context_text: str,
        candidates: list[CandidateOption],
        has_assumptions: bool = True,
    ) -> TacticalDecision:
        if not isinstance(context_text, str) or not context_text.strip():
            raise ValueError("context_text must be a non-blank string")
        if not candidates:
            raise ValueError("candidates must be non-empty")

        seen_labels: set[str] = set()
        for cand in candidates:
            if cand.label in seen_labels:
                raise ValueError(
                    f"Duplicate candidate label in evaluate_options: {cand.label!r}"
                )
            seen_labels.add(cand.label)

        is_auction_eval = (
            "| Phase: auction" in context_text
            and all(cand.action >= BIDDING_ACTION_BASE for cand in candidates)
        )
        questions: dict[str, dict[str, Any]] = {}
        for idx, cand in enumerate(candidates):
            if is_auction_eval:
                questions[f"cand_{idx}"] = {
                    "type": "score",
                    "instructions": (
                        f"How good is the bridge auction call '{cand.label}' given the current hand, "
                        "live auction (including forcing bids and partner's calls), partnership "
                        "bidding system, and the Active Strategy's explicitly recommended call? "
                        "Score the recommended call in Active Strategy highest (score 4) when consistent with "
                        "the live auction (including 4NT Ace/keycard ask responses per the active "
                        "bidding system, 6-level slam completions after keycard checks, cuebids, and game invites)."
                    ),
                    "criteria": list(_AUCTION_SCORE_CRITERIA),
                }
            else:
                make_prob_str = (
                    f"{cand.make_prob:.2f}" if cand.make_prob is not None else "N/A"
                )
                questions[f"cand_{idx}"] = {
                    "type": "score",
                    "instructions": (
                        f"Rate tactical quality of candidate action '{cand.label}' "
                        f"(DDS baseline_ev={cand.baseline_ev:.1f}, make_prob={make_prob_str}) "
                        "for achieving the Active Strategy while avoiding blunders."
                    ),
                    "criteria": list(_DECISION_SCORE_CRITERIA),
                }

        if has_assumptions:
            questions["assumption_violated"] = {
                "type": "noul",
                "instructions": (
                    "Do the observed Board Facts (such as unexpected suit show-outs, voids, "
                    "or auction calls) directly contradict a critical assumption in the "
                    "Active Strategy?"
                ),
                "criteria": {
                    "true_description": (
                        "Observed board facts directly contradict a critical Active Strategy "
                        "assumption, requiring immediate strategic replanning."
                    ),
                    "false_description": (
                        "Observed board facts remain consistent with the Active Strategy "
                        "assumptions."
                    ),
                },
            }

        resp = self._client.decisions.create(
            model=self.model,
            input=context_text,
            questions=questions,
        )
        answers = resp.get("answers") if isinstance(resp, Mapping) else getattr(resp, "answers", None)
        if not isinstance(answers, Mapping) or not answers:
            prompt_feedback = (
                resp.get("prompt_feedback")
                if isinstance(resp, Mapping)
                else getattr(resp, "prompt_feedback", None)
            )
            if prompt_feedback is not None:
                raw_reason = (
                    prompt_feedback.get("block_reason")
                    if isinstance(prompt_feedback, Mapping)
                    else getattr(prompt_feedback, "block_reason", None)
                )
                raw_msg = (
                    prompt_feedback.get("block_reason_message")
                    if isinstance(prompt_feedback, Mapping)
                    else getattr(prompt_feedback, "block_reason_message", None)
                )
                reason_str = raw_reason.strip() if isinstance(raw_reason, str) else ""
                msg_str = raw_msg.strip() if isinstance(raw_msg, str) else ""
                if reason_str or msg_str:
                    details = (
                        f"{reason_str}: {msg_str}"
                        if reason_str and msg_str
                        else (reason_str or msg_str)
                    )
                    raise ValueError(f"Gemini Decisions API blocked request: {details}")
            raise ValueError("Empty answers from Gemini Decisions API")

        option_scores: dict[str, float] = {}
        option_confidences: dict[str, float] = {}
        for idx, cand in enumerate(candidates):
            q_id = f"cand_{idx}"
            ans = answers.get(q_id)
            if ans is None:
                raise ValueError(
                    f"Missing decision answer for candidate {cand.label} ({q_id})"
                )
            raw_score = (
                ans.get("score") if isinstance(ans, Mapping) else getattr(ans, "score", None)
            )
            if not _is_finite_number(raw_score):
                raise ValueError(
                    f"Invalid score for candidate {cand.label} ({q_id}): {raw_score!r}"
                )
            norm_score = min(1.0, max(0.0, float(raw_score) / 4.0))
            option_scores[cand.label] = norm_score

            raw_conf = (
                ans.get("confidence")
                if isinstance(ans, Mapping)
                else getattr(ans, "confidence", None)
            )
            if _is_finite_number(raw_conf):
                option_confidences[cand.label] = float(raw_conf)

        violated = False
        violation_reason = ""
        noul_prob_val: float | None = None
        noul_conf_val: float | None = None
        if has_assumptions:
            v_ans = answers.get("assumption_violated")
            if v_ans is None:
                raise ValueError("Missing decision answer for assumption_violated")
            raw_noul = (
                v_ans.get("noul")
                if isinstance(v_ans, Mapping)
                else getattr(v_ans, "noul", None)
            )
            if not _is_finite_number(raw_noul) or not (0.0 <= float(raw_noul) <= 1.0):
                raise ValueError(
                    f"Invalid noul probability for assumption_violated: {raw_noul!r}"
                )
            noul_prob_val = float(raw_noul)
            raw_v_conf = (
                v_ans.get("confidence")
                if isinstance(v_ans, Mapping)
                else getattr(v_ans, "confidence", None)
            )
            if _is_finite_number(raw_v_conf):
                noul_conf_val = float(raw_v_conf)

            violated = noul_prob_val >= self.violation_threshold
            if violated:
                violation_reason = (
                    "Decisions API flagged assumption contradiction "
                    f"(p={noul_prob_val:.2f} >= {self.violation_threshold:.2f})"
                )

        best_label, best_score = max(option_scores.items(), key=lambda kv: kv[1])
        best_conf = option_confidences.get(best_label)
        top_part = (
            f"Top candidate {best_label}={best_score:.2f} (conf={best_conf:.2f})"
            if best_conf is not None
            else f"Top candidate {best_label}={best_score:.2f}"
        )
        if noul_prob_val is not None:
            viol_part = (
                f"p_violation={noul_prob_val:.2f} (conf={noul_conf_val:.2f})"
                if noul_conf_val is not None
                else f"p_violation={noul_prob_val:.2f}"
            )
            rationale = f"Decisions API ({self.model}): {top_part}; {viol_part}."
        else:
            rationale = f"Decisions API ({self.model}): {top_part}."

        GLOBAL_USAGE_TRACKER.record_l2()
        return TacticalDecision(
            assumption_violated=violated,
            violation_reason=violation_reason,
            option_scores=option_scores,
            rationale=rationale,
        )

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        if schema is not TacticalDecision:
            raise ValueError(
                "GeminiDecisionsClient only supports closed-set TacticalDecision evaluation, "
                "not open-ended generation"
            )

        parsed_candidates: list[CandidateOption] = []
        for match in _CANDIDATE_LINE_RE.finditer(user_prompt):
            label = match.group("label").strip()
            ev = float(match.group("ev"))
            mp_raw = match.group("mp")
            mp = None if mp_raw == "N/A" else min(1.0, max(0.0, float(mp_raw)))
            parsed_candidates.append(
                CandidateOption(
                    action=0,
                    label=label,
                    baseline_ev=ev,
                    make_prob=mp,
                )
            )

        if not parsed_candidates:
            raise ValueError("No candidate options found in user_prompt")

        has_assumptions = _NO_ASSUMPTIONS_LINE_RE.search(user_prompt) is None
        combined_context = (
            f"{system_prompt.strip()}\n\n{user_prompt.strip()}"
            if system_prompt.strip()
            else user_prompt.strip()
        )
        decision = self.evaluate_options(
            context_text=combined_context,
            candidates=parsed_candidates,
            has_assumptions=has_assumptions,
        )
        return cast(T, decision)

