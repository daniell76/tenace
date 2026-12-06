from __future__ import annotations

from typing import Any

from tenace.finetune.train_lora import (
    build_prompt_completion_pair,
    compute_eval_metrics,
    normalize_predicted_bid,
    prepare_base_model_for_bf16_lora,
    resolve_lora_target_modules,
)


class _FakeGemma4Tokenizer:
    """Minimal fake mimicking Gemma 4's `<|turn>role\\n...<turn|>\\n` chat template."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **kwargs: Any,
    ) -> str:
        assert tokenize is False
        del kwargs
        parts = ["<bos>"]
        for msg in messages:
            role = "model" if msg["role"] == "assistant" else msg["role"]
            parts.append(f"<|turn>{role}\n{msg['content']}<turn|>\n")
        if add_generation_prompt:
            parts.append("<|turn>model\n")
        return "".join(parts)


def test_build_prompt_completion_pair_matches_gemma4_template() -> None:
    tok = _FakeGemma4Tokenizer()
    messages = [
        {"role": "user", "content": "Output ONLY the single best legal bridge call.\nSYS:21gf_gib | HAND:AKQ2.AKQ2.AK2.32"},
        {"role": "assistant", "content": "2C"},
    ]
    pair = build_prompt_completion_pair(messages, tok)
    assert pair["prompt"].endswith("<|turn>model\n")
    assert pair["completion"] == "2C<turn|>\n"
    full = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    assert pair["prompt"] + pair["completion"] == full


def test_resolve_lora_target_modules_isolates_language_model_on_multimodal() -> None:
    multimodal_names = [
        "model.vision_tower.encoder.layers.0.self_attn.q_proj",
        "model.audio_tower.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.mlp.gate_proj",
    ]
    target = resolve_lora_target_modules(multimodal_names)
    assert isinstance(target, str)
    assert "language_model" in target

    text_only_names = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.down_proj",
    ]
    target_text = resolve_lora_target_modules(text_only_names)
    assert isinstance(target_text, list)
    assert "q_proj" in target_text and "down_proj" in target_text


def test_normalize_predicted_bid_and_compute_eval_metrics() -> None:
    assert normalize_predicted_bid("3NT<turn|>\n") == "3NT"
    assert normalize_predicted_bid("  1n  ") == "1NT"
    assert normalize_predicted_bid("Pass.") == "Pass"
    assert normalize_predicted_bid("X") == "Dbl"
    assert normalize_predicted_bid("XX") == "RDbl"
    assert normalize_predicted_bid("garbage text") is None

    metrics = compute_eval_metrics(
        raw_predictions=["Pass", "3NT<turn|>", "2H", "nonsense"],
        targets=["Pass", "3NT", "3H", "1S"],
    )
    assert metrics["total"] == 4
    assert metrics["exact_match"] == 0.5
    assert metrics["valid_call_rate"] == 0.75
    assert metrics["non_pass_total"] == 3
    assert round(metrics["non_pass_exact_match"], 4) == round(1 / 3, 4)


def test_prepare_base_model_for_bf16_lora_freezes_without_fp32_upcast() -> None:
    class _FakeParam:
        def __init__(self, dtype: str) -> None:
            self.dtype = dtype
            self.requires_grad = True
            self.upcast_called = False

        def to(self, *_args: Any, **_kwargs: Any) -> _FakeParam:
            self.upcast_called = True
            return self

    class _FakeModel:
        def __init__(self) -> None:
            self._params = [_FakeParam("bfloat16"), _FakeParam("uint8")]
            self.input_grads_enabled = False
            self.gc_enabled = False
            self.config = type("Cfg", (), {"use_cache": True})()

        def parameters(self) -> list[_FakeParam]:
            return self._params

        def enable_input_require_grads(self) -> None:
            self.input_grads_enabled = True

        def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
            del kwargs
            self.gc_enabled = True

    m = _FakeModel()
    prepare_base_model_for_bf16_lora(m)
    assert m.config.use_cache is False
    assert all(not p.requires_grad for p in m.parameters())
    assert all(not p.upcast_called for p in m.parameters())
    assert m.input_grads_enabled is True
    assert m.gc_enabled is True
