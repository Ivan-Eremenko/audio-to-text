"""Qwen3.x thinking-mode workarounds for OpenAI-compatible servers (LM Studio)."""

# Use chat_template_kwargs={"enable_thinking": False} when the runtime supports it.
# The assistant prefill remains as a fallback for LM Studio/Qwen combinations.
_THINK_OPEN = "<" + "think" + ">"
_THINK_CLOSE = "</" + "think" + ">"
QWEN_DISABLE_THINKING_PREFILL = f"{_THINK_OPEN}{_THINK_CLOSE}\n\n"
