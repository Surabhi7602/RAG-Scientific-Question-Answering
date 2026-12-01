"""OpenAI-compatible chat client with vLLM model discovery and token counting."""
import os
import time

from openai import OpenAI


class LLMClient:
    def __init__(
        self, base_url: str, model: str, temperature: float = 0.0, max_tokens: int = 256,
        seed: int = 42, timeout: float = 120.0, retries: int = 5,
    ) -> None:
        self.model, self.base_url = model, base_url
        self.temperature, self.max_tokens, self.seed = temperature, max_tokens, seed
        # EMPTY is the placeholder for a vLLM endpoint behind the private SSH tunnel.
        self._client = OpenAI(
            base_url=base_url, api_key=os.getenv("VLLM_API_KEY") or "EMPTY",
            timeout=timeout, max_retries=retries,
        )

    def check_model(self) -> int | None:
        """Check the tunnel quickly and return the advertised context limit if available."""
        models = self._client.with_options(timeout=5, max_retries=1).models.list().data
        for model in models:
            if model.id == self.model:
                return getattr(model, "max_model_len", None)
        raise ValueError(f"Expected {self.model!r}; server models: {[model.id for model in models]}")

    @staticmethod
    def _messages(prompt: str) -> list[dict]:
        return [{"role": "user", "content": prompt}]

    def count_tokens(self, prompt: str) -> int:
        """Count the tokens with Gemma's chat template and generation prefix."""
        url = self.base_url.rstrip("/").removesuffix("/v1") + "/tokenize"
        result = self._client.post(
            url, cast_to=dict, body={"model": self.model, "messages": self._messages(prompt),
                                    "add_generation_prompt": True},
        )
        return result["count"]

    def complete(self, prompt: str) -> tuple[str, float, dict]:
        """(reply text, latency in ms, token usage). The prompt is one user message: Gemma's chat
        template has no system role."""
        start = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model, messages=self._messages(prompt),
            temperature=self.temperature, max_tokens=self.max_tokens, seed=self.seed,
        )
        ms = (time.perf_counter() - start) * 1000
        usage = {"prompt_tokens": resp.usage.prompt_tokens,
                 "completion_tokens": resp.usage.completion_tokens} if resp.usage else {}
        return resp.choices[0].message.content or "", ms, usage
