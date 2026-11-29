"""Fournisseur Anthropic (modèles Claude). Le message système est transmis dans un champ dédié."""
from modules.llm.llm_service import BaseProvider, LLMConfig, LLMError, ProviderStatus, http_json

BASE_URL = "https://api.anthropic.com/v1"
API_VERSION = "2023-06-01"


class AnthropicProvider(BaseProvider):
    name = "anthropic"
    requires_key = True

    def _headers(self, api_key):
        return {"x-api-key": api_key, "anthropic-version": API_VERSION}

    def check(self, config: LLMConfig, api_key=None) -> ProviderStatus:
        try:
            http_json(f"{BASE_URL}/models", headers=self._headers(api_key), timeout=min(config.timeout, 10))
        except LLMError as exc:
            return ProviderStatus("anthropic", False, f"Connexion Anthropic impossible : {exc}")
        return ProviderStatus("anthropic", True, "Connexion Anthropic vérifiée.")

    def chat(self, messages, config: LLMConfig, api_key=None) -> str:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        body = {
            "model": config.model,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "system": system,
            "messages": turns,
        }
        data = http_json(f"{BASE_URL}/messages", body, headers=self._headers(api_key), timeout=config.timeout)
        try:
            return "".join(block["text"] for block in data["content"] if block.get("type") == "text")
        except (KeyError, TypeError):
            raise LLMError("Réponse Anthropic inattendue.") from None