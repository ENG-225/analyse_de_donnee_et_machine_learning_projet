"""Fournisseur OpenAI (modèles GPT). Nécessite une clé API dans les secrets ou l'environnement."""
from modules.llm.llm_service import BaseProvider, LLMConfig, LLMError, ProviderStatus, http_json

BASE_URL = "https://api.openai.com/v1"


class OpenAIProvider(BaseProvider):
    name = "openai"
    requires_key = True

    def _headers(self, api_key):
        return {"Authorization": f"Bearer {api_key}"}

    def check(self, config: LLMConfig, api_key=None) -> ProviderStatus:
        try:
            http_json(f"{BASE_URL}/models", headers=self._headers(api_key), timeout=min(config.timeout, 10))
        except LLMError as exc:
            return ProviderStatus("openai", False, f"Connexion OpenAI impossible : {exc}")
        return ProviderStatus("openai", True, "Connexion OpenAI vérifiée.")

    def chat(self, messages, config: LLMConfig, api_key=None) -> str:
        body = {
            "model": config.model,
            "messages": messages,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        }
        data = http_json(f"{BASE_URL}/chat/completions", body, headers=self._headers(api_key), timeout=config.timeout)
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise LLMError("Réponse OpenAI inattendue.") from None