"""Fournisseur Google Gemini. La clé est transmise dans un en-tête, jamais dans l'URL."""
from modules.llm.llm_service import BaseProvider, LLMConfig, LLMError, ProviderStatus, http_json

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class GeminiProvider(BaseProvider):
    name = "gemini"
    requires_key = True

    def _headers(self, api_key):
        return {"x-goog-api-key": api_key}

    def check(self, config: LLMConfig, api_key=None) -> ProviderStatus:
        try:
            http_json(f"{BASE_URL}/models", headers=self._headers(api_key), timeout=min(config.timeout, 10))
        except LLMError as exc:
            return ProviderStatus("gemini", False, f"Connexion Gemini impossible : {exc}")
        return ProviderStatus("gemini", True, "Connexion Gemini vérifiée.")

    def chat(self, messages, config: LLMConfig, api_key=None) -> str:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages if m["role"] != "system"
        ]
        body = {
            "contents": contents,
            "systemInstruction": {"parts": [{"text": system}]},
            "generationConfig": {"temperature": config.temperature, "maxOutputTokens": config.max_tokens},
        }
        url = f"{BASE_URL}/models/{config.model}:generateContent"
        data = http_json(url, body, headers=self._headers(api_key), timeout=config.timeout)
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError):
            raise LLMError("Réponse Gemini inattendue.") from None