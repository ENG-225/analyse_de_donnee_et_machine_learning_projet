"""Fournisseur Ollama : modèles locaux, aucune donnée ne quitte la machine."""
from modules.llm.llm_service import BaseProvider, LLMConfig, LLMError, ProviderStatus, http_json


class OllamaProvider(BaseProvider):
    name = "ollama"
    requires_key = False

    def check(self, config: LLMConfig, api_key=None) -> ProviderStatus:
        base = config.base_url.rstrip("/")
        try:
            data = http_json(f"{base}/api/tags", timeout=min(config.timeout, 10))
        except LLMError as exc:
            return ProviderStatus("ollama", False, f"Ollama indisponible : {exc}")

        models = [m.get("name", "") for m in data.get("models", [])]
        if config.model in models or f"{config.model}:latest" in models:
            return ProviderStatus("ollama", True, "Ollama est connecté et le modèle est disponible.", models)
        return ProviderStatus(
            "ollama", False,
            f"Ollama répond, mais le modèle « {config.model} » n'est pas installé. "
            f"Exécutez dans un terminal : ollama pull {config.model}",
            models,
        )

    def chat(self, messages, config: LLMConfig, api_key=None) -> str:
        body = {
            "model": config.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": config.temperature, "num_predict": config.max_tokens},
        }
        data = http_json(f"{config.base_url.rstrip('/')}/api/chat", body, timeout=config.timeout)
        try:
            return data["message"]["content"]
        except (KeyError, TypeError):
            raise LLMError("Réponse Ollama inattendue.") from None