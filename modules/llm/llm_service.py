"""Interface commune des fournisseurs de modèles de langage.

La logique métier ne dépend jamais d'un fournisseur précis : elle passe par LLMService.
Aucun SDK n'est requis : les appels HTTP utilisent la bibliothèque standard (urllib).
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, fields

DEFAULT_TIMEOUT = 60
MAX_OUTPUT_TOKENS = 1024
MIN_TIMEOUT = 5
MAX_TIMEOUT = 300


class LLMError(Exception):
    """Erreur de l'assistant. Le message est destiné à l'utilisateur et ne contient jamais de clé API."""


@dataclass
class LLMConfig:
    provider: str = "ollama"
    model: str = "llama3.2"
    temperature: float = 0.2
    max_tokens: int = 700
    timeout: int = DEFAULT_TIMEOUT
    base_url: str = "http://localhost:11434"
    allow_external: bool = False

    def validated(self) -> "LLMConfig":
        if not 0 <= self.temperature <= 1:
            raise LLMError("La température doit être comprise entre 0 et 1.")
        if not 1 <= self.max_tokens <= MAX_OUTPUT_TOKENS:
            raise LLMError(f"La longueur maximale des réponses doit être comprise entre 1 et {MAX_OUTPUT_TOKENS}.")
        if not MIN_TIMEOUT <= self.timeout <= MAX_TIMEOUT:
            raise LLMError(f"Le délai maximal doit être compris entre {MIN_TIMEOUT} et {MAX_TIMEOUT} secondes.")
        return self


def load_config(section: dict | None) -> LLMConfig:
    """Construit la configuration à partir de la section [llm] des secrets, avec des valeurs par défaut sûres."""
    section = dict(section or {})
    defaults = LLMConfig()
    values = {f.name: section.get(f.name, getattr(defaults, f.name)) for f in fields(LLMConfig)}
    values["temperature"] = float(values["temperature"])
    values["max_tokens"] = int(values["max_tokens"])
    values["timeout"] = int(values["timeout"])
    values["allow_external"] = bool(values["allow_external"])
    return LLMConfig(**values).validated()


@dataclass
class ProviderStatus:
    provider: str
    connected: bool
    message: str
    models: list[str] = field(default_factory=list)


class BaseProvider(ABC):
    name = "base"
    requires_key = False

    @abstractmethod
    def check(self, config: LLMConfig, api_key: str | None = None) -> ProviderStatus:
        """Vérifie réellement la connexion. Ne retourne connected=True que si la vérification réussit."""

    @abstractmethod
    def chat(self, messages: list[dict], config: LLMConfig, api_key: str | None = None) -> str:
        """Envoie les messages (rôles system, user, assistant) et retourne le texte généré."""


def http_json(url: str, body: dict | None = None, headers: dict | None = None,
              timeout: int = DEFAULT_TIMEOUT) -> dict:
    """Appel HTTP JSON. Les messages d'erreur ne reprennent ni l'URL complète ni les en-têtes."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    request_headers = {"Content-Type": "application/json", **(headers or {})}
    request = urllib.request.Request(
        url, data=data, headers=request_headers,
        method="POST" if body is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise LLMError(
            f"Erreur HTTP {exc.code} du fournisseur. Vérifiez la clé API, le nom du modèle et vos quotas."
        ) from None
    except TimeoutError:
        raise LLMError("Délai d'attente dépassé. Augmentez le délai maximal ou réessayez.") from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise LLMError("Délai d'attente dépassé. Augmentez le délai maximal ou réessayez.") from None
        raise LLMError(
            "Connexion impossible. Vérifiez que le service est démarré et que l'adresse configurée est correcte."
        ) from None
    except json.JSONDecodeError:
        raise LLMError("Réponse invalide du fournisseur.") from None


class LLMService:
    """Point d'entrée unique de l'application pour parler à un modèle de langage."""

    def __init__(self, config: LLMConfig, api_keys: dict[str, str] | None = None):
        self.config = config.validated()
        self.api_keys = {k: v for k, v in (api_keys or {}).items() if v}
        self.verified = False

    def provider(self) -> BaseProvider:
        from modules.llm.providers import PROVIDERS

        if self.config.provider not in PROVIDERS:
            raise LLMError(f"Fournisseur inconnu : {self.config.provider}.")
        return PROVIDERS[self.config.provider]

    def _key(self, provider: BaseProvider) -> str | None:
        key = self.api_keys.get(provider.name)
        if provider.requires_key and not key:
            return None
        return key

    def check(self) -> ProviderStatus:
        provider = self.provider()
        key = self._key(provider)
        if provider.requires_key and not key:
            self.verified = False
            return ProviderStatus(
                provider.name, False,
                f"Aucune clé API configurée pour {provider.name}. Ajoutez-la dans .streamlit/secrets.toml "
                "(section [llm_keys]) ou dans une variable d'environnement.",
            )
        status = provider.check(self.config, key)
        self.verified = status.connected
        return status

    def send(self, messages: list[dict]) -> str:
        provider = self.provider()
        if provider.name != "ollama" and not self.config.allow_external:
            raise LLMError(
                "Envoi vers un fournisseur externe non autorisé. Cochez la confirmation dans les paramètres "
                "de l'assistant : des résumés du jeu de données seront transmis à ce fournisseur."
            )
        key = self._key(provider)
        if provider.requires_key and not key:
            raise LLMError(f"Aucune clé API configurée pour {provider.name}.")
        text = provider.chat(messages, self.config, key)
        self.verified = True
        return text