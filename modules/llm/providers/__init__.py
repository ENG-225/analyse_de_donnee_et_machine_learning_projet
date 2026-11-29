"""Registre des fournisseurs. Ajouter un fournisseur : créer un fichier, puis l'enregistrer ici."""
from modules.llm.providers.anthropic_api import AnthropicProvider
from modules.llm.providers.gemini_api import GeminiProvider
from modules.llm.providers.ollama import OllamaProvider
from modules.llm.providers.openai_api import OpenAIProvider

PROVIDERS = {
    provider.name: provider
    for provider in (OllamaProvider(), OpenAIProvider(), AnthropicProvider(), GeminiProvider())
}