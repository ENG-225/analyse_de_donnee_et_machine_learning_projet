"""Historique de conversation : bornes de taille, validation des questions, retours utilisateur."""
from __future__ import annotations

from dataclasses import dataclass, field

MAX_QUESTION_CHARS = 1000
MAX_HISTORY_MESSAGES = 12
MAX_STORED_MESSAGES = 60
FEEDBACK_VALUES = ("positif", "négatif")


def validate_question(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Saisissez une question.")
    if len(cleaned) > MAX_QUESTION_CHARS:
        raise ValueError(f"La question dépasse {MAX_QUESTION_CHARS} caractères. Raccourcissez-la.")
    return cleaned


@dataclass
class Message:
    role: str
    content: str
    category: str | None = None
    sources: list[dict] = field(default_factory=list)
    tool: str | None = None
    feedback: str | None = None
    comment: str = ""


class Conversation:
    def __init__(self):
        self.messages: list[Message] = []

    def add(self, role: str, content: str, **meta) -> int:
        if role not in ("user", "assistant"):
            raise ValueError("Rôle de message inconnu.")
        self.messages.append(Message(role=role, content=content, **meta))
        if len(self.messages) > MAX_STORED_MESSAGES:
            self.messages = self.messages[-MAX_STORED_MESSAGES:]
        return len(self.messages) - 1

    def recent(self) -> list[dict]:
        """Derniers messages transmis au modèle (rôle et contenu uniquement)."""
        history = [{"role": m.role, "content": m.content} for m in self.messages]
        return history[-MAX_HISTORY_MESSAGES:]

    def set_feedback(self, index: int, value: str, comment: str = "") -> None:
        if value not in FEEDBACK_VALUES:
            raise ValueError("Retour inconnu.")
        if not 0 <= index < len(self.messages) or self.messages[index].role != "assistant":
            raise ValueError("Seule une réponse de l'assistant peut être évaluée.")
        self.messages[index].feedback = value
        self.messages[index].comment = (comment or "")[:500]

    def clear(self) -> None:
        self.messages = []