"""Assistant IA : questions sur les données, explications statistiques et aide technique.

Deux modes : avec un modèle de langage (Ollama ou fournisseur externe), ou hors-ligne
(calculs exacts et base documentaire, sans aucune connexion).
"""
from __future__ import annotations

import os

import streamlit as st

from modules.llm import prompts
from modules.llm.assistant import answer_question, answer_without_llm
from modules.llm.conversation import Conversation, validate_question
from modules.llm.llm_service import LLMConfig, LLMService, load_config
from modules.llm.providers import PROVIDERS
from utils.cache import cached_profile
from utils.state import get_working_df
from utils.ui import load_css, sidebar_info

CONV_KEY = "llm_conversation"
PENDING_KEY = "llm_pending"
STATUS_KEY = "llm_status"
OFFLINE = "aucun (mode hors-ligne)"
EXAMPLES = {
    "data": ["Combien de lignes et de colonnes contient mon jeu de données ?",
             "Quelles variables présentent le plus de valeurs manquantes ?",
             "Existe-t-il des valeurs aberrantes dans mes données ?"],
    "results": ["Quelle est la moyenne de la variable principale ?"],
    "terms": ["C'est quoi une p-value ?", "Quelle différence entre Pearson et Spearman ?",
              "Qu'est-ce que la distance de Cook ?"],
    "models": ["Quel est le meilleur modèle selon la validation ?"],
    "tools": ["À quoi sert Streamlit dans ce projet ?"],
    "learn": ["Pourquoi séparer les données d'entraînement et de test ?",
              "Comment détecter un surapprentissage ?"],
    "improve": ["Comment améliorer les performances d'un réseau de neurones ?"],
    "help": ["Pourquoi mon fichier n'est-il pas lu correctement ?"],
}


def read_secrets() -> tuple[dict, dict]:
    try:
        section = dict(st.secrets["llm"]) if "llm" in st.secrets else {}
        keys = dict(st.secrets["llm_keys"]) if "llm_keys" in st.secrets else {}
    except Exception:
        section, keys = {}, {}
    return section, keys


def read_api_keys(keys: dict) -> dict:
    """Clés lues depuis les secrets ou l'environnement. Elles ne sont jamais affichées."""
    result = {}
    for provider in ("openai", "anthropic", "gemini"):
        value = keys.get(provider) or os.environ.get(f"{provider.upper()}_API_KEY", "")
        if value:
            result[provider] = value
    return result


load_css()
sidebar_info()

st.title("🤖 Assistant IA")
st.caption(
    "Pose des questions sur tes données, les termes statistiques et les modèles. "
    "L'assistant s'appuie sur les calculs de l'application ; il ne les remplace pas."
)

section, key_section = read_secrets()
base_config = load_config(section)
provider_names = [OFFLINE] + list(PROVIDERS)
default_provider = OFFLINE

with st.expander("Configuration du mode", expanded=False):
    provider = st.selectbox(
        "Mode de réponse", provider_names,
        index=provider_names.index(default_provider), key="llm_provider",
    )
    service = None
    if provider == OFFLINE:
        st.info(
            "Mode hors-ligne : aucune connexion à un modèle de langage. Les chiffres viennent directement "
            "des calculs de l'application, et les définitions de la base documentaire. Aucune donnée ne sort de votre machine."
        )
    else:
        model = st.text_input("Modèle", value=base_config.model, key="llm_model")
        temperature = st.slider("Température", 0.0, 1.0, float(base_config.temperature), 0.05, key="llm_temp")
        max_tokens = st.slider("Longueur maximale des réponses (tokens)", 64, 1024,
                               int(base_config.max_tokens), 32, key="llm_max")
        timeout = st.slider("Délai maximal d'attente (s)", 5, 300, int(base_config.timeout), 5, key="llm_timeout")
        base_url = st.text_input("Adresse d'Ollama", value=base_config.base_url, key="llm_url")
        allow_external = st.checkbox(
            "J'autorise l'envoi de résumés du jeu de données à un fournisseur externe (non requis pour Ollama)",
            value=base_config.allow_external, key="llm_external",
        )
        if provider != "ollama" and not allow_external:
            st.warning("Fournisseur externe : cochez la case ci-dessus pour autoriser l'envoi.")
        try:
            config = LLMConfig(
                provider=provider, model=model, temperature=temperature, max_tokens=max_tokens,
                timeout=timeout, base_url=base_url, allow_external=allow_external,
            ).validated()
            service = LLMService(config, read_api_keys(key_section))
        except Exception as exc:
            st.error(str(exc))
            service = None

        if service is not None and st.button("Vérifier la connexion", key="llm_check"):
            st.session_state[STATUS_KEY] = service.check()
        status = st.session_state.get(STATUS_KEY)
        if status is None:
            st.info("Connexion non vérifiée : l'assistant ne se présente comme connecté qu'après une vérification réussie.")
        elif status.connected:
            st.success(status.message)
        else:
            st.error(status.message)

        if provider != "ollama" and not read_api_keys(key_section).get(provider):
            st.info(
                f"Procédure : ajoutez la clé dans `.streamlit/secrets.toml` (section [llm_keys], clé « {provider} ») "
                "ou dans une variable d'environnement, puis relancez l'application."
            )

category = st.radio(
    "Catégorie de question",
    list(prompts.CATEGORIES),
    format_func=prompts.CATEGORIES.get,
    horizontal=True,
    key="llm_category",
)
st.caption("Exemples cliquables :")
cols = st.columns(2)
for i, example in enumerate(EXAMPLES[category]):
    if cols[i % 2].button(example, key=f"llm_ex_{category}_{i}"):
        st.session_state[PENDING_KEY] = example

if CONV_KEY not in st.session_state:
    st.session_state[CONV_KEY] = Conversation()
conv: Conversation = st.session_state[CONV_KEY]

df = get_working_df()
types = cached_profile(df)[0] if df is not None else None
extras = {
    "gcmp_output": st.session_state.get("gcmp_output"),
    "ml_output": st.session_state.get("ml_output"),
    "dl_output": st.session_state.get("dl_output"),
}

prompt = st.chat_input("Posez votre question en français…")
question = prompt or st.session_state.pop(PENDING_KEY, None)
if question:
    try:
        clean_question = validate_question(question)
    except ValueError as exc:
        st.warning(str(exc))
    else:
        history = conv.recent()
        conv.add("user", clean_question, category=category)
        with st.spinner("Génération de la réponse…"):
            if service is None:
                result = answer_without_llm(clean_question, df=df, types=types,
                                            extras=extras, category=category)
            else:
                result = answer_question(
                    clean_question, df=df, types=types, service=service,
                    history=history, category=category, extras=extras,
                )


            if not result["used_llm"]:
                    fallback = answer_without_llm(
                        clean_question, df=df, types=types,
                        extras=extras, category=category,
                    )
                    result["text"] = (
                        "*Le modèle de langage n'est pas disponible : réponse hors-ligne.*\n\n"
                        + fallback["text"]
                    )
                    result["sources"] = fallback["sources"]
        conv.add("assistant", result["text"], category=category,
                 sources=result["sources"], tool=result["tool"])

top_bar = st.columns([3, 1])
if top_bar[1].button("Effacer la conversation", key="llm_clear"):
    conv.clear()
    st.rerun()

for i, message in enumerate(conv.messages):
    with st.chat_message(message.role):
        st.markdown(message.content)
        if message.role != "assistant":
            continue
        if message.tool:
            st.caption(f"Outil analytique utilisé : {message.tool} (calcul exact)")
        if message.sources:
            st.caption("Sources documentaires : " + " · ".join(f"{s['term']} ({s['source']})" for s in message.sources))
        c1, c2, _ = st.columns([1, 1, 4])
        if c1.button("👍", key=f"llm_pos_{i}"):
            conv.set_feedback(i, "positif")
            st.rerun()
        if c2.button("👎", key=f"llm_neg_{i}"):
            conv.set_feedback(i, "négatif")
            st.rerun()
        if message.feedback:
            st.caption(f"Retour enregistré : {message.feedback}")

st.caption(
    "Confidentialité : en mode hors-ligne, rien ne quitte votre machine. Les chiffres sont des calculs exacts, "
    "mais vérifiez les interprétations importantes."
)