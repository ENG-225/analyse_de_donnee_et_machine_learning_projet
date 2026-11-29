"""Rapport HTML autonome : modèle Jinja2 avec échappement automatique."""
from __future__ import annotations

import base64

from jinja2 import BaseLoader, Environment
from markupsafe import Markup

TEMPLATE = """<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>{{ title }}</title>
<style>
body { font-family: Arial, sans-serif; max-width: 1000px; margin: 2rem auto; color: #1F2937; line-height: 1.5; }
h1 { color: #1F6FEB; }
h2 { border-bottom: 2px solid #E2E8F0; padding-bottom: .3rem; margin-top: 2rem; }
table { border-collapse: collapse; margin: .5rem 0 1.2rem; font-size: .9rem; }
th, td { border: 1px solid #CBD5E1; padding: .3rem .5rem; text-align: left; }
th { background: #F3F6FA; }
.meta { color: #64748B; font-size: .9rem; }
.note { background: #F3F6FA; padding: .6rem; border-left: 4px solid #1F6FEB; }
</style>
</head>
<body>
<h1>{{ title }}</h1>
<p class="meta">Jeu de données : {{ dataset_name }} · Généré le {{ generated_at }}</p>
{% for section in sections %}
<h2>{{ section.title }}</h2>
{% for p in section.paragraphs %}<p>{{ p }}</p>{% endfor %}
{% for t in section.tables %}
<p><strong>{{ t.caption }}</strong></p>
{{ t.html }}
{% endfor %}
{% endfor %}
{% if figures %}
<h2>Graphiques sélectionnés</h2>
{% for f in figures %}
<h3>{{ f.title }}</h3>
{% if f.html %}{{ f.html }}{% elif f.png_b64 %}<img alt="{{ f.title }}" src="data:image/png;base64,{{ f.png_b64 }}" style="max-width:100%">{% endif %}
{% endfor %}
{% endif %}
<p class="note">Ce rapport reprend uniquement les résultats calculés par l'application. Les conclusions
s'appuient sur les hypothèses de chaque méthode et ne démontrent pas de relation causale.</p>
</body>
</html>
"""


def render_html(report, figures: list[dict]) -> str:
    """figures : liste de dicts {title, html (str ou None), png (bytes ou None)}."""
    env = Environment(loader=BaseLoader(), autoescape=True)
    template = env.from_string(TEMPLATE)

    sections = []
    for section in report.sections:
        sections.append({
            "title": section.title,
            "paragraphs": section.paragraphs,
            "tables": [
                {"caption": t.caption, "html": Markup(t.frame.to_html(index=False, border=0, na_rep="—"))}
                for t in section.tables
            ],
        })

    fig_items = []
    for fig in figures:
        png_b64 = base64.b64encode(fig["png"]).decode("ascii") if fig.get("png") else None
        fig_items.append({
            "title": fig["title"],
            "html": Markup(fig["html"]) if fig.get("html") else None,
            "png_b64": png_b64,
        })

    return template.render(
        title=report.title,
        dataset_name=report.dataset_name,
        generated_at=report.generated_at,
        sections=sections,
        figures=fig_items,
    )