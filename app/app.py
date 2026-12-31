"""MIROIR - interface Gradio."""
import json

import gradio as gr
from matplotlib.figure import Figure

import moteur as mo

NOM, SLOGAN = 'MIROIR', "Chaque sein est la référence de l'autre."
COULEURS = ['#7FB7D6', '#F2A24B']                # sein A, sein B
FOND, PANNEAU, TEXTE, DOUX = '#12161C', '#1B212A', '#EEF1F4', '#A3AFBD'

DEMO = {p.stem.replace('_', ' ').capitalize(): str(p) for p in
        sorted((mo.ICI / 'demo').glob('*.zip'), key=lambda p: int(p.stem.split('_')[1]))}
fichier_v = mo.ICI / 'demo' / 'verites.json'
VERITES = json.loads(fichier_v.read_text()) if fichier_v.exists() else {}

STYLE = f"""<style>
.gradio-container {{ --body-background-fill:{FOND}; --background-fill-primary:{PANNEAU}; --background-fill-secondary:{FOND};
  --block-background-fill:{PANNEAU}; --block-border-color:#2C3541; --border-color-primary:#2C3541; --input-background-fill:{FOND};
  --body-text-color:{TEXTE}; --body-text-color-subdued:{DOUX}; --block-label-text-color:{DOUX}; --block-title-text-color:{TEXTE};
  --block-label-background-fill:{PANNEAU}; --button-secondary-background-fill:#2C3541; --button-secondary-text-color:{TEXTE};
  --button-primary-background-fill:{COULEURS[1]}; --button-primary-background-fill-hover:#FFB869; --button-primary-text-color:#1A1206;
  --checkbox-label-background-fill:{FOND}; --checkbox-label-background-fill-selected:#2C3541; --checkbox-label-text-color:{TEXTE};
  --checkbox-label-text-color-selected:{TEXTE}; --checkbox-background-color:{FOND}; --checkbox-background-color-selected:{COULEURS[1]};
  --slider-color:{COULEURS[1]}; --color-accent:{COULEURS[1]}; --link-text-color:{COULEURS[0]};
  background:{FOND} !important; color:{TEXTE}; }}
button.primary {{ color:#1A1206 !important; }}
button[aria-label="Share"], button[title="Share"] {{ display:none !important; }}
.gradio-container label.float, .gradio-container .block > label {{ border-color:#2C3541 !important; }}
body, gradio-app {{ background:{FOND} !important; }}
.mi-tete {{ display:flex; align-items:baseline; gap:18px; flex-wrap:wrap; padding:6px 2px; }}
.mi-tete b {{ font-size:34px; letter-spacing:.16em; font-weight:600; color:{TEXTE}; }}
.mi-tete span {{ color:{DOUX}; font-size:16px; }}
.mi-avis {{ color:{TEXTE}; border:1px solid #7A5A2C; border-radius:6px; padding:8px 12px; font-size:14px; }}
.mi-duo {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:14px; }}
.mi-carte {{ background:{PANNEAU}; border-radius:8px; padding:16px 18px; color:{TEXTE}; }}
.mi-carte h3 {{ margin:0; font-size:15px; font-weight:600; }}
.mi-verdict {{ font-size:26px; font-weight:600; margin:4px 0 2px; }}
.mi-doux {{ color:{DOUX}; font-size:14px; }}
.mi-ligne {{ display:grid; grid-template-columns:48px 1fr 40px; gap:8px; align-items:center; font-size:14px; margin-top:6px; }}
.mi-rail {{ background:#2C3541; border-radius:3px; height:8px; }}
.mi-rail i {{ display:block; height:8px; border-radius:3px; }}
.mi-balance {{ position:relative; height:12px; border-radius:6px; background:#2C3541; margin:10px 0 6px; }}
.mi-balance i {{ position:absolute; top:-5px; width:4px; height:22px; border-radius:2px; background:{TEXTE}; }}
</style>"""


def nom_sein(n):
    return n.replace('sein', 'Sein ')


# ---------- Onglet 1 : poste de lecture ----------
def cartes(res):
    html = ''
    for (n, s), coul in zip(res.items(), COULEURS):
        barres = ''.join(f'<div class="mi-ligne"><span>{c}</span><div class="mi-rail"><i style="width:{p:.0%};'
                         f'background:{coul}"></i></div><span>{p:.0%}</span></div>' for c, p in zip(mo.CLASSES, s['acr']))
        html += (f'<div class="mi-carte"><h3 style="color:{coul}">{nom_sein(n)}</h3>'
                 f'<div class="mi-verdict">{"À vérifier" if s["suspect"] else "Non suspect"}</div>'
                 f'<div class="mi-doux">Score suspect {s["score"]:.0%}, seuil {mo.examen["seuil"]:.0%}</div>{barres}</div>')
    return f'<div class="mi-duo">{html}</div>'


def balance(res):
    if len(res) < 2:
        return ('<div class="mi-carte"><h3>Balance entre les 2 seins</h3><div class="mi-doux">Un seul sein dans cet examen : '
                'la comparaison est impossible et le résultat est moins fiable.</div></div>')
    (na, a), (nb, b) = res.items()
    ecart = b['score'] - a['score']
    if abs(ecart) < 0.10:
        phrase = 'Les deux seins ont des scores proches.'
    else:
        phrase = f'{nom_sein(nb if ecart > 0 else na)} est nettement plus suspect que l\'autre ({abs(ecart) * 100:.0f} points d\'écart).'
    return (f'<div class="mi-carte"><h3>Balance entre les 2 seins</h3><div class="mi-balance"><i style="left:{50 + 48 * ecart:.0f}%"></i></div>'
            f'<div style="display:flex;justify-content:space-between" class="mi-doux"><span>{nom_sein(na)}</span>'
            f'<span>{nom_sein(nb)}</span></div><div style="margin-top:6px">{phrase}</div></div>')


def courbes(res):
    fig = Figure(figsize=(6, 3.2), facecolor=PANNEAU, layout='constrained')
    ax = fig.subplots()
    ax.set_facecolor(PANNEAU)
    for (n, s), coul in zip(res.items(), COULEURS):
        ax.plot(s['phases'], s['courbe'], color=coul, lw=2.2, marker='o', ms=5, label=nom_sein(n))
    ax.axhline(0, color='#4A5666', lw=1)
    ax.set_xticks(range(8), [f'W{i}' for i in range(8)])
    ax.set_ylabel('Contraste gagné', color=DOUX)
    ax.tick_params(colors=DOUX)
    for cote in ax.spines.values():
        cote.set_visible(False)
    ax.set_title('Contraste au point le plus actif de chaque sein', color=TEXTE, loc='left', fontsize=11)
    ax.legend(frameon=False, labelcolor=TEXTE)
    return fig


def explication(res):
    texte = []
    for n, s in res.items():
        # on additionne les contributions d'une même mesure
        total = {}
        for p, nom in zip(s['poids_mesures'], mo.NOMS):
            total[nom] = total.get(nom, 0) + p
        if s['poids_difference'] is not None:
            for p, nom in zip(s['poids_difference'], mo.NOMS):
                cle = f"{nom}, par rapport à l'autre sein"
                total[cle] = total.get(cle, 0) + p
        tri = sorted(total, key=total.get)
        pour = [k for k in tri[::-1][:2] if total[k] > 0]
        contre = [k for k in tri[:2] if total[k] < 0]
        texte.append(f"**Pourquoi ce score, {nom_sein(n)} ?**\n"
                     + ''.join(f'\n- ▲ {k}' for k in pour) + ''.join(f'\n- ▼ {k}' for k in contre))
    return '\n\n'.join(texte) + "\n\n▲ augmente le score suspect, ▼ le diminue."


def images(res, coupe, phase, prise):
    vues = [mo.vue(s, coupe, phase, prise) for s in res.values()]
    return vues + [None] * (2 - len(vues))


def chemin(choix, fichier):
    return str(fichier) if fichier else DEMO.get(choix)


def ouvrir(choix, fichier):
    c = chemin(choix, fichier)
    if not c:
        raise gr.Error('Choisis un examen ou charge un fichier .zip.')
    try:
        res = mo.analyser_examen(c)
    except Exception as e:
        raise gr.Error(f'Examen illisible : {e}')
    coupes = sorted({k for s in res.values() for _, k in s['images']})
    active = max(res.values(), key=lambda s: s['score'])['coupe']
    a, b = images(res, active, 5, True)
    return (cartes(res), balance(res), courbes(res), explication(res), a, b,
            gr.update(minimum=coupes[0], maximum=coupes[-1], value=active), 5, True, c)


def bouger(c, coupe, phase, prise):
    return images(mo.analyser_examen(c), coupe, phase, prise) if c else (None, None)


# ---------- Onglet 2 : duel ----------
def duel_ouvrir(choix):
    c = DEMO.get(choix)
    if not c:
        raise gr.Error('Choisis une patiente.')
    res = mo.analyser_examen(c)
    coupes = sorted({k for s in res.values() for _, k in s['images']})
    milieu = coupes[len(coupes) // 2]
    a, b = images(res, milieu, 5, False)
    return (a, b, gr.update(minimum=coupes[0], maximum=coupes[-1], value=milieu), 5, None,
            gr.update(value=None, visible=len(res) == 2), '', c)


def duel_reveler(c, avis_a, avis_b, score):
    if not c:
        raise gr.Error("Ouvre d'abord un examen.")
    res = mo.analyser_examen(c)
    avis = [avis_a, avis_b][:len(res)]
    if None in avis:
        raise gr.Error('Donne ton avis pour chaque sein avant de révéler.')
    verites = VERITES[mo.Path(c).stem]
    score, html = dict(score), ''
    nouveau = c not in score['vus']
    for (n, s), av, coul in zip(res.items(), avis, COULEURS):
        vrai = verites[n] in ('ACR4', 'ACR5')
        toi, lui = (av == 'À vérifier') == vrai, s['suspect'] == vrai
        if nouveau:
            score['toi'] += toi
            score['modele'] += lui
            score['total'] += 1
        html += (f'<div class="mi-carte"><h3 style="color:{coul}">{nom_sein(n)}</h3>'
                 f'<div class="mi-verdict">{verites[n]}, {"suspect" if vrai else "non suspect"}</div>'
                 f'<div>Toi : {av}, {"juste" if toi else "faux"}</div>'
                 f'<div>MIROIR : {"À vérifier" if s["suspect"] else "Non suspect"}, {"juste" if lui else "faux"}</div></div>')
    score['vus'] = score['vus'] + [c] if nouveau else score['vus']
    html = (f'<div class="mi-duo">{html}<div class="mi-carte"><h3>Score</h3><div class="mi-verdict">Toi {score["toi"]}, '
            f'MIROIR {score["modele"]}</div><div class="mi-doux">sur {score["total"]} seins</div></div></div>')
    return html, score


def image_seule(img):
    if img is None:
        raise gr.Error("Charge d'abord une image IRM.")
    return mo.analyser_image(img)


# ---------- Interface ----------
with gr.Blocks(title=NOM) as demo:
    gr.HTML(STYLE + f'<div class="mi-tete"><b>{NOM}</b><span>{SLOGAN}</span></div>'
            '<div class="mi-avis">Prototype académique, non destiné au diagnostic médical.</div>')

    with gr.Tab('Poste de lecture'):
        courant = gr.State()
        with gr.Row():
            choix = gr.Dropdown(list(DEMO), value=None, label='Examen de démonstration', scale=2)
            fichier = gr.File(label='ou un examen .zip', file_types=['.zip'], height=130, scale=2)
            go = gr.Button("Lire l'examen", variant='primary', scale=1)
        verdicts = gr.HTML()
        with gr.Row():
            img_a = gr.Image(label='Sein A', interactive=False, height=430)
            img_b = gr.Image(label='Sein B', interactive=False, height=430)
        with gr.Row():
            coupe = gr.Slider(1, 30, step=1, value=1, label='Coupe')
            phase = gr.Slider(0, 7, step=1, value=5, label='Temps : phase W0 à W7')
            prise = gr.Checkbox(True, label='Colorer la prise de contraste')
        with gr.Row():
            with gr.Column():
                asym = gr.HTML()
                pourquoi = gr.Markdown()
            graphe = gr.Plot(show_label=False)
        go.click(ouvrir, [choix, fichier], [verdicts, asym, graphe, pourquoi, img_a, img_b, coupe, phase, prise, courant])
        for curseur in (coupe, phase, prise):
            curseur.change(bouger, [courant, coupe, phase, prise], [img_a, img_b], show_progress='hidden')

    with gr.Tab('Duel'):
        gr.Markdown("Regarde l'examen, donne ton avis, puis révèle la réponse. MIROIR se trompe aussi.")
        d_courant, d_score = gr.State(), gr.State({'toi': 0, 'modele': 0, 'total': 0, 'vus': []})
        with gr.Row():
            d_choix = gr.Dropdown(list(DEMO), value=None, label='Patiente', scale=3)
            d_go = gr.Button("Ouvrir l'examen", scale=1)
        with gr.Row():
            d_a = gr.Image(label='Sein A', interactive=False, height=400)
            d_b = gr.Image(label='Sein B', interactive=False, height=400)
        with gr.Row():
            d_coupe = gr.Slider(1, 30, step=1, value=1, label='Coupe')
            d_phase = gr.Slider(0, 7, step=1, value=5, label='Temps : phase W0 à W7')
        with gr.Row():
            avis_a = gr.Radio(['Non suspect', 'À vérifier'], label='Ton avis, sein A')
            avis_b = gr.Radio(['Non suspect', 'À vérifier'], label='Ton avis, sein B')
        d_rev = gr.Button('Révéler la réponse', variant='primary')
        d_html = gr.HTML()
        d_go.click(duel_ouvrir, d_choix, [d_a, d_b, d_coupe, d_phase, avis_a, avis_b, d_html, d_courant])
        for curseur in (d_coupe, d_phase):
            curseur.change(lambda c, k, p: bouger(c, k, p, False), [d_courant, d_coupe, d_phase], [d_a, d_b],
                           show_progress='hidden')
        d_rev.click(duel_reveler, [d_courant, avis_a, avis_b, d_score], [d_html, d_score])

    with gr.Tab('Image seule'):
        gr.Markdown(f"Réseau EfficientNet-B0. Accuracy sur des patientes jamais vues : **{mo.cfg['accuracy_test']:.1%}**. "
                    'Ses prédictions ne sont pas fiables.')
        with gr.Row():
            with gr.Column():
                entree = gr.Image(type='pil', label='Image IRM')
                b_img = gr.Button("Analyser l'image", variant='primary')
            with gr.Column():
                scores = gr.Label(num_top_classes=4, label='Scores des 4 catégories')
                cam = gr.Image(label='Grad-CAM (rouge = forte influence)')
        b_img.click(image_seule, entree, [scores, cam])

    with gr.Tab('Fiabilité'):
        gr.Markdown("""
### Ce que MIROIR sait faire
En validation croisée par patiente (35 patientes, 63 seins), le dépistage détecte **82 %** des seins suspects (ACR4-5).
Il laisse tranquilles **52 %** des seins non suspects. La catégorie exacte est juste dans environ **43 %** des cas.

### Ce qu'il ne sait pas faire
- Il rate environ 1 sein suspect sur 5 et donne beaucoup de fausses alertes.
- Sur les 13 seins de test, il détecte 3 seins suspects sur 5.
- Il distingue très mal ACR4 et ACR5.
- Avec un seul sein, il ne peut pas comparer.

### Pourquoi ces chiffres sont honnêtes
Les patientes sont séparées entre entraînement et évaluation. En mélangeant les images au hasard, un modèle très simple
atteint 100 %, uniquement parce qu'il reconnaît des patientes déjà vues.
""")

if __name__ == '__main__':
    demo.launch()
