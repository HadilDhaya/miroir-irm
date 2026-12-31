"""MIROIR - calculs : lecture d'un examen, mesures, prédictions, Grad-CAM."""
import io
import json
import re
import zipfile
from functools import lru_cache
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from scipy.ndimage import gaussian_filter, label

ICI = Path(__file__).parent
cfg = json.loads((ICI / 'config.json').read_text())
CLASSES, MOY, STD, TAILLE = cfg['classes'], cfg['moyenne'], cfg['ecart_type'], cfg['taille']
examen = joblib.load(ICI / 'modele_examen.joblib')
HAUT = 115          # lignes du haut (coeur, thorax) non utilisées par le modèle

BASE = ['intensité maximale', 'prise de contraste maximale', 'évolution tardive du contraste',
        'taille de la plus grande zone claire', 'surface totale claire', 'surface qui prend le contraste',
        'volume du sein', 'intensité moyenne du sein', 'prise de contraste relative']
NOMS = BASE + BASE     # 9 mesures sur les coupes les plus marquées, puis 9 moyennes


# ---------- Lecture et mesures ----------
def lire(octets):
    a = np.array(Image.open(io.BytesIO(octets)).convert('L')).astype('float32')
    a[-14:] = 0                                  # texte incrusté masqué
    a[-30:, :30] = 0
    a[-30:, -30:] = 0
    return a


def mesurer(images):
    """images : {(phase, coupe): image}. Renvoie les 18 mesures, la coupe la plus active et son point."""
    debut, lignes, meilleure = min(p for p, _ in images), [], (-1, None, None)
    for c in sorted(c for p, c in images if p == 5):
        if not all((p, c) in images for p in (debut, 5, 7)):
            continue
        avant, milieu, fin = [gaussian_filter(images[p, c], 2.5)[HAUT:] for p in (debut, 5, 7)]
        prise, tissu, clair = milieu - avant, milieu > 25, milieu > 110
        k = np.unravel_index(milieu.argmax(), milieu.shape)
        zones = np.bincount(label(clair)[0].ravel())[1:]
        lignes.append([milieu.max(), prise.max(), fin[k] - milieu[k], zones.max() if len(zones) else 0,
                       clair.sum(), (prise > 15).sum(), tissu.sum(),
                       milieu[tissu].mean() if tissu.any() else 0, prise.max() / (avant.max() + 20)])
        if prise.max() > meilleure[0]:
            y, x = np.unravel_index(prise.argmax(), prise.shape)
            meilleure = (prise.max(), c, (y + HAUT, x))
    if not lignes:
        raise ValueError('Il faut la première phase, W5 et W7 pour au moins une coupe de chaque sein.')
    lignes = np.array(lignes)
    m = np.concatenate([np.percentile(lignes, 90, axis=0), lignes.mean(0)])
    return np.sign(m) * np.log1p(np.abs(m)), debut, meilleure[1], meilleure[2]


def poids(modele, x):
    """Contribution de chaque mesure à la décision (régression logistique)."""
    echelle, regression = modele[0], modele[-1]
    return regression.coef_[0] * echelle.transform([x])[0]


@lru_cache(maxsize=8)
def analyser_examen(chemin):
    """Analyse un .zip contenant 1 ou 2 seins (fichiers nommés sein_Wphase_coupe.jpg)."""
    seins = {}
    with zipfile.ZipFile(chemin) as z:
        for nom in z.namelist():
            r = re.fullmatch(r'(.+)_W(\d+)_(\d+)', Path(nom).stem)
            if r and nom.lower().endswith('.jpg'):
                seins.setdefault(r[1], {})[int(r[2]), int(r[3])] = lire(z.read(nom))
    if len(seins) not in (1, 2):
        raise ValueError('Le .zip doit contenir 1 ou 2 seins de la même patiente.')

    noms = sorted(seins)
    mes = {n: mesurer(seins[n]) for n in noms}
    resultat = {}
    for n in noms:
        m, debut, coupe, point = mes[n]
        autre = [mes[k][0] for k in noms if k != n]
        d = m - autre[0] if autre else np.zeros_like(m)
        score = (examen['suspect_mesures'].predict_proba([m])[0, 1]
                 + examen['suspect_difference'].predict_proba([d])[0, 1]) / 2
        # courbe : intensité moyenne autour du point le plus actif, à chaque phase
        y, x = point
        phases = sorted(p for p, c in seins[n] if c == coupe)
        zone = [seins[n][p, coupe][max(0, y - 5):y + 6, max(0, x - 5):x + 6].mean() for p in phases]
        resultat[n] = {'images': seins[n], 'debut': debut, 'coupe': coupe, 'point': point,
                       'phases': phases, 'courbe': [v - zone[0] for v in zone],
                       'score': float(score), 'suspect': bool(score >= examen['seuil']),
                       'acr': examen['acr'].predict_proba([d])[0],
                       'poids_mesures': poids(examen['suspect_mesures'], m),
                       'poids_difference': poids(examen['suspect_difference'], d) if autre else None}
    return resultat


def vue(sein, coupe, phase, montrer_prise):
    """Image d'un sein, avec ou sans la prise de contraste en surimpression."""
    dispo_c = sorted({c for _, c in sein['images']})
    coupe = min(dispo_c, key=lambda c: abs(c - coupe))
    dispo_p = sorted(p for p, c in sein['images'] if c == coupe)
    phase = min(dispo_p, key=lambda p: abs(p - phase))
    image = sein['images'][phase, coupe]
    rgb = np.stack([image / 255] * 3, -1)
    if montrer_prise and (sein['debut'], coupe) in sein['images']:
        prise = gaussian_filter(image - sein['images'][sein['debut'], coupe], 2)
        prise[:HAUT] = 0
        force = np.clip((prise - 12) / 40, 0, 1)[..., None] * 0.8
        rgb = rgb * (1 - force) + np.array([1.0, 0.62, 0.2]) * force
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).resize((image.shape[1] * 2, image.shape[0] * 2))


# ---------- Image seule : Deep Learning ----------
class Reseau(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = timm.create_model('efficientnet_b0', pretrained=False, num_classes=0)
        self.tete = nn.Sequential(nn.Dropout(0.4), nn.Linear(self.base.num_features, 4))


reseau = Reseau()
reseau.load_state_dict(torch.load(ICI / 'modele_final.pt', map_location='cpu'))
reseau.eval()


def preparer(img):
    """Même prétraitement que pendant l'entraînement."""
    img = img.convert('L')
    if img.height != 311:
        img = img.resize((round(img.width * 311 / img.height), 311))
    a = np.array(img)
    a[-14:, :] = 0
    a[-30:, :30] = 0
    a[-30:, -30:] = 0
    h, l = a.shape
    c = max(h, l)
    carre = np.zeros((c, c), dtype=np.uint8)
    carre[(c - h) // 2:(c - h) // 2 + h, (c - l) // 2:(c - l) // 2 + l] = a
    return np.array(Image.fromarray(carre).resize((TAILLE, TAILLE), Image.BILINEAR))


def analyser_image(img):
    """Scores des 4 classes et Grad-CAM pour une image."""
    a = preparer(img)
    x = ((torch.tensor(a / 255, dtype=torch.float32) - MOY) / STD)[None, None].repeat(1, 3, 1, 1)
    with torch.no_grad():
        carte = reseau.base.forward_features(x)
    carte = carte.detach().requires_grad_(True)
    sortie = reseau.tete(reseau.base.forward_head(carte))
    sortie.max().backward()
    proba = torch.softmax(sortie, 1)[0].detach().numpy()
    cam = torch.relu((carte.grad.mean((2, 3), keepdim=True) * carte).sum(1, keepdim=True)).detach()
    cam = nn.functional.interpolate(cam, size=(TAILLE, TAILLE), mode='bilinear')[0, 0]
    cam = (cam / (cam.max() + 1e-8)).numpy()
    fusion = 0.6 * np.stack([a / 255] * 3, -1) + 0.4 * matplotlib.colormaps['jet'](cam)[..., :3]
    scores = {c: float(p) for c, p in zip(CLASSES, proba)}
    return scores, Image.fromarray((fusion * 255).astype(np.uint8)).resize((448, 448))
