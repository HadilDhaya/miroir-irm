"""Mesures de prise de contraste, comparaison des 2 seins et modèle de dépistage (MIROIR).

Utilisation : python src/mesures.py --data dataset2
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter, label
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CLASSES = ['ACR2', 'ACR3', 'ACR4', 'ACR5']


class Examens:
    """Lit les images d'un sein et calcule ses mesures."""

    def __init__(self, data, split_csv):
        self.data, self.w = Path(data), pd.read_csv(split_csv)
        self.fichier = {(r.sein, r.phase, r.coupe): r.fichier for r in self.w.itertuples()}

    def lire(self, *cle):
        a = np.array(Image.open(self.data / self.fichier[cle])).astype('float32')
        a[-14:] = 0                                     # texte masqué
        a[-30:, :30] = 0
        a[-30:, -30:] = 0
        return gaussian_filter(a, 2.5)[115:]            # sans le haut (coeur, thorax)

    def coupes(self, sein, g, phases):
        return [c for c in sorted(g[g.phase == 5].coupe) if all((sein, p, c) in self.fichier for p in phases)]

    def contraste(self, sein, g):
        """18 mesures : 9 grandeurs, résumées par leur 90e centile et leur moyenne sur les coupes."""
        debut, lignes = g.phase.min(), []
        for c in self.coupes(sein, g, (debut, 5, 7)):
            avant, milieu, fin = [self.lire(sein, p, c) for p in (debut, 5, 7)]
            prise, tissu, clair = milieu - avant, milieu > 25, milieu > 110
            k = np.unravel_index(milieu.argmax(), milieu.shape)
            zones = np.bincount(label(clair)[0].ravel())[1:]
            lignes.append([milieu.max(), prise.max(), fin[k] - milieu[k], zones.max() if len(zones) else 0,
                           clair.sum(), (prise > 15).sum(), tissu.sum(),
                           milieu[tissu].mean() if tissu.any() else 0, prise.max() / (avant.max() + 20)])
        m = np.concatenate([np.percentile(lignes, 90, axis=0), np.mean(lignes, axis=0)])
        return np.sign(m) * np.log1p(np.abs(m))

    def courbe_et_forme(self, sein, g):
        """14 mesures sur la zone qui prend le plus le contraste : cinétique et morphologie."""
        def proche(phases, x):
            return min(phases, key=lambda q: (abs(q - x), q))
        dispo = sorted(g.phase.unique())
        p0, p1, p2 = dispo[0], proche(dispo[1:], 1), proche(dispo[1:], 2)
        utiles = {p0, p1, p2, 5, 7}
        cs = self.coupes(sein, g, utiles)
        V = {q: np.stack([self.lire(sein, q, c) for c in cs]) for q in utiles}
        prise = V[5] - V[p0]
        tissu = np.stack([binary_erosion(x, iterations=5) for x in V[5] > 20])      # sans la peau
        seuil = max(12, np.percentile(prise[tissu], 98)) if tissu.any() else 12
        zones, n = label((prise > seuil) & tissu)
        if n == 0:
            return [0] * 14
        taille = np.bincount(zones.ravel())[1:]
        grandes = np.argsort(-taille)[:5]
        R = zones == grandes[np.argmax([prise[zones == k + 1].sum() for k in grandes])] + 1
        z, y, x = np.where(R)
        coeur = np.stack([binary_erosion(r, iterations=2) for r in R])
        bord, base = R & ~coeur, V[p0][R].mean() + 10
        courbe = [V[q][R].mean() - V[p0][R].mean() for q in (p1, p2, 5, 7)]
        coupe = R[R.sum((1, 2)).argmax()]
        aire, contour = coupe.sum(), (coupe & ~binary_erosion(coupe)).sum()
        return [np.log1p(R.sum()), len(set(z)), seuil / 10, prise[R].max() / 10, prise[R].mean() / 10,
                courbe[0] / base, courbe[1] / base, courbe[2] / base, (courbe[3] - courbe[1]) / base,
                V[5][R].std() / 10, (V[5][bord].mean() - V[5][coeur].mean()) / 10 if coeur.any() else 0,
                4 * np.pi * aire / (contour ** 2 + 1), aire / ((np.ptp(y) + 1) * (np.ptp(x) + 1)),
                np.log1p((taille > 30).sum())]


def difference(M, patient):
    """Chaque sein moins l'autre sein de la même patiente (0 si un seul sein)."""
    D = np.zeros_like(M)
    for i, p in enumerate(patient):
        autre = [k for k in np.where(patient == p)[0] if k != i]
        if autre:
            D[i] = M[i] - M[autre[0]]
    return D


def regression():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=1000))


def trois_modeles():
    return [regression(), RandomForestClassifier(200, min_samples_leaf=3, class_weight='balanced', random_state=0),
            make_pipeline(StandardScaler(), SVC(C=1, class_weight='balanced', probability=True, random_state=0))]


def probas(groupes, creer, y, tr, te):
    """Moyenne des probabilités des modèles de creer() sur chaque groupe de mesures."""
    ps = [m.fit(G[tr], y[tr]).predict_proba(G[te]) for G in groupes for m in creer()]
    return np.mean(ps, axis=0)


def evaluer_acr(nom, groupes, creer, y, patient, repetitions):
    r = []
    for graine in range(repetitions):
        P = np.zeros((len(y), 4))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=graine).split(y, y, patient):
            P[te] = probas(groupes, creer, y, tr, te)
        q = P.argmax(1)
        r.append([(q == y).mean(), f1_score(y, q, average='macro'), (q[y >= 2] >= 2).mean()])
    m, e = np.mean(r, 0), np.std(r, 0)
    print(f'{nom:42s} accuracy {m[0]:.1%} ± {e[0]:.1%} | macro-F1 {m[1]:.3f} | suspects détectés {m[2]:.1%}')


def choisir_seuil(groupes, s, patient, tr, objectif=0.85):
    """Seuil de dépistage choisi avec les patientes d'entraînement seulement."""
    p = np.zeros(len(tr))
    for a, b in StratifiedGroupKFold(4, shuffle=True, random_state=0).split(tr, s[tr], patient[tr]):
        p[b] = probas(groupes, lambda: [regression()], s, tr[a], tr[b])[:, 1]
    _, sens, seuils = roc_curve(s[tr], p)
    return float(seuils[np.argmax(sens >= objectif)])


def evaluer_depistage(nom, groupes, s, patient, repetitions=50):
    r = []
    for graine in range(repetitions):
        p, d = np.zeros(len(s)), np.zeros(len(s), int)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=graine).split(s, s, patient):
            p[te] = probas(groupes, lambda: [regression()], s, tr, te)[:, 1]
            d[te] = p[te] >= choisir_seuil(groupes, s, patient, tr)
        r.append([d[s == 1].mean(), 1 - d[s == 0].mean(), roc_auc_score(s, p)])
    m = np.mean(r, 0)
    print(f'{nom:42s} sensibilité {m[0]:.1%} | spécificité {m[1]:.1%} | AUC {m[2]:.3f}')


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--data', default='dataset2')
    a.add_argument('--sortie', default='resultats')
    a = a.parse_args()
    ex = Examens(a.data, Path(a.sortie) / 'split.csv')
    seins = list(ex.w.groupby('sein'))
    M = np.array([ex.contraste(s, g) for s, g in seins])
    K = np.array([ex.courbe_et_forme(s, g) for s, g in seins], dtype=float)
    patient = np.array([g.patient.iloc[0] for _, g in seins])
    y = np.array([CLASSES.index(g.classe.iloc[0]) for _, g in seins])
    s = (y >= 2).astype(int)
    D, DK = difference(M, patient), difference(K, patient)

    print(f'Catégorie ACR, validation croisée par patiente ({len(y)} seins, référence {(y == 1).mean():.1%})')
    un = lambda: [regression()]
    evaluer_acr('Mesures de contraste', [M], un, y, patient, 50)
    evaluer_acr('Comparaison des 2 seins', [D], un, y, patient, 50)
    evaluer_acr('+ courbe et forme', [D, DK], un, y, patient, 50)
    evaluer_acr('Combinaison de 3 modèles', [D, DK], trois_modeles, y, patient, 30)
    print('\nDépistage : suspect (ACR4-5) ou non')
    evaluer_depistage('Mesures + comparaison', [M, D], s, patient)
    evaluer_depistage('+ courbe et forme', [M, D, DK], s, patient)

    # modèle de l'application, entraîné sans les patientes du test
    tr = np.array([i for i, (_, g) in enumerate(seins) if g.split.iloc[0] != 'test'])
    joblib.dump({'acr': regression().fit(D[tr], y[tr]), 'suspect_mesures': regression().fit(M[tr], s[tr]),
                 'suspect_difference': regression().fit(D[tr], s[tr]),
                 'seuil': choisir_seuil([M, D], s, patient, tr)}, Path(a.sortie) / 'modele_examen.joblib')
    print('\nModèle de dépistage enregistré dans', Path(a.sortie) / 'modele_examen.joblib')
