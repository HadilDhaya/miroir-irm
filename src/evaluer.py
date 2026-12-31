"""Choisit le réseau sur la validation, puis évalue sur le test. Produit aussi le Grad-CAM.

Utilisation : python src/evaluer.py --data dataset2
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             cohen_kappa_score, f1_score)

from donnees import CLASSES, TAILLE, Base
from entrainer import device, predire
from modeles import CNN, FineTune, Transfer

MODELES = {'cnn_scratch': (CNN, False), 'transfer_gele': (lambda: Transfer(False), False),
           'finetune_gris': (FineTune, False), 'finetune_3canaux': (FineTune, True)}


def charger(nom, sortie):
    m = MODELES[nom][0]()
    m.load_state_dict(torch.load(sortie / f'{nom}.pt', map_location='cpu'))
    return m.to(device)


def scores(p, v, df):
    """Métriques par image, et accuracy par sein (moyenne des probabilités de ses images)."""
    s = pd.DataFrame(p, columns=CLASSES).assign(sein=df.sein.values, vrai=v).groupby(['sein', 'vrai']).mean().reset_index()
    q = p.argmax(1)
    return {'accuracy': accuracy_score(v, q), 'macro_F1': f1_score(v, q, average='macro'),
            'weighted_F1': f1_score(v, q, average='weighted'),
            'kappa_quadratique': cohen_kappa_score(v, q, weights='quadratic'),
            'accuracy_par_sein': accuracy_score(s.vrai, s[CLASSES].values.argmax(1))}


def gradcam(modele, x):
    """Probabilités et carte de chaleur de la classe prédite (réseaux Transfer et FineTune)."""
    modele.eval()
    x = x.to(device)
    x = x.repeat(1, 3, 1, 1) if x.shape[1] == 1 else x
    with torch.no_grad():
        carte = modele.base.forward_features(x)
    carte = carte.detach().requires_grad_(True)
    sortie = modele.tete(modele.base.forward_head(carte))
    sortie.max(1).values.sum().backward()
    cam = torch.relu((carte.grad.mean((2, 3), keepdim=True) * carte).sum(1, keepdim=True)).detach()
    cam = nn.functional.interpolate(cam, size=(TAILLE, TAILLE), mode='bilinear')[:, 0]
    cam = cam / (cam.amax((1, 2), keepdim=True) + 1e-8)
    return torch.softmax(sortie, 1).detach().cpu().numpy(), cam.cpu().numpy()


def figure_gradcam(base, modele, sortie):
    idx = np.where(base.df.split == 'test')[0]
    lots = [gradcam(modele, x) for x, _ in base.loader('test')]
    p, cams = (np.concatenate(z) for z in zip(*lots))
    pred, vrai = p.argmax(1), base.y[idx]
    for nom, masque in (('correctes', pred == vrai), ('erreurs', pred != vrai)):
        choix = [k[p[k].max(1).argmax()] for c in range(4) if len(k := np.where(masque & (vrai == c))[0])]
        if not choix:
            continue
        fig, ax = plt.subplots(2, len(choix), figsize=(3.2 * len(choix), 7), squeeze=False)
        for j, i in enumerate(choix):
            for a in ax[:, j]:
                a.imshow(base.X[idx[i]], cmap='gray')
                a.axis('off')
            ax[0, j].set_title(f'vrai : {CLASSES[vrai[i]]}')
            ax[1, j].imshow(cams[i], cmap='jet', alpha=0.4)
            ax[1, j].set_title(f'prédit : {CLASSES[pred[i]]} ({p[i].max():.0%})')
        fig.tight_layout(h_pad=3)
        fig.savefig(sortie / f'gradcam_{nom}.png', dpi=150)
        plt.close(fig)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--data', default='dataset2')
    a.add_argument('--sortie', default='resultats')
    a = a.parse_args()
    sortie = Path(a.sortie)
    base = Base(a.data, sortie / 'split.csv')

    val = {n: scores(*predire(charger(n, sortie), base.loader('val', t)), base.df[base.df.split == 'val'])
           for n, (_, t) in MODELES.items()}
    val = pd.DataFrame(val).T.round(3)
    final = val.macro_F1.idxmax()
    print('VALIDATION\n' + val.to_string(), '\nRéseau choisi :', final)

    res, preds = {}, {}
    for n, (_, t) in MODELES.items():
        p, v = predire(charger(n, sortie), base.loader('test', t))
        res[n], preds[n] = scores(p, v, base.df[base.df.split == 'test']), p.argmax(1)
    res['toujours_ACR3'] = scores(np.eye(4)[np.ones(len(v), int)], v, base.df[base.df.split == 'test'])
    res = pd.DataFrame(res).T.round(3)
    print('\nTEST\n' + res.to_string())
    val.to_csv(sortie / 'resultats_validation.csv')
    res.to_csv(sortie / 'resultats_test.csv')
    print('\n' + classification_report(v, preds[final], target_names=CLASSES, digits=3, zero_division=0))

    fig, ax = plt.subplots(2, 2, figsize=(11, 10))
    for x, (n, q) in zip(ax.flat, preds.items()):
        ConfusionMatrixDisplay.from_predictions(v, q, labels=range(4), display_labels=CLASSES, normalize='true',
                                                values_format='.2f', cmap='Blues', ax=x, colorbar=False)
        x.set(title=n, xlabel='Prédiction', ylabel='Vraie classe')
    fig.tight_layout()
    fig.savefig(sortie / 'matrices_confusion.png', dpi=150)
    figure_gradcam(base, charger('transfer_gele', sortie), sortie)
    print('Figures enregistrées dans', sortie)
