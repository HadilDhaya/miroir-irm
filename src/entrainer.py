"""Entraîne les 4 expériences de Deep Learning et remplit le journal.

Utilisation : python src/entrainer.py --data dataset2
"""
import argparse
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from donnees import SEED, Base
from modeles import CNN, FineTune, Transfer

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def predire(modele, dl):
    modele.eval()
    probas, vrais = [], []
    with torch.no_grad():
        for img, lab in dl:
            probas.append(torch.softmax(modele(img.to(device)), 1).cpu())
            vrais.append(lab)
    return torch.cat(probas).numpy(), torch.cat(vrais).numpy()


def entrainer(modele, nom, epoques, lr, base, sortie, trois=False, note='', max_lots=None):
    """Garde l'époque qui a le meilleur macro-F1 de validation."""
    modele, debut = modele.to(device), time.time()
    train_dl, val_dl = base.loader('train', trois), base.loader('val', trois)
    perte = nn.CrossEntropyLoss(weight=base.poids.to(device))
    opt = torch.optim.AdamW([p for p in modele.parameters() if p.requires_grad], lr=lr, weight_decay=1e-3)
    histo, meilleur, meilleure_ep = [], -1, 0
    for ep in range(1, epoques + 1):
        modele.train()
        total, bons, n = 0, 0, 0
        for i, (img, lab) in enumerate(train_dl):
            if max_lots and i >= max_lots:
                break
            img, lab = img.to(device), lab.to(device)
            opt.zero_grad()
            sorties = modele(img)
            l = perte(sorties, lab)
            l.backward()
            opt.step()
            total, bons, n = total + l.item() * len(lab), bons + (sorties.argmax(1) == lab).sum().item(), n + len(lab)
        p, v = predire(modele, val_dl)
        val_loss = nn.functional.nll_loss(torch.log(torch.tensor(p) + 1e-8), torch.tensor(v), weight=base.poids).item()
        acc, f1 = accuracy_score(v, p.argmax(1)), f1_score(v, p.argmax(1), average='macro')
        histo.append([ep, total / n, bons / n, val_loss, acc, f1])
        print(f'{nom} | époque {ep:2d} | train acc {bons / n:.3f} | val acc {acc:.3f} macro-F1 {f1:.3f}')
        if f1 > meilleur:
            meilleur, meilleure_ep = f1, ep
            torch.save(modele.state_dict(), sortie / f'{nom}.pt')

    h = pd.DataFrame(histo, columns=['epoque', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'val_f1'])
    h.to_csv(sortie / f'{nom}_historique.csv', index=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, m in zip(ax, ['loss', 'acc']):
        a.plot(h.epoque, h[f'train_{m}'], label='train')
        a.plot(h.epoque, h[f'val_{m}'], label='validation')
        a.set(title=f'{nom} : {m}', xlabel='Époque')
        a.legend()
    fig.savefig(sortie / f'{nom}_courbes.png', dpi=150)
    plt.close(fig)
    ligne = pd.DataFrame([dict(nom=nom, epoques=epoques, lr=lr, batch=base.batch, meilleure_epoque=meilleure_ep,
                               val_f1=round(meilleur, 4), minutes=round((time.time() - debut) / 60, 1), note=note)])
    journal = sortie / 'journal.csv'
    ligne.to_csv(journal, mode='a', header=not journal.exists(), index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='dataset2')
    p.add_argument('--sortie', default='resultats')
    p.add_argument('--rapide', action='store_true', help='1 époque et 2 lots, pour vérifier que le code tourne')
    a = p.parse_args()
    sortie = Path(a.sortie)
    base = Base(a.data, sortie / 'split.csv')
    ep, lots = (lambda n: 1 if a.rapide else n), (2 if a.rapide else None)

    experiences = [
        ('cnn_scratch', CNN, 15, 1e-3, False, 'CNN 4 blocs, loss pondérée, augmentation'),
        ('transfer_gele', Transfer, 8, 1e-3, False, 'EfficientNet-B0 ImageNet, base gelée'),
        ('finetune_gris', lambda: FineTune(sortie / 'transfer_gele.pt'), 8, 1e-4, False, 'fin du réseau dégelée, 1 canal'),
        ('finetune_3canaux', lambda: FineTune(sortie / 'transfer_gele.pt'), 8, 1e-4, True, 'fin du réseau dégelée, 3 canaux')]
    for nom, creer, n, lr, trois, note in experiences:
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        entrainer(creer(), nom, ep(n), lr, base, sortie, trois, note, lots)
