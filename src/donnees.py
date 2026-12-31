"""Préparation des données : découpage par patiente, vérification des fuites, prétraitement.

Utilisation : python src/donnees.py --data dataset2
"""
import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

CLASSES = ['ACR2', 'ACR3', 'ACR4', 'ACR5']
TAILLE, SEED = 224, 42


def lire_nom(f):
    """ACR4_36_W4_7.jpg -> classe, patiente, phase, coupe."""
    classe, num, _, phase, coupe = re.fullmatch(r'(ACR\d)_(\d+)([dg]?)_W(\d+)_(\d+)', f.stem).groups()
    if num == '72':                 # 72 = deuxième sein de la patiente 7
        num = '7'
    return {'fichier': f'{f.parent.name}/{f.name}', 'classe': classe, 'patient': int(num),
            'sein': '_'.join(f.stem.split('_')[:2]), 'phase': int(phase), 'coupe': int(coupe)}


def decouper(data, essais=20000):
    """Découpage 60/20/20 par patiente : on garde le plus équilibré parmi plusieurs essais."""
    df = pd.DataFrame([lire_nom(f) for f in sorted(Path(data).rglob('*.jpg'))])
    seins = (df.drop_duplicates('sein').groupby(['patient', 'classe']).size().unstack(fill_value=0)[CLASSES])
    images = df.groupby(['patient', 'classe']).size().unstack(fill_value=0)[CLASSES]
    parts, n = {'train': 0.6, 'val': 0.2, 'test': 0.2}, round(0.2 * len(seins))
    rng, meilleur, meilleur_score = np.random.default_rng(SEED), None, np.inf
    for _ in range(essais):
        ordre = rng.permutation(seins.index)
        essai = {'test': ordre[:n], 'val': ordre[n:2 * n], 'train': ordre[2 * n:]}
        score = 0
        for nom, p in parts.items():
            score += ((seins.loc[essai[nom]].sum() / seins.sum() - p) ** 2).sum()
            score += ((images.loc[essai[nom]].sum() / images.sum() - p) ** 2).sum()
        if score < meilleur_score:
            meilleur, meilleur_score = essai, score
    df['split'] = df.patient.map({p: nom for nom, ps in meilleur.items() for p in ps})
    return df


def verifier(df, data):
    """Arrête le programme si une patiente ou une image est dans deux ensembles."""
    assert (df.groupby('patient').split.nunique() == 1).all(), 'Fuite : patiente dans deux ensembles'
    empreintes = [hashlib.md5(np.array(Image.open(Path(data) / f)).tobytes()).hexdigest() for f in df.fichier]
    assert not pd.Series(empreintes).duplicated().any(), 'Images identiques'
    print('Aucune fuite entre patientes, aucune image identique')


def preparer(img):
    """Texte masqué, image rendue carrée sans déformation, 224 x 224."""
    a = np.array(img.convert('L'))
    a[-14:, :] = 0
    a[-30:, :30] = 0
    a[-30:, -30:] = 0
    h, l = a.shape
    carre = np.zeros((h, h), dtype=np.uint8)
    debut = (h - l) // 2
    carre[:, debut:debut + l] = a
    return np.array(Image.fromarray(carre).resize((TAILLE, TAILLE), Image.BILINEAR))


class IRM(Dataset):
    """Images à 1 canal, ou à 3 canaux : première phase, image, prise de contraste."""

    def __init__(self, base, split, transform, trois=False):
        self.b, self.transform, self.trois = base, transform, trois
        self.idx = np.where(base.df.split == split)[0]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        k = self.idx[i]
        image = self.b.trois_canaux(k) if self.trois else self.b.X[k]
        return self.transform(image), int(self.b.y[k])


class Base:
    """Charge les images en mémoire et fournit les DataLoaders."""

    def __init__(self, data, split_csv, batch=64, workers=2):
        self.df = pd.read_csv(split_csv)
        self.X = np.stack([preparer(Image.open(Path(data) / f)) for f in self.df.fichier])
        self.y = self.df.classe.map(CLASSES.index).values
        noires = self.X.reshape(len(self.X), -1).mean(1) < 2        # presque noires : retirées de train
        garder = ~(noires & (self.df.split == 'train').values)
        self.X, self.y, self.df = self.X[garder], self.y[garder], self.df[garder].reset_index(drop=True)

        df = self.df
        cle = list(zip(df.sein, df.coupe, df.phase))
        position, phase1 = {c: i for i, c in enumerate(cle)}, df.groupby('sein').phase.min()
        self.premier = np.array([position.get((s, c, phase1[s]), i) for i, (s, c, _) in enumerate(cle)])

        # statistiques calculées sur train uniquement
        train = (df.split == 'train').values
        self.moy, self.std = self.X[train].mean() / 255, self.X[train].std() / 255
        ech = torch.stack([self.trois_canaux(k) for k in np.where(train)[0][::10]]).float() / 255
        m3, s3 = ech.mean((0, 2, 3)).tolist(), ech.std((0, 2, 3)).tolist()
        nb = np.bincount(self.y[train])
        self.poids = torch.tensor(nb.sum() / (4 * nb), dtype=torch.float32)

        augmentation = [T.RandomHorizontalFlip(), T.RandomAffine(10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
                        T.ColorJitter(brightness=0.2, contrast=0.2)]
        fin1 = [T.ToTensor(), T.Normalize([self.moy], [self.std])]
        fin3 = [T.ConvertImageDtype(torch.float32), T.Normalize(m3, s3)]
        self.tf = {(False, True): T.Compose([T.ToPILImage()] + augmentation + fin1),
                   (False, False): T.Compose([T.ToPILImage()] + fin1),
                   (True, True): T.Compose(augmentation + fin3), (True, False): T.Compose(fin3)}
        self.batch, self.workers = batch, workers

    def trois_canaux(self, k):
        avant, image = self.X[self.premier[k]], self.X[k]
        diff = np.clip((image.astype(int) - avant.astype(int)) * 3, 0, 255).astype(np.uint8)
        return torch.from_numpy(np.stack([avant, image, diff]))

    def loader(self, split, trois=False):
        train = split == 'train'
        return DataLoader(IRM(self, split, self.tf[trois, train], trois), batch_size=self.batch,
                          shuffle=train, num_workers=self.workers)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='dataset2')
    p.add_argument('--sortie', default='resultats')
    a = p.parse_args()
    df = decouper(a.data)
    verifier(df, a.data)
    Path(a.sortie).mkdir(exist_ok=True)
    df.to_csv(Path(a.sortie) / 'split.csv', index=False)
    print(len(df), 'images |', df.sein.nunique(), 'seins |', df.patient.nunique(), 'patientes')
    print(df.groupby('split').patient.nunique().to_string())
    print(df.groupby(['split', 'classe']).size().unstack().to_string())
