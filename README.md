# MIROIR : classification ACR des IRM mammaires

> **Prototype académique, non destiné au diagnostic médical.**

Projet semestriel 4, sujet 1 : classification automatique des images IRM mammaires par Deep Learning (ACR2, ACR3, ACR4, ACR5).
Réalisé par **Hadil Dhaya**, encadré par Dr.Ing Rihab Laajili, année universitaire 2026/2027.

## L'idée

Les réseaux de neurones entraînés sur 21 patientes mémorisent les patientes et ne dépassent pas le hasard sur de nouvelles.
MIROIR mesure donc la prise de contraste de chaque sein, puis le compare **à l'autre sein de la même patiente**.

## Résultats

| Question | Résultat | Évaluation |
|---|---|---|
| Catégorie ACR, réseau choisi sur la validation (transfer learning) | accuracy 18,8 % | test, par image |
| Catégorie ACR, combinaison de 3 modèles | accuracy 50,1 % (référence 39,7 %) | validation croisée, par sein |
| Sein suspect (ACR4-5) ou non | sensibilité 81,8 %, spécificité 51,9 % | validation croisée, par sein |

En mélangeant les images au hasard, un simple kNN atteint 100 % : c'est une fuite de données. Avec un découpage par patiente, il tombe à 24,2 %.
Le détail est dans [docs/experiences.md](docs/experiences.md).

## Organisation

```
app/        application MIROIR (interface et calculs)
src/        préparation, entraînement, évaluation, mesures
notebooks/  notebook complet, sans les sorties
docs/       documentation des expériences
```

## Installation

Python 3.11 ou plus récent.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux et macOS : source .venv/bin/activate)
pip install -r requirements.txt
```

## Lancer l'application

Il faut `modele_final.pt` et `modele_examen.joblib` dans `app/`, puis :

```bash
python app/app.py
```

L'adresse à ouvrir s'affiche dans le terminal. L'application lit un examen `.zip` contenant un ou deux seins,
avec des fichiers nommés `seinA_W5_12.jpg` (sein, phase, coupe). Les examens de démonstration sont fournis séparément.

## Refaire les expériences

La base n'est pas publiée. Placer le dossier `dataset2/` à la racine, puis lancer dans l'ordre :

```bash
python src/donnees.py       # découpage par patiente et contrôle des fuites
python src/entrainer.py     # 4 réseaux (GPU conseillé)
python src/evaluer.py       # validation, test, matrices de confusion, Grad-CAM
python src/mesures.py       # mesures de contraste et dépistage
```

Les résultats vont dans `resultats/`. `python src/entrainer.py --rapide` vérifie seulement que le code tourne.
Les réseaux peuvent donner des scores légèrement différents selon le matériel ; les mesures sont reproductibles.

## Confidentialité

Aucune image médicale n'est dans ce dépôt. Le fichier `.gitignore` bloque la base, les examens de démonstration
et les figures qui montrent des patientes.

## Ressources

- EfficientNet-B0 préentraîné sur ImageNet, bibliothèque [timm](https://github.com/huggingface/pytorch-image-models)
- PyTorch, scikit-learn, SciPy, Gradio
- Un outil d'IA générative a aidé au développement, comme l'autorise le cahier des charges.
