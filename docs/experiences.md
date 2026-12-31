# Documentation des expériences

Toutes les évaluations séparent les patientes. Graine : 42. Batch : 64. Optimiseur : AdamW (weight decay 0,001).
Perte : entropie croisée pondérée par classe. Époque gardée : meilleur macro-F1 de validation.

## 1. Deep Learning, par image

| Expérience | Époques | Taux d'apprentissage | Val accuracy | Val macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|---|---|---|
| CNN from scratch | 15 | 0,001 | 0,303 | 0,197 | 0,155 | 0,140 |
| **Transfer learning** (EfficientNet-B0 gelé) | 8 | 0,001 | 0,291 | **0,243** | 0,188 | 0,186 |
| Fine-tuning, images grises | 8 | 0,0001 | 0,255 | 0,199 | 0,196 | 0,197 |
| Fine-tuning, 3 canaux | 8 | 0,0001 | 0,266 | 0,204 | 0,121 | 0,111 |
| *Toujours répondre ACR3* | | | | | 0,320 | 0,121 |

Le réseau retenu est choisi sur la validation (macro-F1), jamais sur le test.

## 2. Mesures de contraste, par sein

Validation croisée par patiente en 5 groupes, répétée avec plusieurs graines. 63 seins, 35 patientes.
Référence (toujours ACR3) : 39,7 %.

| Méthode | Accuracy, 4 classes | Macro-F1 | Seins suspects détectés |
|---|---|---|---|
| Mesures de contraste | 30,9 % | 0,307 | 70,4 % |
| Comparaison des 2 seins | 42,7 % | 0,376 | 62,7 % |
| + courbe de contraste et forme | 46,0 % | 0,399 | 59,0 % |
| Combinaison de 3 modèles | **50,1 %** | 0,377 | 35,7 % |

## 3. Dépistage : suspect (ACR4-5) ou non

Le seuil est choisi avec les patientes d'entraînement seulement.

| Méthode | Sensibilité | Spécificité | AUC |
|---|---|---|---|
| **Mesures + comparaison (application)** | **81,8 %** | 51,9 % | 0,708 |
| + courbe et forme | 82,2 % | 51,3 % | 0,749 |

## 4. Contrôle de la fuite de données

| Découpage, même modèle kNN | Accuracy |
|---|---|
| Images mélangées au hasard | 100,0 % (fuite) |
| Par patiente | 24,2 % |

## Limites

- 35 patientes seulement, dont 9 avec un sein ACR5. Le test ne contient que 13 seins.
- Plusieurs dizaines de variantes ont été comparées sur les mêmes patientes : les meilleurs scores sont sans doute un peu optimistes.
- Sur le test, la combinaison de 3 modèles classe 6 seins sur 13, et le dépistage de l'application détecte 3 seins suspects sur 5.
- La catégorie ACR est donnée au sein entier : certaines coupes ne montrent pas de lésion.
