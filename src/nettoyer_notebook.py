"""Retire toutes les sorties d'un notebook (images médicales comprises) avant GitHub.

Utilisation : python src/nettoyer_notebook.py mon_notebook.ipynb notebooks/Projet_IRM_Classification.ipynb
"""
import json
import sys

source, sortie = sys.argv[1:3]
with open(source, encoding='utf-8') as f:
    nb = json.load(f)
for c in nb['cells']:
    c.pop('attachments', None)
    if c['cell_type'] == 'code':
        c['outputs'], c['execution_count'] = [], None
    c['metadata'] = {}
nb['metadata'].pop('widgets', None)
with open(sortie, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(len(nb['cells']), 'cellules nettoyées ->', sortie)
