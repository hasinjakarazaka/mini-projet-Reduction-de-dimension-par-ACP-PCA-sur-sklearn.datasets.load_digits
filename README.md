# Mini-projet PCA (ACP)

**Sujet** : Mise en oeuvre pédagogique de l'ACP (PCA) sur le jeu `sklearn.datasets.load_digits`.

## Membres du groupe
- HASINA ANDRIAMALALA Miora Fitiavana
- RAZAKAMANANTSOA Voaja Hasinjaka

## Structure du dépôt
```
mini-projet-pca/
├── README.md
├── requirements.txt
├── src/
│   └── pca_digits.py
├── notebooks/
├── results/
├── report/
└── slides/
```

## Exécution
- Depuis la racine du dépôt :

```bash
python pca_digits.py --k 2
python pca_digits.py --k 3 --save_figures
```

Les figures sont sauvegardées dans `results/` si l'option `--save_figures` est activée.

## Livrables
- `report/` : rapport final (PDF)
- `slides/` : support de présentation (PDF/PPT)
- `results/` : figures et tableaux générés

## Remarques
- `requirements.txt` contient uniquement NumPy et Matplotlib (conformément aux consignes). Si vous avez besoin de `scikit-learn` en local, ajoutez `scikit-learn` manuellement.
