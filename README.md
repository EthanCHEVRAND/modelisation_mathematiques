# Modélisation mathématique

Ce dépôt contient les travaux pratiques de modélisation mathématique réalisés en
Python sous forme de notebooks Jupyter.

## Contenu

Le dossier [`tp/`](./tp/) contient les trois carnets :

- [TP1 — Matrices et décomposition en valeurs singulières](./tp/modelisation-tp1.ipynb)
- [TP2 — Marche aléatoire, PageRank et modèle de texte](./tp/modelisation-tp2.ipynb)
- [TP3 — Dérivation, descente de gradient et bifurcations](./tp/modelisation-tp3.ipynb)

Le dossier `projet/` est réservé au projet.

## Installation et utilisation

```bash
python -m pip install jupyterlab numpy matplotlib pillow scipy networkx
```

Lancez JupyterLab depuis la racine :

```bash
jupyter lab
```

Vous pouvez aussi ouvrir directement un notebook dans VS Code avec l’extension
Jupyter. Exécutez les cellules dans l’ordre avec **Maj+Entrée**.

## Ressources du cours

- [Énoncé du TP1](https://cours.gclab.fr/modelisation/tp1-matrice-svd/)
- [Énoncé du TP2](https://cours.gclab.fr/modelisation/tp2-marche-aleatoire/)
- [Énoncé du TP3](https://cours.gclab.fr/modelisation/tp3-gradient-bifurcation/)

# Projet de génération et d'analyse de donjons

Ce projet Python génère des donjons, les représente sous forme de graphes et
compare leurs propriétés mathématiques. Il avance des structures simples vers
des analyses de marche aléatoire, SVD, PageRank, entropie, optimisation et
conditionnement.

## Structure du projet

- `generation/` : salles, donjons et deux méthodes de génération.
- `mathematics/` : matrices, marches aléatoires, PageRank, SVD, entropie,
  conditionnement et optimisation.
- `visualization/` : figures statiques et tableau de bord HTML interactif.
- `experiments/` : comparaisons reproductibles entre les générateurs.
- `tests/` : tests unitaires.
- `main.py` : lance une démonstration complète et enregistre ses résultats.
- `RAPPORT.md` : interprétation des premières expériences.
- `results/` : figures et tableaux produits par le programme.

## Installation

Depuis le dossier `projet/`, créez et activez un environnement virtuel :

```bash
python -m venv .venv
```

Linux ou macOS :

```bash
source .venv/bin/activate
```

Windows PowerShell :

```powershell
.\.venv\Scripts\Activate.ps1
```

Installez les bibliothèques nécessaires :

```bash
python -m pip install -r requirements.txt
```

## Lancer le programme

```bash
python main.py
```

Le programme génère un donjon arborescent et un donjon avec des boucles,
effectue les analyses et enregistre les graphiques, fichiers CSV et le tableau
de bord HTML dans `results/`. À la fin, il propose d'ouvrir le tableau de bord :
répondez `o` ou `oui` pour l'ouvrir dans votre navigateur.

Si vous déclinez, vous pouvez toujours ouvrir `results/dashboard.html`
manuellement. Le tableau de bord est autonome et fonctionne hors ligne. Vous
pouvez choisir le type de donjon, zoomer, déplacer la carte et survoler une
salle pour voir ses détails.

Les générateurs acceptent le nombre de salles, la difficulté moyenne, la graine
aléatoire, les probabilités des types et le nombre de connexions supplémentaires.
Ils peuvent aussi recevoir un dictionnaire de nombres exacts pour certaines
salles, par exemple `{"tresor": 2, "repos": 3}`.

## Lancer les tests

```bash
python -m unittest discover -s tests -v
```

## Expériences principales

- Comparaison d'un arbre et d'un graphe avec des boucles : taille, connexions,
  cycles, chemins et déplacements simulés.
- Approximation de la matrice d'adjacence par SVD, avec mesure de l'erreur et
  des liens perdus ou ajoutés après seuillage.
- Marche aléatoire paresseuse pour calculer une distribution stationnaire, et
  simulations arrêtées à l'arrivée au boss.
- PageRank calculé par itérations et comparé au degré des salles.
- Modèle bigramme des types de salles et calcul des entropies.
- Descente de gradient avec JAX sur les probabilités continues d'apparition des
  types de salles.
- Conditionnement d'une matrice de caractéristiques et mesure de l'effet
  d'une connexion supplémentaire.

Les générateurs utilisent des graines aléatoires pour rendre les expériences
reproductibles. La matrice de transition est stochastique par lignes. La
distribution stationnaire est calculée comme un vecteur ligne multiplié par
cette matrice; la marche utilisée pour cette convergence inclut une probabilité
de rester sur place afin d'éviter les oscillations des graphes bipartis.