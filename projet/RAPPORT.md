# Rapport des premières expériences

Les résultats ci-dessous sont produits par `python main.py`. Les graines
aléatoires sont fixées dans le programme, afin de pouvoir reproduire les
expériences. Les observations décrivent les paramètres testés et ne sont pas
des lois générales sur tous les donjons.

Les graphes et comparaisons peuvent aussi être explorés dans le tableau de bord
interactif `results/dashboard.html`.

## Comparaison des générateurs

Le programme compare dix donjons de douze salles par méthode. Chaque donjon
est évalué avec 300 marches aléatoires et une limite de 500 déplacements.
Chaque graphe arborescent comporte 11 connexions et aucun cycle. Le générateur
avec boucles ajoute quatre connexions, soit quatre cycles.

| Mesure moyenne | Arborescent | Avec boucles |
| --- | ---: | ---: |
| Longueur moyenne des plus courts chemins | 2,991 | 2,374 |
| Déplacements pour atteindre le boss | 45,662 | 36,055 |
| Salles uniques visitées | 8,514 | 8,435 |
| Simulations atteignant le boss | 100 % | 99,93 % |

Dans cet échantillon, les connexions supplémentaires raccourcissent les
chemins et le temps moyen mesuré pour atteindre le boss. Le nombre de salles
uniques visitées reste proche : ajouter des passages n'augmente donc pas
automatiquement l'exploration de chaque partie. La limite de 500 pas explique
les quelques simulations sans arrivée au boss.

## SVD de la matrice d'adjacence

Sur l'exemple affiché, l'approximation de rang 3 a une erreur relative de
`0,6386` pour l'arbre et de `0,5897` pour le graphe avec boucles. Pour ce dernier,
un seuil de `0,5` conserve 12 connexions sur 15 et n'en ajoute aucune. Au seuil
`0,25`, 13 connexions originales sont conservées, mais 9 connexions inexistantes
sont également ajoutées. Au seuil `0,75`, seules 5 connexions originales sont
conservées.

Le seuil représente donc un compromis : la matrice approchée est réelle et
dense, et sa transformation en graphe binaire peut créer ou supprimer des
passages.

## Marches aléatoires et PageRank

La marche utilisée pour calculer la distribution stationnaire est rendue
paresseuse : à chaque étape, elle peut rester dans la même salle. Cela évite les
oscillations périodiques des graphes bipartis. Elle converge en 401 itérations
pour l'arbre et 249 pour le graphe avec boucles. La distribution obtenue sur
l'arbre diffère de moins de `2,1 × 10⁻¹¹` de la distribution théorique
proportionnelle au degré des salles.

PageRank est calculé par itérations avec amortissement et redistribution
uniforme du rang des salles sans sortie. Sur l'exemple avec boucles, il converge
en 85 itérations. Son score est fortement corrélé au degré (`0,9903`) et assez
corrélé aux visites observées avant l'arrivée au boss (`0,8756`). Ces mesures
concernent un seul donjon : les marches interrompues à l'arrivée au boss ne
suivent pas la même distribution que la marche stationnaire.

## Entropie et optimisation

Sur les parcours simulés de l'exemple, l'entropie des types de salles est de
`1,4105` bits pour l'arbre et `1,4619` bits pour le graphe avec boucles.
L'entropie conditionnelle vaut respectivement `1,1893` et `1,2028` bits. L'écart
est faible ; il ne suffit pas à conclure que tout graphe avec boucles est plus
diversifié.

La descente de gradient utilise JAX pour ajuster les probabilités des salles
combat, trésor et repos. Pour la fonction de coût définie dans
`mathematics/optimization.py`, le coût passe de `0,3822` à `0,3164`. Les
probabilités obtenues sont environ `0,440`, `0,280` et `0,280`. Sur dix donjons
simulés, la difficulté moyenne des salles intérieures passe de `1,55` à `1,10`,
tandis que l'entropie conditionnelle passe de `1,499` à `1,518` bits.

Cette optimisation porte sur une approximation continue de deux objectifs
(difficulté moyenne des salles intérieures et entropie des types), pas sur la
qualité complète d'un donjon ni sur son temps d'exploration.

## Conditionnement et limites

Pour l'exemple, le conditionnement de la matrice de caractéristiques vaut
`121,94` pour l'arbre et `137,43` pour le graphe avec boucles. Celui de la
matrice de transition du graphe avec boucles, calculé sur les valeurs
singulières non nulles, vaut `11,64`. Après l'ajout d'une connexion, le
conditionnement des caractéristiques passe de `137,43` à `141,69` et l'écart
L1 entre les deux PageRank vaut `0,0823`. Le conditionnement dépend du choix des
caractéristiques ; il ne suffit pas à lui seul à mesurer la qualité du donjon.

Les expériences portent sur de petits graphes et un nombre limité de graines.
Pour obtenir des conclusions plus générales, il faudra augmenter le nombre de
donjons et étudier la variabilité des résultats, notamment selon le nombre de
salles, la difficulté et la quantité de boucles.
