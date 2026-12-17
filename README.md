# Homicides aux États-Unis (1976-2024) — analyse exploratoire avec PySpark

Projet de groupe du **Master 1 BIDABI** (Université Sorbonne Paris Nord, 2025-2026), encadré par **Toufik Djebra**.

> **Problématique :** comment les homicides américains ont-ils évolué sur 48 ans, et peut-on identifier des patterns d'affaires non résolues méritant d'être investigués ?

Ce dépôt contient la **Partie 2 du projet : l'analyse exploratoire**, réalisée par Awatif Bechir Youssouf. Elle s'appuie sur la base nettoyée produite à l'étape précédente du projet (Partie 1). Les autres volets du projet (transformations avancées, optimisation, clustering des cold cases avec KMeans) figurent dans la présentation du groupe et ne sont pas détaillés ici.

## L'équipe

| Nom | Rôle dans ce dépôt |
|---|---|
| **Awatif Bechir Youssouf** | Analyse exploratoire (Partie 2) et présentation orale des résultats |
| **Nabiha Mahfooz** | Membre du groupe |
| **Nirinah Vanilla Rafidison** | Membre du groupe |
| **Fanny Halia Lattard** | Membre du groupe |

Enseignant : Toufik Djebra.

## Les données

- **Source :** Supplementary Homicide Reports (SHR), FBI / Murder Accountability Project.
- **Volume :** 910 416 homicides, de 1976 à 2024, 31 colonnes à l'origine.
- Les fichiers CSV (plus de 300 Mo) ne sont pas versionnés ici. Voir [`data/README.md`](data/README.md).

**Nettoyage effectué en amont (Partie 1) :**
- 2 651 doublons supprimés ;
- âges codés 999 (code FBI « inconnu ») remplacés par des valeurs nulles ;
- auteur manquant interprété comme une affaire non résolue, ligne conservée ;
- colonnes dérivées : `Decade`, `IsUnsolved`, `IsFirearm`, `Region`, `Date`.

## Ce que fait l'analyse exploratoire

Le notebook répond à 8 questions analytiques avec PySpark (`groupBy`, `agg`, `pivot`, fonctions de fenêtre) :

| # | Question | Outils PySpark |
|---|---|---|
| 1 | Combien d'homicides au total sur 1976-2024 ? | `count`, `filter` |
| 2 | Comment évoluent-ils chaque année ? | `groupBy("Year")`, `agg` |
| 3 | Quels États sont les plus touchés ? | `groupBy("State")`, `orderBy` |
| 4 | Quels États ont le pire taux de résolution ? | `groupBy`, taux calculé |
| 5 | Quelles sont les 10 armes les plus utilisées ? | `groupBy("Weapon")` |
| 6 | Quel est le profil des victimes (âge, sexe, origine) ? | `avg`, `countDistinct` |
| 7 | Quelles victimes sont les plus oubliées dans les affaires non résolues ? | `filter(IsUnsolved)`, `groupBy("VicRace", "VicSex")` |
| 8 | Quelle arme domine dans chaque État ? | `pivot` et `Window` + `row_number` |

Une carte choroplèthe du taux de non-résolution par État complète l'analyse.

## Principaux résultats

D'après la présentation du groupe :

| Indicateur | Valeur |
|---|---|
| Homicides analysés | 910 416 |
| Affaires résolues | 645 164 (70,86 %) |
| Affaires non résolues | 265 252 (29,14 %) |
| Victimes de sexe masculin | 705 336 (77,5 %) |
| Âge moyen des victimes | 33,2 ans |
| Victimes blanches / noires | 48,7 % / 47,8 % |

Environ 3 homicides sur 10 n'ont jamais été élucidés.

## Structure du dépôt

```
.
├── notebooks/
│   └── partie2_eda_homicides.ipynb   # analyse exploratoire (Google Colab)
├── scripts/
│   └── partie2_eda_pyspark_colab.py  # même analyse sous forme de script
├── data/
│   └── README.md                     # où trouver les données
└── README.md
```

## Reproduire l'analyse

1. Ouvrir le notebook dans Google Colab et installer PySpark : `!pip install pyspark`.
2. Téléverser le fichier `SHR_nettoye.csv` (base nettoyée) et adapter la variable `CHEMIN_CSV`.
3. Exécuter les cellules dans l'ordre.

## Outils

`Python` · `PySpark` · `pandas` · `matplotlib` · `Google Colab`
