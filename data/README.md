# Données

Les fichiers de données ne sont pas versionnés dans ce dépôt (plus de 300 Mo chacun).

- **Source :** Supplementary Homicide Reports (SHR), FBI / Murder Accountability Project, 1976-2024.
- **Fichier brut utilisé par le projet :** `SHR76_24a.csv`.
- **Fichier attendu par le notebook :** `SHR_nettoye.csv`, la base nettoyée (doublons supprimés, âges 999 mis à null, colonnes `Decade`, `IsUnsolved`, `IsFirearm`, `Region`, `Date`).

Placer le fichier à la racine de l'espace de travail (ou dans Colab) et adapter la variable `CHEMIN_CSV` du notebook.
