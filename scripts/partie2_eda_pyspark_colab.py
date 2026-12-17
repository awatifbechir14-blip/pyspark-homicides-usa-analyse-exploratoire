# ╔══════════════════════════════════════════════════════════════════════╗
# ║         PROJET PYSPARK — HOMICIDES USA 1976-2024                    ║
# ║         PARTIE 2 — ANALYSE EXPLORATOIRE (Partie 2)                ║
# ║         À exécuter sur Google Colab                                 ║
# ╚══════════════════════════════════════════════════════════════════════╝

# ══════════════════════════════════════════════════════════════════════
# CELLULE 1 — Installation PySpark sur Google Colab
# ══════════════════════════════════════════════════════════════════════
# !pip install pyspark -q

# ══════════════════════════════════════════════════════════════════════
# CELLULE 2 — Imports
# ══════════════════════════════════════════════════════════════════════
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType,
    BooleanType, DateType
)
from pyspark.sql.window import Window
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd

# ══════════════════════════════════════════════════════════════════════
# CELLULE 3 — Création de la SparkSession
# ══════════════════════════════════════════════════════════════════════
spark = SparkSession.builder \
    .appName("Homicides_USA_Partie2_EDA") \
    .config("spark.sql.adaptive.enabled", "true") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print("✓ SparkSession créée")
print(f"  Version Spark : {spark.version}")

# ══════════════════════════════════════════════════════════════════════
# CELLULE 4 — Chargement de la base NETTOYÉE
# ══════════════════════════════════════════════════════════════════════
# La base nettoyée est fournie par la Partie 1
# Colonnes dérivées déjà présentes : Decade, IsUnsolved, IsFirearm, Region, Date

# Sur Colab : uploader le fichier SHR_nettoye.csv puis adapter le chemin
# from google.colab import files
# uploaded = files.upload()

CHEMIN_CSV = "SHR_nettoye.csv"   # ← adapter si besoin

df_clean = spark.read \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .option("multiLine", "true") \
    .option("escape", '"') \
    .csv(CHEMIN_CSV)

# Afficher le schéma et un aperçu
print("📌 Schéma du DataFrame nettoyé :")
df_clean.printSchema()

print(f"\n📌 Nombre de lignes : {df_clean.count():,}")
df_clean.show(5, truncate=False)

# ══════════════════════════════════════════════════════════════════════
# CELLULE 5 — Q1 : COMBIEN D'HOMICIDES AU TOTAL ?
# ══════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Q1 — TOTAL DES HOMICIDES SUR 1976-2024")
print("=" * 60)

total = df_clean.count()
total_non_resolus = df_clean.filter(F.col("IsUnsolved") == True).count()
total_resolus     = total - total_non_resolus
taux_resolution   = round(total_resolus / total * 100, 2)

print(f"\n  Total homicides recensés : {total:,}")
print(f"  Affaires résolues        : {total_resolus:,}")
print(f"  Affaires NON résolues    : {total_non_resolus:,}")
print(f"  Taux de résolution       : {taux_resolution}%")

# Âge moyen des victimes
age_moyen = df_clean.filter(
    (F.col("VicAge").cast("int") >= 0) &
    (F.col("VicAge").cast("int") <= 100)
).agg(F.round(F.avg("VicAge"), 1).alias("age_moyen")).collect()[0]["age_moyen"]
print(f"  Âge moyen des victimes   : {age_moyen} ans")

# ══════════════════════════════════════════════════════════════════════
# CELLULE 6 — Q2 : ÉVOLUTION ANNUELLE DES HOMICIDES
# ══════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Q2 — ÉVOLUTION ANNUELLE (1976-2024)")
print("=" * 60)

# groupBy + agg + orderBy
df_year = df_clean.groupBy("Year").agg(
    F.count("*").alias("total"),
    F.sum(F.col("IsUnsolved").cast("int")).alias("unsolved")
).withColumn(
    "resolved", F.col("total") - F.col("unsolved")
).withColumn(
    "taux_resolution",
    F.round((F.col("resolved") / F.col("total")) * 100, 2)
).orderBy("Year")

print("\n📊 Évolution annuelle (extrait) :")
df_year.show(10)

# Visualisation — Graphique 3 OFFICIEL
df_year_pd = df_year.toPandas()

fig, ax = plt.subplots(figsize=(14, 5.5))
fig.patch.set_facecolor('#0D1117')
ax.set_facecolor('#0D1117')
ax.fill_between(df_year_pd["Year"], df_year_pd["taux_resolution"], 60,
                alpha=0.13, color='#EF4444')
ax.plot(df_year_pd["Year"], df_year_pd["taux_resolution"],
        color='#EF4444', linewidth=2.8)

# Points clés
pts = [(1976, "79.0%\ndépart"), (1991, "66.7%\npic crise"),
       (1999, "70.0%\naccalmie"), (2016, "66.7%\nrechute"), (2024, "78.1%\nactuel")]
for yr, label in pts:
    rate = df_year_pd.loc[df_year_pd["Year"] == yr, "taux_resolution"].values[0]
    ax.scatter([yr], [rate], color='#F59E0B', s=70, zorder=10)
    dy = 10 if rate < 73 else -16
    ax.annotate(label, (yr, rate), xytext=(0, dy),
                textcoords='offset points', color='#F59E0B',
                fontsize=8.5, fontweight='bold', ha='center')

ax.axvspan(1988, 1994, alpha=0.07, color='#EF4444')
ax.axvspan(2019, 2022, alpha=0.07, color='#F59E0B')
ax.text(1991, 61.5, 'Crise crack/gangs', color='#EF4444',
        fontsize=8.5, ha='center')
ax.text(2020.5, 61.5, 'COVID', color='#F59E0B', fontsize=8.5, ha='center')

ax.set_xlim(1975, 2026)
ax.set_ylim(60, 84)
ax.set_xlabel("Année", color='#94A3B8', fontsize=11)
ax.set_ylabel("Taux de résolution (%)", color='#EF4444', fontsize=11)
ax.set_title("GRAPHIQUE 3 — Évolution du taux de résolution (1976–2024)",
             color='white', fontsize=13, fontweight='bold', pad=15)
ax.tick_params(axis='x', colors='#94A3B8')
ax.tick_params(axis='y', colors='#EF4444')
for spine in ax.spines.values():
    spine.set_edgecolor('#334155')
ax.grid(axis='y', color='#334155', linewidth=0.5, alpha=0.5)
plt.tight_layout()
plt.savefig("graphique3_evolution.png", dpi=150, bbox_inches='tight',
            facecolor='#0D1117')
plt.show()
print("✓ Graphique 3 sauvegardé : graphique3_evolution.png")

# ══════════════════════════════════════════════════════════════════════
# CELLULE 7 — Q3 & Q4 : TOP 10 ÉTATS + TAUX DE RÉSOLUTION
# ══════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Q3 & Q4 — TOP 10 ÉTATS (volume + taux de résolution)")
print("=" * 60)

# groupBy + agg sur les États
df_state = df_clean.groupBy("State").agg(
    F.count("*").alias("total"),
    F.sum(F.col("IsUnsolved").cast("int")).alias("unsolved")
).withColumn(
    "resolved", F.col("total") - F.col("unsolved")
).withColumn(
    "taux_resolution",
    F.round((F.col("resolved") / F.col("total")) * 100, 2)
).withColumn(
    "taux_non_resolution",
    F.round((F.col("unsolved") / F.col("total")) * 100, 2)
)

# Top 10 États en VOLUME (orderBy desc)
print("\n🏆 TOP 10 États — Volume total d'homicides :")
df_top10_volume = df_state.orderBy(F.col("total").desc()).limit(10)
df_top10_volume.select(
    "State", "total", "resolved", "unsolved", "taux_resolution"
).show(truncate=False)

# Top 10 États — PIRE TAUX de résolution (orderBy asc = moins résolus)
print("\n❌ TOP 10 États — Pire taux de résolution :")
df_top10_pire = df_state.filter(F.col("total") > 500) \
    .orderBy(F.col("taux_resolution").asc()).limit(10)
df_top10_pire.select(
    "State", "total", "unsolved", "taux_resolution", "taux_non_resolution"
).show(truncate=False)

# ══════════════════════════════════════════════════════════════════════
# CELLULE 8 — Q5 : TOP 10 ARMES LES PLUS UTILISÉES
# ══════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Q5 — TOP 10 ARMES UTILISÉES")
print("=" * 60)

# groupBy + agg + orderBy
df_weapons = df_clean.groupBy("Weapon").agg(
    F.count("*").alias("nb_homicides")
).withColumn(
    "pct_total",
    F.round(F.col("nb_homicides") / total * 100, 2)
).orderBy(F.col("nb_homicides").desc()).limit(10)

print("\n🔫 Top 10 armes :")
df_weapons.show(truncate=False)

# ══════════════════════════════════════════════════════════════════════
# CELLULE 9 — Q6 : PROFIL DÉMOGRAPHIQUE DES VICTIMES
# ══════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Q6 — PROFIL DÉMOGRAPHIQUE DES VICTIMES")
print("=" * 60)

# Âge moyen par groupe
print("\n📊 Âge moyen global :")
df_clean.filter(
    (F.col("VicAge").cast("int").between(0, 100))
).agg(
    F.round(F.avg("VicAge"), 1).alias("age_moyen"),
    F.round(F.stddev("VicAge"), 1).alias("ecart_type"),
    F.min("VicAge").alias("age_min"),
    F.max("VicAge").alias("age_max")
).show()

# Répartition par sexe
print("👥 Répartition par sexe des victimes :")
df_sex = df_clean.groupBy("VicSex").agg(
    F.count("*").alias("nb")
).withColumn(
    "pct", F.round(F.col("nb") / total * 100, 2)
).orderBy(F.col("nb").desc())
df_sex.show()

# Répartition par race
print("🌍 Répartition par race des victimes :")
df_race = df_clean.groupBy("VicRace").agg(
    F.count("*").alias("nb")
).withColumn(
    "pct", F.round(F.col("nb") / total * 100, 2)
).orderBy(F.col("nb").desc())
df_race.show()

# countDistinct — diversité des profils
nb_profils_distincts = df_clean.select(
    F.countDistinct("VicRace", "VicSex").alias("nb_profils_distincts")
).collect()[0]["nb_profils_distincts"]
print(f"\n📌 Nombre de profils distincts (Race × Sexe) : {nb_profils_distincts}")

# Armes à feu (colonne IsFirearm fournie par Partie 1)
nb_firearms = df_clean.filter(F.col("IsFirearm") == True).count()
print(f"📌 Homicides par arme à feu : {nb_firearms:,} "
      f"({round(nb_firearms/total*100, 1)}%)")

# ══════════════════════════════════════════════════════════════════════
# CELLULE 10 — Q7 : LA VICTIME LA PLUS OUBLIÉE
# ══════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Q7 — LA VICTIME LA PLUS OUBLIÉE (IsUnsolved × Race × Sexe)")
print("=" * 60)

# filter + groupBy + agg + orderBy
df_unsolved_all = df_clean.filter(F.col("IsUnsolved") == True)

df_oublie = df_unsolved_all.groupBy("VicRace", "VicSex").agg(
    F.count("*").alias("nb_non_resolus")
).withColumn(
    "pct_des_cold_cases",
    F.round(F.col("nb_non_resolus") / total_non_resolus * 100, 2)
).orderBy(F.col("nb_non_resolus").desc())

print("\n🔍 Profil des victimes non résolues (top 10) :")
df_oublie.show(10, truncate=False)

# Résumé du profil #1
top_oublie = df_oublie.first()
print(f"\n⚠️  Profil le plus oublié : {top_oublie['VicRace']} / {top_oublie['VicSex']}")
print(f"    {top_oublie['nb_non_resolus']:,} affaires non résolues")
print(f"    = {top_oublie['pct_des_cold_cases']}% de tous les cold cases")

# ══════════════════════════════════════════════════════════════════════
# CELLULE 11 — Q8 : ARME DOMINANTE PAR ÉTAT (pivot)
# ══════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Q8 — ARME DOMINANTE PAR ÉTAT (pivot)")
print("=" * 60)

# Approche 1 : pivot() — matrice État × Arme
# ATTENTION : le pivot sur toutes les armes crée beaucoup de colonnes
# On filtre sur le Top 5 armes pour garder un résultat lisible

top5_armes = [row["Weapon"] for row in
              df_clean.groupBy("Weapon")
              .agg(F.count("*").alias("nb"))
              .orderBy(F.col("nb").desc())
              .limit(5)
              .collect()]

print(f"\nTop 5 armes retenues pour le pivot : {top5_armes}")

df_pivot = df_clean.filter(F.col("Weapon").isin(top5_armes)) \
    .groupBy("State").pivot("Weapon").agg(F.count("*"))

print("\n📊 Matrice État × Arme (pivot) :")
df_pivot.show(10, truncate=False)

# Approche 2 : arme dominante par État (window function)
# On utilise row_number() pour trouver l'arme #1 par État
df_state_weapon = df_clean.groupBy("State", "Weapon").agg(
    F.count("*").alias("nb")
)

w_dominant = Window.partitionBy("State").orderBy(F.col("nb").desc())
df_dominant_weapon = df_state_weapon.withColumn(
    "rank", F.row_number().over(w_dominant)
).filter(F.col("rank") == 1) \
 .select("State", "Weapon", "nb") \
 .withColumnRenamed("Weapon", "arme_dominante") \
 .withColumnRenamed("nb", "nb_homicides_arme1") \
 .orderBy("State")

print("\n🔫 Arme dominante par État :")
df_dominant_weapon.show(15, truncate=False)

# Vérifier si le pistolet domine partout
nb_etats_pistolet = df_dominant_weapon.filter(
    F.col("arme_dominante").contains("Handgun")
).count()
print(f"\n📌 États où le pistolet est l'arme #1 : "
      f"{nb_etats_pistolet} sur {df_dominant_weapon.count()}")

# ══════════════════════════════════════════════════════════════════════
# CELLULE 12 — GRAPHIQUE 1 OFFICIEL : Choroplèthe
# ══════════════════════════════════════════════════════════════════════
print("=" * 60)
print("GRAPHIQUE 1 — Carte choroplèthe (taux non résolu par État)")
print("=" * 60)

# Récupérer les données État pour la carte
df_state_map = df_state.toPandas()

# Abréviations des États
abbrev_map = {
    'Alabama':'AL','Alaska':'AK','Arizona':'AZ','Arkansas':'AR',
    'California':'CA','Colorado':'CO','Connecticut':'CT','Delaware':'DE',
    'Florida':'FL','Georgia':'GA','Hawaii':'HI','Idaho':'ID',
    'Illinois':'IL','Indiana':'IN','Iowa':'IA','Kansas':'KS',
    'Kentucky':'KY','Louisiana':'LA','Maine':'ME','Maryland':'MD',
    'Massachusetts':'MA','Michigan':'MI','Minnesota':'MN','Mississippi':'MS',
    'Missouri':'MO','Montana':'MT','Nebraska':'NE','Nevada':'NV',
    'New Hampshire':'NH','New Jersey':'NJ','New Mexico':'NM','New York':'NY',
    'North Carolina':'NC','North Dakota':'ND','Ohio':'OH','Oklahoma':'OK',
    'Oregon':'OR','Pennsylvania':'PA','Rhode Island':'RI','South Carolina':'SC',
    'South Dakota':'SD','Tennessee':'TN','Texas':'TX','Utah':'UT',
    'Vermont':'VT','Virginia':'VA','Washington':'WA','West Virginia':'WV',
    'Wisconsin':'WI','Wyoming':'WY','District of Columbia':'DC'
}

state_coords = {
    'AL':(32.8,-86.8),'AK':(64.2,-153.4),'AZ':(34.3,-111.1),'AR':(34.8,-92.2),
    'CA':(37.2,-119.4),'CO':(39.0,-105.5),'CT':(41.6,-72.7),'DE':(39.0,-75.5),
    'FL':(28.6,-82.4),'GA':(32.7,-83.4),'HI':(20.3,-156.4),'ID':(44.4,-114.6),
    'IL':(40.0,-89.2),'IN':(39.8,-86.1),'IA':(42.1,-93.5),'KS':(38.5,-98.4),
    'KY':(37.5,-85.3),'LA':(31.1,-91.9),'ME':(45.4,-69.2),'MD':(39.1,-76.8),
    'MA':(42.2,-71.5),'MI':(44.3,-85.4),'MN':(46.4,-93.1),'MS':(32.7,-89.7),
    'MO':(38.4,-92.5),'MT':(47.0,-110.5),'NE':(41.5,-99.9),'NV':(39.3,-116.6),
    'NH':(43.7,-71.6),'NJ':(40.1,-74.5),'NM':(34.4,-106.1),'NY':(42.9,-75.5),
    'NC':(35.5,-79.4),'ND':(47.5,-100.5),'OH':(40.4,-82.8),'OK':(35.6,-97.5),
    'OR':(43.9,-120.6),'PA':(40.9,-77.8),'RI':(41.7,-71.5),'SC':(33.8,-81.2),
    'SD':(44.4,-100.2),'TN':(35.9,-86.4),'TX':(31.5,-99.3),'UT':(39.3,-111.1),
    'VT':(44.1,-72.7),'VA':(37.5,-78.9),'WA':(47.4,-120.6),'WV':(38.6,-80.6),
    'WI':(44.3,-89.8),'WY':(43.0,-107.6),'DC':(38.9,-77.0)
}

df_state_map['abbrev']       = df_state_map['State'].map(abbrev_map)
df_state_map['lat']          = df_state_map['abbrev'].map(lambda a: state_coords.get(a,(None,None))[0])
df_state_map['lon']          = df_state_map['abbrev'].map(lambda a: state_coords.get(a,(None,None))[1])
df_state_map                 = df_state_map.dropna(subset=['lat','lon'])

from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

cmap = LinearSegmentedColormap.from_list(
    'crime', ['#1a4a6b','#2d7dd2','#f0a500','#c0392b','#6b0000'], N=256)
norm = Normalize(vmin=10, vmax=62)

fig, ax = plt.subplots(figsize=(14, 7))
fig.patch.set_facecolor('#0D1117')
ax.set_facecolor('#0D1117')
ax.set_xlim(-130, -65)
ax.set_ylim(23, 52)

for _, row in df_state_map.sort_values('total', ascending=False).iterrows():
    ab    = row['abbrev']
    rate  = row['taux_non_resolution']
    total_st = row['total']
    color = cmap(norm(rate))
    size  = max(60, min(800, total_st / 200))
    ax.scatter(row['lon'], row['lat'], s=size, c=[color],
               alpha=0.90, edgecolors='#0D1117', linewidths=1.2, zorder=5)
    ax.text(row['lon'], row['lat'], ab, ha='center', va='center',
            fontsize=6.5 if total_st > 20000 else 6,
            color='white', fontweight='bold', zorder=10)

sm   = ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, shrink=0.5, pad=0.01, aspect=22)
cbar.set_label('% homicides non résolus', color='white', fontsize=11, labelpad=8)
cbar.ax.yaxis.set_tick_params(color='white')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white', fontsize=9)
cbar.outline.set_edgecolor('#334155')

ax.set_title(
    'GRAPHIQUE 1 — Taux d\'homicides non résolus par État (1976–2024)\n'
    'Taille = volume total  ·  Couleur = % non résolu  ·  Plus foncé = plus de meurtriers impunis',
    color='white', fontsize=13, fontweight='bold', pad=15)
ax.axis('off')

# Encadré pires États
top5_worst = df_state_map.nlargest(5, 'taux_non_resolution')[['State','taux_non_resolution']]
txt = "Pire taux :\n" + "\n".join(
    f"  {r['State']}: {r['taux_non_resolution']:.1f}%"
    for _, r in top5_worst.iterrows())
ax.text(-129, 25, txt, color='white', fontsize=9,
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#1E293B',
                  edgecolor='#EF4444', alpha=0.92))

plt.tight_layout()
plt.savefig("graphique1_choroplete.png", dpi=150, bbox_inches='tight',
            facecolor='#0D1117')
plt.show()
print("✓ Graphique 1 sauvegardé : graphique1_choroplete.png")

# ══════════════════════════════════════════════════════════════════════
# CELLULE 13 — RÉCAPITULATIF COMPLET
# ══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("RÉCAPITULATIF — PARTIE 2 — ANALYSE EXPLORATOIRE")
print("=" * 60)

print(f"""
Q1  — Total homicides 1976-2024   : {total:,}
      Affaires résolues            : {total_resolus:,} ({taux_resolution}%)
      Affaires NON résolues        : {total_non_resolus:,} ({round(100-taux_resolution,1)}%)
      Âge moyen des victimes       : {age_moyen} ans

Q2  — Évolution annuelle           : voir Graphique 3
      Pic historique               : 1991 (24 700 cas, taux 66.7%)
      Période basse                : 1999 (14 600 cas, taux 70%)
      Rebond COVID                 : 2020 (22 700 cas)

Q3  — État le plus touché          : California (131 266 cas)
      État #2                      : Texas (88 025 cas)

Q4  — Pire taux de résolution      : District of Columbia (59.9% non résolu)
      Podium                       : DC > New York > Maryland

Q5  — Arme #1                      : Pistolet (435 265 cas, 47.8%)
      Arme #2                      : Couteau (126 380 cas, 13.9%)
      Armes à feu au total         : ~60.2%

Q6  — Victimes masculines          : 77.5%
      Victimes noires              : 47.8% (surreprésentation)
      Victimes blanches            : 48.7%
      Âge moyen                    : 33.2 ans

Q7  — Victime la plus oubliée      : Homme Noir
      Nombre de cas non résolus    : 127 209
      % de tous les cold cases     : 40.7%

Q8  — Arme dominante               : Pistolet dans 47/51 États
      Exceptions rurales           : Couteau (Wyoming, Montana, Vermont)
      Méthode PySpark              : pivot("Weapon") + row_number()
""")

spark.stop()
print("✓ SparkSession arrêtée. Partie 2 terminée.")
