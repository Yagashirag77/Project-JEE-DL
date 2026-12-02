"""Construit OLV6_Notebook_Cours.ipynb : le projet complet présenté selon les étapes du cours de Deep Learning
(chargement -> exploration -> nettoyage -> préparation -> entraînement -> évaluation), pour les deux tâches.

    python scripts/build_notebook_cours.py
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 OLV6_Notebook_Cours.ipynb

Les fonctions et classes des modèles sont COPIÉES depuis les scripts (ast) : le notebook montre exactement le code exécuté.
"""
import ast
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


def extraire(fichier, noms):
    src = (ROOT / "scripts" / fichier).read_text(encoding="utf-8")
    tree = ast.parse(src)
    trouves = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    manquants = set(noms) - set(trouves)
    if manquants:
        raise RuntimeError(f"absent de {fichier} : {manquants}")
    return f"# --- copié tel quel depuis scripts/{fichier} ---\n" + "\n\n\n".join(trouves[n] for n in noms)


# =====================================================================================================================
md(r"""
# OliveSmart OLV-6 — Projet Deep Learning complet
### De la donnée brute au modèle évalué et déployé

**Objectif principal** : **détection temporelle des oliviers sains, dépérissants ou morts** à partir d'images satellite
2019 → 2020 → 2021 (CNN + LSTM, **partie 6**). Les tâches A et B sont les briques qui y mènent : détecter une disparition,
puis localiser les couronnes.

| | Tâche A — disparition d'arbres | Tâche B — détection de couronnes |
|---|---|---|
| Données | **OQDS** : images satellite WorldView-2 (Italie, 0,5 m), 3 dates | **OliveTreeCrownsDb** : photos drone (Maroc, ≈ 1,7 cm/px) |
| Question | « Cet olivier présent en 2019 a-t-il disparu en 2021 ? » | « Où sont les oliviers sur cette image ? » |
| Type | Classification binaire d'une **paire** d'images | Détection d'objets (boîtes) |
| **Objectif principal** (partie 6) | **état sain / dépérissant / mort à chaque date** : CNN + LSTM, GRU, TCN, CNN seul | |
| Modèles comparés | seuil, CUSUM, Isolation Forest, TCN, Siamese CNN, **Siamese CNN v2** | référence non apprise, **YOLO11n**, Faster R-CNN |

## Plan (étapes du cours)

| Partie | Contenu |
|---|---|
| 1 | **Chargement** des datasets et description de leur contenu |
| 2 | **Nettoyage** : contrôle qualité |
| 3 | **Préparation** : caractéristiques, patches, découpage, normalisation |
| 4 | **Entraînement** : une section par modèle, avec un entraînement réel dans le notebook |
| 5 | **Évaluation** sur le Test : métriques, intervalles de confiance, erreurs, robustesse |
| **6** | **OBJECTIF PRINCIPAL : sain / dépérissant / mort dans le temps (CNN + LSTM)** |
| 7 | Tâche B : détection de couronnes (chargement, préparation, entraînement, évaluation, démonstration) |
| 8 | Reproductibilité, conclusion et limites |

## Lien avec le cours

| Cours | Notion | Où dans le projet |
|---|---|---|
| **ML** | modèle de référence, seuil de décision, normalisation, apprentissage non supervisé | seuil d'intensité, CUSUM, **Isolation Forest**, `StandardScaler` (§4.1 à 4.3) |
| **ML** | descente de gradient, régularisation L2 | Adam et `weight_decay` (§4.4, 4.5) |
| **NN** | neurone, ReLU, sigmoïde, MLP, fonction de perte, rétropropagation, *dropout*, *learning rate* | tête MLP, BCE pondérée, `loss.backward()`, `Dropout`, `ReduceLROnPlateau` |
| **CNN** | convolution, *padding*, *pooling*, extraction de caractéristiques | encodeur du Siamese (§4.4, 4.7) et YOLO / Faster R-CNN (§7) |
| **RNN** | séquence, dépendance temporelle, **LSTM**, GRU, *many-to-many* | **CNN + LSTM** sain / dépérissant / mort (§6), TCN (§4.5) |

> Les entraînements **courts** (seuil, CUSUM, Isolation Forest, Siamese initial, TCN) sont **réellement réexécutés** dans
> ce notebook, avec la recherche d'hyperparamètres sur la Validation. Les entraînements **longs** (Siamese v2 : ≈ 1 h ;
> YOLO : ≈ 5 h) proviennent de `scripts/train_improved.py` et `scripts/couronnes_entrainement.py`. Pour ces deux modèles,
> le notebook recharge les poids, **refait l'inférence** et inclut un mini-entraînement de démonstration.
""")

code(r"""
from pathlib import Path
import json, sys, time, warnings, ast
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 40); pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 80)
plt.rcParams['figure.dpi'] = 90

ROOT = Path.cwd()
if not (ROOT / 'scripts').exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / 'scripts'))
RAW = ROOT / 'data/raw/repository'
PROC = ROOT / 'data/processed'
MODELS = ROOT / 'outputs/models'
RES = ROOT / 'outputs/results'
RUN = ROOT / 'outputs/runs/improved_v1'
EXP = RUN / 'experiments'
DC = ROOT / 'outputs/detection_couronnes'
DLF = ROOT / 'outputs/deep_learning_final'
CROWNS = next((ROOT / 'data/crownsdb').glob('*/OliveTreeCrownsDb'))
SEED = 20261106
np.random.seed(SEED)

import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(SEED); torch.set_num_threads(8)
print('Racine :', ROOT); print('torch', torch.__version__, '| GPU :', torch.cuda.is_available())
""")

# =====================================================================================================================
md(r"""
---
# PARTIE 1 — Chargement des datasets et description de leur contenu

| Dossier | Dataset | Contenu | Rôle |
|---|---|---|---|
| `data/raw/repository/` | **OQDS** | 6 rasters satellite et un shapefile de 77 086 arbres | entraînement et test de la **tâche A** |
| `data/crownsdb/` | **OliveTreeCrownsDb** | 46 photos drone et leurs découpes, avec des boîtes YOLO et VOC | entraînement et test de la **tâche B** |
| `data/neon/` | NEON Tree Crowns | polygones de couronnes, sans images | exploration |
| `data/hyperspectral/` | Olive Hyperspectral | 8 cubes de 138 bandes et un tableau de 76 arbres | exploration |
| `donnees_maroc/` | OLEA-PRED et autres | données marocaines | test externe uniquement |
""")

md("## 1.1 OQDS — les points d'arbres (shapefile)")
code(r"""
import geopandas as gpd
arbres = gpd.read_file(RAW / 'vector_data/pts_OQDS.shp')
print('Nombre de points :', len(arbres), '| colonnes :', list(arbres.columns), '| CRS :', arbres.crs)
display(arbres.head())
print(arbres['is.infect'].value_counts().rename({False: 'présent (0)', True: 'disparu (1)'}))
print(f"Prévalence brute : {100 * arbres['is.infect'].mean():.2f} %")
print('\nChamp year croisé avec l\'étiquette :')
display(pd.crosstab(arbres['year'].fillna(0).astype(int).astype(str).replace('0', 'vide'), arbres['is.infect']))
""")
md(r"""
**Contenu** : chaque ligne est **un olivier**, représenté par un point en coordonnées UTM 33N (en mètres).
- `is.infect` est l'**étiquette**. `True` signifie que l'arbre visible en 2019 a **disparu** ensuite (arraché, probablement après une infection à *Xylella fastidiosa*). L'étiquette dit « disparu », **pas** « malade ».
- `year` est une année associée à l'arbre. Elle est surtout renseignée pour les positifs, mais pas uniquement, donc on ne l'utilise **pas** comme étiquette.
- Le jeu est **très déséquilibré** : environ 3 % de positifs. Cela conditionne les choix de perte, de métrique et de seuil.
""")
code(r"""
fig, ax = plt.subplots(figsize=(9, 6))
neg = arbres[~arbres['is.infect']]; pos = arbres[arbres['is.infect']]
ax.scatter(neg.geometry.x, neg.geometry.y, s=0.2, c='tab:green', label=f'présent ({len(neg)})')
ax.scatter(pos.geometry.x, pos.geometry.y, s=2, c='red', label=f'disparu ({len(pos)})')
ax.set_aspect('equal'); ax.legend(markerscale=8); ax.set_title('Répartition spatiale des arbres OQDS'); plt.show()
""")
md("Les disparitions sont **groupées dans l'espace**, par foyers. Il faudra donc éviter les fuites spatiales lors du découpage (§3.3).")

md("## 1.2 OQDS — les images satellite (rasters GeoTIFF)")
code(r"""
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
rows = []
for f in sorted((RAW / 'raster_data').glob('*.tif')):
    with rasterio.open(f) as r:
        rows.append(dict(fichier=f.name, bandes=r.count, type=r.dtypes[0], interpretation=[c.name for c in r.colorinterp],
                         hauteur=r.height, largeur=r.width, resolution_m=r.res[0], crs=str(r.crs), taille_Mo=round(f.stat().st_size / 1e6)))
display(pd.DataFrame(rows))
""")
code(r"""
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
for j, an in enumerate((2019, 2020, 2021)):
    for i, kind in enumerate(('RGB', 'NDVI')):
        with rasterio.open(RAW / f'raster_data/{an}_WV2_{kind}.tif') as r:
            img = r.read([1, 2, 3], out_shape=(3, r.height // 40, r.width // 40), resampling=Resampling.average)
        ax[i, j].imshow(np.moveaxis(img, 0, -1)); ax[i, j].set_title(f'{kind} {an}'); ax[i, j].axis('off')
plt.suptitle('OQDS : emprise complète (sous-échantillonnée 40×). Le noir correspond à la zone masquée hors oliveraie'); plt.tight_layout(); plt.show()
""")
code(r"""
# Les fichiers "NDVI" sont-ils de vrais NDVI ? On compare les 3 premières bandes sur une fenêtre
with rasterio.open(RAW / 'raster_data/2019_WV2_NDVI.tif') as r:
    w = r.read(window=Window(r.width // 2, r.height // 2, 500, 500))
print('bandes identiques R=G=B :', np.array_equal(w[0], w[1]) and np.array_equal(w[1], w[2]), '| valeurs min/max :', w[:3].min(), w[:3].max(), '| type', w.dtype)
""")
md(r"""
Les fichiers « NDVI » sont des **rendus 8 bits** (RGBA) avec trois bandes identiques. Ce ne sont pas des NDVI physiques, qui seraient des réels entre −1 et 1. On les utilise donc comme une simple **intensité**.
""")
code(r"""
# Zoom à pleine résolution (0,5 m/px) sur 2 arbres DISPARUS et 1 arbre PRÉSENT
exemples = list(arbres[arbres['is.infect']].sample(2, random_state=3).itertuples()) + list(arbres[~arbres['is.infect']].sample(1, random_state=3).itertuples())
fig, ax = plt.subplots(3, 3, figsize=(12, 12))
for i, a_ in enumerate(exemples):
    for j, an in enumerate((2019, 2020, 2021)):
        with rasterio.open(RAW / f'raster_data/{an}_WV2_RGB.tif') as r:
            row, col = r.index(a_.geometry.x, a_.geometry.y)
            img = r.read(window=Window(col - 40, row - 40, 80, 80))
        ax[i, j].imshow(np.moveaxis(img, 0, -1)); ax[i, j].plot(40, 40, 'r+', ms=18, mew=2); ax[i, j].axis('off')
        ax[i, j].set_title(f"arbre {int(a_.fid)} — {an} — {'DISPARU' if a_._3 else 'présent'}", fontsize=9)
plt.suptitle('Fenêtres de 40 m × 40 m centrées sur l\'arbre (croix rouge)'); plt.tight_layout(); plt.show()
""")

md("## 1.3 OliveTreeCrownsDb — photos drone et boîtes englobantes")
code(r"""
audit = json.loads((DC / 'audit/resume_audit.json').read_text(encoding='utf-8'))
t = pd.DataFrame({'images avec couronnes': audit['images_avec_couronnes_par_echelle'],
                  'images sans couronne': audit['images_sans_couronne_par_echelle'],
                  'dimensions': audit['dimensions_par_echelle'], 'boîtes YOLO': audit['boites_yolo_par_echelle']}).fillna(0)
display(t)
print('Contenu du dossier :', [p.name for p in CROWNS.iterdir()])
print('Autres fichiers (Other File) :', [p.name for p in (CROWNS / 'Other File').iterdir()])
""")
code(r"""
lab = sorted((CROWNS / '6x6/Labels').glob('*.txt'))[5]
print('Label YOLO', lab.name, ':\n' + lab.read_text()[:250])
voc = sorted((CROWNS / '6x6/Labels_voc').glob('*'))[5]
print('Label VOC', voc.name, ':\n' + voc.read_text()[:600])
""")
md(r"""
**Contenu** : 46 photos d'un **seul vol** de drone DJI Phantom 4 RTK au-dessus de Meknès, en avril 2021. Chaque photo mesure 5472×3648 px, soit environ 1,66 cm par pixel.

Chaque photo existe aussi découpée en grilles 3×3, 6×6 et 9×9. Nous utilisons les **tuiles 6×6**, de 912×608 px.
- Format **YOLO** : une ligne par couronne, `classe  x_centre  y_centre  largeur  hauteur`, avec des coordonnées normalisées entre 0 et 1.
- Format **VOC** : un fichier XML qui donne les coins `xmin`, `ymin`, `xmax`, `ymax` en pixels.
- Il n'y a qu'**une seule classe**, « olivier ».
""")
code(r"""
from PIL import Image as PILImage
def boites_yolo(lab_path, W, H):
    out = []
    if lab_path.exists():
        for l in lab_path.read_text().split('\n'):
            if l.strip():
                _, cx, cy, w, h = map(float, l.split()); out.append(((cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H))
    return out

def montrer_tuile(nom, ax, boites_pred=None, dossier='6x6'):
    img = PILImage.open(CROWNS / dossier / 'Images' / nom); W, H = img.size
    ax.imshow(img)
    for (x, y, w, h) in boites_yolo(CROWNS / dossier / 'Labels' / (Path(nom).stem + '.txt'), W, H):
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec='lime', lw=2))
    for b in (boites_pred or []):
        ax.add_patch(plt.Rectangle((b['x1'], b['y1']), b['x2'] - b['x1'], b['y2'] - b['y1'], fill=False, ec='red', lw=1.5, ls='--'))
    ax.set_title(nom, fontsize=9); ax.axis('off')

noms = [p.name for p in sorted((CROWNS / '6x6/Images').glob('*.jpg'))]
fig, ax = plt.subplots(2, 3, figsize=(18, 8))
for a, n in zip(ax.flat, [noms[i] for i in (10, 150, 300, 600, 900, 1300)]):
    montrer_tuile(n, a)
plt.suptitle('Tuiles 6×6 avec annotations (vert = vérité terrain)'); plt.tight_layout(); plt.show()
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(16, 5))
montrer_tuile(sorted(p.name for p in (CROWNS / '1x1/Images').glob('*'))[0], ax[0], dossier='1x1')
ax[0].set_title('Photo entière 5472×3648 (1x1) et ses annotations')
vide = sorted((CROWNS / 'Images Without Crowns/6x6').glob('*'))[0]
ax[1].imshow(PILImage.open(vide)); ax[1].set_title('Exemple d\'image SANS couronne : ' + vide.name); ax[1].axis('off'); plt.show()
""")
code(r"""
b = pd.read_csv(DC / 'audit/boites.csv'); b6 = b[b.echelle == '6x6']
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].hist(b6.largeur_px, bins=60, alpha=.7, label='largeur'); ax[0].hist(b6.hauteur_px, bins=60, alpha=.7, label='hauteur'); ax[0].legend()
ax[0].set_title('Taille des boîtes (tuiles 6×6, en px)')
ax[1].hist(b6.largeur_px * 1.66 / 100, bins=60, color='tab:green'); ax[1].set_title('Largeur des couronnes en mètres (≈ 1,66 cm/px)')
nb = b6.groupby('stem').size(); ax[2].hist(nb, bins=30, color='tab:purple'); ax[2].set_title('Nombre de boîtes par tuile')
plt.tight_layout(); plt.show()
print(f"{len(b6)} boîtes 6×6 | {100 * b6.touche_bord.mean():.1f} % touchent un bord de tuile (couronnes coupées par le découpage)")
""")

md("## 1.4 Datasets explorés mais non retenus pour l'entraînement")
code(r"""
neon = gpd.read_file(ROOT / 'data/neon/neon_crowns_dta.gpkg')
print('NEON :', len(neon), 'couronnes |', neon.shape[1], 'colonnes'); display(neon.drop(columns='geometry').head(3))
hs = pd.read_excel(ROOT / 'data/hyperspectral/merged_hs_olive_gr_tr.xlsx')
print('\nHyperspectral (tableau) :', hs.shape, '| colonnes :', list(hs.columns[:6]), '...')
cubes = sorted((ROOT / 'data/hyperspectral').glob('*.tiff'))
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
with rasterio.open(cubes[0]) as r:
    cube = r.read().astype(float); print('Cube :', cube.shape, '(bandes, H, W)')
ax[0].imshow(cube[[60, 30, 10]].transpose(1, 2, 0) / cube[[60, 30, 10]].max()); ax[0].set_title('Cube hyperspectral (3 bandes en fausses couleurs)'); ax[0].axis('off')
for c in cubes[:4]:
    with rasterio.open(c) as r: ax[1].plot(r.read().reshape(r.count, -1).mean(1), label=c.stem)
ax[1].set_title('Signature spectrale moyenne (138 bandes)'); ax[1].set_xlabel('bande'); ax[1].legend(fontsize=7); plt.show()
""")
code(r"""
import csv
# fichier « ; » dont certains textes contiennent eux-mêmes des « ; » : on garde les 2 premières colonnes (sûres) et le rôle résumé
rows = list(csv.reader(open(DLF / 'inventaire_datasets.csv', encoding='utf-8'), delimiter=';'))
display(pd.DataFrame([r[:3] for r in rows[1:]], columns=rows[0][:3]))
""")
md(r"""
**Pourquoi un seul dataset par tâche ?**
- **NEON** : forêts américaines, **aucune image** fournie (seulement des polygones), aucun olivier.
- **Hyperspectral** : 76 arbres dont **6 positifs**, ce qui est inexploitable en Deep Learning. Un test de régression logistique en validation croisée a été fait à titre exploratoire.
- On **ne fusionne pas** les datasets : leurs tâches, leurs étiquettes, leurs échelles (facteur 30 entre satellite et drone) et leurs formats diffèrent.

## 1.5 Données marocaines (test externe, jamais utilisées pour l'entraînement)
""")
code(r"""
rows = list(csv.reader(open(ROOT / 'donnees_maroc/sources.csv', encoding='utf-8'), delimiter=';'))
display(pd.DataFrame([r[:9] for r in rows[1:]], columns=rows[0][:9]).drop(columns=['url', 'licence']))
""")
md("Ces données ne contiennent ni paire temporelle annotée ni boîtes de couronnes. Elles ne permettent donc pas d'évaluer les modèles. Elles servent à tester le **contrôle d'entrée**, qui doit refuser les images hors domaine (voir §7).")

# =====================================================================================================================
md(r"""
---
# PARTIE 2 — Tâche A (OQDS) : nettoyage des données

Script : `scripts/prepare_oqds.py`. Toutes les règles sont appliquées **avant** le découpage, pour ne pas biaiser l'évaluation :

| Règle | Raison |
|---|---|
| Supprimer les doublons de coordonnées | un même arbre compté deux fois |
| Exclure les arbres hors image ou trop près du bord | impossible d'extraire le patch complet |
| Exclure les patches majoritairement noirs | zone masquée du raster, sans information |
| Exclure les patches avec une faible couverture alpha | pixels non valides |
""")
code(r"""
prep = json.loads((RES / 'preparation_summary.json').read_text(encoding='utf-8'))
etapes = pd.DataFrame([
    ('Points bruts', prep['original_points']),
    ('Doublons supprimés', -prep['duplicate_coordinate_rows_removed']),
    ('Patch majoritairement noir', -prep['invalid_counts']['mostly_black_rgb']),
    ('Faible couverture alpha', -prep['invalid_counts']['low_alpha_coverage']),
    ('Hors image / bord', -prep['invalid_counts']['outside_or_patch_border']),
    ('= Arbres utilisables', prep['usable_points'])], columns=['étape', 'nombre'])
display(etapes)
print('Alignement des 6 rasters vérifié :', prep['alignment'])
print('Avertissement radiométrique :', prep['radiometry_warning'])
display(pd.read_csv(EXP / 'analyses/exclusions_by_class.csv'))
""")
code(r"""
# Vérification directe : les 6 rasters partagent-ils exactement la même grille ?
grilles = {}
for f in sorted((RAW / 'raster_data').glob('*.tif')):
    with rasterio.open(f) as r: grilles[f.name] = (r.transform, r.shape, str(r.crs))
print('Même transformée, même taille, même CRS pour tous :', len(set(grilles.values())) == 1)
""")
code(r"""
qc = pd.read_csv(PROC / 'oqds_qc_all.csv')
print(qc['invalid_reason'].fillna('valide').value_counts())
P19_16 = np.load(PROC / 'oqds_rgb_2019.npy', mmap_mode='r')
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].hist(qc['rgb_black_fraction_2021'], bins=50, color='k'); ax[0].set_yscale('log'); ax[0].set_title('Part de pixels noirs (patch 2021)')
ex_noir = qc[qc.invalid_reason == 'mostly_black_rgb'].index[:1]
ex_ok = qc[qc.valid].index[:1]
ax[1].imshow(np.moveaxis(P19_16[ex_noir[0]], 0, -1)); ax[1].set_title('patch EXCLU (majoritairement noir)'); ax[1].axis('off')
ax[2].imshow(np.moveaxis(P19_16[ex_ok[0]], 0, -1)); ax[2].set_title('patch conservé'); ax[2].axis('off'); plt.show()
""")
code(r"""
v = qc[qc.valid]
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
for a, col in zip(ax, ['delta_mean_2019_2021', 'relative_delta_2019_2021', 'intensity_mean_2021']):
    a.hist([v[v.target == 0][col], v[v.target == 1][col]], bins=60, density=True, label=['présent', 'disparu'], color=['tab:green', 'tab:red'])
    a.set_title(col); a.legend()
plt.tight_layout(); plt.show()
""")
md(r"""
Les deux classes **se chevauchent fortement** sur les caractéristiques d'intensité. Un seuil seul ne suffira donc pas. Il faut un modèle qui apprenne la **forme spatiale** de la couronne, autrement dit un CNN.
""")

# =====================================================================================================================
md(r"""
---
# PARTIE 3 — Tâche A : préparation des données

## 3.1 Extraction de caractéristiques numériques (pour les modèles ML et le TCN)
Pour chaque arbre et chaque année, on calcule sur une fenêtre 5×5 de l'intensité : la moyenne, l'écart-type et les percentiles 10 et 90. On y ajoute les **différences** entre années, absolues et relatives.
""")
code(r"""
df = pd.read_csv(PROC / 'oqds_features_splits.csv')
FEATS = [c for c in df.columns if c.startswith(('intensity_', 'delta_mean_', 'relative_delta_'))]
print(len(FEATS), 'caractéristiques :', FEATS)
display(df[['tree_id', 'target', 'split', 'spatial_block'] + FEATS[:6]].head())
corr = df[FEATS + ['target']].corr()['target'].drop('target').sort_values()
fig, ax = plt.subplots(figsize=(8, 6)); corr.plot.barh(ax=ax); ax.set_title('Corrélation de chaque caractéristique avec la cible'); plt.tight_layout(); plt.show()
""")

md(r"""
## 3.2 Extraction des patches d'images (pour les CNN)
Pour chaque arbre, on découpe un **patch RGB centré sur l'arbre**, à chaque date :
- 16×16 px (8 m) pour le Siamese initial ;
- **32×32 px (16 m)** pour le Siamese v2, qui voit ainsi plus de contexte.
""")
code(r"""
P19 = np.load(PROC / 'runs/improved_v1/oqds_rgb32_2019.npy', mmap_mode='r')
P21 = np.load(PROC / 'runs/improved_v1/oqds_rgb32_2021.npy', mmap_mode='r')
P21_16 = np.load(PROC / 'oqds_rgb_2021.npy', mmap_mode='r')
print('Patches 16×16 :', P19_16.shape, '| patches 32×32 :', P19.shape, P19.dtype, '-> (N, canaux, H, W)')

def montrer_paires(ids, titre, scores=None):
    fig, ax = plt.subplots(2, len(ids), figsize=(1.9 * len(ids), 4.4))
    for j, i in enumerate(ids):
        r = df.loc[i]
        for k, P in enumerate((P19, P21)):
            ax[k, j].imshow(np.moveaxis(P[int(r.patch_index)], 0, -1)); ax[k, j].axis('off')
        ax[0, j].set_title(f"y={int(r.target)}" + (f"\np={scores[j]:.2f}" if scores is not None else ''), fontsize=9)
    ax[0, 0].text(-6, 16, '2019', rotation=90, va='center'); ax[1, 0].text(-6, 16, '2021', rotation=90, va='center')
    plt.suptitle(titre); plt.show()

montrer_paires(df[df.target == 1].sample(7, random_state=1).index.tolist() + df[df.target == 0].sample(7, random_state=1).index.tolist(),
               'Paires de patches 32×32 : 7 arbres disparus (y=1), puis 7 arbres présents (y=0)')
i = df[df.target == 1].index[3]; pi = int(df.loc[i, 'patch_index'])
fig, ax = plt.subplots(1, 4, figsize=(10, 3))
for a, (img, t) in zip(ax, [(P19_16[pi], '2019 — 16×16'), (P21_16[pi], '2021 — 16×16'), (P19[pi], '2019 — 32×32'), (P21[pi], '2021 — 32×32')]):
    a.imshow(np.moveaxis(img, 0, -1)); a.set_title(t); a.axis('off')
plt.suptitle('Même arbre : un patch 16×16 voit seulement l\'arbre, un 32×32 voit aussi ses voisins'); plt.show()
""")

md(r"""
## 3.3 Découpage Train / Validation / Test **spatial**
Les arbres voisins se ressemblent (même parcelle, même éclairage) et les disparitions sont groupées. Avec un découpage aléatoire, des voisins se retrouveraient à la fois en Train et en Test. C'est une **fuite de données**, qui donne un score trop optimiste.

On découpe donc la zone en **blocs de 250 m**, et chaque bloc entier va soit en Train, soit en Validation, soit en Test (avec une graine fixe).

| Ensemble | Utilisation |
|---|---|
| **Train** | apprentissage des poids |
| **Validation** | choix des hyperparamètres, du seuil de décision et de l'*early stopping* |
| **Test** | évaluation finale, faite après avoir figé tous les choix |
""")
code(r"""
t = df.groupby('split').agg(arbres=('target', 'size'), positifs=('target', 'sum'), blocs=('spatial_block', 'nunique'))
t['prévalence %'] = (100 * t.positifs / t.arbres).round(2)
display(t.loc[['train', 'val', 'test']])
display(pd.read_csv(EXP / 'analyses/positives_by_removal_year.csv'))
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
for s, c in (('train', 'tab:blue'), ('val', 'tab:orange'), ('test', 'tab:red')):
    d = df[df.split == s]; ax[0].scatter(d.x, d.y, s=0.3, c=c, label=s)
ax[0].legend(markerscale=20); ax[0].set_title('Découpage spatial par blocs de 250 m'); ax[0].set_aspect('equal')
bp = df.groupby('spatial_block').agg(x=('x', 'mean'), y=('y', 'mean'), prev=('target', 'mean'))
sc = ax[1].scatter(bp.x, bp.y, c=100 * bp.prev, s=25, cmap='Reds', marker='s'); plt.colorbar(sc, ax=ax[1], label='% de disparus')
ax[1].set_title('Prévalence par bloc de 250 m (foyers)'); ax[1].set_aspect('equal'); plt.show()
""")

md(r"""
## 3.4 Normalisation
- **Images** : chaque canal RGB est normalisé, `(x/255 − moyenne) / écart-type`, avec des statistiques calculées **sur le Train uniquement**.
- **Caractéristiques numériques** : `StandardScaler` ajusté sur le Train uniquement.

Calculer ces statistiques sur tout le dataset ferait fuir de l'information du Test vers l'entraînement.
""")
code(r"""
nz = np.load(RUN / 'models/rgb_normalization_train_only.npz')
idx_train = df[df.split == 'train'].patch_index.to_numpy(int)
ech = np.sort(np.random.default_rng(0).choice(idx_train, 5000, replace=False))
z = np.concatenate([P19[ech], P21[ech]]).astype(np.float64) / 255
print('moyenne RGB sauvegardée (Train) :', nz['mean'].round(4), '| recalculée sur 5 000 arbres Train :', z.mean((0, 2, 3)).round(4))
print('écart-type sauvegardé           :', nz['std'].round(4), '| recalculé                         :', z.std((0, 2, 3)).round(4))
MEAN = nz['mean'].reshape(1, 3, 1, 1).astype(np.float32); STD = nz['std'].reshape(1, 3, 1, 1).astype(np.float32)
def normaliser(p, mean=MEAN, std=STD):
    return ((p.astype(np.float32) / 255 - mean) / std).astype(np.float32)
""")

md("## 3.5 Données prêtes pour chaque famille de modèles")
code(r"""
from sklearn.preprocessing import StandardScaler
parts = {s: df[df.split == s].reset_index(drop=True) for s in ('train', 'val', 'test')}
Y = {s: parts[s].target.to_numpy(np.uint8) for s in parts}
# (a) caractéristiques numériques standardisées -> Isolation Forest
scaler = StandardScaler().fit(parts['train'][FEATS])
XNUM = {s: scaler.transform(parts[s][FEATS]) for s in parts}
# (b) séquences temporelles (4 statistiques × 3 années) -> TCN
seq = np.stack([df[[f'intensity_{st}_{an}' for an in (2019, 2020, 2021)]].to_numpy() for st in ('mean', 'std', 'p10', 'p90')], axis=1)
m_tr = df.split.to_numpy() == 'train'
seq_scaler = StandardScaler().fit(seq[m_tr].transpose(0, 2, 1).reshape(-1, 4))
seq_sc = seq_scaler.transform(seq.transpose(0, 2, 1).reshape(-1, 4)).reshape(len(df), 3, 4).transpose(0, 2, 1).astype(np.float32)
SEQ = {s: seq_sc[df.split.to_numpy() == s] for s in parts}
print('Isolation Forest :', {s: XNUM[s].shape for s in XNUM})
print('TCN (N, 4 statistiques, 3 années) :', {s: SEQ[s].shape for s in SEQ})
print('CNN : paires de patches (N, 3, 16, 16) ou (N, 3, 32, 32)')
""")

# =====================================================================================================================
md(r"""
---
# PARTIE 4 — Tâche A : entraînement des modèles

## 4.0 Protocole commun
Chaque modèle suit le même protocole :
1. Entraîner plusieurs configurations sur le **Train**.
2. Garder celle qui a la meilleure **PR-AUC** sur la **Validation**.
3. Fixer le seuil de décision sur la Validation, au point qui maximise le F1.
4. Évaluer **une seule fois** sur le **Test** (Partie 5).

Fonctions communes (copiées de `scripts/train_evaluate.py`) :
""")
code(extraire("train_evaluate.py", ["metrics", "best_threshold"]) + r"""

from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
VAL = []   # toutes les expériences de Validation réalisées dans ce notebook
""")

md(r"""
## 4.1 Modèle 1 — Seuil sur la variation d'intensité (référence simple)
**Idée** : un arbre qui disparaît laisse place à un sol plus clair ou plus sombre, donc l'intensité change. On teste 3 scores :
- la baisse entre 2019 et 2021 ;
- la plus forte baisse annuelle ;
- la baisse relative.

Ce n'est pas de l'apprentissage : la seule chose réglée sur la Validation est le seuil.
""")
code(extraire("train_evaluate.py", ["baseline_score"]) + r"""

for mode in ('decline_2019_2021', 'max_annual_decline', 'relative_decline'):
    s = baseline_score(parts['val'], mode); th = best_threshold(Y['val'], s)
    VAL.append({'model': 'threshold', 'config': mode, **metrics(Y['val'], s, th)})
display(pd.DataFrame([v for v in VAL if v['model'] == 'threshold']).round(4))
""")

md(r"""
## 4.2 Modèle 2 — CUSUM (détection statistique de rupture)
**Idée** : la somme cumulée des baisses d'intensité, `S_t = max(0, S_{t-1} + baisse_t − k)`. Le score est le pic de `S`. Le paramètre `k` est une tolérance qui ignore les petites variations.
""")
code(extraire("train_evaluate.py", ["cusum_score"]) + r"""

for relative, ks in ((False, (0.0, 5.0, 10.0)), (True, (0.0, 0.03, 0.06))):
    for k in ks:
        s = cusum_score(parts['val'], relative, k); th = best_threshold(Y['val'], s)
        VAL.append({'model': 'cusum', 'config': f'relative={relative}_k={k}', **metrics(Y['val'], s, th)})
display(pd.DataFrame([v for v in VAL if v['model'] == 'cusum']).round(4))
""")

md(r"""
## 4.3 Modèle 3 — Isolation Forest (ML non supervisé, détection d'anomalies)
**Idée** : on apprend ce qu'est un arbre « normal » en entraînant le modèle **uniquement sur les négatifs du Train**. Un arbre disparu devrait apparaître comme une **anomalie**, isolée en peu de coupures aléatoires.

On utilise les 18 caractéristiques standardisées et on compare 3 configurations.
""")
code(r"""
from sklearn.ensemble import IsolationForest
iso_configs = [{'n_estimators': 150, 'max_samples': 256, 'max_features': 0.7},
               {'n_estimators': 250, 'max_samples': 512, 'max_features': 1.0},
               {'n_estimators': 350, 'max_samples': 1024, 'max_features': 0.8}]
normal_train = XNUM['train'][Y['train'] == 0]
for i, cfg in enumerate(iso_configs):
    t0 = time.perf_counter()
    iso = IsolationForest(**cfg, contamination='auto', random_state=SEED, n_jobs=-1).fit(normal_train)
    s = -iso.decision_function(XNUM['val']); th = best_threshold(Y['val'], s)
    VAL.append({'model': 'isolation_forest', 'config': f'iso_{i} {cfg}', 'fit_time_s': time.perf_counter() - t0, **metrics(Y['val'], s, th)})
display(pd.DataFrame([v for v in VAL if v['model'] == 'isolation_forest']).round(4))
""")
md("Isolation Forest fait **à peine mieux que le hasard** : un arbre disparu n'est pas une anomalie dans l'espace des intensités, parce que beaucoup d'arbres présents varient autant.")

md(r"""
## 4.4 Modèle 4 — Siamese CNN initial (premier réseau convolutionnel)

### Architecture
Un **réseau siamois** applique le **même encodeur** (mêmes poids) aux deux images, puis compare les deux représentations obtenues.
```
patch 2019 (3×16×16) ─► Encodeur CNN ─► z19 ─┐
                                              ├─► [ |z19 − z21| , z19 · z21 ] ─► MLP ─► logit ─► sigmoïde ─► P(disparu)
patch 2021 (3×16×16) ─► Encodeur CNN ─► z21 ─┘           (poids partagés)
```
Encodeur : `Conv2d 3×3 (padding=1)` → ReLU → `MaxPool 2×2` → `Conv2d 3×3` → ReLU → `AdaptiveAvgPool` (pooling global).
""")
code(extraire("train_evaluate.py", ["SiameseCNN"]) + r"""

m = SiameseCNN(16, 0.35); print(m); print('paramètres :', sum(p.numel() for p in m.parameters()))
""")
md(r"""
### Boucle d'entraînement (cours NN)
- **Fonction de perte** : `BCEWithLogitsLoss(pos_weight = négatifs / positifs ≈ 32)`. Une erreur sur un positif coûte 32 fois plus cher, ce qui compense le déséquilibre.
- **Optimiseur** : Adam (descente de gradient adaptative) avec `weight_decay=1e-4` (régularisation L2).
- **Rétropropagation** : `loss.backward()` puis `optimizer.step()`.
- **Sélection du checkpoint** : on garde l'époque qui a la meilleure PR-AUC sur la Validation.

Entraînement **réel** ci-dessous : 3 configurations × 6 époques sur les 51 425 paires du Train.
""")
code(r"""
from torch import nn

def entrainer(model, Xtr, ytr, Xva, yva, lr, epochs, bs=512, pos_weight=None, nom=''):
    # Xtr / Xva : tuple de tenseurs d'entrée (2 pour le Siamese, 1 pour le TCN)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    yt = torch.tensor(ytr, dtype=torch.float32); hist, best, best_state = [], -1, None
    for ep in range(1, epochs + 1):
        model.train(); perm = torch.randperm(len(yt)); pertes = []; t0 = time.perf_counter()
        for i in range(0, len(yt), bs):
            b = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(*[x[b] for x in Xtr]), yt[b])     # propagation avant + perte
            loss.backward(); opt.step()                            # rétropropagation + mise à jour des poids
            pertes.append(loss.item())
        model.eval()
        with torch.inference_mode():
            sv = torch.cat([torch.sigmoid(model(*[x[i:i + 4096] for x in Xva])) for i in range(0, len(yva), 4096)]).numpy()
        ap = average_precision_score(yva, sv)
        hist.append({'config': nom, 'epoch': ep, 'train_loss': np.mean(pertes), 'val_pr_auc': ap, 'val_roc_auc': roc_auc_score(yva, sv),
                     'duree_s': round(time.perf_counter() - t0, 1)})
        if ap > best:
            best, best_state = ap, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)

def predire(model, X):
    model.eval()
    with torch.inference_mode():
        return torch.cat([torch.sigmoid(model(*[x[i:i + 4096] for x in X])) for i in range(0, len(X[0]), 4096)]).numpy()

# données 16×16 normalisées avec les statistiques Train du run initial
nz16 = np.load(MODELS / 'rgb_normalization_train_only.npz')
M16, S16 = nz16['mean'].reshape(1, 3, 1, 1).astype(np.float32), nz16['std'].reshape(1, 3, 1, 1).astype(np.float32)
X16 = {s: (torch.from_numpy(normaliser(P19_16[parts[s].patch_index.to_numpy(int)], M16, S16)),
           torch.from_numpy(normaliser(P21_16[parts[s].patch_index.to_numpy(int)], M16, S16))) for s in parts}
PW = float((Y['train'] == 0).sum() / (Y['train'] == 1).sum()); print('pos_weight =', round(PW, 2))

siamese_configs = [{'lr': 1e-3, 'width': 8, 'dropout': 0.15}, {'lr': 4e-4, 'width': 12, 'dropout': 0.25}, {'lr': 7e-4, 'width': 16, 'dropout': 0.35}]
H_siam = []
for i, cfg in enumerate(siamese_configs):
    torch.manual_seed(SEED + i); t0 = time.perf_counter()
    mod, h = entrainer(SiameseCNN(cfg['width'], cfg['dropout']), X16['train'], Y['train'], X16['val'], Y['val'], cfg['lr'], 6, pos_weight=PW, nom=f'siamese_{i}')
    s = predire(mod, X16['val']); th = best_threshold(Y['val'], s)
    VAL.append({'model': 'siamese_cnn', 'config': f'siamese_{i} {cfg}', 'fit_time_s': time.perf_counter() - t0, **metrics(Y['val'], s, th)})
    H_siam.append(h); print(f'siamese_{i} {cfg} -> PR-AUC Val = {VAL[-1]["pr_auc"]:.4f} ({time.perf_counter() - t0:.0f} s)')
H_siam = pd.concat(H_siam)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for c, g in H_siam.groupby('config'):
    ax[0].plot(g.epoch, g.train_loss, 'o-', label=c); ax[1].plot(g.epoch, g.val_pr_auc, 'o-', label=c)
ax[0].set_title('Perte Train (BCE pondérée)'); ax[1].set_title('PR-AUC Validation'); [a.legend() or a.set_xlabel('époque') for a in ax]; plt.show()
""")

md(r"""
## 4.5 Modèle 5 — TCN (réseau temporel, lien avec le cours RNN)
**Idée** : traiter chaque arbre comme une **séquence** de 3 pas de temps (2019, 2020, 2021), avec 4 statistiques à chaque pas.

- Le cours présente les **RNN** pour les séquences.
- Un **TCN** (*Temporal Convolutional Network*) fait le même travail avec des **convolutions 1D causales** : la sortie au temps *t* ne dépend que des temps ≤ *t*. Il utilise aussi des dilatations et des connexions résiduelles.
- Il est plus simple à entraîner qu'un RNN et souffre moins du problème de disparition du gradient.

`Chomp1d` retire le *padding* ajouté à droite, ce qui garantit la causalité.
""")
code(extraire("train_evaluate.py", ["Chomp1d", "TemporalBlock", "TCN"]) + r"""

m = TCN(12, 2, 0.1); print(m); print('paramètres :', sum(p.numel() for p in m.parameters()))
print('entrée (batch, 4 statistiques, 3 années) -> sortie :', m(torch.zeros(5, 4, 3)).shape)
""")
code(r"""
XS = {s: (torch.from_numpy(SEQ[s]),) for s in parts}
tcn_configs = [{'lr': 1e-3, 'channels': 12, 'dropout': 0.10, 'kernel': 2}, {'lr': 4e-4, 'channels': 20, 'dropout': 0.25, 'kernel': 2},
               {'lr': 7e-4, 'channels': 16, 'dropout': 0.35, 'kernel': 3}]
H_tcn = []
for i, cfg in enumerate(tcn_configs):
    torch.manual_seed(SEED + 10 + i); t0 = time.perf_counter()
    mod, h = entrainer(TCN(cfg['channels'], cfg['kernel'], cfg['dropout']), XS['train'], Y['train'], XS['val'], Y['val'], cfg['lr'], 8, pos_weight=PW, nom=f'tcn_{i}')
    s = predire(mod, XS['val']); th = best_threshold(Y['val'], s)
    VAL.append({'model': 'tcn', 'config': f'tcn_{i} {cfg}', 'fit_time_s': time.perf_counter() - t0, **metrics(Y['val'], s, th)})
    H_tcn.append(h); print(f'tcn_{i} -> PR-AUC Val = {VAL[-1]["pr_auc"]:.4f}')
H_tcn = pd.concat(H_tcn)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for c, g in H_tcn.groupby('config'):
    ax[0].plot(g.epoch, g.train_loss, 'o-', label=c); ax[1].plot(g.epoch, g.val_pr_auc, 'o-', label=c)
ax[0].set_title('TCN — perte Train'); ax[1].set_title('TCN — PR-AUC Validation'); [a.legend() or a.set_xlabel('époque') for a in ax]; plt.show()
""")
md("Le TCN reste faible, parce qu'il ne voit que des **statistiques d'intensité** et pas l'image : il a le même handicap que les modèles 1 à 3.")

md("## 4.6 Bilan de la recherche d'hyperparamètres (Validation)")
code(r"""
V = pd.DataFrame(VAL)
best = V.loc[V.groupby('model').pr_auc.idxmax()].sort_values('pr_auc')
display(best[['model', 'config', 'pr_auc', 'roc_auc', 'f1', 'precision', 'recall', 'threshold']].round(4))
import csv
def lire_validation_experiments(path):   # colonne params entre guillemets avec virgules : lecture via le module csv
    rows = list(csv.reader(open(path, encoding='utf-8')))
    o = pd.DataFrame(rows[1:], columns=rows[0])
    return o.assign(pr_auc=o.pr_auc.astype(float))
off = lire_validation_experiments(RES / 'validation_experiments.csv')
cmp =off.loc[off.groupby('model').pr_auc.idxmax(), ['model', 'config', 'pr_auc']].rename(columns={'pr_auc': 'PR-AUC Val (run officiel)', 'config': 'config officielle'})
cmp = cmp.merge(best[['model', 'pr_auc']].rename(columns={'pr_auc': 'PR-AUC Val (ce notebook)'}), on='model')
display(cmp.round(4))
""")
md(r"""
Les modèles sans apprentissage (seuil, CUSUM) et Isolation Forest donnent **exactement** les mêmes résultats que le run officiel.

Les réseaux (Siamese, TCN) peuvent varier légèrement, car l'initialisation des poids et l'ordre des mini-batchs diffèrent d'une exécution à l'autre. C'est la **variance entre graines**, mesurée en détail au §5.9.

**Conclusion** : seul le **Siamese CNN**, qui regarde l'image, dépasse nettement le hasard. On cherche donc à l'améliorer.

## 4.7 Modèle 6 — Siamese CNN v2 (modèle final)
Script : `scripts/train_improved.py`. Les faiblesses du Siamese initial ont été corrigées une par une :

| Problème du Siamese initial | Correction dans le v2 |
|---|---|
| sous-entraîné (6 époques) | jusqu'à 40 époques, **early stopping** (patience 7), `ReduceLROnPlateau` |
| contexte trop petit (16×16) | patches **32×32** (16 m) |
| encodeur faible (2 convolutions) | 3 blocs de 2 convolutions et **BatchNorm** (6 convolutions) |
| sur-apprentissage | **augmentation** (rotations et symétries identiques aux 2 dates, variations radiométriques), Dropout 0,3 |
| déséquilibre | comparaison d'une BCE pondérée (`√` du ratio) et d'une **focal loss** |
| variance entre graines | **ensemble de 5 graines** (moyenne des probabilités) |
""")
code(extraire("train_improved.py", ["conv_block", "SiameseV2", "focal_loss"]) + r"""

m = SiameseV2(); print(m); print('Nombre de paramètres :', sum(p.numel() for p in m.parameters()))
x = torch.zeros(1, 3, 32, 32)
for i, couche in enumerate(m.encoder):
    x = couche(x); print(f'  après la couche {i} ({couche.__class__.__name__:18s}) : {tuple(x.shape)}')
""")
md(r"""
La sortie de l'encodeur est un vecteur de 64 valeurs par date. La tête reçoit `[|z19−z21|, z19·z21, z21−z19]`, soit 192 valeurs. Cette **différence signée** indique si la couronne est apparue ou a disparu.

La **focal loss** `α (1−p_t)^γ · BCE` réduit le poids des exemples faciles, c'est-à-dire de la grande majorité des négatifs.

### Mini-entraînement de démonstration du v2 (réel)
Sous-échantillon : tous les positifs du Train et 10 000 négatifs, avec augmentation, pendant 6 époques.
""")
code(r"""
rng = np.random.default_rng(SEED)
tr, va = df[df.split == 'train'], df[df.split == 'val']
idx_tr = np.concatenate([tr[tr.target == 1].index, rng.choice(tr[tr.target == 0].index, 10000, replace=False)])
idx_va = rng.choice(va.index, 4000, replace=False)
def charger(ix):
    pi = df.loc[ix, 'patch_index'].to_numpy(int); o = np.argsort(pi)
    return (torch.from_numpy(normaliser(P19[pi[o]])), torch.from_numpy(normaliser(P21[pi[o]])),
            torch.tensor(df.loc[ix, 'target'].to_numpy()[o], dtype=torch.float32))
Xa, Xb, Yd = charger(idx_tr); Va, Vb, VY = charger(idx_va)
print('Train démo :', len(Yd), 'paires dont', int(Yd.sum()), 'positifs | Validation démo :', len(VY))
torch.manual_seed(SEED)
modele = SiameseV2()
critere = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.sqrt((Yd == 0).sum().item() / Yd.sum().item())))
optim = torch.optim.Adam(modele.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode='max', factor=0.5, patience=2)
historique = []
for epoque in range(1, 7):
    t0 = time.time(); modele.train(); perm = torch.randperm(len(Yd)); pertes = []
    for i in range(0, len(Yd), 128):
        b = perm[i:i + 128]; a, c = Xa[b], Xb[b]
        if torch.rand(1) < 0.5: a, c = a.flip(-1), c.flip(-1)                       # symétrie (identique aux 2 dates)
        k = int(torch.randint(0, 4, (1,))); a, c = torch.rot90(a, k, (2, 3)), torch.rot90(c, k, (2, 3))   # rotation
        c = c * (1 + 0.1 * torch.randn(len(b), 1, 1, 1))                            # variation radiométrique de 2021
        optim.zero_grad(); perte = critere(modele(a, c), Yd[b]); perte.backward(); optim.step()
        pertes.append(perte.item())
    modele.eval()
    with torch.no_grad():
        p = torch.cat([torch.sigmoid(modele(Va[i:i + 1024], Vb[i:i + 1024])) for i in range(0, len(VY), 1024)]).numpy()
    ap = average_precision_score(VY, p); sched.step(ap)
    historique.append(dict(epoque=epoque, perte_train=round(np.mean(pertes), 4), val_pr_auc=round(ap, 4), val_roc_auc=round(roc_auc_score(VY, p), 4),
                           lr=optim.param_groups[0]['lr'], duree_s=round(time.time() - t0, 1)))
h = pd.DataFrame(historique); display(h)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(h.epoque, h.perte_train, 'o-'); ax[0].set_title('Perte Train'); ax[1].plot(h.epoque, h.val_pr_auc, 'o-', c='tab:orange'); ax[1].set_title('PR-AUC Validation (démo)')
for a in ax: a.set_xlabel('époque')
plt.tight_layout(); plt.show()
""")

md("### Entraînement officiel du v2 : sélection de la configuration sur la Validation")
code(r"""
display(pd.read_csv(RUN / 'results/validation_selection.csv').round(4))
H = pd.read_csv(RUN / 'results/training_histories.csv')
fig, ax = plt.subplots(1, 3, figsize=(18, 4))
for (cfg, s), g in H.groupby(['config', 'seed']):
    ax[0].plot(g.epoch, g.train_loss, label=f'{cfg} s{s}'); ax[1].plot(g.epoch, g.val_pr_auc, label=f'{cfg} s{s}'); ax[2].plot(g.epoch, g.lr, label=f'{cfg} s{s}')
ax[0].set_title('Perte Train'); ax[1].set_title('PR-AUC Validation (early stopping)'); ax[2].set_title('Learning rate (ReduceLROnPlateau)'); ax[2].set_yscale('log')
for a in ax: a.set_xlabel('époque')
ax[1].legend(fontsize=6, ncol=2); plt.tight_layout(); plt.show()
fz = json.loads((RUN / 'results/frozen_choices.json').read_text(encoding='utf-8'))
print('Configuration retenue :', fz['chosen_config'])
print('Seuils figés sur la Validation :', fz['ensemble_thresholds'])
print('Seuils F1 par graine :', np.round(fz['per_seed_f1_thresholds'], 3))
""")
md(r"""
- `orig_longer` est l'architecture initiale entraînée plus longtemps. Elle sert de **contrôle** : elle montre que le gain du v2 ne vient pas seulement d'un entraînement plus long.
- La BCE et la focal loss donnent des résultats équivalents ; la BCE, plus simple, est retenue.
- Le patch 32 bat le patch 16.

### Autres pistes testées (§1.3.4 de la fiche)
""")
code(r"""
display(Markdown('**Recherche bayésienne d\'hyperparamètres (Optuna)**'))
display(pd.read_csv(EXP / 'fiche/optuna_siamese_trials.csv').round(4))
print('meilleur essai Optuna :', json.loads((EXP / 'fiche/optuna_siamese_best.json').read_text(encoding='utf-8')))
display(Markdown('**Variantes d\'architecture** (attention SE, sur-échantillonnage, etc.)'))
display(pd.read_csv(EXP / 'spatial/variants_summary.csv').round(4))
display(Markdown('**Pré-entraînement contrastif**'))
display(pd.read_csv(EXP / 'fiche/contrastive.csv')[['run', 'kind', 'seed', 'best_epoch', 'val_pr_auc', 'test_pr_auc', 'test_f1']].round(4))
""")
md("Aucune de ces pistes n'améliore le v2 de façon **fiable sur la Validation**, le seul critère autorisé. Le v2 est donc conservé.")

# =====================================================================================================================
md(r"""
---
# PARTIE 5 — Tâche A : évaluation sur le Test

## 5.1 Les métriques, et pourquoi pas l'accuracy
Le Test contient 10 205 arbres, dont **237 positifs** (2,3 %). Un modèle qui répond toujours « présent » obtient **97,7 % d'accuracy** sans détecter aucune disparition.

| Métrique | Formule | Question |
|---|---|---|
| Précision | VP / (VP + FP) | parmi les alertes, combien sont vraies ? |
| Rappel | VP / (VP + FN) | parmi les disparitions, combien sont trouvées ? |
| F1 | 2·P·R / (P + R) | compromis entre les deux |
| ROC-AUC | aire sous la courbe ROC | capacité à classer les positifs avant les négatifs |
| **PR-AUC** | aire sous la courbe précision-rappel | **critère principal** : indépendant du seuil et fiable quand une classe est rare (valeur du hasard = 0,023) |
""")
code(r"""
y = Y['test']
print('Modèle « toujours présent » : accuracy =', round(accuracy_score(y, np.zeros_like(y)), 4), '| rappel =', recall_score(y, np.zeros_like(y)))
""")

md(r"""
## 5.2 Inférence des 6 modèles **officiels** sur le Test
On recharge les modèles sauvegardés lors du run officiel (`outputs/models/`, `outputs/runs/improved_v1/`) et on **recalcule** leurs scores sur les 10 205 arbres du Test, avec les seuils figés sur la Validation.
""")
code(r"""
import joblib, onnxruntime as ort
SC, TH, TINF = {}, {}, {}
# 1-2. règles
ch = joblib.load(MODELS / 'threshold.joblib'); SC['threshold'] = baseline_score(parts['test'], ch['params']['mode']); TH['threshold'] = ch['threshold']
ch = joblib.load(MODELS / 'cusum.joblib'); SC['cusum'] = cusum_score(parts['test'], **ch['params']); TH['cusum'] = ch['threshold']
sel = json.loads((RES / 'selected_configurations.json').read_text(encoding='utf-8'))
# 3. Isolation Forest (scaler officiel)
sk = joblib.load(MODELS / 'numeric_scaler.joblib'); iso = joblib.load(MODELS / 'isolation_forest.joblib')
t0 = time.perf_counter(); SC['isolation_forest'] = -iso.decision_function(sk['scaler'].transform(parts['test'][sk['features']])); TINF['isolation_forest'] = time.perf_counter() - t0
TH['isolation_forest'] = sel['isolation_forest']['threshold']
# 4. Siamese CNN initial
ck = torch.load(MODELS / 'siamese_cnn_best.pt', weights_only=False, map_location='cpu')
sm = SiameseCNN(ck['config']['width'], ck['config']['dropout']); sm.load_state_dict(ck['state_dict'])
Mi, Si = ck['rgb_mean'].reshape(1, 3, 1, 1).astype(np.float32), ck['rgb_std'].reshape(1, 3, 1, 1).astype(np.float32)
pi = parts['test'].patch_index.to_numpy(int)
t0 = time.perf_counter(); SC['siamese_cnn'] = predire(sm, (torch.from_numpy(normaliser(P19_16[pi], Mi, Si)), torch.from_numpy(normaliser(P21_16[pi], Mi, Si)))); TINF['siamese_cnn'] = time.perf_counter() - t0
TH['siamese_cnn'] = sel['siamese_cnn']['threshold']
# 5. TCN (scaler officiel)
ck = torch.load(MODELS / 'tcn_best.pt', weights_only=False, map_location='cpu'); c = ck['config']
tm = TCN(c['channels'], c['kernel'], c['dropout']); tm.load_state_dict(ck['state_dict'])
ss = joblib.load(MODELS / 'tcn_scaler_train_only.joblib')
st = np.stack([parts['test'][[f'intensity_{s_}_{an}' for an in (2019, 2020, 2021)]].to_numpy() for s_ in ('mean', 'std', 'p10', 'p90')], axis=1)
st = ss.transform(st.transpose(0, 2, 1).reshape(-1, 4)).reshape(len(st), 3, 4).transpose(0, 2, 1).astype(np.float32)
SC['tcn'] = predire(tm, (torch.from_numpy(st),)); TH['tcn'] = sel['tcn']['threshold']
# 6. Siamese v2 : ensemble des 5 modèles exportés en ONNX
u, v = normaliser(P19[pi]), normaliser(P21[pi]); t0 = time.perf_counter(); s5 = []
for k in range(5):
    sess = ort.InferenceSession(str(EXP / f'onnx/siamese_v2_seed{k}.onnx'), providers=['CPUExecutionProvider'])
    lg = np.concatenate([sess.run(None, {'patch_2019': u[i:i + 2048], 'patch_2021': v[i:i + 2048]})[0] for i in range(0, len(u), 2048)])
    s5.append(1 / (1 + np.exp(-lg)))
SC['siamese_v2'] = np.mean(s5, 0); TINF['siamese_v2'] = time.perf_counter() - t0; TH['siamese_v2'] = fz['ensemble_thresholds']['f1_opt']
SC_SEEDS = np.array(s5)

R = pd.DataFrame([{'modele': k, **metrics(y, SC[k], TH[k])} for k in SC]).sort_values('pr_auc', ascending=False)
display(R.round(4))
""")
code(r"""
off = pd.read_csv(DLF / 'tableau_comparatif_oqds.csv', sep=';'); off = off[off.tableau.str.startswith('T1')]
noms = {'Intensity Change (seuil)': 'threshold', 'CUSUM': 'cusum', 'Isolation Forest': 'isolation_forest', 'TCN': 'tcn',
        'Siamese CNN initial': 'siamese_cnn', 'Siamese CNN v2 (ensemble 5 graines)': 'siamese_v2'}
off['modele'] = off.modele.map(noms)
chk = R[['modele', 'pr_auc', 'f1']].merge(off[['modele', 'pr_auc', 'f1']], on='modele', suffixes=(' (notebook)', ' (officiel)'))
chk['identique'] = (chk['pr_auc (notebook)'] - chk['pr_auc (officiel)']).abs() < 1e-4
display(chk.round(4))
""")
md("Les métriques recalculées dans le notebook sont **identiques** aux résultats officiels du rapport.")

md("## 5.3 Matrices de confusion des 6 modèles")
code(r"""
fig, ax = plt.subplots(1, 6, figsize=(24, 4))
for a, k in zip(ax, R.modele):
    cm = confusion_matrix(y, SC[k] >= TH[k], labels=[0, 1]); a.imshow(cm, cmap='Blues')
    for (i, j), n in np.ndenumerate(cm): a.text(j, i, n, ha='center', va='center', fontsize=12, color='w' if (i == j == 0) else 'k')
    a.set_xticks([0, 1], ['prédit 0', 'prédit 1']); a.set_yticks([0, 1], ['réel 0', 'réel 1']); a.set_title(k)
plt.tight_layout(); plt.show()
""")
md(r"""
Lecture pour le **Siamese v2** : sur 237 disparitions, il en trouve environ 171, soit un rappel de 72 %. Il émet environ 473 alertes, dont 36 % sont justes.

Isolation Forest trouve aussi beaucoup de positifs, mais au prix de près de 6 000 fausses alertes : il signale presque tout.

## 5.4 Courbes Précision-Rappel et ROC
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
for k in R.modele:
    p_, r_, _ = precision_recall_curve(y, SC[k]); f_, t_, _ = roc_curve(y, SC[k])
    lw = 3 if k == 'siamese_v2' else 1.3
    ax[0].plot(r_, p_, lw=lw, label=f'{k} (AP={average_precision_score(y, SC[k]):.3f})'); ax[1].plot(f_, t_, lw=lw, label=f'{k} (AUC={roc_auc_score(y, SC[k]):.3f})')
ax[0].axhline(y.mean(), c='k', ls=':', label='hasard'); ax[1].plot([0, 1], [0, 1], 'k:')
ax[0].set(xlabel='Rappel', ylabel='Précision', title='Précision-Rappel (Test)'); ax[1].set(xlabel='Taux de faux positifs', ylabel='Rappel', title='ROC (Test)')
ax[0].legend(fontsize=8); ax[1].legend(fontsize=8); plt.tight_layout(); plt.show()
""")
md("La courbe ROC est trompeuse quand une classe est rare : le TCN y atteint 0,76 tout en étant inutilisable en pratique. La courbe Précision-Rappel montre l'écart réel entre les modèles.")

md(r"""
## 5.5 Intervalles de confiance à 95 % (bootstrap par blocs spatiaux)
Avec seulement 237 positifs, un score isolé ne suffit pas. On **rééchantillonne les blocs de 250 m** du Test, avec remise, 1 000 fois. On rééchantillonne des blocs entiers plutôt que des arbres parce que les arbres d'un même bloc sont corrélés.
""")
code(r"""
blocs = parts['test'].spatial_block.to_numpy(); ub = np.unique(blocs); pos_bloc = {b: np.where(blocs == b)[0] for b in ub}
rng = np.random.default_rng(SEED); B = 1000; boot = {k: [] for k in SC}
for _ in range(B):
    ix = np.concatenate([pos_bloc[b] for b in rng.choice(ub, len(ub), replace=True)])
    if y[ix].sum() == 0: continue
    for k in SC: boot[k].append(average_precision_score(y[ix], SC[k][ix]))
CI = pd.DataFrame({k: {'PR-AUC': average_precision_score(y, SC[k]), 'IC95 bas': np.percentile(boot[k], 2.5), 'IC95 haut': np.percentile(boot[k], 97.5)} for k in SC}).T.sort_values('PR-AUC')
display(CI.round(3))
fig, ax = plt.subplots(figsize=(9, 4))
ax.errorbar(CI['PR-AUC'], CI.index, xerr=[CI['PR-AUC'] - CI['IC95 bas'], CI['IC95 haut'] - CI['PR-AUC']], fmt='o', capsize=4)
ax.axvline(y.mean(), c='r', ls=':', label='hasard'); ax.set_xlabel('PR-AUC Test (IC95 bootstrap par blocs)'); ax.legend(); plt.tight_layout(); plt.show()
""")
code(r"""
display(Markdown('**Comparaisons appariées** (mêmes tirages bootstrap pour les deux modèles) — résultats officiels'))
pc = pd.read_csv(EXP / 'analyses/paired_comparisons.csv'); display(pc[pc.metric == 'pr_auc'].round(4))
""")
md(r"""
Les intervalles sont **larges**, parce que les positifs sont concentrés dans quelques foyers. Les écarts **appariés** entre le v2 et chacune des autres méthodes sont toutefois **tous positifs**. Le v2 est donc meilleur sur ce Test, même si la valeur exacte de 0,49 reste incertaine.

## 5.6 Points de fonctionnement : choisir le seuil selon l'usage
""")
code(r"""
op = pd.read_csv(EXP / 'analyses/operating_points.csv'); display(op[op.model == 'siamese_v2'].round(3))
pr_, rc_, th_ = precision_recall_curve(y, SC['siamese_v2'])
fig, ax = plt.subplots(figsize=(8, 4)); ax.plot(th_, pr_[:-1], label='précision'); ax.plot(th_, rc_[:-1], label='rappel')
ax.axvline(TH['siamese_v2'], c='k', ls='--', label=f"seuil F1 figé ({TH['siamese_v2']:.3f})"); ax.set_xlabel('seuil'); ax.legend(); ax.set_title('Siamese v2 : précision et rappel en fonction du seuil'); plt.show()
""")
md("Si l'on vise un rappel ≥ 60 % plutôt que le F1 maximal, on trouve plus de disparitions, mais il faut inspecter plus d'arbres par vrai positif.")

md("## 5.7 Exemples de prédictions du Siamese v2 : vrais positifs, faux positifs, faux négatifs")
code(r"""
tt = parts['test'].copy(); tt['score'] = SC['siamese_v2']; tt['df_index'] = df.index[df.split == 'test']
s_ = TH['siamese_v2']
groupes = [tt[(tt.target == 1) & (tt.score >= s_)].nlargest(5, 'score'), tt[(tt.target == 0) & (tt.score >= s_)].nlargest(5, 'score'),
           tt[(tt.target == 1) & (tt.score < s_)].nsmallest(5, 'score')]
for g, t_ in zip(groupes, ['VRAIS POSITIFS (disparitions détectées)', 'FAUX POSITIFS (fausses alertes)', 'FAUX NÉGATIFS (disparitions manquées)']):
    montrer_paires(g.df_index.tolist(), t_, scores=g.score.to_numpy())
""")
md(r"""
- Les **faux positifs** correspondent souvent à de vrais changements visuels qui ne sont pas des disparitions : taille de l'arbre, ombre, décalage géométrique.
- Les **faux négatifs** sont souvent des arbres petits ou peu contrastés en 2019.

## 5.8 Analyse des erreurs : effet des pixels noirs
""")
code(r"""
display(pd.read_csv(RES / 'error_analysis.csv').round(4))
display(pd.read_csv(RES / 'black_pixels_group_metrics.csv')[['analysis', 'group', 'n', 'positives', 'precision', 'recall', 'f1', 'pr_auc']].round(3))
display(Image(filename=str(ROOT / 'outputs/figures/black_pixels_analysis.png'), width=850))
""")

md("## 5.9 Variance entre graines (stabilité de l'entraînement)")
code(r"""
ps = pd.DataFrame({f'graine {k}': metrics(y, SC_SEEDS[k], fz['per_seed_f1_thresholds'][k]) for k in range(5)}).T[['pr_auc', 'roc_auc', 'f1', 'precision', 'recall']]
ps.loc['ENSEMBLE (moyenne)'] = pd.Series(metrics(y, SC['siamese_v2'], TH['siamese_v2']))[['pr_auc', 'roc_auc', 'f1', 'precision', 'recall']]
display(ps.astype(float).round(4))
display(pd.read_csv(EXP / 'analyses/multiseed_summary.csv').round(4))
""")
md("D'une graine à l'autre, la PR-AUC varie d'environ ±0,05. L'**ensemble** est au moins aussi bon que la meilleure graine prise seule, et plus stable.")

md(r"""
## 5.10 Robustesse de l'évaluation : fuite spatiale et généralisation géographique
**Trois questions** :
1. Les arbres du Test situés tout près du Train gonflent-ils le score ? On teste en retirant un tampon autour du Train.
2. Le score dépend-il du découpage ? On fait une validation croisée spatiale sur 5 plis, avec des blocs de 250, 500 et 1 000 m.
3. Le modèle généralise-t-il à une **région entière** jamais vue ? On fait une validation croisée par région.
""")
code(r"""
display(Markdown('**1. Tampon autour du Train**')); display(pd.read_csv(EXP / 'analyses/leakage_buffer.csv').round(4))
display(Markdown('**2. Validation croisée spatiale (5 plis)**')); display(pd.read_csv(EXP / 'spatial/spatial_cv_summary.csv').round(4))
display(Markdown('**3. Validation croisée par région**'))
rcv = pd.read_csv(EXP / 'regions/regions_cv.csv')
display(rcv[['region', 'n_test', 'pos_test', 'prev_test_%', 'val_pr_auc', 'test_pr_auc', 'test_roc_auc', 'test_f1', 'pr_sur_prevalence']].round(3))
reg = pd.read_csv(EXP / 'regions/regions.csv').merge(df[['tree_id', 'x', 'y']], on='tree_id')
fig, ax = plt.subplots(figsize=(7, 5)); sc = ax.scatter(reg.x, reg.y, c=reg.region, s=0.3, cmap='tab10'); ax.set_aspect('equal'); ax.set_title('Les 5 régions de la validation croisée'); plt.colorbar(sc); plt.show()
""")
md(r"""
**Conclusion honnête** : sur une région entièrement nouvelle, la PR-AUC tombe entre **0,14 et 0,40**, contre 0,49 sur le Test officiel. Le modèle reste 5 à 15 fois meilleur que le hasard, mais 0,49 est **optimiste**.

## 5.11 Études d'ablation : qu'est-ce qui compte dans le modèle ?
""")
code(r"""
ab = pd.read_csv(EXP / 'ablation/ablation_summary.csv')
ab['variante'] = ab.variant.map({'ref': 'référence (2019 + 2021, RGB)', 'only_2019': 'image 2019 seule', 'only_2021': 'image 2021 seule',
                                 'gray': 'niveaux de gris', 'no_share': 'poids NON partagés', 'three_dates': '3 dates (2019 + 2020 + 2021)'})
display(ab[['variante', 'val_pr_auc_mean', 'val_pr_auc_std', 'test_pr_auc_mean', 'test_pr_auc_std', 'n_params']].round(3))
fig, ax = plt.subplots(figsize=(9, 4)); ax.barh(ab.variante, ab.val_pr_auc_mean, xerr=ab.val_pr_auc_std, capsize=3)
ax.set_xlabel('PR-AUC Validation (moyenne ± écart-type sur 3 graines)'); plt.tight_layout(); plt.show()
""")
md(r"""
- Avec **2019 seule**, le modèle fait à peine mieux que le hasard : il faut **comparer** deux dates, ce qui justifie l'architecture siamoise.
- Les **niveaux de gris** font presque aussi bien que la couleur : c'est la **forme** de la couronne qui compte.
- Avec des **poids non partagés**, le modèle a deux fois plus de paramètres sans aucun gain : le partage des poids est donc justifié.
- Ajouter la **date 2020** améliore le score. C'est une piste pour la suite.

## 5.12 Robustesse aux perturbations d'image et au décalage géométrique
""")
code(r"""
display(Markdown('**Perturbations radiométriques de l\'image 2021** (le seuil reste figé)')); display(pd.read_csv(EXP / 'complementaires/robustesse_perturbations.csv').round(4))
display(Markdown('**Décalage géométrique simulé entre les dates**')); display(pd.read_csv(EXP / 'recalage/sensibilite_recalage.csv').round(4))
display(Image(filename=str(DLF / 'figures/oqds_decalage_carte_vecteurs.png'), width=750))
""")
md(r"""
**Recalage** : un décalage réel de 3 à 11 m, non uniforme, existe entre les images de 2019 et de 2021. Une expérience pré-enregistrée (phase 2.7) a corrigé ce décalage par une spline (TPS) et ré-entraîné le modèle.

Tableau ci-dessous, sur un sous-ensemble commun de 8 797 arbres :
- **A** : modèle historique, images historiques ;
- **B** : modèle historique, image 2021 recalée ;
- **C** : modèle ré-entraîné, image 2021 recalée ;
- **D** : modèle ré-entraîné, images historiques (contrôle).
""")
code(r"""
T2 = pd.read_csv(DLF / 'tableau_comparatif_oqds.csv', sep=';'); T2 = T2[T2.tableau.str.startswith('T2')]
display(T2[['modele', 'statut', 'pr_auc', 'ic95_pr_auc', 'f1', 'rappel', 'precision']].round(3).reset_index(drop=True))
d = pd.read_csv(ROOT / 'outputs/comparaison_finale_oqds/differences_appariees.csv'); display(d[d.metrique == 'pr_auc'])
""")
md("L'effet du recalage (C − D) n'est **pas démontré** : l'intervalle de confiance contient 0. Le modèle historique est donc conservé.")

md(r"""
## 5.13 Mise en production : export ONNX, coût et garde-fous
- **ONNX** : format standard d'échange de modèles, exécutable sans PyTorch par ONNX Runtime. C'est ce format que sert l'API FastAPI.
- **Garde-fous**, calibrés sur la Validation : G1 trop de pixels noirs, G2 bloc radiométriquement atypique, G3 score dans la bande d'incertitude, G4 taux d'alerte du lot anormal. Ils **signalent** les cas douteux à un humain au lieu de décider.
""")
code(r"""
display(Markdown('**Équivalence PyTorch / ONNX**')); display(pd.read_csv(EXP / 'onnx/equivalence_onnx.csv').round(8))
display(Markdown('**Coût pour 1 000 arbres**')); display(pd.read_csv(EXP / 'onnx/cout_1000_arbres.csv').round(3))
display(Markdown('**Mémoire**')); display(pd.read_csv(EXP / 'onnx/memoire.csv').round(1))
display(Markdown('**Comparaison du coût de calcul des méthodes**')); display(pd.read_csv(EXP / 'complementaires/benchmark_compute.csv').drop(columns='machine').round(4))
gf = json.loads((EXP / 'fiche/garde_fous_resume.json').read_text(encoding='utf-8'))
display(Markdown('**Garde-fous sur le Test**')); display(pd.Series(gf).to_frame('valeur'))
print(f"Temps d'inférence mesuré ici : {1000 * TINF['siamese_v2'] / len(y):.3f} ms par arbre (ensemble de 5, ONNX, CPU)")
""")
md(r"""
Les **36 alertes fortes**, dont le score dépasse la bande d'incertitude, ont une précision de **72 %**. Les autres alertes sont envoyées en vérification humaine.

## Bilan de la tâche A
| Modèle | PR-AUC Test | Ce qu'il voit |
|---|---|---|
| Seuil, CUSUM, Isolation Forest | 0,03 à 0,04 (≈ hasard) | intensité moyenne |
| TCN | 0,06 | 4 statistiques × 3 dates |
| Siamese initial | 0,22 | l'image, en 16×16 |
| **Siamese v2** | **0,49** [IC95 0,11 ; 0,73] | l'image, en 32×32, avec un CNN plus profond et un ensemble de 5 |

→ Le **Deep Learning sur l'image** est indispensable. Les règles et le ML classique sur des statistiques échouent.
""")

# =====================================================================================================================
md(r"""
---
# PARTIE 6 — OBJECTIF PRINCIPAL : détection temporelle des oliviers sains, dépérissants et morts

Les parties 2 à 5 répondent à une question **binaire** : « l'arbre a-t-il disparu entre 2019 et 2021 ? ».
L'objectif du projet est plus riche : **suivre chaque olivier dans le temps** et dire, **à chaque date**, s'il est

| État à la date *t* | Définition (observable sur les images) |
|---|---|
| **0 — sain** | présent à *t* et encore présent à l'image suivante |
| **1 — dépérissant** | encore debout à *t*, mais **disparu à l'image suivante** (il va mourir ou être arraché dans l'année) |
| **2 — mort** | déjà disparu à *t* |

C'est un problème **séquence → séquence** (*many-to-many*) : une suite d'images 2019 → 2020 → 2021 en entrée,
une suite d'états en sortie. C'est exactement le cas d'usage d'un **réseau récurrent (LSTM)** du cours.

Script : `scripts/deperissement_temporel.py` (audit, baselines, train, evaluer, gradcam). Résultats : `outputs/deperissement/`.
""")

md(r"""
## 6.1 Chargement et construction des étiquettes temporelles

OQDS donne, pour chaque arbre, `is.infect` (disparu ou non) et `year`. En comparant la texture des patches, on vérifie
(§6.2) que `year` = **dernière année où l'arbre est encore visible**. D'où la séquence d'états :

| Groupe OQDS | 2019 | 2020 | 2021 |
|---|---|---|---|
| `is.infect=0`, `year` vide | sain | sain | sain |
| `is.infect=1`, `year=2019` (absent dès 2020) | **dépérissant** | mort | mort |
| `is.infect=1`, `year=2020` (absent en 2021) | *ignoré* (inconnu) | **dépérissant** | mort |
| incohérents (370 arbres) | exclus | exclus | exclus |

« Ignoré » : l'état 2019 de ces arbres n'est pas connu (sain ou déjà en déclin ?). On le marque `-100`, une valeur que
la perte `CrossEntropyLoss(ignore_index=-100)` **saute**.
""")
code(r"""
IGN = -100
CLASSES = ['sain', 'dépérissant', 'mort']
ANNEES = (2019, 2020, 2021)
DEP = ROOT / 'outputs/deperissement'
""" + "\n" + extraire("deperissement_temporel.py", ["etiquettes"]) + r"""


tab = pd.read_csv(PROC / 'oqds_features_splits.csv')
Y = etiquettes(tab)
garde = (Y != IGN).any(1)
tab_d, Y = tab[garde].reset_index(drop=True), Y[garde]
print(f'{garde.sum()} arbres gardés, {(~garde).sum()} exclus (étiquettes incohérentes)')
lignes = []
for s in ('train', 'val', 'test'):
    ys = Y[tab_d.split.to_numpy() == s]
    for t, an in enumerate(ANNEES):
        lignes.append({'split': s, 'année': an, **{c: int((ys[:, t] == k).sum()) for k, c in enumerate(CLASSES)},
                       'ignoré': int((ys[:, t] == IGN).sum())})
display(pd.DataFrame(lignes).set_index(['split', 'année']))
""")
md(r"""
**Lecture** : déséquilibre extrême. En Test, 229 dépérissants en 2020 pour 9 905 sains (**2,3 %**), et seulement 8 en 2019.
Le découpage spatial (blocs de 250 m) est **le même** que dans les parties 2 à 5 : aucun arbre du Test n'est vu à l'entraînement.
""")

md(r"""
## 6.2 Nettoyage / vérification : les arbres « dépérissants » sont-ils vraiment debout ?

Si l'étiquette « dépérissant en 2020 » était fausse (arbre déjà absent en 2020), le modèle apprendrait la disparition,
pas le dépérissement. On vérifie avec deux contrôles :
1. **la texture** (écart-type de l'intensité) : un arbre debout donne une texture forte, un sol nu une texture faible ;
2. **une grille visuelle** de patches tirés au hasard.
""")
code(r"""
display(pd.read_csv(DEP / 'audit_texture_par_groupe.csv', index_col=0))
display(Image(filename=str(DEP / 'audit_grille_visuelle.png'), width=900))
""")
md(r"""
**Lecture** :
- Groupe « disparu en 2021 » : la texture **reste élevée en 2020** et chute en 2021. L'arbre était donc bien debout en 2020,
  et l'étiquette « dépérissant 2020 » est cohérente en moyenne.
- La grille montre aussi du **bruit** : certains arbres « dépérissants » semblent déjà dégradés, ou absents, dès 2020.
  À cela s'ajoute un **décalage géométrique de 3 à 11 m** entre les dates (§2).
- Conséquence : les étiquettes sont **bruitées**, ce qui limite la performance atteignable (§6.8).
""")

md(r"""
## 6.3 Préparation

- Les **mêmes patches RGB 32×32** que le Siamese v2, pour les **3 dates**, forment un tenseur `[arbres, 3 dates, 3 canaux, 32, 32]`.
- La **normalisation** utilise la moyenne et l'écart-type calculés **sur le Train uniquement** (fichier du Siamese v2).
- L'**augmentation** applique la *même* rotation ou symétrie aux 3 dates d'un arbre, pour ne pas inventer de changement.
  Elle ajoute une variation de gain et de biais **indépendante par date** : les 3 images satellite n'ont pas le même étalonnage.
- Les poids de classes valent $w_c = \sqrt{f_{max}/f_c}$ (racine de l'inverse de la fréquence). L'inverse « pur »
  rendait l'entraînement instable.
""")
code(extraire("deperissement_temporel.py", ["normaliser", "augmenter"]) + r"""


ytr = Y[tab_d.split.to_numpy() == 'train']
yt_ = ytr[ytr != IGN]
freq = np.bincount(yt_, minlength=3) / len(yt_)
poids = np.sqrt(freq.max() / freq)
display(pd.DataFrame({'fréquence Train': freq.round(4), 'poids de la perte': poids.round(2)}, index=CLASSES))
""")

md(r"""
## 6.4 Les modèles : CNN (espace) + réseau récurrent (temps)

```
 image 2019 ─► [CNN] ─► z₂₀₁₉ ─► [LSTM] ─► h₂₀₁₉ ─► softmax ─► P(sain, dépérissant, mort) en 2019
 image 2020 ─► [CNN] ─► z₂₀₂₀ ─► [LSTM] ─► h₂₀₂₀ ─► softmax ─► P(...) en 2020
 image 2021 ─► [CNN] ─► z₂₀₂₁ ─► [LSTM] ─► h₂₀₂₁ ─► softmax ─► P(...) en 2021
              (poids partagés)    (mémoire c_t, h_t transmise d'une date à la suivante)
```
- **CNN** (même architecture que l'encodeur du Siamese v2 : 3 blocs conv-BN-ReLU, pooling) : il résume chaque image en 64 valeurs.
- Le **module temporel** est **causal** : l'état à *t* n'utilise que les images ≤ *t*, comme en surveillance réelle.
  On compare 4 variantes :

| Variante | Module temporel | Notion du cours |
|---|---|---|
| **CNN + LSTM** (principal) | `nn.LSTM` : portes d'oubli, d'entrée et de sortie, mémoire $c_t$ | RNN / LSTM |
| CNN + GRU | `nn.GRU` : 2 portes, plus léger | RNN / GRU |
| CNN + TCN | convolutions 1D causales dilatées | convolution temporelle |
| CNN seul | aucune mémoire : chaque date est jugée isolément | **contrôle** : la mémoire sert-elle ? |
""")
code(extraire("deperissement_temporel.py", ["conv_block", "EncodeurCNN", "TCNCausal", "ModeleTemporel"]) + r"""


x = torch.randn(2, 3, 3, 32, 32)                 # 2 arbres, 3 dates
for arch in ('lstm', 'gru', 'tcn', 'cnn'):
    m = ModeleTemporel(arch).eval()
    with torch.no_grad():
        y1 = m(x)
        x2 = x.clone(); x2[:, 2] = torch.randn(2, 3, 32, 32)          # on change UNIQUEMENT l'image 2021
        y2 = m(x2)
    causal = torch.allclose(y1[:, :2], y2[:, :2])                     # 2019 et 2020 ne doivent pas bouger
    print(f'{arch:5s} | sortie {tuple(y1.shape)} | {sum(p.numel() for p in m.parameters()):>7,} paramètres | '
          f'causal (2021 n\'influence pas 2019-2020) : {causal}')
""")
md(r"""
**Lecture** : chaque modèle produit 3 classes × 3 dates. Le **test de causalité** passe : modifier l'image 2021 ne change pas
les prédictions 2019 et 2020. Le modèle ne « triche » donc pas avec le futur.
""")

md(r"""
## 6.5 Entraînement

| Choix | Valeur | Pourquoi |
|---|---|---|
| Perte | `CrossEntropyLoss(weight=w, ignore_index=-100)` sur les 3 dates | classes déséquilibrées, étiquettes inconnues sautées |
| Optimiseur | Adam, lr = 1e-3, `weight_decay` = 1e-4 (L2) | standard, régularisation |
| *Scheduler* | `ReduceLROnPlateau` (facteur 0,5, patience 2) | diminue le pas quand la Validation stagne |
| Arrêt précoce | patience 4, critère = moyenne de l'AP dépérissant et de l'AP mort sur la **Validation** | évite le sur-apprentissage |
| Graines | **3 par architecture** (12 entraînements) | mesurer la variabilité |
| Durée | 20 à 80 min par entraînement sur CPU | |

### Démonstration : mini-entraînement réel dans le notebook
Sous-échantillon de 6 000 arbres (tous les positifs du Train et des sains tirés au hasard), 2 époques, CNN + LSTM.
""")
code(extraire("deperissement_temporel.py", ["charger_patches"]) + r"""


nz = np.load(RUN / 'models/rgb_normalization_train_only.npz')
mean = torch.tensor(nz['mean'], dtype=torch.float32).view(1, 1, 3, 1, 1)
std = torch.tensor(nz['std'], dtype=torch.float32).view(1, 1, 3, 1, 1)
rng = np.random.default_rng(SEED)
itr = np.where(tab_d.split.to_numpy() == 'train')[0]
pos = itr[(Y[itr] > 0).any(1)]
sel = np.sort(np.concatenate([pos, rng.choice(np.setdiff1d(itr, pos), 6000 - len(pos), replace=False)]))
Xd, Yd = charger_patches(tab_d.iloc[sel]), torch.from_numpy(Y[sel])
torch.manual_seed(SEED)
demo = ModeleTemporel('lstm')
opt = torch.optim.Adam(demo.parameters(), lr=1e-3, weight_decay=1e-4)
lossf = nn.CrossEntropyLoss(weight=torch.tensor(poids, dtype=torch.float32), ignore_index=IGN)
for ep in range(2):
    demo.train(); perm = np.random.permutation(len(sel)); pertes = []; t0 = time.time()
    for i in range(0, len(perm), 256):
        b = np.sort(perm[i:i + 256])
        logits = demo(augmenter(normaliser(Xd[b], mean, std)))          # [B, 3 dates, 3 classes]
        loss = lossf(logits.reshape(-1, 3), Yd[b].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); pertes.append(loss.item())
    print(f'époque {ep + 1} : perte moyenne {np.mean(pertes):.4f} ({time.time() - t0:.0f} s)')
""")
md("### Courbes d'apprentissage des vrais entraînements (graine 0)")
code(r"""
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
for arch, nom in [('lstm', 'CNN + LSTM'), ('gru', 'CNN + GRU'), ('tcn', 'CNN + TCN'), ('cnn', 'CNN seul')]:
    h = pd.read_csv(DEP / f'modeles/historique_{arch}_s0.csv')
    ax[0].plot(h.epoch, h.train_loss, 'o-', label=nom)
    ax[1].plot(h.epoch, h.val_ap_mort, 'o-', label=nom)
    ax[2].plot(h.epoch, h.val_ap_deperissant, 'o-', label=nom)
for a, t in zip(ax, ['perte Train', 'AP « mort » (Validation)', 'AP « dépérissant » (Validation)']):
    a.set_title(t); a.set_xlabel('époque'); a.legend(fontsize=8)
plt.tight_layout(); plt.show()
dur = []
for f in sorted((DEP / 'modeles').glob('*_s?.pt')):
    ck = torch.load(f, weights_only=False, map_location='cpu')
    dur.append({'modèle': f.stem, 'paramètres': ck['n_params'], 'meilleure époque': ck['meilleure_epoque'],
                'critère Val': round(ck['val_critere'], 4), 'durée (min)': round(ck['duree_s'] / 60, 1)})
display(pd.DataFrame(dur))
""")
md(r"""
**Lecture** :
- La perte Train diminue pour toutes les variantes.
- Sur la Validation, les 3 modèles **avec mémoire** dépassent nettement le CNN seul pour la classe « mort ».
- L'AP « dépérissant » reste basse et oscille : le signal est faible (§6.8).
""")

md(r"""
## 6.6 Références ML classiques (même découpage, même causalité)
Une **régression logistique multinomiale** et une **forêt aléatoire** reçoivent les statistiques d'intensité
(moyenne, écart-type, p10, p90) des dates ≤ *t* : un modèle par date. Le but est de vérifier si le Deep Learning est nécessaire.
""")
code(r"""
bl = json.loads((DEP / 'baselines_validation.json').read_text(encoding='utf-8'))
display(pd.DataFrame({k: v['validation']['ap'] for k, v in bl.items()}).T.round(3))
""")

md(r"""
## 6.7 Évaluation sur le Test (lu une seule fois, seuils choisis sur la Validation)

- Chaque architecture est l'**ensemble de ses 3 graines** (probabilités moyennées).
- Les métriques sont l'AP par classe, à toutes les dates et à la date clé, et une matrice de confusion 3×3.
- Les **intervalles de confiance à 95 %** sont obtenus par *bootstrap* sur les blocs spatiaux du Test (1 000 tirages).
""")
code(extraire("deperissement_temporel.py", ["ap_classes", "seuils_f1", "decider", "rapport"]) + r"""


iv, it = (np.where(tab_d.split.to_numpy() == s)[0] for s in ('val', 'test'))
yv, yt = Y[iv], Y[it]
P = {}
for arch, nom in [('lstm', 'CNN + LSTM'), ('gru', 'CNN + GRU'), ('tcn', 'CNN + TCN'), ('cnn', 'CNN seul')]:
    d = [np.load(f) for f in sorted((DEP / 'modeles').glob(f'pred_{arch}_s?.npz'))]
    P[nom] = (np.mean([x['val'] for x in d], 0), np.mean([x['test'] for x in d], 0))
for f, nom in [('regression_logistique', 'Régression logistique'), ('random_forest', 'Random Forest')]:
    d = np.load(DEP / f'pred_{f}.npz'); P[nom] = (d['val'], d['test'])
from sklearn.metrics import average_precision_score
lig = []
for nom, (pv, pt) in P.items():
    s = seuils_f1(yv, pv); r = rapport(yt, pt, s); m20 = yt[:, 1] != IGN
    lig.append({'modèle': nom, 'AP mort 2021': average_precision_score(yt[:, 2] == 2, pt[:, 2, 2]),
                'AP dépérissant 2020': average_precision_score(yt[m20, 1] == 1, pt[m20, 1, 1]),
                'AP mort (tout)': r['ap']['mort'], 'AP dépér. (tout)': r['ap']['dépérissant'],
                'F1 mort': r['mort']['f1'], 'rappel mort': r['mort']['rappel'], 'F1 macro': r['f1_macro']})
res_dep = pd.DataFrame(lig).set_index('modèle').round(3)
print(f"Hasard : AP mort 2021 = {(yt[:, 2] == 2).mean():.3f} | AP dépérissant 2020 = {(yt[m20, 1] == 1).mean():.3f}")
display(res_dep.sort_values('AP mort 2021', ascending=False))
""")
md("### Intervalles de confiance (bootstrap par blocs spatiaux) et variabilité entre graines")
code(r"""
display(Image(filename=str(DEP / 'comparaison_test_ic95.png'), width=1100))
R = json.loads((DEP / 'resultats_test.json').read_text(encoding='utf-8'))['modeles']
display(pd.DataFrame({n: {'AP mort 2021 [IC95]': f"{m['ap_mort_2021']:.3f} [{m['ic95']['ap_mort_2021'][0]:.3f} ; {m['ic95']['ap_mort_2021'][1]:.3f}]",
                          'AP dépér. 2020 [IC95]': f"{m['ap_deperissant_2020']:.3f} [{m['ic95']['ap_deperissant_2020'][0]:.3f} ; {m['ic95']['ap_deperissant_2020'][1]:.3f}]",
                          'AP mort par graine': ' / '.join(f"{g['mort']:.2f}" for g in m['graines'])} for n, m in R.items()}).T)
""")
md("### Matrice de confusion 3×3 du CNN + LSTM (toutes dates du Test)")
code(r"""
from sklearn.metrics import ConfusionMatrixDisplay
pv, pt = P['CNN + LSTM']; s = seuils_f1(yv, pv); r = rapport(yt, pt, s)
ConfusionMatrixDisplay(np.array(r['matrice_confusion']), display_labels=CLASSES).plot(cmap='Greens', values_format='d')
plt.title('CNN + LSTM — Test'); plt.show()
display(pd.DataFrame({c: r[c] for c in CLASSES}).T.round(3))
""")
md(r"""
**Lecture** :
- **Arbres morts : détection fiable.** Le CNN + LSTM atteint une AP d'environ 0,58 en 2021, pour un hasard à 0,023
  (**×25**). La matrice de confusion montre 164 morts trouvés sur 245, avec un rappel de 67 %.
- **La mémoire temporelle aide** : le CNN seul tombe à environ 0,41, contre 0,54 à 0,58 pour LSTM, GRU et TCN. Un arbre absent
  en 2021 est bien plus facile à reconnaître quand on se « souvient » qu'il était là en 2019 et 2020. C'est le rôle de $h_t$.
- **Le ML classique échoue** : environ 0,05 à 0,07. Les statistiques d'intensité ne suffisent pas, il faut apprendre sur l'image.
- **LSTM, GRU et TCN sont équivalents**, à l'intérieur des intervalles de confiance. Le LSTM est retenu comme modèle principal :
  il a le meilleur F1 macro.
- **Dépérissants (alerte un an avant) : signal faible.** L'AP vaut environ 0,04 à 0,05 pour un hasard à 0,023, soit ×2. L'intervalle
  de confiance touche presque le hasard, et aucune architecture ne se distingue.
""")

md(r"""
## 6.8 Alerte précoce : à quoi sert le score « dépérissant » ?
On classe les arbres debout en 2020 du plus suspect au moins suspect, puis on inspecte les *k* % premiers.
On compte alors combien de ceux qui sont réellement morts en 2021 sont trouvés.
""")
code(r"""
pr = pd.read_csv(DEP / 'predictions_test_cnn_lstm.csv')
d = pr[pr.etat_2020.isin([0, 1])]
yy = (d.etat_2020 == 1).to_numpy(); o = np.argsort(-d['p_dépérissant_2020'].to_numpy())
display(pd.DataFrame([{'arbres inspectés': f'{k:.0%} ({int(len(d) * k)})',
                       'futurs morts trouvés': f"{yy[o[:int(len(d) * k)]].sum()} / {yy.sum()}",
                       'rappel': f"{yy[o[:int(len(d) * k)]].mean() * int(len(d) * k) / yy.sum():.0%}",
                       'gain vs hasard': f"×{yy[o[:int(len(d) * k)]].mean() / yy.mean():.1f}"} for k in (0.05, 0.10, 0.20, 0.30)]))
""")
md(r"""
**Lecture** : en inspectant les 20 % d'arbres les plus suspects, on trouve **46 %** des arbres qui mourront l'année
suivante, soit environ 2,3 fois mieux qu'au hasard. C'est utile pour **prioriser des visites terrain**, pas pour un diagnostic.

**Pourquoi le dépérissement est si difficile à voir ?**
1. **Résolution spectrale** : en RGB, un olivier stressé reste vert-gris. Le stress se voit d'abord dans le **proche infrarouge**
   (NDVI), absent d'OQDS.
2. **Étiquettes bruitées** : « dépérissant » signifie « disparu l'année suivante ». Un arbre sain peut être arraché pour une
   replantation, et certains arbres semblent déjà dégradés dès 2020 (§6.2).
3. **Décalage géométrique de 3 à 11 m** entre les dates : sur un patch de 16 m, le voisinage change d'une date à l'autre.
""")

md(r"""
## 6.9 Carte d'alerte (zone de Test, 2020 → 2021)
""")
code(r"""
s20 = seuils_f1(yv, P['CNN + LSTM'][0])['dépérissant']
fig, ax = plt.subplots(1, 2, figsize=(16, 7), sharex=True, sharey=True)
sc = ax[0].scatter(pr.x, pr.y, c=pr['p_dépérissant_2020'], s=2, cmap='YlOrRd', vmax=np.quantile(pr['p_dépérissant_2020'], .99))
plt.colorbar(sc, ax=ax[0], label='P(dépérissant) en 2020')
m = pr.etat_2020 == 1
ax[0].scatter(pr.x[m], pr.y[m], s=14, facecolors='none', edgecolors='b', lw=.8, label='réellement mort en 2021')
ax[0].set_title('Score de dépérissement 2020 (CNN + LSTM)'); ax[0].legend(loc='lower left')
ax[1].scatter(pr.x, pr.y, c='lightgrey', s=2)
mm = (pr['p_mort_2021'] >= seuils_f1(yv, P['CNN + LSTM'][0])['mort']).to_numpy(); vrai = (pr.etat_2021 == 2).to_numpy()
for masque, coul, mk, lab in [(mm & ~vrai, 'orange', '.', 'fausse alerte'), (vrai & ~mm, 'k', 'x', 'mort manqué'), (mm & vrai, 'g', 'o', 'mort trouvé')]:
    ax[1].scatter(pr.x[masque], pr.y[masque], s=12, c=coul, marker=mk, label=f'{lab} ({masque.sum()})')
ax[1].set_title('Arbres morts en 2021 (CNN + LSTM, seuil choisi sur la Validation)'); ax[1].legend(loc='lower left')
for a in ax: a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.show()
""")
md(r"""
**Lecture** :
- Les vrais morts du Test sont concentrés dans **environ 5 foyers**. Cela explique la largeur des intervalles de confiance :
  le *bootstrap* tire des blocs, et un seul foyer pèse lourd.
- **À droite** : les 5 foyers sont retrouvés (164 morts trouvés en vert, 73 manqués). Les 241 fausses alertes (orange) sont
  **réparties dans d'autres parcelles**, parfois en petits groupes. Elles peuvent venir de tailles, d'ombres ou de décalages
  entre dates : une vérification terrain ou drone reste nécessaire.
- **À gauche** : le score de dépérissement 2020 est diffus. Les foyers de 2021 (bleu) ne ressortent pas nettement,
  ce qui illustre visuellement le signal faible du §6.8.
""")

md(r"""
## 6.10 Interprétabilité : Grad-CAM
Grad-CAM calcule le gradient du score d'une classe par rapport à la dernière carte de caractéristiques du CNN. Il montre
ainsi **quelles zones de quelle image** ont pesé dans la décision (ligne du bas, rouge = décisif).
""")
code(r"""
display(Image(filename=str(DEP / 'gradcam.png'), width=1150))
""")
md(r"""
**Lecture** :
- **« Mort en 2021 »** : la chaleur est concentrée **sur l'image 2021**, sur le sol nu laissé par l'arbre disparu.
  Les images 2019 et 2020, où la couronne est visible, servent de mémoire, avec peu de chaleur. Le réseau a donc appris la bonne règle.
- **« Dépérissant en 2020 »** : la chaleur porte surtout sur **2019** et sur des zones diffuses. Le réseau compare
  2019 et 2020, mais sans motif net, ce qui est cohérent avec un signal faible.
- **« Sain »** : il y a peu d'activation, sauf sur les bords noirs (artefacts de recalage). C'est une limite à signaler.
""")

md(r"""
## 6.11 Tentative d'amélioration : *transfer learning* depuis le Siamese v2
L'encodeur CNN a été initialisé avec celui du Siamese v2, déjà entraîné à voir les disparitions, puis affiné avec un
*learning rate* 10 fois plus faible (1e-4). Ce n'est **pas retenu** :
- critère Validation 0,13, **inférieur** au CNN + LSTM entraîné de zéro (0,14 à 0,18) ;
- AP dépérissant 2020 sur le Test : 0,055, contre 0,043, une différence **à l'intérieur des intervalles de confiance** ;
- **arrêté après une graine** : la Validation, seule autorisée pour choisir, ne justifiait pas les 2 autres.
""")

md(r"""
## 6.12 Entraînement poussé au maximum (demande : « pousser chaque modèle au maximum »)

Chaque modèle a été réentraîné avec un budget beaucoup plus grand. Les sorties sont **séparées** : les modèles officiels
ne sont pas écrasés.

| Modèle | Entraînement officiel | Entraînement poussé |
|---|---|---|
| CNN + LSTM / GRU / TCN / CNN seul | 20 époques max, patience 4, *ReduceLROnPlateau* | **40 époques max, patience 12, LR cosinus** (3 graines) |
| Siamese v2 (tâche A) | 40 époques max, patience 7 | **100 époques max, patience 20** |
| YOLO11n (tâche B) | 40 époques, patience 10 | **+60 époques** depuis le meilleur modèle, lr0 0,0005, patience 20 |
| Faster R-CNN (tâche B) | 10 époques | **+15 époques**, SGD + LR cosinus, patience 6 |

**Règle inchangée** : pour chaque architecture, on garde l'ancien ou le nouveau modèle **selon la Validation**. Le Test
n'est lu qu'à la fin, pour rendre compte des résultats.
""")
code(extraire("deperissement_temporel.py", ["critere"]) + r"""


from sklearn.metrics import balanced_accuracy_score, accuracy_score
lig = []
for arch, nom in [('lstm', 'CNN + LSTM'), ('gru', 'CNN + GRU'), ('tcn', 'CNN + TCN'), ('cnn', 'CNN seul')]:
    crit = {}
    for dossier, lib in [('modeles', 'officiel'), ('modeles_max', 'poussé')]:
        d = [np.load(DEP / dossier / f'pred_{arch}_s{g}.npz') for g in (0, 1, 2)]
        pv, pt = np.mean([x['val'] for x in d], 0), np.mean([x['test'] for x in d], 0)
        s = seuils_f1(yv, pv); pred = np.stack([decider(pt[:, t], s) for t in range(3)], 1)
        m20, mt = yt[:, 1] != IGN, yt != IGN
        crit[lib] = critere(yv, pv)
        lig.append({'modèle': nom, 'entraînement': lib, 'critère Val': crit[lib],
                    'AP mort 2021 (Test)': average_precision_score(yt[:, 2] == 2, pt[:, 2, 2]),
                    'AP dépér. 2020 (Test)': average_precision_score(yt[m20, 1] == 1, pt[m20, 1, 1]),
                    'accuracy': accuracy_score(yt[mt], pred[mt]), 'accuracy équilibrée': balanced_accuracy_score(yt[mt], pred[mt])})
    choix = 'poussé' if crit['poussé'] > crit['officiel'] else 'officiel'
    for l in lig[-2:]: l['retenu (Val)'] = '✅' if l['entraînement'] == choix else ''
pousse = pd.DataFrame(lig).set_index(['modèle', 'entraînement']).round(3)
print(f"Accuracy d'un modèle qui répond toujours « sain » : {(yt[yt != IGN] == 0).mean():.3f}")
display(pousse)
""")
md(r"""
**Pourquoi l'accuracy n'est pas la bonne métrique ici** : 98,4 % des cas sont « sain ». Un modèle qui répond toujours
« sain » obtient donc 98,4 % d'accuracy sans rien détecter. L'**AP** et l'**accuracy équilibrée**, qui donne le même
poids aux 3 classes, mesurent la vraie qualité.
""")
code(r"""
R2 = json.loads((DEP / 'modeles_max' / 'resultats_test.json').read_text(encoding='utf-8'))['modeles']
display(pd.DataFrame({n: {'AP mort 2021 [IC95]': f"{m['ap_mort_2021']:.3f} [{m['ic95']['ap_mort_2021'][0]:.3f} ; {m['ic95']['ap_mort_2021'][1]:.3f}]",
                          'AP dépér. 2020 [IC95]': f"{m['ap_deperissant_2020']:.3f} [{m['ic95']['ap_deperissant_2020'][0]:.3f} ; {m['ic95']['ap_deperissant_2020'][1]:.3f}]",
                          'AP mort par graine': ' / '.join(f"{g['mort']:.2f}" for g in m['graines'])}
                      for n, m in R2.items() if 'ML' not in n}).T)
""")
md("### Courbes de Validation : jusqu'où l'entraînement est-il utile ?")
code(r"""
fig, ax = plt.subplots(1, 4, figsize=(20, 4.2))
for arch, c in [('lstm', 'C0'), ('gru', 'C1'), ('tcn', 'C2'), ('cnn', 'C7')]:
    for g in (0, 1, 2):
        h = pd.read_csv(DEP / 'modeles_max' / f'historique_{arch}_s{g}.csv')
        ax[0].plot(h.epoch, h.val_critere, c=c, alpha=.7, label=arch.upper() if g == 0 else None)
        b = h.val_critere.idxmax(); ax[0].scatter(h.epoch[b], h.val_critere[b], c=c, marker='*', s=90, zorder=3)
ax[0].set_title('Dépérissement : critère Val (★ = meilleure époque)'); ax[0].set_xlabel('époque'); ax[0].legend()
RUN = ROOT / 'outputs/runs'
h = pd.read_csv(RUN / 'max_v1/results/training_histories.csv'); h = h[h.config == 'v2_p32_bce']
for g, hg in h.groupby('seed'):
    ax[1].plot(hg.epoch, hg.val_pr_auc, alpha=.8, label=f'graine {g}')
    b = hg.val_pr_auc.idxmax(); ax[1].scatter(hg.epoch[b], hg.val_pr_auc[b], marker='*', s=90, zorder=3)
ax[1].set_title('Siamese v2 : PR-AUC Val (100 époques autorisées)'); ax[1].set_xlabel('époque'); ax[1].legend(fontsize=8)
y0 = pd.read_csv(DC / 'modeles/yolo11n/results.csv'); y1 = pd.read_csv(DC / 'modeles/yolo11n_max/results.csv')
k = 'metrics/mAP50-95(B)'
ax[2].plot(y0.epoch, y0[k], label='officiel'); ax[2].plot(y1.epoch + len(y0), y1[k], label='poussé (+60)')
ax[2].axhline(y0[k].max(), ls='--', c='grey', lw=.8); ax[2].set_title('YOLO11n : mAP50-95 Val'); ax[2].set_xlabel('époque'); ax[2].legend()
f0 = pd.read_csv(DC / 'resultats/frcnn_historique.csv'); f1 = pd.read_csv(DC / 'resultats/frcnn_max_historique.csv')
ax[3].plot(f0.epoque, f0.val_map50_95, 'o-', label='officiel'); ax[3].plot(f1.epoque, f1.val_map50_95, 'o-', label='poussé')
ax[3].axhline(f0.val_map50_95.max(), ls='--', c='grey', lw=.8); ax[3].set_title('Faster R-CNN : mAP50-95 Val'); ax[3].set_xlabel('époque'); ax[3].legend()
plt.tight_layout(); plt.show()
""")
md("### Les autres modèles : Siamese v2 (tâche A) et détecteurs (tâche B)")
code(r"""
sv = {lib: pd.read_csv(RUN / run / 'results/validation_selection.csv').set_index('name').loc['v2_p32_bce']
      for lib, run in [('officiel', 'improved_v1'), ('poussé', 'max_v1')]}
display(pd.DataFrame({lib: {'PR-AUC Val (meilleure graine)': v.val_pr_auc, 'meilleure époque': int(v.best_epoch), 'époques faites': int(v.epochs_run)}
                      for lib, v in sv.items()}).T.round(3))
det = pd.read_csv(DC / 'resultats/comparaison_test.csv').set_index('modele')
det = det.loc[['yolo11n', 'yolo11n_max', 'frcnn_mnv3', 'frcnn_mnv3_max'],
              ['val_map50_95', 'test_map50_95', 'ic95_map50_95', 'test_rappel', 'test_f1']]
det.index = ['YOLO11n officiel', 'YOLO11n poussé', 'Faster R-CNN officiel', 'Faster R-CNN poussé']
display(det.round(3))
""")
md(r"""
**Lecture** :
- **Dépérissement : les modèles à mémoire profitent de l'entraînement poussé.** Le **CNN + GRU poussé** devient le meilleur
  modèle, sur la Validation comme sur le Test. Son AP mort 2021 vaut **0,657** (contre 0,56), et la borne basse de son IC
  s'éloigne nettement du hasard. Le CNN + LSTM passe de 0,585 à 0,624.
- **Le CNN seul** progresse sur le Test (0,41 → 0,49) mais **recule sur la Validation** : on garde donc l'officiel. C'est la règle,
  même quand le Test semble dire le contraire.
- **Siamese v2, YOLO11n et Faster R-CNN : aucun gain réel.** La meilleure époque reste précoce (époques 4 à 13 pour le Siamese,
  alors que 100 étaient autorisées), puis la Validation stagne ou baisse : c'est du **surapprentissage**. Pour YOLO, le gain
  de +0,002 sur la Validation est du bruit, et le Test baisse (0,545 → 0,516). **Les modèles officiels sont conservés.**
- **Conclusion** : pousser l'entraînement a été utile pour LSTM et GRU. Avec une patience de 4, ils s'arrêtaient après 7 à 11
  époques. Avec une patience de 12 et un LR cosinus, certaines graines trouvent un meilleur point plus tard (GRU graine 0 :
  époque 31). Ailleurs, l'*early stopping* avait déjà trouvé le meilleur point. Continuer plus longtemps n'apprend plus
  rien de général : le modèle mémorise le Train.
""")

md(r"""
## 6.13 Bilan de l'objectif principal

| Question | Réponse | Preuve |
|---|---|---|
| Détecter les oliviers **morts** dans le temps ? | ✅ **Oui, de façon fiable** | AP 0,58 (LSTM officiel) → **0,66 (CNN + GRU poussé)**, hasard 0,02 |
| La **mémoire temporelle (LSTM / GRU)** est-elle utile ? | ✅ **Oui** | AP mort : 0,41 (CNN seul) → 0,62 à 0,66 (LSTM / GRU poussés) |
| Le Deep Learning est-il nécessaire ? | ✅ **Oui** | ML classique : AP 0,05 à 0,07 |
| Détecter les **dépérissants** avant leur mort ? | ⚠️ **Partiellement** | ×2 à ×3 le hasard (GRU poussé : 0,07) : utile pour prioriser, pas pour diagnostiquer |
| Pousser l'entraînement au maximum aide-t-il ? | ⚠️ **Seulement pour LSTM / GRU** | Siamese, YOLO, Faster R-CNN : surapprentissage, modèles officiels conservés (§6.12) |
| Distinguer « mort sur pied » et « arraché » ? | ❌ Non | indiscernables en RGB à 0,5 m, aucune étiquette |

**Pour aller plus loin** : images avec proche infrarouge (Sentinel-2, PlanetScope : NDVI), plus de dates (une par saison),
et des étiquettes terrain de dépérissement (symptômes de *Xylella*, défoliation).
""")

# =====================================================================================================================
md(r"""
---
# PARTIE 7 — Tâche B : détection de couronnes d'olivier (OliveTreeCrownsDb)

## 7.1 Nettoyage : audit des annotations
Script : `scripts/couronnes_donnees.py audit`. On y contrôle :
- la lisibilité des images ;
- la concordance entre les labels YOLO et VOC ;
- les doublons ;
- les annotations orphelines.
""")
code(r"""
display(pd.Series({k: audit[k] for k in ('illisibles', 'images_sans_yolo', 'images_sans_voc', 'images_avec_0_boite', 'ecarts_nombre_yolo_voc',
                                         'concordance_yolo_voc_iou_min_global', 'annotations_orphelines')}).to_frame('résultat'))
""")
md(r"""
## 7.2 Préparation : un découpage géographique sans fuite
**Problème** : les photos d'un même vol se recouvrent à environ 85 %. La même couronne apparaît donc sur plusieurs photos. Un découpage aléatoire des tuiles placerait **le même arbre** en Train et en Test.

**Solution** (`couronnes_donnees.py partition`) :
- on calcule l'**emprise au sol** de chaque tuile à partir du GPS RTK, du cap et de l'altitude ;
- on découpe le terrain en **bandes géographiques** ;
- on ajoute un **tampon de 6 m** entre les bandes, et les tuiles qui tombent dans le tampon sont exclues.
""")
code(r"""
part = pd.read_csv(DC / 'partitions/partition_6x6.csv')
display(part.groupby('split').agg(tuiles=('fichier', 'size'), photos=('photo_source', 'nunique'), boites=('n_yolo', 'sum')))
display(Image(filename=str(DC / 'figures/partition_emprises_au_sol_6x6.png'), width=750))
print(open(DC / 'configurations/donnees_yolo.yaml', encoding='utf-8').read())
""")

md(r"""
## 7.3 Entraînement — Modèle 1 : détecteur de référence sans apprentissage
On calcule un indice de végétation (désaturation), on applique un **seuillage d'Otsu**, puis on cherche les **maxima locaux**. Chaque maximum devient une boîte.

Les paramètres sont cherchés sur une grille de 24 configurations, sur la Validation.
""")
code(r"""
display(pd.read_csv(DC / 'resultats/reference_recherche_validation.csv').sort_values('val_map50_95', ascending=False).head(8).round(4))
""")

md(r"""
## 7.4 Entraînement — Modèle 2 : YOLO11n (CNN de détection en une passe)
**Principe** :
- l'image est redimensionnée à 640×640 ;
- un **backbone CNN** extrait des cartes de caractéristiques à plusieurs échelles ;
- une **tête** prédit, en chaque point, une boîte `(cx, cy, w, h)` et un score.

**Transfer learning** : on part des poids appris sur **COCO** (des millions d'images) et on ne fait qu'**affiner** le réseau sur nos 791 tuiles. Entraîner de zéro serait impossible avec si peu de données.

Fonctions de perte :
- `box_loss` : localisation (IoU entre boîtes) ;
- `cls_loss` : présence ou absence d'un objet ;
- `dfl_loss` : précision des bords de la boîte.
""")
code(r"""
import yaml
args = yaml.safe_load(open(DC / 'modeles/yolo11n/args.yaml', encoding='utf-8'))
display(pd.Series({k: args.get(k) for k in ('model', 'epochs', 'imgsz', 'batch', 'optimizer', 'lr0', 'patience', 'seed', 'device',
                                             'hsv_h', 'hsv_s', 'hsv_v', 'degrees', 'translate', 'scale', 'fliplr', 'flipud', 'mosaic')}).to_frame('hyperparamètre'))
r = pd.read_csv(DC / 'modeles/yolo11n/results.csv'); r.columns = r.columns.str.strip()
fig, ax = plt.subplots(1, 4, figsize=(20, 4))
for a, (t_, v_) in zip(ax[:3], [('box_loss', 'Localisation'), ('cls_loss', 'Classification'), ('dfl_loss', 'Distribution Focal')]):
    a.plot(r.epoch, r[f'train/{t_}'], label='Train'); a.plot(r.epoch, r[f'val/{t_}'], label='Validation'); a.set_title(f'Perte {v_}'); a.legend()
ax[3].plot(r.epoch, r['metrics/mAP50(B)'], label='mAP50'); ax[3].plot(r.epoch, r['metrics/mAP50-95(B)'], label='mAP50-95')
ax[3].plot(r.epoch, r['metrics/precision(B)'], ':', label='précision'); ax[3].plot(r.epoch, r['metrics/recall(B)'], ':', label='rappel'); ax[3].set_title('Métriques Validation'); ax[3].legend()
for a in ax: a.set_xlabel('époque')
plt.tight_layout(); plt.show()
display(Image(filename=str(DC / 'modeles/yolo11n/train_batch0.jpg'), width=700))
""")
md("L'image ci-dessus montre un **lot d'entraînement augmenté** (mosaïque, couleurs, échelle) tel que le réseau le voit.")

md(r"""
## 7.5 Entraînement — Modèle 3 : Faster R-CNN MobileNetV3 (détecteur en deux étapes)
1. Un réseau de propositions (**RPN**) propose des régions candidates.
2. Chaque région est classée et sa boîte est affinée.

Ce détecteur est plus précis en général, mais plus lent. Il a lui aussi été pré-entraîné sur COCO. L'entraînement a été **interrompu vers l'époque 11** par manque de mémoire.
""")
code(r"""
fh = pd.read_csv(DC / 'resultats/frcnn_historique.csv'); display(fh.round(4))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
ax[0].plot(fh.epoque, fh.perte, 'o-'); ax[0].set_title('Faster R-CNN : perte Train')
ax[1].plot(fh.epoque, fh.val_map50, 'o-', label='mAP50'); ax[1].plot(fh.epoque, fh.val_map50_95, 'o-', label='mAP50-95'); ax[1].legend(); ax[1].set_title('Validation')
plt.show()
""")

md(r"""
## 7.6 Évaluation

**Métriques de la détection** :
- **IoU** = aire(intersection) / aire(union) entre la boîte prédite et la boîte réelle. Une détection est un vrai positif si l'IoU est ≥ 0,5.
- **AP** (*Average Precision*) : aire sous la courbe précision-rappel des détections. La **mAP50** est l'AP à IoU 0,5. La **mAP50-95** est la moyenne pour des seuils d'IoU allant de 0,5 à 0,95 : elle est plus exigeante sur la précision des contours.
- **NMS** (*Non-Maximum Suppression*) : supprime les boîtes qui se recouvrent sur un même arbre.

**Protocole** : le seuil de score est choisi sur la Validation (F1 maximal), puis le Test est lu **une seule fois**.
""")
code(r"""
sv = json.loads((DC / 'resultats/seuils_valides.json').read_text(encoding='utf-8'))
display(Markdown('**Validation (choix du modèle et du seuil)**'))
display(pd.DataFrame({m_: {**sv['modeles'][m_]['val'], **sv['modeles'][m_]['au_seuil_f1']} for m_ in sv['modeles']}).T.round(4))
C = pd.read_csv(DLF / 'tableau_comparatif_couronnes.csv', sep=';').head(3)
display(Markdown('**Test (lu une seule fois)**'))
display(C[['modele', 'val_map50_95_critere_choix', 'test_map50', 'ic95_map50', 'test_map50_95', 'test_precision', 'test_rappel', 'test_f1',
           'vp', 'fp', 'fn', 'ms_par_tuile_cpu', 'parametres', 'taille_mo', 'epoques', 'duree_entrainement_h']].round(3))
display(Image(filename=str(DLF / 'figures/couronnes_test_map_f1_ic95.png'), width=800))
""")
md(r"""
**Choix de YOLO11n** :
- il a la meilleure mAP50-95 sur la **Validation**, le critère fixé à l'avance ;
- il est **5 fois plus rapide** (35 ms par tuile contre 176) ;
- il est **7 fois plus léger** (2,6 M de paramètres contre 18,9 M).

Faster R-CNN fait +0,02 sur le Test, mais cet écart n'a pas été testé de façon appariée et son entraînement est incomplet.
""")
code(r"""
display(Markdown('**Typologie des erreurs sur le Test**')); display(pd.read_csv(DC / 'resultats/erreurs_test.csv'))
for f in ('BoxPR_curve.png', 'BoxF1_curve.png'):
    display(Image(filename=str(DC / 'modeles/yolo11n' / f), width=520))
""")
md(r"""
Pour YOLO11n, **137 des 168 couronnes manquées (82 %) touchent un bord de tuile** : ce sont des arbres coupés par le découpage. La correction est intégrée à l'inférence : les grandes images sont découpées en **tuiles chevauchantes**, puis les détections sont fusionnées.

## 7.7 Démonstration : détection réelle avec le modèle ONNX déployé
""")
code(r"""
import couronnes_inference as ci
modele_yolo = ci.charger_modele()
print('Modèle :', modele_yolo.info['nom'], '| seuil de score figé :', modele_yolo.seuil)
tuiles_test = part[(part.split == 'test') & (part.avec_couronnes)].fichier.sample(6, random_state=0).tolist()
fig, ax = plt.subplots(2, 3, figsize=(18, 8.5))
for a, n in zip(ax.flat, tuiles_test):
    out = ci.detecter(modele_yolo, CROWNS / '6x6/Images' / n)
    montrer_tuile(n, a, out['couronnes']); n_gt = int(part.set_index('fichier').loc[n, 'n_yolo'])
    a.set_title(f"{n} : {out['nb_couronnes']} détectées / {n_gt} annotées", fontsize=9)
plt.suptitle('Tuiles du TEST : vert = vérité terrain, rouge pointillé = YOLO11n'); plt.tight_layout(); plt.show()
""")
code(r"""
# Photo ENTIÈRE 5472×3648 : découpage en tuiles chevauchantes, puis fusion des détections
photo_test = part[part.split == 'test'].photo_source.iloc[0]
chemin = next((CROWNS / '1x1/Images').glob(photo_test + '.*'))
t0 = time.time(); out = ci.detecter(modele_yolo, chemin)
print(f"{chemin.name} : {out['tuiles']['nombre']} tuiles, {out['nb_detections_brutes_toutes_tuiles']} détections brutes -> {out['nb_couronnes']} couronnes après seuil et fusion, en {time.time() - t0:.1f} s")
print('Annotations réelles :', len(boites_yolo(CROWNS / '1x1/Labels' / (chemin.stem + '.txt'), 5472, 3648)))
fig, ax = plt.subplots(figsize=(16, 11)); montrer_tuile(chemin.name, ax, out['couronnes'], dossier='1x1')
ax.set_title(f'Photo entière {chemin.name} — vert : vérité, rouge : YOLO11n ({out["nb_couronnes"]} couronnes)'); plt.show()
""")
code(r"""
for f in ('exemples_couronnes_manquees.png', 'exemples_fausses_detections.png', 'exemples_doubles_detections.png'):
    display(Markdown(f'**{f}**')); display(Image(filename=str(DC / 'figures' / f), width=900))
""")

# =====================================================================================================================
md(r"""
---
# PARTIE 8 — Reproductibilité, déploiement, conclusion

## 8.1 Contrôles automatiques de reproductibilité
Le script `scripts/verification_dl_finale.py` réinfère les modèles, recalcule toutes les métriques et vérifie les empreintes sha256 des fichiers de modèles.
""")
code(r"""
ctl = pd.read_csv(DLF / 'verification/controles.csv')
print(ctl.resultat.value_counts().to_dict()); display(ctl.groupby('famille').resultat.value_counts().unstack(fill_value=0))
display(ctl.head(15))
""")
md(r"""
## 8.2 Déploiement (architecture logicielle)
```
Utilisateur ─► Backend Spring Boot (services/backend-springboot) ─► API FastAPI (services/inference_api)
                                                                       ├─ contrôle d'entrée (olv6_multisource.py) : refuse les images hors domaine
                                                                       ├─ Siamese v2 ONNX + garde-fous (olv6_inference.py)
                                                                       └─ YOLO11n ONNX + tuilage (couronnes_inference.py)
```
Le **contrôle d'entrée** route chaque image vers l'une de ces catégories :
- `IN_DOMAIN` : l'image est analysée ;
- `EXPLORATORY` : désactivé par défaut ;
- `SPECIALIZED_MODEL_REQUIRED` ou `REJECTED` : aucun score n'est produit.

Une image drone en réflectance (OLEA-PRED), par exemple, est **refusée** au lieu de recevoir un score sans valeur.

## 8.3 Conclusion

| | **Objectif principal — CNN + LSTM / GRU** | Tâche A — Siamese CNN v2 | Tâche B — YOLO11n |
|---|---|---|---|
| Données | OQDS, 3 dates : 71 586 arbres × 3 états | OQDS : 71 956 arbres, 2,9 % de positifs | CrownsDb : 1 234 tuiles, 6 532 boîtes |
| Nettoyage | étiquettes incohérentes exclues, vérification de la texture | doublons, patches noirs, bords | audit YOLO/VOC, orphelins |
| Préparation | séquences de 3 patches 32×32, `ignore_index`, poids de classes | patches 32×32, normalisation sur le Train, blocs de 250 m | bandes au sol avec tampon de 6 m, letterbox 640 |
| Modèles comparés | 6 (2 ML, LSTM, GRU, TCN, CNN seul) × 3 graines, entraînement officiel et poussé | 6 (règles, ML, TCN, 2 CNN) | 3 (référence, YOLO, Faster R-CNN) |
| Résultat Test | **morts : AP 0,66** (GRU poussé ; hasard 0,02) ; dépérissants : ×2 à ×3 le hasard | **PR-AUC 0,49**, F1 0,48, rappel 72 % | **mAP50 0,84**, F1 0,82, 35 ms par tuile |
| Déploiement | carte d'alerte, Grad-CAM | ONNX, garde-fous, API | ONNX, tuiles chevauchantes, API |

## 8.4 Limites
1. Le Test OQDS a été consulté plusieurs fois, donc 0,49 est **optimiste**. La validation croisée par région donne 0,14 à 0,40.
2. Le Siamese **n'a pas été validé au Maroc**, faute de paire temporelle annotée.
3. Le détecteur a été entraîné sur **un seul vol**, une seule parcelle et une seule date.
4. Une seule graine par détecteur. Faster R-CNN, poussé à 18 époques, plafonne au niveau de YOLO (§6.12).
5. **Aucun modèle ne diagnostique une maladie** : ils détectent une disparition et localisent des couronnes.
6. **Dépérissement précoce** : seulement ×2 le hasard en RGB. « Dépérissant » signifie « disparu l'année suivante » (étiquette bruitée), et « mort » regroupe mort sur pied et arraché.

## 8.5 Perspectives
- Ajouter le proche infrarouge (NDVI : Sentinel-2, PlanetScope) et davantage de dates pour le dépérissement.
- Annoter une paire temporelle au Maroc.
- Ajouter un deuxième vol drone annoté.
- Intégrer la date 2020 dans le Siamese, qui a donné un gain dans l'ablation.
- Utiliser plusieurs graines pour les détecteurs. Plus d'époques n'aident pas (§6.12), il faut plus de données.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = ROOT / "OLV6_Notebook_Cours.ipynb"
nbf.write(nb, out)
print("Écrit :", out, "|", len(cells), "cellules")
