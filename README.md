# VICReg From Scratch

Implémentation from scratch (PyTorch) de **VICReg** (*Variance-Invariance-Covariance
Regularization for Self-Supervised Learning*, Bardes, Ponce & LeCun, ICLR 2022),
entraînée sur CIFAR-10, avec une expérience d'ablation qui mesure l'effet de chaque
terme de régularisation sur l'effondrement (*collapse*) des représentations.

## Le principe

Deux vues augmentées de la même image sont encodées séparément, puis une loss à
trois termes s'applique sur leurs embeddings :

- **Invariance** : rapproche les deux embeddings (ils doivent représenter la même image).
- **Variance** : maintient l'écart-type de chaque dimension au-dessus d'un seuil γ sur le batch,
  empêche l'effondrement vers un vecteur constant.
- **Covariance** : décorrèle les paires de dimensions, empêche la redondance d'information.

Contrairement à BYOL, SimSiam ou I-JEPA, VICReg n'a **ni stop-gradient, ni momentum
encoder, ni poids partagés obligatoires** : les deux branches sont entraînées par
backprop classique, en même temps. C'est la régularisation explicite (variance +
covariance) qui empêche le collapse, pas une astuce architecturale.

```
Image → deux vues augmentées (crop, couleur, flip, grayscale)
      → Encoder (CNN + global average pooling) partagé      → représentation y (256-d)
      → Expander (MLP, dimension plus grande)               → embedding z (512-d)
      → Loss = λ·Invariance + μ·Variance + ν·Covariance      (calculée sur z)
```

L'expander ne sert qu'à l'entraînement : c'est la représentation y que l'on garde.

## Deux formes de collapse

- **Collapse complet** : toutes les images donnent le même vecteur. L'écart-type de chaque
  dimension tombe à 0. C'est ce qu'empêche le terme de **variance**.
- **Collapse dimensionnel** : les vecteurs varient, mais toutes les dimensions bougent
  ensemble ; les embeddings n'occupent qu'un sous-espace de faible dimension. L'écart-type
  ne le voit pas. C'est ce qu'empêche le terme de **covariance**.

## Structure du projet

```
├── config.py          # architecture, hyperparamètres, coefficients de la loss, ablations
├── model.py           # Encoder (CNN) + Expander (MLP)
├── augmentations.py   # les deux vues augmentées
├── vicreg_loss.py     # invariance, variance, covariance
├── dataset.py         # CIFAR-10 : pré-entraînement (train/val) et sonde linéaire (train/test)
├── diagnostics.py     # mesures du collapse : écart-type, corrélation moyenne, rang effectif
├── train_vicreg.py    # pré-entraînement + runs d'ablation, logs JSON par epoch
├── linear_probe.py    # sonde linéaire sur l'encodeur gelé (+ baseline réseau aléatoire)
├── plot_results.py    # figures à partir des logs JSON
└── results/           # logs JSON, figures, sorties console (logs/)
```

## Protocole

Trois configurations, entraînées 10 epochs chacune avec la même graine :

| Config | Invariance | Variance | Covariance |
|---|---|---|---|
| `vicreg_full` | ✅ | ✅ | ✅ |
| `no_variance` | ✅ | ❌ | ✅ |
| `no_covariance` | ✅ | ✅ | ❌ |

**Diagnostics du collapse**, à chaque epoch, sur un split de validation de 5 000 images
tenu à l'écart du train, pour l'embedding z et la représentation y :

- **écart-type moyen par dimension** : tend vers 0 en cas de collapse complet ;
- **corrélation moyenne entre dimensions** (valeur absolue) : proche de 1 si les dimensions
  sont redondantes (collapse dimensionnel) ;
- **rang effectif** du spectre de covariance (Roy & Vetterli, 2007) : nombre « effectif »
  d'axes utilisés, entre 1 et la dimension (512 pour z, 256 pour y).

**Sonde linéaire** : l'encodeur (et l'expander) sont gelés à la dernière epoch. Un
classifieur linéaire est entraîné sur les features standardisées des 50 000 images de
train de CIFAR-10, sans augmentation, puis évalué sur les 10 000 images de test. Le
point de comparaison est le même réseau **non entraîné** (poids aléatoires).

## Résultats

### Diagnostics du collapse

![Diagnostics du collapse](results/ablation_collapse.png)

Valeurs à la dernière epoch :

| Config | z : std | z : corr | z : rang (/512) | y : rang (/256) |
|---|---|---|---|---|
| `vicreg_full` | 0.815 | **0.084** | **98.7** | **21.7** |
| `no_variance` | **0.003** | *bruit* | *bruit* | 1.5 |
| `no_covariance` | 1.003 | **0.999** | **1.0** | 5.6 |

- **Sans variance : collapse complet dès la première epoch.** L'écart-type de z vaut 0.012
  après une epoch, puis 0.003. La loss restante (invariance + covariance) est minimisée
  parfaitement par un vecteur constant : la distance entre les deux vues est nulle **et** la
  covariance aussi. Le terme de covariance ne protège donc pas du collapse complet. La
  corrélation et le rang de z sont alors calculés sur le bruit résiduel d'un vecteur quasi
  constant et ne sont pas interprétables (en pointillés sur la figure).
- **Sans covariance : collapse dimensionnel total.** L'écart-type est à la cible (≈ 1) : avec
  cette seule mesure, cette config paraît saine. Mais la corrélation moyenne vaut 0.999 et
  le rang effectif 1.0 : les 512 dimensions de z sont des copies d'une même valeur, z vit sur
  une droite. Le réseau satisfait la contrainte de variance en faisant varier toutes les
  dimensions ensemble.
- **VICReg complet** : écart-type qui monte vers γ, corrélation faible et décroissante, rang
  effectif croissant (≈ 99 dimensions effectives sur 512).
- **La représentation y est moins riche que z** (rang ≈ 22 sur 256 pour `vicreg_full`) : la
  loss décorrèle z, pas y, donc rien ne force y à répartir son information sur toutes ses
  dimensions.

### Sonde linéaire

![Sonde linéaire](results/linear_probe.png)

| Réseau | y (représentation) | z (embedding) |
|---|---|---|
| Réseau aléatoire (non entraîné) | 47.4 % | 45.5 % |
| `vicreg_full` | **69.5 %** | 66.5 % |
| `no_variance` | 35.7 % | 40.3 % |
| `no_covariance` | 60.1 % | 40.6 % |

Précision sur les 10 000 images de test, hasard à 10 %.

- **VICReg apprend des features utiles sans aucun label** : +22 points sur le réseau aléatoire.
- **y est meilleur que z** (69.5 contre 66.5), comme dans le papier : l'expander spécialise z
  pour la loss, la représentation y garde une information plus générale.
- **Le collapse complet détruit l'information** : sans variance, la sonde fait moins bien
  qu'un réseau aléatoire.
- **Sans covariance, le collapse est surtout absorbé par l'expander** : z (rang 1) tombe à
  40.6 %, mais y atteint encore 60.1 %, au-dessus du réseau aléatoire. Le terme de covariance
  apporte quand même 9 points sur y (69.5 contre 60.1).

Diagnostics et sonde sont complémentaires : un rang effectif bas ne signifie pas une
absence totale d'information. Le rang mesure comment la variance se répartit entre les axes ;
la sonde standardise chaque dimension et peut exploiter des directions de très faible variance
(c'est pourquoi y de `no_covariance`, de rang ≈ 6, atteint 60 %).

## Simplifications par rapport au papier original

- **CNN léger** (3 blocs conv, 256-d en sortie) au lieu d'un ResNet-50, expander 512-d
  au lieu de 8192-d.
- **Augmentations adaptées à 32×32** : flou gaussien et solarisation retirés (pensés
  pour du 224×224), crop/couleur/flip/grayscale conservés.
- **10 epochs** au lieu de 1000, AdamW au lieu de LARS. Coefficients de loss
  (`λ=μ=25, ν=1`) repris tels quels du papier (section 4.2), sans grid search.

## Limites

- **Une seule graine** : pas de barres d'erreur. Les écarts importants (collapse, +22 points)
  sont nets ; les écarts plus fins (y contre z, 3 points) restent à confirmer
  (`--seeds 0 1 2`).
- **10 epochs** : `vicreg_full` n'a pas convergé (écart-type et rang encore en hausse), sa
  précision est donc une borne basse.
- Diagnostics calculés sur une vue augmentée du split de validation, sonde linéaire évaluée
  à la dernière epoch, sans réglage de ses hyperparamètres.

## Installation et utilisation

```bash
pip install -r requirements.txt
python train_vicreg.py      # 3 configs d'ablation, 10 epochs (options --seeds, --epochs, --configs)
python linear_probe.py      # sonde linéaire sur chaque encodeur + réseau aléatoire
python plot_results.py      # figures dans results/
```

Testé sur **Google Colab (GPU T4)**. Le premier lancement télécharge CIFAR-10 (170 Mo).

## Références

- Bardes, Ponce & LeCun, *VICReg: Variance-Invariance-Covariance Regularization for
  Self-Supervised Learning*, ICLR 2022 ([arXiv:2105.04906](https://arxiv.org/abs/2105.04906))
- Roy & Vetterli, *The effective rank: A measure of effective dimensionality*, EUSIPCO 2007
