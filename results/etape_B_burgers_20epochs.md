# Étape B — Reproduction Burgers (ν = 0,1), premier test

- Date : 16/11/2026
- Notebook : notebooks/Etape_B_reproduction_Burgers.ipynb (Colab, GPU)
- Données : Burgers R10 (Li et al.), 1000 train / 200 test, résolution 1024
- Cadre : « départ u(x,0) → arrivée u(x,T) » (comme l'article)
- Réglages : preset thuml (AdamW, lr 1e-3, lr β 1e-2, batch 8, OneCycle), **20 epochs**, 1 graine (42), sans bruit

## Résultats (erreur relative L2 sur le test, meilleure valeur)

| Modèle | Paramètres | Erreur test | β appris |
| --- | --- | --- | --- |
| FNO | 221,9 K | 0,532 % | — |
| DEL-FNO | 222,0 K | 0,378 % | 0,989 ; 2,000 (départ 1,0 ; 2,0) |

Gain de DEL-FNO : **29,1 %**.
Article (500 epochs) : FNO ≈ 0,065 %, DEL-FNO ≈ 0,055 %.

## Évolution pendant l'entraînement (erreur test)

| Epoch | FNO | DEL-FNO | β (DEL-FNO) |
| --- | --- | --- | --- |
| 1 | 36,083 % | 45,141 % | 0,99 ; 2,00 |
| 5 | 8,924 % | 4,827 % | 0,98 ; 2,00 |
| 10 | 2,413 % | 3,639 % | 0,99 ; 2,00 |
| 15 | 1,349 % | 0,810 % | 0,99 ; 2,00 |
| 20 | 0,532 % | 0,378 % | 0,99 ; 2,00 |

Temps : ~26 s (FNO) et ~36 s (DEL-FNO) pour 20 epochs.

## Ce qu'on en retient

- DEL-FNO fait mieux que FNO à nombre de paramètres quasi égal : le gain vient des dérivées, pas de la taille.
- Erreurs ~8 fois plus grandes que l'article : normal avec 20 epochs au lieu de 500 (l'erreur baissait encore).
- Les β n'ont presque pas bougé : entraînement trop court (l'article : β stable après 200-400 epochs),
  pas de bruit, et β plafonné à 2 dans le code (m_max = 2.0).
- Une seule graine : à confirmer avec plusieurs graines.

## À faire ensuite

1. Relancer avec 500 epochs (~12-15 min par modèle).
2. Ajouter du bruit (σ = 0,05) : le gain doit augmenter et les β descendre.
3. Plusieurs graines (5) pour la présentation.
