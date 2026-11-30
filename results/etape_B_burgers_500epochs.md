# Étape B — Reproduction Burgers (ν = 0,1), 500 epochs (test T2)

- Date : 17/11/2026 — Colab GPU — notebook : notebooks/Etape_B_reproduction_Burgers.ipynb
- Réglages de l'article (preset thuml), 500 epochs, 1 graine (42), sans bruit, β plafonné à 2

## Résultats (meilleure erreur relative L2 sur le test)

| Modèle | Nous | Article | β appris |
| --- | --- | --- | --- |
| FNO | 0,074 % | 0,065 % | — |
| DEL-FNO | 0,061 % | 0,055 % | 1,353 ; 2,000 |

Gain de DEL-FNO : **17,7 %** (article : 15 %). Reproduction réussie.
Temps : ~9 min (FNO), ~14 min (DEL-FNO).

## Trajectoire des β (DEL-FNO)

| Epoch | 1 | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400-500 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| β1 | 0,99 | 0,97 | 1,01 | 1,14 | 1,23 | 1,29 | 1,33 | 1,35 | 1,35 |
| β2 | 2,00 | 2,00 | 2,00 | 2,00 | 2,00 | 2,00 | 2,00 | 2,00 | 2,00 |

## Observations

- β1 monte de 1 à 1,35 : la 1re dérivée devient fractionnaire.
- β2 reste à 2,00 pile tout le long : compatible avec le plafond β ≤ 2 (remarque R1, test T3).
- Les β bougent surtout pendant la phase de learning rate haut de OneCycle (epochs ~85-350), puis se figent :
  ils suivent le même calendrier que le reste du réseau (remarque R2, test T4).
- Erreur de test très instable au milieu (2-4 % vers les epochs 50-250), puis descend à la fin : effet du learning rate haut.
