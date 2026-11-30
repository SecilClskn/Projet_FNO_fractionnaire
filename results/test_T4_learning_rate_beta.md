# Tests T4 et T4b — Learning rate des β (17/11/2026)

## T4 : quel learning rate reçoivent vraiment les β ? (sans entraînement)

| Moment | Reste du réseau | β | h_eff |
| --- | --- | --- | --- |
| Début | 4,0e-5 | 4,0e-5 | 4,0e-5 |
| Pic (30 %) | 1,0e-3 | 1,0e-3 | 1,0e-3 |
| Fin | 4,0e-9 | 4,0e-9 | 4,0e-9 |

=> Dans le Notebook1 de l'article, OneCycleLR reçoit un seul max_lr = 1e-3 et l'impose à tous les groupes :
les β n'ont PAS le learning rate 10× annoncé dans l'article (1e-2). Remarque R2 confirmée.
(Les Notebook2 et 3 des auteurs utilisent bien max_lr = [lr, lr_beta].)

## T4b : DEL-FNO avec max_lr = [1e-3, 1e-2, 1e-3], plafond β ≤ 2 gardé, 500 epochs, graine 42

| | T2 (code de l'article) | T4b (lr des β corrigé) |
| --- | --- | --- |
| Erreur test | 0,061 % | 0,061 % |
| β1 final | 1,353 | 1,702 |
| β2 final | 2,000 | 2,000 |

Trajectoire de β1 en T4b : ~0,95 jusqu'à l'epoch 200, puis 1,29 (225), 1,42 (250), 1,55 (300), 1,66 (350), 1,70 (425-500).

Conclusions :
- Même erreur avec deux β1 très différents : l'erreur est peu sensible à la valeur exacte de β1 ;
  la valeur finale dépend du chemin d'entraînement plutôt que d'un « vrai » meilleur ordre.
- Le 1,35 de T2 était un arrêt prématuré (learning rate qui tombe), pas une convergence.
- β1 se rapproche de β2 : redondance possible → test T5 avec un seul β.
- β2 reste à 2,000 même avec un learning rate 10× → plafond (test T3).
- Une seule graine : à confirmer.
