# Suivi RunPod — Peu_de_donnees R1000, partie 3

- Données : `burgers_li_regenere_v1000_r1024_N2048.mat` (régénérées le 02/12, recette Li et al. 2020)
- Case : n_train = 1000, σ = 0,05 ; 5 modèles × graines 42 / 108 / 888 = 15 entraînements ; test propre + test bruité
- Pod : RTX A5000, `/workspace/fno/`, lancé le 02/12 à 12 h 53 (heure de Paris)

| Heure (Paris) | Avancement | Remarque |
|---|---|---|
| 02/12 12:53 | 0 / 15 | lancement (FNO seul, graine 42) |
| 02/12 13:21 | 1 / 15 | FNO seul g42 : 5,432 % propre / 5,567 % bruité (21 min) |
| 02/12 15:32 | 5 / 15 | graine 42 complète (5 modèles), FNO seul g108 en cours. Durées : FNO 21 min, entiers 26 min, β appris 33 min → fin estimée ≈ 19 h 50 |

## Graine 42 (test propre / test bruité, %)

| Modèle | Propre | Bruité | β | s | Dérivée morte |
|---|---|---|---|---|---|
| FNO seul | 5,432 | 5,567 | — | — | — |
| Entiers figés (1 ; 2) | 5,410 | 5,553 | 1 ; 2 | 0 ; 1,35 | D1 |
| β appris | 5,483 | 5,638 | 0,83 ; 1,67 | 0 ; 1,41 | D1 |
| Entiers figés corrigé | 5,467 | 5,601 | 1 ; 2 | −0,01 ; 1,09 | aucune |
| β appris corrigé | 5,510 | 5,637 | 2,42 ; 1,65 | −0,79 ; −1,60 | aucune |

Repère publié (leurs données d'origine, test propre) : FNO 1,615 % / DEL-FNO 1,490 %. Nos données régénérées sont
nettement plus difficiles (≈ 5,4 %, train ≈ 0,2 % → fort surapprentissage).
| 02/12 16:02 | 7 / 15 | parties 1 et 2 lancées en parallèle sur le même pod (GPU ≈ 95 % au lieu de 9 %) ; la partie 3 va ralentir un peu |
| 02/12 16:54 | P3 : 8 / 15 ; P2 : 16 / 30 ; P1 : 1 / 15 | P2 n = 125 terminée ; fins estimées : P3 ≈ 20 h, P2 ≈ 20 h, P1 ≈ nuit (≈ 4 h du matin) |

## Partie 2, n_train = 125, σ = 0 (terminée, 3 graines, test propre, %)

| Modèle | g42 | g108 | g888 | Moyenne (± écart-type) |
|---|---|---|---|---|
| FNO seul | 18,32 | 18,42 | 18,70 | 18,48 (± 0,20) |
| Entiers figés (1 ; 2) | 18,44 | 18,67 | 17,54 | 18,22 (± 0,60) |
| β appris | 18,61 | 18,45 | 17,58 | 18,21 (± 0,55) |
| Entiers figés corrigé | 18,50 | 18,58 | 17,54 | 18,21 (± 0,58) |
| β appris corrigé | 18,58 | 18,61 | 17,56 | 18,25 (± 0,60) |

Gain apparent ≈ +1,4 % pour les 4 modèles à dérivées, mais il vient de la seule graine 888 (FNO 18,70) ; sur 42 et 108
le FNO seul est le meilleur. Aucune dérivée morte à n = 125. Repère publié (leurs données) : 11,00 / 10,99 %.

## Partie 3, graine 108 (en cours) : FNO 4,98 / entiers 5,19 / β appris 5,15 % (test propre) — le FNO seul est le meilleur.
## Partie 1, n = 1800 : FNO seul g42 = 2,57 % (repère publié 0,541 %).

| Heure (Paris) | Avancement | Remarque |
|---|---|---|
| 02/12 17:34 | P3 : 10 / 15 ; P2 : 18 / 30 ; P1 : 2 / 15 | graine 108 de la P3 terminée ; P3 et P2 ≈ 20 h ; P1 ≈ nuit |

## Partie 3, graine 108 (test propre / bruité, %)
FNO 4,980 / 5,198 ; entiers 5,192 / 5,407 (D1 morte) ; β appris 5,151 / 5,368 (D1 morte) ;
entiers corrigé 5,148 / 5,353 ; β appris corrigé 5,144 / 5,364. → le FNO seul est le meilleur sur cette graine.

## Partie 2, n = 500, graine 42 (en cours) : FNO 8,796 / entiers 8,805 (D1 morte) / β appris 8,712 % (**D1 et D2 mortes** :
s = 0 ; 0, donc le modèle n'utilise plus aucune dérivée — ses 1 % d'avance ne viennent donc pas des dérivées).
## Partie 1, n = 1800, graine 42 : FNO 2,575 / entiers 2,586 % (D1 morte).

| 02/12 18:06 | P3 : 11 / 15 ; P2 : 21 / 30 ; P1 : 2 / 15 | P3 FNO g888 = 5,925 / 6,025 % ; P2 n = 500 : graine 42 finie, FNO g108 = 9,310 % ; P1 « β appris » g42 en cours avec **s = 0 ; 0** (les 2 dérivées mortes, β = 1,82 ; 3,41 sans effet) |

P2 n = 500, graine 42 complète : FNO 8,796 / entiers 8,805 / β appris 8,713 (D1+D2 mortes) / entiers corrigé 8,797 / β appris corrigé 8,772 %.

| 03/12 10:25 | **TERMINÉ** : P3 15 / 15, P2 30 / 30, P1 15 / 15 | P3 finie ≈ 19 h 40 le 02/12, P2 ≈ 20 h 10, P1 ≈ 3 h 55 le 03/12. Résultats : `peu_de_donnees_R1000_resultats_finaux.md` |
