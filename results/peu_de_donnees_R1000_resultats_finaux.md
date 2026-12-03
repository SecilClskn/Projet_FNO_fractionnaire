# Peu_de_donnees R1000 — résultats finaux (RunPod, 02-03/12/2026)

Données : `burgers_li_regenere_v1000_r1024_N2048.mat` (régénérées, recette Li et al. 2020, ν = 0,001, T = 1, 1024 points).
Code : leur Notebook 3 tel quel (`runpod/run_peu_de_donnees.py`), 500 epochs, graines 42 / 108 / 888, test = 200 dernières.
« Corrigé » = échelle s sans relu (une dérivée ne peut plus mourir). 60 entraînements, GPU RTX A5000.

Erreur relative L2 sur le test (%), moyenne des 3 graines (± écart-type). Gain = baisse d'erreur par rapport au FNO seul.

| n_train | σ | FNO seul | Entiers figés | β appris (leur DEL-FNO) | Entiers corrigé | β appris corrigé | Publié (leurs données) FNO / DEL |
|---|---|---|---|---|---|---|---|
| 125 | 0 | 18,48 (± 0,20) | 18,22 (± 0,60) · +1,4 % | 18,21 (± 0,55) · +1,5 % | 18,21 (± 0,58) · +1,5 % | 18,25 (± 0,60) · +1,3 % | 11,00 / 10,99 |
| 500 | 0 | 9,08 (± 0,26) | 8,88 (± 0,15) · +2,3 % | 8,89 (± 0,17) · +2,2 % | 8,81 (± 0,07) · +3,0 % | 8,87 (± 0,13) · +2,4 % | 2,80 / 2,91 |
| 1000 | 0,05 (propre) | 5,45 (± 0,47) | 5,46 (± 0,29) · −0,2 % | 5,49 (± 0,35) · −0,8 % | 5,46 (± 0,31) · −0,2 % | 5,49 (± 0,34) · −0,9 % | 1,615 / 1,490 |
| 1000 | 0,05 (test bruité) | 5,60 | 5,60 · 0,0 % | 5,64 · −0,8 % | 5,59 · +0,1 % | 5,63 · −0,5 % | — |
| 1800 | 0 | 2,70 (± 0,26) | 2,59 (± 0,11) · +4,3 % | 2,60 (± 0,16) · +3,7 % | 2,58 (± 0,11) · +4,7 % | 2,59 (± 0,08) · +4,4 % | 0,541 / 0,505 |

## Par graine (test propre, %)

| n | Modèle | g42 | g108 | g888 |
|---|---|---|---|---|
| 125 | FNO seul | 18,32 | 18,42 | 18,70 |
| 125 | Entiers / β appris | 18,44 / 18,61 | 18,67 / 18,45 | 17,54 / 17,58 |
| 500 | FNO seul | 8,80 | 9,31 | 9,14 |
| 500 | Entiers / β appris | 8,81 / 8,71 | 9,05 / 9,05 | 8,78 / 8,89 |
| 1000 σ 0,05 | FNO seul | 5,43 | 4,98 | 5,93 |
| 1000 σ 0,05 | Entiers / β appris | 5,41 / 5,48 | 5,19 / 5,15 | 5,77 / 5,84 |
| 1800 | FNO seul | 2,58 | 3,00 | 2,54 |
| 1800 | Entiers / β appris | 2,59 / 2,62 | 2,69 / 2,75 | 2,48 / 2,44 |

## Dérivées mortes (s = 0) — leur modèle « β appris » (relu)

| n | g42 | g108 | g888 |
|---|---|---|---|
| 125 | aucune | aucune | aucune |
| 500 | **D1 + D2** | **D1 + D2** | aucune |
| 1000, σ 0,05 | D1 | D1 | D1 |
| 1800 | **D1 + D2** | **D1 + D2** | **D1 + D2** |

Modèles corrigés à n = 1800 : s ≈ 0,01 à 0,08 (dérivées presque éteintes même sans relu).

## Ce qu'on en retient
1. **Entiers = β appris partout** (écarts ≤ 0,6 %, bien sous la variation entre graines) : apprendre l'ordre n'apporte rien, comme dans tous nos tests précédents.
2. **Avec bruit (σ = 0,05, n = 1000) : aucun gain** (−0,2 à −0,9 % propre ; 0 à −0,8 % bruité). On ne retrouve pas leur +7,7 %.
3. **Les gains sans bruit (+1,4 à +4,7 %) ne viennent pas des dérivées** :
   - n = 1800 : leur DEL-FNO a ses **deux dérivées mortes dans les 3 graines** (le modèle ne voit plus que u) et gagne quand même +3,7 % ;
     les corrigés gardent s ≈ 0,01-0,08, donc presque rien.
   - n = 500 : 2 graines sur 3 avec les deux dérivées mortes, même gain que les autres.
   - Le « gain » vient surtout d'une graine où le FNO seul tombe mal (n = 125 : g888 18,70 ; n = 1800 : g108 3,00).
     Hypothèse : à poids de départ différents (le DEL-FNO a une couche d'entrée plus large), le tirage aléatoire change ;
     l'écart reflète la variabilité entre initialisations, pas l'apport des dérivées.
4. **Corriger le relu ne change rien** : corrigé ≈ tel quel dans toutes les cases.
5. Nos erreurs sont 2 à 5× les leurs : données régénérées plus difficiles (cf. CLAUDE.md, paramètres sigma / tau / gamma / tspan inconnus). Comparaison entre modèles valable, comparaison avec leurs chiffres seulement indicative.

Test utile pour confirmer le point 3 : DEL-FNO avec s = 0 figé dès le départ (étape 3 du plan) — s'il fait pareil que DEL-FNO, le gain vient de l'initialisation.
