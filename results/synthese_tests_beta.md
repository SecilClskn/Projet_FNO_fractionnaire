# Synthèse des tests sur les β (Burgers ν = 0,1, 500 epochs, graine 42, sans bruit) — 17/11/2026

| Test | Plafond β ≤ 2 | lr des β | Erreur test | β1 | β2 |
| --- | --- | --- | --- | --- | --- |
| T2 (code de l'article) | oui | = réseau (bug OneCycle) | 0,061 % | 1,353 | 2,000 (gelé) |
| T3 | non (M_MAX = 5) | = réseau | 0,060 % | 1,350 | 1,977 |
| T4b | oui | 10× (1e-2) | 0,061 % | 1,702 | 2,000 (gelé) |
| T3b | non | 10× | 0,064 % | 1,716 | 2,001 |
| FNO sans dérivées | — | — | 0,074 % | — | — |

Trajectoire de β2 en T3b : 2,06 (ep 1) → 2,15 (ep 25) → 2,09 (75) → 2,00 (125-150) → 1,99-2,02 jusqu'à la fin.

Conclusions provisoires (1 graine, données propres) :
- Les dérivées aident toujours : 0,060-0,064 % contre 0,074 % pour le FNO seul.
- L'erreur ne dépend presque pas de la valeur des β (0,060-0,064 %, sans doute du bruit d'entraînement).
- β2 libre revient vers 2 (= ordre de la PDE) : pas de β* nettement sous m sur données propres.
- β1 dépend du learning rate (1,35 vs 1,70), pas du plafond : sa valeur finale reflète le réglage d'entraînement.
- Le plafond gelait β2 dès l'epoch 1 (le gradient le pousse au-dessus de 2 au début).
