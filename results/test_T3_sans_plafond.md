# Test T3 — DEL-FNO sans le plafond β ≤ 2 (17/11/2026)

Code du Notebook1 (learning rate de l'article), seul changement : m_max = 5 au lieu de 2. 500 epochs, graine 42, sans bruit.

| | T2 (plafond 2) | T3 (sans plafond) |
| --- | --- | --- |
| Erreur test | 0,061 % | 0,060 % |
| β1 final | 1,353 | 1,350 |
| β2 final | 2,000 (bloqué) | 1,977 (beta_raw = 1,977) |
| Échelles finales | — | 6,6 ; 70,6 |

Trajectoire de β2 en T3 : 2,01 (ep 1) → 2,02 (ep 25-100) → 2,00 (150) → 1,99 (175-225) → 1,98 (250-500).

Conclusions :
- Le plafond bloquait bien β2 : dès le début le gradient le pousse au-dessus de 2 ; avec clamp, son gradient devient nul
  et β2 reste gelé à 2,00 pour tout l'entraînement, même quand il aurait voulu redescendre.
- Sans plafond, β2 finit légèrement sous 2 (1,977) : dans le sens de β* < m, mais écart petit (1 graine, sans bruit).
- Erreur quasi identique : la valeur exacte des β compte peu pour l'erreur (comme T4b).
- Suite : T3b = sans plafond + bon learning rate (réglage des notebooks 2 et 3).
