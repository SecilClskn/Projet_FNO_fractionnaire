<!-- Copie du doc en ligne « Journal de bord » (https://claude.ai/artifact/T5rPnCq3Mnt8Mk84561m6V), mise à jour le 30/11/2026. La version en ligne fait foi. -->

# Journal de bord : remarques et tests (partie 1)

Nov 17, 2026 · @Secil

## Mode d'emploi

On note ici **tout ce qu'on remarque** (dans le code, l'article ou nos résultats) et **chaque test qu'on veut faire**, avec son statut. Ça servira directement pour la partie « critique » des présentations et du rapport.

- Une remarque = ce qu'on a vu, où (cellule, section de l'article), et pourquoi ça compte.
- Un test = la question posée, ce qu'on change, et ce qu'on s'attend à voir. On change **un seul réglage à la fois**.
- Les résultats chiffrés vont aussi dans `results/resultats.csv` du dossier projet.

## Les tests

**Les tests, dans l'ordre où on les lance.** Tous sur Burgers ν = 0,1, cadre « départ → temps T », sans bruit, graine 42.

| # | Test | Question | Ce qu'on change | Statut | Résultat |
| --- | --- | --- | --- | --- | --- |
| T1 | Reproduction, 20 epochs | Le code tourne-t-il, et DEL-FNO bat-il FNO ? | rien (réglages de l'article), 20 epochs | Fait | FNO 0,532 %, DEL-FNO 0,378 % (gain 29 %), β = 0,989 ; 2,000 |
| T2 | Reproduction, 500 epochs | Retrouve-t-on les chiffres de l'article (0,065 % et 0,055 %) ? | 500 epochs | Fait | FNO 0,074 %, DEL-FNO 0,061 % (gain 17,7 %), β = 1,353 ; 2,000. Très proche de l'article (0,065 % et 0,055 %, gain 15 %) |
| T3 | Sans plafond β ≤ 2 | Le plafond à 2 bloque-t-il β₂ ? | M\_MAX = 5 au lieu de 2, on affiche beta\_raw, 500 epochs | Fait | Oui : β₂ monte à 2,01 dès l'epoch 1, puis redescend et finit à 1,977 (sous 2). Erreur 0,060 % (contre 0,061 %), β₁ = 1,35 inchangé |
| T4 | Learning rate des β | Les β apprennent-ils vraiment 10 fois plus vite que le reste ? | d'abord afficher les learning rates pendant l'entraînement ; si confirmé, corriger max\_lr de OneCycleLR et relancer | Fait | R2 confirmée. Avec la correction (T4b) : même erreur 0,061 %, mais β₁ = 1,702 au lieu de 1,353 ; β₂ toujours 2,000 |

Ce qu'on attend pour T3 : si β₂ monte au-dessus de 2, le plafond bloquait le modèle (surprenant, la théorie de l'article dit β\* < 2) ; s'il descend sous 2, on retrouve la prédiction de l'article ; s'il reste vers 2, c'est le bon compromis sans bruit.

**Tests suivants prévus :**

- [ ] **T4b** : learning rate des β corrigé (1e-2), plafond 2 gardé (fait, voir résultats)
- [ ] **T3** : sans plafond (M\_MAX = 5), code de l'article sinon
- [ ] **T8** : **β₁ fixé** (non appris) à 1,0 ; 0,5 ; 1,35 ; 1,7 ; 2,0, avec β₂ fixé à 2. Courbe erreur selon β₁ : plate = la valeur de β₁ compte peu, en creux = il existe un meilleur ordre. Le cas β₁ = 1 est le modèle « dérivées entières fixées » de la tâche 2. Explication possible si c'est plat : changer β revient à multiplier chaque fréquence par |ξ|^Δβ, ce que les poids de Fourier du FNO peuvent compenser sur les modes gardés
- [ ] **T5** : **un seul β**, sans plafond et avec le bon learning rate. Idée : avec deux β, ils se rejoignent parfois et donnent la même information (redondance), donc on ne sait plus lequel compte
- [ ] **T6** : plusieurs graines (au moins 3) pour les réglages qui comptent, puisque les β varient beaucoup d'une graine à l'autre (R5)
- [ ] **T7** : avec bruit (σ = 0,05)

**Plan après T8 (décidé le 17/11) :**

1. **Nos propres données** avec le générateur `src/generer_donnees.py` (prêt et vérifié) : des films complets sur une barre périodique, pour la chaleur (ordre 2), Burgers et Allen-Cahn (non linéaires), et la chaleur fractionnaire (ordre 1,5 connu). Nécessaire car le fichier Burgers de l'article n'a que le départ et l'arrivée, pas de film.
2. **Une autre règle simple, 3 graines** : FNO seul / dérivées entières fixées / dérivées fractionnaires apprises. Pour savoir si Burgers était un coup de chance (= tâche 2). Attention : la chaleur est exactement une multiplication de chaque vague, que le FNO sait faire seul ; il faut aussi une règle non linéaire.
3. **Tâche 1** : paires u(t) → u(t + δt), puis rollout, sur ces films.
4. **Tâche 3** : chaleur fractionnaire (le modèle retrouve-t-il l'ordre 1,5 ?), puis d'autres PDE fractionnaires.

## Remarques sur le code de l'article

**Deux réglages du code pourraient empêcher les β de bouger librement.** Ce sont des pistes à vérifier (tests T3 et T4), pas encore des conclusions.

### R1. β est plafonné à 2 (test T3)

- **Où** : cellule 8, `torch.clamp(self.beta_raw, 0.0, self.m_max)`, avec `m_max = 2.0`.
- **Ce qu'on a vu** : au test T1, β₂ est resté à 2,000 pile, alors que β₁ a légèrement bougé (0,989).
- **Pourquoi ça compte** : si le gradient pousse β₂ au-dessus de 2, la valeur affichée reste à 2 et le gradient devient nul : β₂ est coincé et ne peut plus redescendre. Le résultat « β\* ≤ 2 » serait alors en partie imposé par le code, pas seulement trouvé par l'apprentissage.
- **L'article** ne mentionne pas ce plafond.

### R2. Le learning rate des β n'est peut-être pas 10 fois plus grand (test T4)

- **Où** : cellule 18. L'optimiseur donne bien 10⁻² aux β et 10⁻³ au reste, mais le planificateur `OneCycleLR` reçoit un seul `max_lr = cfg.lr` (10⁻³).
- **Pourquoi ça compte** : dans PyTorch, une valeur unique de `max_lr` s'applique à tous les groupes de paramètres. Les β apprendraient donc au même rythme que le reste, alors que l'article dit 10 fois plus vite. Ça expliquerait en partie pourquoi ils bougent si peu.
- **À vérifier** en affichant les learning rates de chaque groupe pendant l'entraînement.

### R3. Remarques mineures

- L'échelle de chaque dérivée est codée comme `h_eff^(-β)`, avec `h_eff` appris, plutôt qu'un `s` libre comme dans l'article : l'échelle dépend donc aussi de β.
- Le plancher à 0 est logique : un β négatif serait une intégrale, plus une dérivée. On le garde.

### R4. Les deux notebooks des auteurs ne sont pas cohérents entre eux

- **Notebook1** (celui qu'on utilise, FNO contre DEL-FNO) : β plafonné à 2 par `clamp`, et learning rate des β écrasé par OneCycle (R1, R2).
- **Notebook2 et 3** (ceux des figures 2 et 3, validation de la théorie) : β = exp(γ), donc **pas de plafond**, et `max_lr = [lr, lr_beta]`, donc **le bon learning rate 10×**.
- Le Notebook1 ressemble à une version plus ancienne ou moins soignée du code.

### R5. Dans les runs sauvegardés des auteurs (Notebook2 et 3), les β sont très instables et dépassent souvent 2

Ce sont les sorties enregistrées dans leurs propres notebooks, avec 3 graines (42, 108, 888) par réglage :

| Burgers | Réglage | β finaux (graines 42 / 108 / 888) |
| --- | --- | --- |
| ν = 0,1 | sans bruit | (1,29 ; 2,32) / (1,95 ; 1,94) / (1,34 ; 2,04) |
| ν = 0,1 | bruit 0,05 | (0,65 ; 4,12) / (0,77 ; 2,13) / (2,10 ; 2,15) |
| ν = 0,1 | bruit 0,1 | (0,53 ; 2,09) / (0,63 ; 2,13) / (1,34 ; 2,11) |
| ν = 0,001 | sans bruit | (1,35 ; 2,80) / (0,47 ; 2,69) / (1,49 ; 2,16) |

- **β₂ dépasse souvent 2** (jusqu'à 4,28), alors que le résultat central de l'article est β\* < m = 2.
- **D'une graine à l'autre, les β changent énormément** pour le même réglage : on ne peut pas parler d'un « β optimal » bien défini.
- **Parfois les deux β se rejoignent** (1,95 et 1,94 ; 2,10 et 2,15) : les deux colonnes donnent alors presque la même information, comme on le voit dans T4b.
- Leurs graphiques font la **moyenne des β sur 3 graines**, ce qui cache cette dispersion.
- Les runs utilisent **2 β**, alors que la section 7.3 de l'article parle d'un seul β appris : à vérifier.
- Dans certains runs, les échelles affichées tombent à 0 et les β ne bougent plus : la dérivée est alors éteinte, et son β ne veut plus rien dire. À vérifier.

### R6. Dans les Notebook2 et 3, l'échelle passe par un ReLU : une dérivée peut s'éteindre pour de bon

- **Où** : `scale = F.relu(self.scale_)`, avec `scale_` initialisé à 1.
- **Pourquoi ça compte** : si `scale_` devient négatif, l'échelle vaut 0 **et son gradient aussi**. La colonne de cette dérivée est alors nulle, et ni l'échelle ni β ne reçoivent plus aucun gradient : la dérivée est éteinte définitivement (« ReLU mort »).
- **Ce qu'on voit dans leurs logs** : plusieurs runs affichent `scale=[0.0000, 0.0000]` dès l'epoch 200, avec des β qui ne bougent plus jusqu'à l'epoch 500. Dans ces runs, DEL-FNO n'utilise plus aucune dérivée, et les β « appris » affichés n'ont plus de sens. Pourtant, ils entrent dans les moyennes des figures 2 et 3.
- **À vérifier** : compter combien de runs finissent avec une échelle à 0.
- **À noter aussi** : ces notebooks utilisent `pct_start = 0.1` et un recuit en cosinus, contre `pct_start = 0.3` dans le Notebook1.

## Résultats obtenus

### T1, reproduction en 20 epochs (16/11/2026)

**DEL-FNO fait 29 % d'erreur en moins que FNO, à nombre de paramètres quasi égal.**

| Modèle | Paramètres | Erreur test | β appris |
| --- | --- | --- | --- |
| FNO | 221,9 K | 0,532 % | — |
| DEL-FNO | 222,0 K | 0,378 % | 0,989 ; 2,000 |

- Erreurs environ 8 fois plus grandes que l'article (0,065 % et 0,055 %) : normal en 20 epochs, l'erreur baissait encore.
- Les β n'ont presque pas bougé : voir les remarques R1 et R2.
- Une seule graine : à confirmer sur plusieurs graines (5 dans l'article).
- Détail complet : `results/etape_B_burgers_20epochs.md` dans le dossier projet.

### T2, reproduction en 500 epochs (17/11/2026)

**On reproduit l'article : DEL-FNO fait 17,7 % d'erreur en moins que FNO, comme les 15 % de l'article.**

| Modèle | Erreur test (nous) | Erreur test (article) | β appris |
| --- | --- | --- | --- |
| FNO | 0,074 % | 0,065 % | — |
| DEL-FNO | 0,061 % | 0,055 % | 1,353 ; 2,000 |

Temps sur GPU Colab : environ 9 min (FNO) et 14 min (DEL-FNO).

**Ce qu'on remarque sur les β :**

- **β₁ monte de 1 à 1,35** : la première dérivée devient fractionnaire, entre la pente et la courbure. Ce n'est pas l'ordre 1 de l'équation.
- **β₂ reste collé à 2,00 du début à la fin**, sans jamais bouger d'un centième. Très compatible avec le plafond à 2 (remarque R1) : à vérifier avec T3.
- **Les β bougent surtout entre les epochs 85 et 350**, quand le learning rate de OneCycle est haut, puis se figent à 1,35 dès l'epoch 350, quand il redescend. Ils suivent donc le même calendrier que le reste du réseau, ce qui va dans le sens de la remarque R2 (à confirmer avec T4).
- **L'erreur de test est très instable au milieu** (elle remonte jusqu'à 2-4 % entre les epochs 50 et 250) avant de descendre à la fin : c'est l'effet du learning rate haut de OneCycle. Il faut regarder la meilleure erreur, pas une epoch au hasard.

**Comparaison avec le run sauvegardé par les auteurs** (sorties enregistrées dans leur `Notebook1_del_NO.ipynb`, même graine 42) :

|  | Run des auteurs | Notre run | Tableau de l'article |
| --- | --- | --- | --- |
| FNO | 0,098 % | 0,074 % | 0,065 % |
| DEL-FNO | 0,083 % | 0,061 % | 0,055 % |
| β appris | 1,35 ; 2,00 | 1,353 ; 2,000 | non donné |

- **Les β sont identiques** à ceux des auteurs : même code, même graine.
- **Le run des auteurs fait moins bien que leur propre tableau** (0,098 % et 0,083 %) : les chiffres du tableau viennent sans doute d'un autre réglage ou d'une moyenne sur 5 graines.
- **Dans leur run Navier-Stokes 2D aussi, les deux β d'ordre 2 restent à 2,00 pile pendant 500 epochs**, alors que ceux d'ordre 1 bougent. Nouvel indice pour la remarque R1 (plafond).

### T4, learning rate des β (17/11/2026)

**Remarque R2 confirmée : le code donne aux β le même learning rate que le reste du réseau, pas 10 fois plus.**

| Moment | Reste du réseau | β | h\_eff |
| --- | --- | --- | --- |
| Début | 4,0e-5 | 4,0e-5 | 4,0e-5 |
| Pic (30 %) | 1,0e-3 | 1,0e-3 | 1,0e-3 |
| Fin | 4,0e-9 | 4,0e-9 | 4,0e-9 |

- L'optimiseur prévoit 1e-2 pour les β, mais `OneCycleLR` reçoit un seul `max_lr = 1e-3` et l'impose à tous les groupes.
- Ça explique la trajectoire de T2 : les β bougent quand le learning rate est haut, puis se figent quand il tombe vers 4e-9.
- L'article (section 7.1) et le README disent pourtant 10 fois plus (1e-2 contre 1e-3).
- **Suite (T4b)** : relancer DEL-FNO avec `max_lr = [1e-3, 1e-2, 1e-3]` (un par groupe), plafond 2 gardé, pour isoler cet effet.

### T4b, learning rate des β corrigé (17/11/2026)

**Même erreur que le code de l'article, mais un β₁ très différent : l'erreur est peu sensible à la valeur exacte de β₁.**

|  | T2 (code de l'article) | T4b (lr des β = 1e-2) |
| --- | --- | --- |
| Erreur test | 0,061 % | 0,061 % |
| β₁ final | 1,353 | 1,702 |
| β₂ final | 2,000 | 2,000 |
| Quand β₁ bouge | epochs 85-350, monte lentement | oscille vers 0,95 jusqu'à l'epoch 200, puis bondit (1,00 → 1,29 en 25 epochs) et se fige vers 1,70 à partir de l'epoch 425 |

Même graine (42), même départ (erreur d'entraînement 95,976 % à l'epoch 1 dans les deux cas) : seule différence, le learning rate des β.

- **Deux β₁ très différents (1,35 et 1,70) donnent la même erreur** : la valeur finale de β dépend du chemin d'entraînement, pas d'un « vrai » meilleur ordre bien défini. Cohérent avec R5.
- **Le 1,35 de T2 était un arrêt prématuré** : β₁ s'y est figé parce que le learning rate tombait, pas parce qu'il avait convergé.
- **β₁ se rapproche de β₂** (1,70 contre 2,00) : les deux colonnes deviennent redondantes, d'où l'idée du test T5 (un seul β).
- **β₂ reste à 2,000 même avec un learning rate 10×** : nouvel indice que c'est le plafond qui le bloque (T3).
- À confirmer avec plusieurs graines : l'égalité à 0,061 % peut être une coïncidence d'arrondi.

### T3, sans plafond β ≤ 2 (17/11/2026)

**Le plafond bloquait bien β₂ : sans lui, β₂ dépasse 2 au début, puis redescend et finit à 1,977, sous 2.**

|  | T2 (plafond 2) | T3 (sans plafond) |
| --- | --- | --- |
| Erreur test | 0,061 % | 0,060 % |
| β₁ final | 1,353 | 1,350 |
| β₂ final | 2,000 (bloqué) | 1,977 (`beta_raw` = 1,977) |
| β₂ au début | 2,00 | 2,01 à l'epoch 1, 2,02 vers l'epoch 25-100 |
| Échelles finales | — | 6,6 et 70,6 |

Même code que T2 (learning rate de l'article), seul le plafond change (M\_MAX = 5).

- **Le mécanisme du blocage est confirmé** : dès les premiers pas, le gradient pousse β₂ au-dessus de 2. Avec le plafond (`clamp`), le paramètre passe au-dessus de 2 et son gradient devient nul : β₂ est gelé à 2,00 pour tout l'entraînement, alors qu'il aurait voulu redescendre plus tard.
- **Sans plafond, β₂ finit légèrement sous 2 (1,977)**, ce qui va dans le sens du résultat de l'article (β\* < m). Mais l'écart est petit, sur 1 graine et sans bruit.
- **L'erreur ne change presque pas** (0,060 % contre 0,061 %) : comme en T4b, la valeur exacte des β compte peu pour l'erreur.
- **β₁ est identique à T2 (1,35)** : avec le learning rate de l'article, il s'arrête au même endroit.
- Suite logique : **T3b**, sans plafond **et** avec le bon learning rate (réglage des notebooks 2 et 3 des auteurs).

### T3b, sans plafond et bon learning rate (17/11/2026)

**Libre de bouger, β₂ monte jusqu'à 2,15 puis revient se poser à 2,00 ; β₁ finit à 1,72 comme en T4b. L'erreur reste au même niveau.**

| Test | Plafond | lr des β | Erreur test | β₁ | β₂ |
| --- | --- | --- | --- | --- | --- |
| T2 (code de l'article) | 2 | = réseau | 0,061 % | 1,353 | 2,000 (gelé) |
| T3 | aucun | = réseau | 0,060 % | 1,350 | 1,977 |
| T4b | 2 | 10× | 0,061 % | 1,702 | 2,000 (gelé) |
| T3b | aucun | 10× | 0,064 % | 1,716 | 2,001 |

Trajectoire de β₂ en T3b : 2,06 (ep 1), 2,15 (ep 25), 2,09 (75), 2,00 (125-150), puis entre 1,99 et 2,02 jusqu'à la fin. Échelles finales : 10,6 et 12,2.

- **β₂ revient tout seul vers 2**, l'ordre de la PDE, quand on le laisse libre (1,977 en T3, 2,001 en T3b). Sur ces données propres, on ne voit pas de β\* nettement sous 2 : l'écart prédit par l'article est soit très petit, soit absent. Cohérent avec leur théorie, qui dit que l'écart est faible sans bruit.
- **β₁ dépend du learning rate, pas du plafond** : 1,35 avec le lr de l'article, 1,70-1,72 avec le bon lr.
- **L'erreur reste entre 0,060 et 0,064 % dans les 4 tests** : les écarts sont probablement du bruit d'entraînement (1 graine). La valeur des β change, l'erreur non.
- Prochaines étapes : T8 (β₁ fixés) pour mesurer directement l'effet de β₁, puis plusieurs graines et du bruit.

### T8, β₁ figé (17/11/2026, arrêté après 2 valeurs)

**Avec des dérivées entières figées (1 et 2), on fait aussi bien qu'avec des dérivées fractionnaires apprises.**

| Modèle | Erreur test |
| --- | --- |
| FNO seul | 0,074 % |
| β₁ = 0,5 et β₂ = 2 figés | 0,063 % |
| β₁ = 1 et β₂ = 2 figés (dérivées entières) | 0,062 % |
| β appris (T2, T3, T4b, T3b) | 0,060 à 0,064 % |

- Sur Burgers propre, le gain vient du fait **d'ajouter des dérivées**, pas du fait qu'elles soient fractionnaires ni de leur valeur exacte (0,5 ou 1 donnent la même erreur).
- Première réponse à la tâche 2, à confirmer : plusieurs graines, avec bruit, autre règle.
- Arrêté après 2 valeurs : la courbe est déjà plate, inutile de tester les autres.

**Priorités décidées le 17/11 :** finir les tests de critique avec **T9** (une seule dérivée, ordre 1 seul puis ordre 2 seul), puis passer aux tâches du projet avec nos propres données. Abandonnés : T5 (un seul β appris), T9 complet sur β₂, graines sur les tests de critique.

### T9, une seule dérivée figée (17/11/2026)

**C'est la dérivée d'ordre 2 (la courbure) qui apporte presque tout le gain.**

| Modèle | Erreur test |
| --- | --- |
| FNO sans dérivées | 0,074 % |
| Ordre 1 seul (pente) | 0,068 % |
| Ordre 2 seul (courbure) | 0,063 % |
| Ordres 1 et 2 | 0,062 % |

- L'ordre 2 seul fait presque aussi bien que les deux dérivées ensemble ; la pente seule n'apporte qu'environ la moitié du gain, et rien de plus quand la courbure est déjà là.
- Cohérent avec T8 (β₁ = 0,5 ou 1 avec β₂ = 2 : même erreur) et avec T3/T3b (β₂ libre revient vers 2).
- Cohérent avec l'idée de l'article : la dérivée d'ordre m (ici 2, la diffusion de Burgers) est celle que le FNO a le plus de mal à apprendre seul.
- Même graine, même architecture pour les deux runs : seule différence, l'ordre.

### T10, avec bruit σ = 0,05 (17/11/2026)

**Avec ce bruit, les dérivées n'aident plus : le FNO seul fait le mieux. Mais β₂ descend bien à 1,59, comme l'article le prédit.**

Bruit sur les entrées d'entraînement seulement (test propre), comme le notebook 2 des auteurs. 500 epochs, graine 42.

| Modèle | Erreur test | β |
| --- | --- | --- |
| FNO seul | 0,448 % | — |
| Dérivées entières figées | 0,498 % | 1 ; 2 |
| Dérivées fractionnaires apprises (sans plafond, bon lr) | 0,526 % | 1,13 ; 1,59 |

- **β₂ descend nettement sous 2 (1,59)** dès l'epoch 50, alors qu'il revenait à 2 sans bruit : le modèle baisse l'ordre pour moins amplifier le bruit. C'est le mécanisme annoncé par l'article.
- **Mais ça ne suffit pas** : les deux modèles avec dérivées font moins bien que le FNO seul, et le fractionnaire un peu moins bien que l'entier. C'est l'inverse de ce que l'article annonce (gain de DEL-FNO de 24 % avec bruit sur Burgers).
- **Piste d'explication : le décalage entre entraînement et test.** Le modèle apprend sur des dérivées remplies de bruit amplifié, puis est testé sur des dérivées propres, très différentes. Le FNO seul subit moins ce décalage. L'écart entre erreur d'entraînement (0,13 %) et de test (0,45-0,53 %) va dans ce sens.
- **À vérifier** : (1) bruit aussi sur le test (plus réaliste : des mesures bruitées partout) ; (2) plusieurs graines, les écarts sont petits ; (3) un bruit plus fort (σ = 0,1).

### T10b, bruit σ = 0,05 aussi sur le test (17/11/2026)

**Avec le test bruité aussi, les trois modèles font la même chose (0,63-0,64 %) : on ne retrouve pas le gain annoncé par l'article avec bruit.**

| Modèle | T10 (test propre) | T10b (test bruité) | β (T10b) |
| --- | --- | --- | --- |
| FNO seul | 0,448 % | 0,630 % | — |
| Dérivées entières figées | 0,498 % | 0,643 % | 1 ; 2 |
| Dérivées fractionnaires apprises | 0,526 % | 0,634 % | 1,14 ; 1,59 |
| *Article, σ = 0,05 (FNO / ∂-FNO)* |  | *0,250 % / 0,190 %* |  |

- **Le décalage entraînement/test expliquait une partie de T10** : avec un test bruité, les modèles à dérivées ne sont plus en retard sur le FNO seul.
- **Mais les dérivées n'apportent rien** : 0,630 / 0,643 / 0,634 %, écarts de 2 % au plus, dans le bruit d'une seule graine.
- **β₂ = 1,59 dans T10 et T10b** : la descente sous 2 avec bruit est stable, comme le prédit l'article. Le mécanisme est là, mais il ne se traduit pas en gain de précision ici.
- **Pourquoi on ne trouve pas comme l'article ?** Leur protocole de bruit pour le tableau 1 n'est pas décrit précisément (bruit relatif ou absolu ? sur le test ?). Leur FNO avec bruit fait 0,250 %, le nôtre 0,45-0,63 % : nos réglages de bruit sont probablement différents. Et nous n'avons qu'une graine.
- **Conclusion prudente** : dans notre cadre (bruit 5 % relatif sur les entrées, 1 graine), on ne reproduit pas l'avantage des dérivées avec bruit. À confirmer avec plusieurs graines avant de l'affirmer.

### Explication probable de T10b : la résolution (17/11/2026)

**À 1024 points, une dérivée calculée sur des données bruitées ne contient presque que du bruit** : les voisins sont si proches que la vraie courbe change à peine entre eux, alors que le bruit saute d'un point à l'autre. Mesuré sur nos courbes lisses avec bruit 0,05 (bruit divisé par signal dans la colonne de dérivée) :

| Ordre β | 1024 points | 256 points | 64 points |
| --- | --- | --- | --- |
| 0,5 | 0,37 | 0,24 | 0,11 |
| 1 | 1,7 | 0,43 | 0,12 |
| 1,5 | 12 | 2,5 | 0,37 |
| 2 | 63 | 5,3 | 0,66 |

- Cohérent avec l'annexe de l'article : le gain avec bruit est plus grand sur grille grossière (39 % à 64 points, 14 % à 2048).
- β₂ = 1,59 (appris en T10/T10b) reste bien trop haut pour 1024 points : il faudrait descendre sous 1.
- **T11** (en cours) : T10b sur 128 points. Premier constat : le FNO seul sur-apprend le bruit (entraînement 0,08 %, test 1,91 %), car le bruit est tiré une seule fois et mémorisé.
- **T11b** (fini, 18/11) : 128 points, bruit σ = 0,05 renouvelé à chaque passage en entraînement, test bruité fixe. Plus de mémorisation (FNO : entraînement 1,24 %, test 1,31 %). Résultat : FNO seul 1,309 % ; dérivées entières 1,311 % ; fractionnaires apprises 1,311 % (β = 0,46 ; 1,64). Les β descendent bien sous l'ordre entier comme le prédit l'article, mais aucun gain de précision. Les 3 courbes d'apprentissage sont presque identiques époque par époque : le réseau semble ignorer les canaux de dérivées (à vérifier : valeur des échelles s).
- **T11c** (fini, 18/11) : mêmes réglages que T11b, on garde le modèle et on « éteint » des canaux au test. Le réseau n'ignore pas les dérivées : il s'en sert, mais il n'en a pas besoin (FNO seul 1,309 %).

  | On éteint… | Entiers figés (1 ; 2) | Fractionnaires appris (0,46 ; 1,64) |
  | --- | --- | --- |
  | rien | 1,312 % | 1,310 % |
  | D¹ (ou D^0,46) | 4,879 % | 1,877 % |
  | D² (ou D^1,64) | 1,472 % | 1,342 % |
  | toutes les dérivées | 4,428 % | 1,821 % |
  | u (contrôle) | 97,7 % | 100,3 % |
  | Part des canaux x / u / D\_1 / D\_2 | 10,7 / 40,7 / 11,1 / 37,5 % | 13,5 / 51,7 / 10,7 / 24,2 % |
  | Échelles s (h\_eff) | 4,33 (0,231) ; 10,84 (0,304) | 1,84 (0,268) ; 8,15 (0,278) |

  Lecture : avec des dérivées entières, le réseau s'en sert beaucoup (sans elles, erreur ×3,4) mais n'en a pas besoin, puisque le FNO seul fait aussi bien. Avec des dérivées fractionnaires, il s'en sert peu (sans elles, erreur ×1,4) et s'appuie surtout sur u. Dans les deux cas, même erreur que le FNO seul. Les dérivées n'apportent pas d'information nouvelle : tout est déjà dans u, et le FNO seul fait l'équivalent d'une dérivée dans ses couches de Fourier. Nuance : éteindre un canal après l'entraînement montre une dépendance, pas une utilité.
- **Reproduction du Notebook 2** (fini, 18/11) : leur code sans modification, leurs graines, σ = 0,05 sur les entrées d'entraînement seulement, test propre. Reproduit : gain +7,7 % (eux +10,1 %). Mais dans les 3 runs DEL-FNO, une dérivée est morte à la fin (s = 0) : le modèle final n'utilise qu'une seule dérivée, et ce n'est pas toujours la même.

  | Graine | FNO nous | FNO eux | DEL-FNO nous | DEL-FNO eux | β (nous) | Dérivée morte |
  | --- | --- | --- | --- | --- | --- | --- |
  | 42 | 0,348 % | 0,352 % | 0,340 % | 0,329 % | 0,66 ; 6,32 | D² |
  | 108 | 0,371 % | 0,376 % | 0,350 % | 0,331 % | 0,73 ; 2,14 | D¹ |
  | 888 | 0,404 % | 0,401 % | 0,346 % | 0,356 % | 1,36 ; 2,12 | D¹ |
  | Moyenne | 0,374 % (± 0,028) | 0,376 % | 0,345 % (± 0,005) | 0,338 % |  |  |
- **Notebook 2 avec β plafonné à 2** (fini, 18/11) : même expérience que la reproduction (σ = 0,05 sur l'entraînement, test propre, leurs graines), seul changement β = min(exp(γ), 2), comme l'article l'annonce (β ≤ m\_max = 2). Résultat : même erreur qu'avant (0,341 % contre 0,345 %). β₂ reste collé à 2 dès le début (il voulait monter) ; D¹ meurt ou presque pour 2 graines ; pour la graine 888, β₁ monte aussi à 2 (deux dérivées d'ordre 2 identiques). Le modèle final utilise surtout une dérivée d'ordre 2 entière, et fait aussi bien.

  | Graine | Plafond 2 | Sans plafond | Eux | β (plafond 2) | Échelle s | Dérivée morte |
  | --- | --- | --- | --- | --- | --- | --- |
  | 42 | 0,337 % | 0,340 % | 0,329 % | 1,27 ; 2,00 | 0,02 ; 3,21 | D¹ presque (s = 0,02) |
  | 108 | 0,350 % | 0,350 % | 0,331 % | 0,73 ; 2,00 | 0 ; 3,14 | D¹ |
  | 888 | 0,336 % | 0,346 % | 0,356 % | 2,00 ; 2,00 | 2,61 ; 3,36 | aucune |
  | Moyenne | 0,341 % | 0,345 % | 0,338 % |  |  |  |
- **Notebook 2 avec test bruité** (fini, 18/11) : leur code, leurs graines, σ = 0,05, seul changement : bruit aussi sur les entrées de test. Le gain passe de +7,7 % (test propre) à +2,0 %, et cet écart (0,011 %) est plus petit que la variation entre graines (± 0,020 %) : plus de gain significatif. Leur +10 % vient donc en grande partie du test propre. Cohérent avec T10b (Notebook 1, test bruité : aucun gain).

  |  | FNO (moyenne 3 graines) | DEL-FNO (moyenne 3 graines) | Gain |
  | --- | --- | --- | --- |
  | Test propre (reproduction) | 0,374 % | 0,345 % | +7,7 % |
  | Test bruité | 0,569 % (± 0,020) | 0,558 % (± 0,021) | +2,0 % |

  Par graine (test bruité) : FNO 0,548 / 0,574 / 0,587 % ; DEL-FNO 0,535 / 0,562 / 0,577 % ; β = (0,66 ; 5,34), (0,69 ; 2,16), (2,12 ; 2,12) ; dérivée morte : D², D¹, aucune.
- **Idées pour plus tard (non lancées)** : T12 = T10b à 1024 points avec un petit bruit (σ = 0,01), zone où l'ordre 1 reste utile mais l'ordre 2 est noyé, là où le fractionnaire devrait gagner ; retirer un nouveau bruit à chaque epoch pour éviter le sur-apprentissage.
- **Décision** : après T11, on arrête les tests sur l'article et on passe aux slides puis aux tâches du projet.

### À faire, dans l'ordre (mis à jour le 17/11 à 17 h)

- [ ] **T9** : une seule dérivée figée, ordre 1 seul puis ordre 2 seul (fait : l'ordre 2 porte le gain)
- [ ] **T10** : les 3 modèles de la tâche 2 avec bruit σ = 0,05 (fait : avec bruit sur l'entraînement seul, le FNO seul gagne ; β₂ descend à 1,59). Idée : sans bruit, le fractionnaire n'apporte rien ; c'est avec du bruit que l'article prédit son avantage. Bruit ajouté comme dans le notebook 2 des auteurs : entrées d'entraînement seulement, écart-type σ × écart-type des données
- [ ] Mettre à jour les slides avec T8, T9, T10
- [ ] **Nos données** : générer des films (Burgers ou Allen-Cahn) avec `src/generer_donnees.py`
- [ ] **Tâche 2** sur ces données : 3 modèles, 3 graines, avec et sans bruit
- [ ] **Tâche 1** : u(t) → u(t + δt), puis rollout
- [ ] **Tâche 3** : chaleur fractionnaire (ordre 1,5 retrouvé ?)

**Idées de tests pour plus tard (18/11)**

- [ ] **T11c** (code prêt, dans le notebook T11b) : le réseau utilise-t-il les dérivées ? On éteint les canaux de dérivées et on regarde si l'erreur monte. Indice déjà vu : à la fin de T11b, le réseau a réduit la taille des dérivées (s de 6 à 1,8 pour D¹, de 36 à 8,0 pour D²) en baissant β et en augmentant h\_eff (0,167 → 0,27 et 0,28).
- [ ] **Lisser avant de dériver** (notre idée, pas dans l'article) : garder seulement les basses fréquences de u avant de calculer les dérivées, pour les 3 modèles (équité). Hypothèse : baisser β n'est qu'une façon maladroite d'atténuer les hautes fréquences (k^β : à k = 100, ×10 000 pour β = 2 contre ×1 600 pour β = 1,6), donc on s'attend à : dérivées entières + lissage ≈ fractionnaires + lissage. Si confirmé, phrase pour le rapport : « Le gain du fractionnaire avec du bruit vient seulement du fait qu'il atténue les hautes fréquences ; un simple lissage fait la même chose avec des dérivées entières. »
- [ ] **Notebook 2 avec test bruité** (notebook prêt : `Notebook2_bruit005_test_bruite.ipynb`, à lancer après la reproduction) : leur code, leurs graines, σ = 0,05, un seul changement — bruit aussi sur les entrées de test. Idée : leur protocole (test propre) avantage les dérivées, car au test elles sont calculées sur des données sans bruit. Dans T10b (test bruité, Notebook 1), aucun gain. Leur +10 % tient-il encore ?

* Pourquoi pas juste baisser le bruit (σ = 0,01 à 1024 points) : rapport bruit / signal de D² encore ≈ 13, et si le bruit devient assez petit pour ne plus noyer les dérivées, on retombe dans le cas sans bruit où les entiers suffisent (T8).

## À dire dans le rapport et à l'oral

- **Critique de l'article :** ils comparent FNO seul contre FNO + dérivées fractionnaires apprises. Ça change deux choses à la fois (ajouter des dérivées, et leur ordre fractionnaire), donc on ne sait pas laquelle aide. Correction (18/11, article complet sur arXiv) : le modèle « dérivées entières » existe bien, mais seulement en annexe (App. I.5, Table 6), pas dans le tableau principal. Sur Burgers, ils écrivent eux-mêmes qu'apprendre β n'apporte rien par rapport à β = 1 et 2 fixés (FNO : seul 0,098 % ; entiers 0,078 % ; appris 0,079 %), ce qui confirme notre T8.
- **Leurs expériences ne sont pas comparables entre elles :** code différent (Notebook 1 : plafond à 2 et mauvais learning rate ; Notebook 2 : β = exp(γ), bon learning rate), bruit défini autrement (Notebook 2 : σ × écart-type sur les entrées d'entraînement seulement, test propre ; tableau de l'article : 0,250 / 0,190, non expliqué), nombre de graines différent.
- **Notre choix :** garder les mêmes conditions pour tous les modèles — toujours les 3 modèles (FNO seul / entières / fractionnaires), mêmes réglages, mêmes données, mêmes graines.
- **Graines :** on prend 3 graines différentes des leurs (eux : 42, 108, 888 ; nous : par exemple 1, 2, 3). Si on trouve la même chose qu'eux avec d'autres graines, le résultat est solide. Si on trouve autre chose, c'est que leur résultat dépend de la chance.
- **Notebook 2, σ = 0,05 (leur protocole = notre T10) :** eux FNO 0,377 %, dérivées 0,339 % (+10 %, 3 graines) ; nous T10 FNO 0,448 %, fractionnaires 0,526 % (1 graine, code du Notebook 1).

**Ce que les auteurs savaient sur Burgers (annexe I.5)**

| Sur Burgers (FNO) | Résultat de leur annexe |
| --- | --- |
| Ajouter des dérivées (FNO seul → β = 1, 2 fixés) | ça marche : 0,098 % → 0,078 % |
| Les rendre fractionnaires (β fixés → β appris) | ça n'apporte rien : 0,078 % contre 0,079 % |

- Ils savaient donc que, sur Burgers, le fractionnaire ne sert à rien : le gain vient des dérivées elles-mêmes.
- Le problème est la présentation : le tableau principal compare seulement FNO seul et FNO + dérivées fractionnaires (+15 % sur Burgers, le lecteur croit que c'est grâce au fractionnaire) ; le titre est « Fractional is Better » ; la preuve que les entiers font aussi bien est dans l'annexe, pas mise en avant.
- Ce n'est pas un mensonge (c'est écrit), mais une présentation qui avantage leur idée.
- Phrase pour le rapport : « Comme le montre l'annexe I.5 de l'article, et comme nous le retrouvons (T8), le gain sur Burgers vient des dérivées et non de leur ordre fractionnaire. »
- Source : [article complet, arXiv 2610.20363](https://arxiv.org/pdf/2610.20363)

**Notebook 1 contre Notebook 2 des auteurs : ce qui change**

|  | Notebook 1 (celui qu'on a utilisé) | Notebook 2 (expérience avec bruit) |
| --- | --- | --- |
| FNO lui-même | 12 modes de Fourier | 16 modes, FNO codé autrement |
| β | plafonné à 2 | β = exp(γ), sans plafond |
| Échelle s des dérivées | apprise comme h^(−β) | relu(s) : une dérivée peut « mourir » |
| Learning rate de β | pas 10× plus grand (bug) | 10× plus grand |
| Scheduler OneCycle | pic à 30 % | pic à 10 % |
| Bruit | aucun | entrées d'entraînement seulement, test propre |
| Graines | 1 (42) | 3 (42, 108, 888) |

Identiques : learning rate 1e-3, batch 8, 500 epochs, weight decay 1e-5, gradient clipping 1.

Attention : dans un même notebook, FNO seul et FNO + dérivées ont les mêmes réglages, donc leur comparaison interne est juste. Le problème : on ne peut pas comparer les chiffres d'un notebook à l'autre (même le FNO seul change), et le modèle « dérivées entières » n'est que dans l'annexe (App. I.5), où il fait aussi bien que β appris sur Burgers.

**Le code publié ne reproduit pas le tableau principal** (vérifié le 18/11 sur tout l'historique du dépôt GitHub : 3 notebooks, une seule branche, rien de supprimé).

| Source | Réglages | FNO | ∂-FNO |
| --- | --- | --- | --- |
| Tableau de l'article, sans bruit | 5 graines, code non publié | 0,065 % | 0,055 % |
| Tableau de l'article, σ = 0,05 | 5 graines, code non publié, bruit non défini dans les diapos | 0,250 % | 0,190 % |
| Notebook 1, sans bruit | 1 graine, démo | 0,098 % | 0,083 % |
| Notebook 2, σ = 0,05 | 3 graines, 16 modes | 0,377 % | 0,339 % |

- Le README dit que le tableau est construit sur la THUML Neural-Solver-Library, sans donner leur code ni leurs réglages.
- Les deux affirmations viennent de montages différents : « ∂-FNO plus précis » vient du tableau (code non publié) ; « β\* descend avec le bruit » vient de la figure (Notebook 2).
- Correction : pas dans les diapos, mais l'article complet (arXiv 2610.20363, App. I.5, Table 6) compare β appris et β = 1, 2 fixés. Burgers : aucun gain d'apprendre β (ils l'écrivent). Gain seulement sur Navier–Stokes (9,18 % contre 9,46 %) et Darcy (0,95 % contre 0,98 %). L'article ne décrit pas comment s est paramétré et ne parle pas de dérivées mortes.
- Phrase pour le rapport : « Le code publié ne permet pas de reproduire le tableau principal : il ne fournit qu'une démo à 1 graine et les expériences des figures. »
- Sources : [diapos ICML 2026](https://icml.cc/media/icml-2026/Slides/63643.pdf), [dépôt GitHub](https://github.com/FaresBMehouachi/delNO).

**Cadre de tous nos résultats (à préciser dans le rapport)** : tous nos tests (T2 à T11c) utilisent le modèle du Notebook 1 des auteurs, avec ses caractéristiques. Les conclusions valent pour ce modèle-là.

| Élément | Valeur (Notebook 1, preset thuml) |
| --- | --- |
| FNO | 4 couches, largeur 64, 12 modes de Fourier |
| Canaux d'entrée | x, u, D^β₁ u, D^β₂ u (pas de canaux croisés u·D) |
| Dérivées | Grünwald–Letnikov, 16 points ; échelle s = h\_eff^(−β), h\_eff appris (départ 2/12 ≈ 0,167) |
| β | départ 1 et 2 ; plafond 2 dans le code d'origine (on l'a enlevé : m\_max = 5) |
| Entraînement | AdamW, lr 1e-3, lr de β 1e-2 (effectif seulement avec notre correction du scheduler), weight decay 1e-5, gradient clipping 1, OneCycle (pic à 30 %), batch 8, 500 epochs |
| Données | Burgers ν = 0,1 (Li et al. 2020), 1000 courbes d'entraînement, 200 de test, 1024 points (128 pour T11) |
| Mesure | erreur relative L2 sur le test ; graine 42 |

**Modèle du Notebook 1 contre modèle du Notebook 2** (en rouge : ce qui change dans le Notebook 2)

| Élément | Notebook 1 (nos tests) | Notebook 2 (expérience avec bruit) |
| --- | --- | --- |
| FNO | 4 couches, largeur 64, 12 modes ; entrée par une couche linéaire | 4 couches, largeur 64, 16 modes ; entrée par un petit MLP |
| Canaux d'entrée | x, u, D^β₁ u, D^β₂ u | x, u, D^β₁ u, D^β₂ u |
| Calcul des dérivées | Grünwald–Letnikov 16 points, centré, bords périodiques | Grünwald–Letnikov 16 points, centré, bords remplis de zéros |
| Échelle s | s = h\_eff^(−β), h\_eff appris (départ s = 6 et 36) | s = relu(s), appris librement (départ s = 1), peut tomber à 0 |
| β | plafonné entre 0 et 2, départ 1 et 2 | β = exp(γ), sans plafond, départ 1 et 2 |
| Optimiseur | AdamW, lr 1e-3, lr de β 1e-2 non appliqué (bug), weight decay 1e-5, clipping 1 | AdamW, lr 1e-3, lr de β 1e-2 bien appliqué, weight decay 1e-5, clipping 1 |
| Scheduler | OneCycle, pic à 30 % | OneCycle, pic à 10 % |
| Batch, epochs | 8, 500 | 8, 500 |
| Données | Burgers ν = 0,1, 1000 / 200 courbes, 1024 points | Burgers ν = 0,1, 1000 / 200 courbes, 1024 points |
| Bruit | aucun | σ × écart-type sur les entrées d'entraînement seulement, test propre |
| Graines | 42 | 42, 108, 888 |

**Dérivées mortes dans le Notebook 2 et 3 (trouvé le 18/11)** — notre critique la plus forte.

Dans les Notebooks 2 et 3, l'échelle est s = relu(s) : si s descend sous 0, elle reste bloquée à 0. La dérivée est alors multipliée par 0 (le réseau ne la voit plus) et β reste figé pour toujours (plus aucun gradient). Leur propre code affiche s dans les sorties : l'information était visible.

| Notebook (sorties publiées par les auteurs) | Entraînements DEL-FNO | Finis avec au moins une dérivée morte (s = 0) |
| --- | --- | --- |
| Notebook 2 (Burgers ν = 0,1) | 39 | 30 |
| Notebook 3 (Burgers ν = 0,001) | 42 | 33 |

- Sans bruit (σ = 0), Notebook 2 : les deux dérivées sont mortes pour les 3 graines (scale = \[0 ; 0\]), alors qu'ils annoncent +13 % de gain sur ce cas.
- Figure 2 (β contre le bruit) : à σ = 0,01 et 0,02, D¹ est morte pour les 3 graines. Les β tracés sont des valeurs bloquées, sans effet sur le réseau.
- Notre run (graine 42, σ = 0,05) : s₂ passe de 0,55 (epoch 100) à 0 (epoch 300), β₂ reste bloqué à 6,32. Le modèle final n'utilise que D¹.
- Nuance : une dérivée morte à l'epoch 300 a pu aider avant de mourir. On ne peut pas dire que le gain est faux. Mais les β rapportés ne sont pas des ordres appris quand la dérivée est morte, et le modèle final n'utilise souvent plus aucune dérivée.
- Lien avec T11c : avec du bruit, le réseau cherche à réduire la dérivée d'ordre 2. Notebook 1 : il peut seulement la réduire (s = h\_eff^(−β)). Notebook 2 : il peut l'éteindre complètement (relu).
- À vérifier : l'article complet en parle-t-il ? (pas dans les diapos ICML)

## Tâche 2 : notre benchmark Burgers presque en choc (19/11)

Données générées avec notre générateur (citées nulle part) : Burgers ν = 0,001, 1200 films, simulés sur 2048 points (dt = 1e-4, vérifié : 0,0005 % d'écart avec une grille 4× plus fine), gardés à 1024 points ; on apprend u(x, 0) → u(x, 1) ; 1000 courbes d'entraînement, 200 de test. Modèle : Notebook 1 corrigé (sans plafond, limite 5 ; bon lr de β ; s = h\_eff^(−β)) ; 3 modèles ; nos graines 1, 2, 3. Notebook : `Tache2_Burgers_choc.ipynb`.

| Version des données | Modèle (graine 1, sans bruit) | Entraînement | Test final | β ; s |
| --- | --- | --- | --- | --- |
| Départs « agités » (plusieurs chocs) | FNO seul | 0,27 % | 13,51 % |  |
| Départs « agités » | Entiers figés | 0,28 % | 14,07 % | 1 ; 2 |
| Départs lisses type Li et al. (1-2 chocs) | FNO seul | 0,25 % | 3,914 % |  |
| Départs lisses | Entiers figés | 0,25 % | 3,932 % | 1 ; 2 — s = 4,09 ; 31,96 |
| Départs lisses | Fractionnaires appris | 0,25 % | 4,025 % | 1,66 ; 1,92 — s = 11,36 ; 26,07 |

- Version agitée abandonnée : sur-apprentissage massif (environ 14 nombres aléatoires par courbe, 1000 exemples trop éparpillés). Remplacée par des départs lisses du même type que Li et al. (amplitude 25/(4π²k²+25), écart-type 0,6).
- Graine 1, version lisse : les 3 modèles sont à égalité (3,9 à 4,0 %) ; aucun gain des dérivées, contrairement à Burgers lisse ν = 0,1 (Notebook 1). Hypothèse : ici l'erreur vient du sur-apprentissage (0,25 % contre 3,9 %), les dérivées n'apportent pas d'information nouvelle. Cohérent avec leur Notebook 3 (ν = 0,001 sans bruit : +2,3 % seulement).
- Sans bruit, le réseau ne réduit pas D² (s₂ ≈ 32, h\_eff proche du départ), contrairement aux tests avec bruit. β fractionnaires : β₁ monte de 1 à 1,66, β₂ reste proche de 2 (1,92).
- Idée pour réduire le sur-apprentissage : augmentation par les symétries exactes de Burgers (décalage circulaire, miroir u(x) → −u(−x)), pour les 3 modèles. À discuter.

**Étape 1 terminée (19/11) : sans bruit, 1024 points, départs lisses, graines 1, 2, 3**

| Graine | FNO seul | Entiers figés (1 ; 2) | Fractionnaires appris | β appris ; s |
| --- | --- | --- | --- | --- |
| 1 | 3,914 % | 3,932 % | 4,025 % | 1,66 ; 1,92 — s 11,36 ; 26,07 |
| 2 | 3,708 % | 4,200 % | 4,234 % | 0,00 ; 1,98 — s 1,00 ; 16,53 |
| 3 | 4,274 % | 3,727 % | 3,675 % | 0,00 ; 1,87 — s 1,00 ; 28,90 |
| Moyenne | 3,966 % (± 0,286) | 3,953 % (± 0,237) | 3,978 % (± 0,283) |  |

- Les 3 modèles sont à égalité : écarts moyens d'environ 0,01 point, 25 fois plus petits que la variation entre graines. Le gagnant change selon la graine (graine 2 : FNO ; graine 3 : dérivées).
- Nouveau : dans le Notebook 1 aussi, β peut se bloquer. Le clamp(β, 0, m\_max) a un plancher à 0 : pour les graines 2 et 3, β₁ tombe à 0 dès l'epoch 50 et y reste (gradient nul). D^0 u = u et s = h^0 = 1 : le canal D¹ devient une copie de u. Équivalent des dérivées mortes du Notebook 2, par un autre mécanisme : le réseau cherche à éliminer la dérivée d'ordre 1.
- β₂ reste proche de 2 (1,87 à 1,98) sans bruit ; D² garde une grande échelle (s ≈ 16 à 32).

## Mises à jour du 20/11

**Notebook 2, graines 7 et 2024 (celles de Bilal), même protocole (test propre, erreur finale)** : FNO 0,394 % et 0,396 % ; DEL-FNO 0,338 % (β 2,01 ; 2,18) et 0,339 % (β 1,13 ; 2,11, s₁ = 0,15). Gain par graine : 42 +2,2 % ; 108 +5,7 % ; 888 +14,4 % ; 7 +14,3 % ; 2024 +14,4 %. Moyenne 3 graines +7,4 % (± 6,3) ; 5 graines +10,2 % (± 5,8). Bilal annonce +15,2 % (± 5,0) sur les mêmes 5 graines : écart à éclaircir avec lui (erreurs par graine).

**Vérification des slides (après la présentation) — à corriger dans le rapport :**

- Ligne « Learned β, fixed code » (0,061 %, β 1,70 ; 2,00) = T4b, bon learning rate SEUL (plafond toujours là). Avec bon lr + sans plafond (T3b) : 0,064 % (β 1,72 ; 2,00).
- « β₂ up to 6.3 » : 6,3 vient de notre relance. Dans les sorties des auteurs (Notebook 2) : β₂ > 2 dans 24 runs sur 39, maximum 4,4 (Notebook 3 : 28 sur 42, max 4,44).
- Époque de mort des dérivées : dans les sorties des auteurs, surtout à l'epoch 100 ou 200 (Notebook 2 : 26 runs sur 30 avant l'epoch 300) ; dans nos relances, entre 300 et 400.
- Vérifié juste : 30 runs DEL-FNO sur 39 finissent avec au moins une dérivée morte dans LEURS sorties (Notebook 3 : 33 sur 42) ; test propre dans leur code (bruit seulement sur a\_train) ; tous les autres chiffres des slides.
- À préciser dans le rapport : le code du Notebook 1 rapporte la meilleure erreur de test vue pendant l'entraînement (toutes les 50 epochs), le Notebook 2 l'erreur finale ; sur la slide bruit Notebook 1, le modèle fractionnaire inclut nos corrections (sans plafond, bon lr).
- Fichier LaTeX corrigé : presentation\_fusionnee.tex (version du 20/11).

**Étape 2 de la tâche 2 (bruit 0,05, 1024 points, test bruité)** lancée avec l'ancienne version du notebook : pas de mesure « test propre » pour cette étape. Début : graine 1 FNO 5,212 %, entiers 5,381 %, fractionnaires 5,285 % (β 0,97 ; 1,54) ; graine 2 FNO 4,845 %, entiers 5,206 %.

**Toolkit du prof** (github.com/PDE-Anonymous/toolkit) : générateur de Burgers fractionnaire 1D (Caputo en temps α, laplacien fractionnaire en espace β) ; types classical / space / time / space-time ; 250 trajectoires (200 / 50), 21 instants, 128 points ; add\_noise relatif. À utiliser pour la tâche 3 (type space, β = 1,5).

## Tâche 2, étape 2 terminée (25/11) : Burgers presque en choc, bruit σ = 0,05, 1024 points

Bruit sur les entrées d'entraînement (renouvelé à chaque passage) et de test (fixe). Erreur finale ; entre parenthèses, le même modèle sur le test sans bruit.

| Graine | FNO seul | Entiers figés | Fractionnaires appris | β appris ; s |
| --- | --- | --- | --- | --- |
| 1 | 5,114 % (4,703) | 5,323 % (4,930) | 5,380 % (4,983) | 1,63 ; 1,63 — s 12,1 ; 9,6 |
| 2 | 4,788 % (4,421) | 5,200 % (4,792) | 5,176 % (4,785) | 0,00 ; 1,63 — s 1,0 ; 10,0 |
| 3 | 5,456 % (5,115) | 5,103 % (4,714) | 4,848 % (4,480) | 0,00 ; 1,61 — s 1,0 ; 11,4 |
| Moyenne, test bruité | 5,119 % (± 0,33) | 5,209 % (± 0,11) | 5,135 % (± 0,27) |  |
| Moyenne, test propre | 4,746 % | 4,812 % | 4,749 % |  |

- Les 3 modèles sont à égalité (écarts < 0,1 point, plus petits que la variation entre graines), avec le test bruité comme avec le test propre. Même avec leur protocole favorable (test propre), aucun gain sur notre benchmark.
- Le mécanisme de l'article se voit : avec bruit, β₂ descend à 1,61-1,63 (contre 1,87-1,97 sans bruit) et l'échelle de D² est réduite (s₂ ≈ 10-14 contre 26-32 sans bruit), y compris pour les entiers figés (h\_eff augmente). Mais aucun gain de précision.
- β₁ bloqué à 0 (plancher du clamp) pour les graines 2 et 3, comme à l'étape 1 ; graine 1 : β₁ = β₂ = 1,63 (deux dérivées identiques).
- Étape 1 relancée avec la nouvelle version : FNO 3,921 %, entiers 3,930 %, fractionnaires 3,905 % (même conclusion que la 1re fois).
- Note : le fichier CSV du Drive mélange 11 et 12 colonnes (ancienne et nouvelle version du notebook), d'où l'erreur ParserError au résumé ; les résultats sont bien sauvegardés.

## Tâche 2, étape 3 terminée (26/11) : Burgers presque en choc, bruit σ = 0,05, 128 points

| Graine | FNO seul | Entiers figés | Fractionnaires appris | β appris ; s |
| --- | --- | --- | --- | --- |
| 1 | 10,207 % (9,339) | 9,852 % (8,976) | 9,790 % (9,112) | 0,91 ; 1,62 — s 3,9 ; 6,4 |
| 2 | 9,418 % (8,457) | 9,767 % (8,868) | 9,878 % (9,073) | 0,96 ; 1,62 — s 4,0 ; 6,1 |
| 3 | 10,081 % (9,115) | 9,253 % (8,393) | 9,667 % (8,886) | 0,94 ; 1,53 — s 4,7 ; 5,5 |
| Moyenne, test bruité (finale) | 9,902 % (± 0,42) | 9,624 % (± 0,32) | 9,778 % (± 0,11) |  |
| Moyenne, test propre | 8,970 % | 8,746 % | 9,024 % |  |
| Moyenne, meilleure erreur pendant l'entraînement | 8,244 % | 7,776 % | 8,294 % |  |

- Fort sur-apprentissage à 128 points : l'erreur de test remonte après l'epoch 250 environ (entraînement \~2 %, test \~10 %), d'où l'écart entre erreur finale et meilleure.
- Petit avantage des dérivées entières : −2,8 % d'erreur finale contre le FNO (−5,7 % sur la meilleure erreur), gagnant pour 2 graines sur 3 ; écart (0,28 point) inférieur à la variation entre graines (0,32 à 0,42) : non significatif.
- Fractionnaires : pas mieux que les entiers (9,78 % contre 9,62 % ; test propre 9,02 % contre 8,75 %).
- β : β₁ reste vers 0,91-0,96 (plus de blocage à 0 à 128 points) ; β₂ descend à 1,53-1,62 ; échelles réduites (s₂ ≈ 5,5-6,4).

**Bilan tâche 2 (notre benchmark, 3 graines) :** sans bruit, bruit à 1024 points, bruit à 128 points : les 3 modèles sont à égalité à la variation entre graines près ; seul petit avantage (non significatif) pour les dérivées entières à 128 points ; jamais d'avantage du fractionnaire sur les entiers. Le mécanisme de l'article (β₂ < 2 avec bruit) est visible mais sans effet sur la précision.

## Grille toolkit, modèle des auteurs (26/11) : premières observations, à rediscuter

**Cadre :** Burgers presque en choc généré avec le toolkit du prof (ν = 0,01 sur \[0, 2π), Re ≈ 630, comparable à notre benchmark tâche 2 où Re ≈ 600). Code du Notebook 2 des auteurs sans corrections, graines 42/108/888, 1000 train / 200 test. 3 modèles : FNO seul / entiers figés (1 ; 2) / β appris. Notebook `Grille_toolkit_Burgers_choc_modele_auteurs.ipynb`, partie A en cours sur Colab (T4).

**σ = 0, 128 points (3 graines, test propre = test bruité) :**

| Graine | FNO seul | Entiers (1 ; 2) | β appris (β finaux) |
| --- | --- | --- | --- |
| 42 | 0,999 % | 0,974 % | 0,970 % (2,94 ; 1,96) |
| 108 | 1,012 % | 0,908 % | 0,922 % (1,83 ; 2,31) |
| 888 | 1,038 % | 0,965 % | 0,979 % (1,76 ; 2,23) |
| **Moyenne** | **1,016 %** | **0,949 % (gain +6,6 %)** | **0,957 % (gain +5,8 %)** |

- **Les 2 dérivées sont mortes (s = 0) à la fin dans les 6 runs avec dérivées**, souvent dès l'epoch 100 ou 200. Pareil que dans leur Notebook 2 sans bruit.
- Pourtant entiers et β appris battent le FNO pour les 3 graines (gain régulier, environ 6 %).
- FNO et DEL-FNO ont **la même architecture** dans leur code (même MLP d'entrée, mêmes 4 couches de Fourier) : seule différence, 2 canaux d'entrée (x, u) contre 4 (x, u, D1, D2).
- Deux explications possibles du gain avec dérivées mortes : (1) les dérivées ont servi au début de l'entraînement avant de mourir (ex. β appris graine 888 : s1 = 0,46 à l'epoch 100) et ont orienté l'apprentissage ; (2) le départ est différent (4 entrées → poids de la 1re couche initialisés plus petits, autre tirage aléatoire).
- **Test pour trancher :** DEL-FNO avec s = 0 fixé dès le départ (4 entrées, dérivées toujours nulles). ≈ 0,95 % → c'est l'initialisation ; ≈ 1,02 % → ce sont les dérivées du début.
- Entiers et β appris à égalité → **le fractionnaire n'apporte rien de plus**.

**Partie A finie (26/11, 128 points, 3 graines). Sortie complète : `results/grille_toolkit_partie_A_sortie.txt`.**

| σ | FNO seul (propre / bruité) | Entiers (1 ; 2) | β appris | Gain entiers / β appris (propre) |
| --- | --- | --- | --- | --- |
| 0 | 1,016 % (± 0,020) | 0,949 % (± 0,036) | 0,957 % (± 0,031) | +6,6 % / +5,8 % |
| 0,01 | 1,257 / 1,343 % | 1,176 / 1,262 % | 1,177 / 1,262 % | +6,4 % / +6,4 % |
| 0,02 | 1,588 / 1,828 % | 1,527 / 1,773 % | 1,526 / 1,781 % | +3,8 % / +3,9 % |

- **Entiers = β appris partout** (écart ≤ 0,01 point) : le fractionnaire n'apporte rien.
- **Le gain des dérivées diminue avec le bruit** (6,6 % → 6,4 % → 3,8 %), à l'inverse de ce que disent les auteurs. À σ = 0,02, le gain (0,06 point) est du même ordre que la variation entre graines du FNO (± 0,07).
- **Dérivées mortes :** à σ = 0, les 2 meurent dans tous les runs. Avec bruit, D1 meurt presque toujours et **seule D2 survit** (s ≈ 0,3 à σ = 0,01 ; s ≈ 0,5-0,6 à σ = 0,02). Exceptions à σ = 0,01 graine 888 : entiers → les 2 mortes ; β appris → D1 vivante (β ≈ 1,98), D2 morte.
- **β de la dérivée qui survit (β appris) :** 1,89 / 1,89 à σ = 0,01 (graines 42, 108), 1,89 / 1,86 / 1,93 à σ = 0,02 → un peu en dessous de 2, comme l'annonce l'article (β\* < ordre de la PDE), mais sans aucun gain d'erreur par rapport à β = 2 figé.
- Le test bruité donne le même classement que le test propre.

**Grille complète (27/11 : parties A, B, C finies). Résumé : `results/grille_toolkit_resume_complet.txt`.** Gain par rapport au FNO seul, test propre / test bruité :

| Cas | FNO seul (propre) | Entiers (1 ; 2) | β appris |
| --- | --- | --- | --- |
| σ = 0, 128 pts | 1,016 % | +6,6 % / +6,6 % | +5,8 % / +5,8 % |
| σ = 0,01, 128 pts | 1,257 % | +6,4 % / +6,0 % | +6,4 % / +6,0 % |
| σ = 0,02, 128 pts | 1,588 % | +3,8 % / +3,0 % | +3,9 % / +2,6 % |
| σ = 0,05, 128 pts | 2,454 % | +0,0 % / −1,5 % | +1,1 % / −0,7 % |
| σ = 0,10, 128 pts | 3,474 % | +1,4 % / −2,3 % | +2,1 % / −2,1 % |
| σ = 0,05, 64 pts | 3,559 % | −1,2 % / −2,1 % | −0,8 % / −1,0 % |
| σ = 0,05, 256 pts | 1,593 % | −3,4 % / −2,0 % | −3,0 % / −1,0 % |

- **Entiers = β appris dans les 7 cases** : le fractionnaire n'apporte jamais rien.
- **Le gain des dérivées disparaît avec le bruit** : environ 6 % jusqu'à σ = 0,01, puis 4 %, puis ≈ 0. Sur le **test bruité**, les dérivées deviennent **nuisibles** dès σ = 0,05 (−1 à −2 %).
- **Résolution (σ = 0,05) :** les dérivées font légèrement pire que le FNO à 64 et à 256 points (−3 % à 256 points). Cohérent avec l'amplification du bruit par la dérivée quand le pas diminue.
- Contraste avec l'article : Table 1 annonce +16,3 % sur Burgers presque en choc à σ = 0,05 ; leur Notebook 3 donne +7,7 % (test propre) ; nous trouvons ≈ 0 %.
- Dans presque tous les runs avec dérivées, au moins une dérivée est morte (D1 surtout).

**Dérivées mortes dans la grille toolkit (parties A et B) :**

| σ | D1 (départ β = 1) | D2 (départ β = 2) | s de D2 à la fin |
| --- | --- | --- | --- |
| 0 | morte (6/6) | morte (6/6) | 0 |
| 0,01 | morte (presque toujours) | vivante | ≈ 0,3 |
| 0,02 | morte | vivante | ≈ 0,5-0,6 |
| 0,05 | morte | vivante | ≈ 0,9-1,1 |
| 0,10 | morte | vivante | ≈ 1,5-1,6 |

- Sans bruit, le modèle final n'utilise aucune dérivée (gain +6 % à expliquer : initialisation ou dérivées du début).
- Plus de bruit → le modèle s'appuie plus sur D2 (s de 0,3 à 1,6), alors que l'erreur ne s'améliore plus et devient pire sur le test bruité : il s'appuie sur une dérivée qui amplifie le bruit.
- D1 meurt tôt (souvent avant l'epoch 200) : le β1 affiché pour « β appris » est figé et ne veut rien dire. Seul β2 est lisible (≈ 1,8-1,9).
- Partie C (64/256 pts) : au moins une dérivée morte dans 5 runs sur 6 par modèle avec dérivées.
- À trancher avec les versions corrigées (s sans relu) du notebook Peu\_de\_donnees\_R1000.

**Pour la comparaison avec la tâche 2 :** comparer les gains par rapport au FNO, pas les erreurs (données différentes). Case la plus proche : 128 points avec bruit (étape 3 ↔ case σ = 0,05, 128 points). Vérifier que l'étape 3 était bien à σ = 0,05. Attention : 4 choses changent entre les deux (modèle, graines, grille, générateur).

## Comparaison avec les auteurs : presque en choc et peu de données (27/11)

**Ce que disent leurs propres sorties publiées** (gain DEL-FNO contre FNO, 3 graines 42/108/888, test propre, 1024 points). Aucun de leurs notebooks ne teste les entiers figés (modèles : FNO et DEL-FNO seulement).

| Notebook | Réglage | Gain |
| --- | --- | --- |
| 2 (ν = 0,1, lisse) | bruit σ = 0 / 0,01 / 0,02 / 0,05 / 0,10 | +13,1 / +12,9 / +9,8 / +10,1 / +21,1 % |
| 2 | n\_train 125 / 250 / 500 / 1000 | −1,7 / +4,1 / +7,4 / +13,1 % |
| 3 (ν = 0,001, presque choc) | bruit σ = 0 / 0,01 / 0,02 / 0,05 / 0,10 | +2,4 / +10,5 / +8,5 / +7,7 / +5,3 % |
| 3 | n\_train 125 / 250 / 500 / 1000 / 1800 | +0,1 / +1,0 / −4,0 / +2,4 / +6,6 % |

- Notebook 3, σ = 0,05 : FNO 1,615 % contre DEL-FNO 1,490 % (+7,7 %), meilleur pour les 3 graines. Sans bruit : +2,4 % seulement (l'article, Table 1 : +26,5 %).
- Article Table 1 (FNO THUML, 5 graines) : Burgers ν = 0,001 +26,5 % (σ = 0) et +16,3 % (σ = 0,05) ; Table 6 (FNO de Li et al.) : β appris = β fixés {1 ; 2} sur Burgers.
- Avec peu de données, leur propre Notebook 3 ne montre **aucun gain** (125 et 500 exemples : +0,1 % et −4,0 %).
- Reynolds : leur Notebook 2 Re ≈ 6 (lisse) ; Notebook 3 et notre tâche 2 Re ≈ 600-1000 ; toolkit Re ≈ 630. Notebooks 2 et 3 = même modèle, seules les données changent.

**Nos gains sans bruit, pour comparer :** Burgers lisse (Notebook 1) entiers +16 %, fractionnaire +18 % (article +15,1 %) ; tâche 2 presque choc 0 / +0,3 % ; toolkit 128 points +6,6 / +5,8 % ; leur Notebook 3 +2,4 %.

**Notebook préparé : `Peu_de_donnees_R1000_tel_quel_vs_corrige.ipynb`** (leurs données ν = 0,001, leur code, leurs graines). 5 modèles : FNO seul, entiers figés, β appris, et les deux mêmes « corrigés » (échelle s sans relu → plus de dérivée morte ; mêmes poids de départ).

- Partie 1 : n\_train 1800, σ = 0. Partie 2 : n\_train 125 et 500, σ = 0. Partie 3 : n\_train 1000, σ = 0,05 (+ test bruité), pour retrouver leur +7,7 %.
- Statut : partie 3 lancée par Secil sur Colab le 30/11, en cours. Parties 1 et 2 à lancer.

## Données toolkit à 1024 points et partie D (27/11)

- Générées : `burgers_toolkit_nu0.01_N1024.npz` (1200 trajectoires, 21 instants, 1024 points, 94 Mo). Mêmes trajectoires que la version 256 points (écart 0,65 % à l'instant final, dû à la résolution) ; pente maximale du choc ≈ 73 (≈ 54 à 256 points). Copié dans `data/` sur le PC ; à mettre dans le Drive `MLDM_donnees`.
- Notebook `Grille_toolkit_PARTIE_D_1024pts.ipynb` : σ = 0,05 à 1024 points, 3 modèles × 3 graines (9 runs). Question : à la résolution des auteurs, retrouve-t-on un gain comme leur +7,7 % ? Statut : à lancer.
- Leçon : on aurait dû garder 1024 points dès le départ (comme les auteurs).

## État au 30/11 et suite

**Ce qu'on sait :** sur Burgers presque en choc (nos données, toolkit), entiers figés = β appris partout ; le petit gain des dérivées (≈ 6 % sans bruit) disparaît avec le bruit et devient négatif sur le test bruité ; presque tous les runs ont au moins une dérivée morte.

**À faire, dans l'ordre :**

1. Analyser la partie 3 du notebook Peu\_de\_donnees (retrouve-t-on +7,7 % ? tel quel contre corrigé ? entiers contre β appris ? test bruité).
2. Lancer les parties 1 et 2 (1800, puis 125 et 500 exemples).
3. Lancer la partie D (1024 points) et comparer à la case 256 points.
4. Test dérivées mortes : DEL-FNO avec s = 0 fixé dès le départ (initialisation ou dérivées du début ?).
5. Tâche 3 : Burgers / chaleur fractionnaire avec le toolkit, même grille.
6. Demander à Bilal ses erreurs par graine (+15,2 % contre nos +10,2 %).
7. Reporter les corrections des slides dans le rapport (13 janvier). Cas 2D seulement s'il reste du temps.

## Tâche 3 : Burgers fractionnaire β = 1,5 (03/12)

- Choix : même grille que le toolkit (mêmes départs u(0), 1024 points, T = 1, α = 1, 1200 trajectoires) ; seule l'équation change : β = 2 → β = 1,5.
- **Problème à ν = 0,01 :** avec β = 1,5, la diffusion est plus faible aux hautes fréquences, donc le mur est beaucoup plus fin (il faudrait plus de 10 000 points). À 1024 points, les données sont cassées : ≈ 675 bosses par courbe (contre 4 pour β = 2), spectre qui s'empile à la coupure. ν = 0,05 : encore cassé (2 à 156 bosses).
- **Décision : ν = 0,1** (mur aussi large qu'avec β = 2 et ν = 0,01). Données propres : 2,2 bosses en moyenne (1 à 5), spectre qui descend (mode 200 : 4,5e-5 du niveau des modes 1–4).
- Fichier : `burgers_toolkit_frac_beta1.5_nu0.1_N1024.npz` (1200 × 21 × 1024, 94 Mo), u(0) identiques au fichier β = 2. Script : `src/generer_toolkit_burgers_frac_beta1.5_N1024.py`.
- Notebook : `notebooks/Tache3_Burgers_fractionnaire_beta1.5.ipynb` (cases A/B/C + D, 3 modèles × 3 graines). Statut : à lancer.
- À dire dans le rapport : ν n'est pas le même qu'en tâche 2 (0,1 contre 0,01), à cause de la résolution.
- Vérif des données de la question 2 : choc, Li régénéré, toolkit 1024 propres ; toolkit 256 points : petites oscillations (Gibbs) dues à la troncature spectrale du toolkit (écart moyen 0,1 % de l'amplitude, max 3 % près du mur) → une phrase dans le rapport.
- Suivi des tests : tableau « Grille des tests FNO » (https://claude.ai/artifact/JGfgFqtM9GkE8BMv1c95rg).
