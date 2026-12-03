# Projet MLDM 2026-2027 — Partie 1 (FNO + dérivées fractionnaires)

## Qui je suis et comment m'aider
- Secil, étudiante en master MLDM (2e année), Université Jean Monnet, Saint-Étienne. Accorder au féminin.
- Je travaille sur la **partie 1 (Q1)** du projet, en binôme. Un autre binôme fait la partie 2 (découverte de PDE).
- Réponds en **français**. Explique simplement, étape par étape, avec des exemples concrets et des chiffres.
  Pas trop d'informations d'un coup. Pas de code tant que je ne le demande pas.
  Je comprends bien le ML classique ; Fourier et les dérivées fractionnaires sont nouveaux pour moi.
- Slides : peu de slides, peu de texte, des tableaux, de jolies transitions.
- Règle de travail : **une seule chose qui change à la fois** entre deux tests ; toujours les 3 modèles
  (FNO seul / dérivées entières figées 1 et 2 / dérivées fractionnaires apprises) dans les mêmes conditions.
- Graines : pour nos propres tests, **3 graines différentes des leurs** (eux : 42, 108, 888 ; nous : par ex. 1, 2, 3).

## Le projet
Titre : « What Do Fractional Derivatives Bring to Physics-Informed Machine Learning? »
(Baptiste Mathevon & Marc Sebban, Laboratoire Hubert Curien / Inria MALICE). Sujet complet : docs/.

**Question Q1 :** est-ce que donner des dérivées fractionnaires en entrée rend un FNO plus précis ?

Tâches demandées par le prof (le sujet ne dit pas quel notebook utiliser) :
1. Adapter le code de Mehouachi & Jabari (2026) pour apprendre à partir de paires `(u(t), u(t + δt))`
   au lieu de `u(0) -> u(T)`. Fenêtre de temps possible. Évaluer l'erreur sur un pas et le **rollout**.
2. Sur des PDE d'ordre entier, comparer FNO standard / FNO + dérivées entières / FNO + dérivées fractionnaires apprises.
   NB du prof : le gain serait plus net avec des données bruitées et/ou peu nombreuses.
3. Refaire la comparaison sur des PDE fractionnaires (Yu et al. 2025 ou toolkit).

Calendrier : présentation d'avancement de 15 min toutes les 2 semaines ; rapport 4 pages LaTeX ICML 2026 le
**13 janvier** ; présentation finale 20 min les 14-15 janvier.

## L'article de référence
Mehouachi & Jabari, « Fractional is Better: Learnable Derivative Orders in Neural Operator Learning », ICML 2026.
arXiv : https://arxiv.org/pdf/2610.20363 — Code : https://github.com/FaresBMehouachi/delNO —
Diapos ICML : https://icml.cc/media/icml-2026/Slides/63643.pdf

- Idée (∂-NO) : une couche au début calcule des dérivées de u ; le FNO reçoit `(x, u, s1·D^β1 u, s2·D^β2 u)`.
  β et s appris avec le reste du réseau. Perte L2 sur des exemples (pas un PINO).
- Dérivée de Grünwald-Letnikov, 16 points, w0 = 1, w_k = w_{k-1}(k-1-β)/k. Équivalent Fourier : × (iξ)^β.
- Affirmation centrale : β* < ordre de la PDE (le bruit est amplifié par la dérivée).
- Tableau principal : 5 graines, code **non publié**. Burgers ν = 0,1 : FNO 0,065 % / ∂-FNO 0,055 % sans bruit ;
  0,250 % / 0,190 % avec σ = 0,05 (protocole de bruit non précisé).
- **Annexe I.5, Table 6** : β appris contre β = 1, 2 fixés. Sur Burgers : 0,098 % / 0,078 % / 0,079 % →
  ils écrivent qu'apprendre β n'apporte rien sur Burgers (gain seulement Navier–Stokes et Darcy).
- L'article ne dit pas comment s est paramétré et ne parle pas des dérivées mortes.
- Dépôt GitHub : 3 notebooks seulement, tous sur Burgers (vérifié sur tout l'historique) :
  - Notebook 1 : démo Burgers ν = 0,1, 1 graine. 12 modes, s = h_eff^(−β), β plafonné à 2 (clamp → gradient nul),
    bug : OneCycleLR écrase le lr 10× des β.
  - Notebook 2 : Figure 2 (β contre bruit / nombre de données / modes), Burgers ν = 0,1, 3 graines. 16 modes,
    β = exp(γ) sans plafond, **s = relu(s) → dérivées mortes**, bords remplis de zéros, OneCycle pic à 10 %,
    bruit sur les entrées d'entraînement seulement, test propre.
  - Notebook 3 : pareil pour Burgers ν = 0,001.

## Ce qu'on a trouvé (journal complet : doc « Journal de bord », lien plus bas)
Notebook 1 (Burgers ν = 0,1, 1024 points, graine 42 sauf mention) :
- Reproduction : FNO 0,074 %, ∂-FNO 0,061 % (β 1,35 ; 2,00).
- Sans plafond (T3) 0,060 % ; bon lr (T4b) 0,061 % avec β1 = 1,70 → β change, l'erreur non.
- β fixés (T8) : 1 et 2 → 0,062 % ; 0,5 et 2 → 0,063 %. Ordre 2 seul 0,063 %, ordre 1 seul 0,068 % (T9).
  → les dérivées entières suffisent (confirmé par leur annexe).
- Bruit σ = 0,05 : T10 (train seul) FNO 0,448 / entières 0,498 / frac 0,526 % ; T10b (train + test)
  0,630 / 0,643 / 0,634 % (β 1,14 ; 1,59). Rapport bruit/signal de D² à 1024 points ≈ 63.
- T11b (128 points, bruit renouvelé à chaque passage) : 1,309 / 1,311 / 1,311 % (β 0,46 ; 1,64).
- T11c (on éteint les canaux) : entières → sans dérivées 4,43 % (il s'en sert beaucoup mais n'en a pas besoin) ;
  fractionnaires → 1,82 % (il s'appuie surtout sur u).
Notebook 2 (leur code, leurs graines, σ = 0,05) :
- Reproduction (test propre) : FNO 0,374 %, DEL-FNO 0,345 % → +7,7 % (eux +10,1 %). Une dérivée morte dans
  chaque run, pas toujours la même. β2 > 2 (6,32 ; 2,14 ; 2,12).
- β plafonné à 2 : 0,341 % → aucun changement ; β2 collé à 2.
- **Test bruité** : FNO 0,569 % (± 0,020), DEL-FNO 0,558 % (± 0,021) → +2,0 %, sous la variation entre graines.
  → leur gain avec bruit vient surtout du test propre.
- Dans leurs propres sorties publiées : 30 runs DEL-FNO sur 39 (Notebook 2) et 33 sur 42 (Notebook 3) finissent
  avec au moins une dérivée morte (s = 0). Sans bruit (Notebook 2), les deux dérivées sont mortes pour les 3 graines.

Tâche 2 — notre benchmark Burgers presque en choc (ν = 0,001, Re ≈ 600, Notebook 1 corrigé, graines 1/2/3) :
- Sans bruit : FNO 3,921 / entiers 3,930 / frac 3,905 % → égalité.
- σ = 0,05, 1024 points (test bruité) : 5,119 / 5,209 / 5,135 % → égalité (test propre aussi).
- σ = 0,05, 128 points : 9,902 / 9,624 / 9,778 % → petit avantage entiers, non significatif.
Grille toolkit (données du toolkit du prof, ν = 0,01 sur [0, 2π), Re ≈ 630 ; code du Notebook 2 tel quel,
graines 42/108/888, 1000/200) — gain contre FNO, test propre / bruité :
- σ = 0 : +6,6 / +5,8 % (entiers / β appris) ; σ = 0,01 : +6,4 % ; σ = 0,02 : ≈ +4 % ; σ = 0,05 : ≈ 0 (test bruité −1 à −2 %) ;
  σ = 0,10 : +1 à +2 % propre, −2 % bruité ; σ = 0,05 à 64, 256 et 1024 points : légèrement pire que FNO
  (−3 % à 256 et à 1024 points : FNO 0,929 / entiers 0,959 / β appris 0,946 % à 1024) → la résolution n'explique pas l'écart.
- Entiers = β appris dans toutes les cases. Dérivées mortes : sans bruit les 2 meurent ; avec bruit D1 meurt, D2
  survit (s ≈ 0,3 → 1,6 quand σ augmente), β2 lisible ≈ 1,8-1,9.
Sorties publiées des auteurs (3 graines, test propre, 1024 points) : Notebook 3 (ν = 0,001) +2,4 % sans bruit,
+7,7 % à σ = 0,05 ; peu de données (125 / 500) +0,1 / −4,0 %. Aucun de leurs notebooks ne teste les entiers figés.

Peu_de_donnees R1000 (03/12, données régénérées, leur code, graines 42/108/888, 5 modèles) — test propre, FNO / entiers / β appris :
- n = 125 : 18,48 / 18,22 / 18,21 % ; n = 500 : 9,08 / 8,88 / 8,89 % ; n = 1800 : 2,70 / 2,59 / 2,60 % (gains +1,4 à +4,7 %).
- n = 1000, σ = 0,05 : 5,45 / 5,46 / 5,49 % (test bruité 5,60 / 5,60 / 5,64 %) → aucun gain, pas de +7,7 %.
- Entiers = β appris partout ; corrigé (sans relu) = tel quel partout.
- Les gains sans bruit ne viennent pas des dérivées : à n = 1800 leur DEL-FNO a les **2 dérivées mortes dans les 3 graines**
  et gagne quand même +3,7 % ; le gain vient surtout d'une graine où le FNO seul tombe mal (variabilité d'initialisation).

Conclusion actuelle (30/11) : sur Burgers, le gain vient des dérivées, pas du fractionnaire (entiers = appris
partout) ; presque en choc, le petit gain disparaît avec le bruit et devient négatif sur un test bruité.
On ne retrouve pas le +16,3 % de l'article ni le +7,7 % de leur Notebook 3 (en cours de vérification).

**02/12 — données du Notebook 3 introuvables :** le fichier des auteurs (burgers_v1000_t200_r1024_N2048.mat, lien
Google Drive de leur code) n'existe plus. Régénéré avec la recette de Li et al. 2020 (u0 ~ N(0, 625(−Δ+25I)^(−2)) sur
[0, 1], ν = 0,001, T = 1, 2048 trajectoires, 1024 points) : `data/burgers_li_regenere_v1000_r1024_N2048.mat` (16 Mo,
clés a et u, forme (2048, 1024)), script `src/generer_burgers_li_v1000.py` (sur GitHub). Le notebook
`Peu_de_donnees_R1000_tel_quel_vs_corrige.ipynb` est adapté pour le lire (cellule 0 Drive, chargeur MIN_SIZES, nom du
fichier). Sans Colab (RunPod) : copier le .mat dans ./data et ignorer la cellule Drive. Partie 3 = n_train 1000,
σ = 0,05, 5 modèles × graines 42/108/888, test propre + test bruité. Leurs chiffres (+7,7 %) = repère seulement.
Recherche du fichier d'origine (02/12, 17 h) : introuvable en ligne (Google, Hugging Face, Zenodo). Indice dans les
sorties de leur Notebook 3 : fichier HDF5 de 3,2 Go, clés input / output / u0 / sigma / tau / gamma / visc / tspan / steps,
output de forme (2048, 201, 1024) (201 instants, on garde le dernier). Leurs paramètres du champ initial (sigma, tau, gamma)
et leur temps final (tspan) peuvent donc différer de notre recette. Nos erreurs sont ≈ 2 à 5× les leurs
(n = 125 : 18,5 % contre 11 % ; n = 1800 : 2,6 % contre 0,54 %). Données vérifiées propres (pas d'oscillations, spectre résolu).
Piste : demander le fichier ou ses paramètres aux auteurs (Mehouachi).

## Prochaines étapes (au 30/11)
1. Analyser `Peu_de_donnees_R1000_tel_quel_vs_corrige.ipynb` (leurs données ν = 0,001, 5 modèles : FNO, entiers,
   β appris, + les 2 « corrigés » = s sans relu). **FAIT le 03/12 sur RunPod** (parties 1, 2, 3 = 60 entraînements,
   données régénérées) → `results/peu_de_donnees_R1000_resultats_finaux.md`. À analyser / mettre dans le journal et le rapport.
2. Partie D (1024 points) : faite le 01/12, aucun gain (−2 à −3 %).
3. Test dérivées mortes : DEL-FNO avec s = 0 fixé dès le départ (le gain sans bruit vient-il de l'initialisation ?).
4. Tâche 3 : Burgers fractionnaire β = 1,5 avec le toolkit, même grille, mais **ν = 0,1** (à ν = 0,01 données cassées à 1024 points). Données prêtes le 03/12 (`burgers_toolkit_frac_beta1.5_nu0.1_N1024.npz`), notebook `Tache3_Burgers_fractionnaire_beta1.5.ipynb` à lancer. Puis tâche 1 (u(t) → u(t+δt) + rollout).
5. Demander à Bilal ses erreurs par graine (+15,2 % contre nos +10,2 %).
6. Rapport (13 janvier) : y mettre les corrections des slides (les slides ne changent plus). 2D seulement s'il reste du temps.

### À faire plus tard (03/12, à lancer quand Secil le dira ; d'abord comprendre les résultats Peu_de_donnees)
- Test de l'initialisation : DEL-FNO avec s = 0 figé dès le départ. S'il fait aussi bien que DEL-FNO, le gain vient du
  point de départ du réseau et pas des dérivées. Quelques runs.
- Calibrer les données régénérées (nos erreurs 2 à 5× les leurs : FNO 1800 ex. 2,70 % contre 0,54 %) : quelques versions
  avec des amplitudes de départ différentes, un FNO seul à 1800 exemples chacune (3 graines, ~10 min/run), garder celle
  à ≈ 0,54 %, relancer la partie 3 dessus. Réglages du script Li et al. (σ = 7², τ = 7, γ = 2,5) non vérifiés.

## Comment on travaille
- Calculs sur **Google Colab** (forfait payant : GPU L4 conseillé ; fermer la session après chaque run).
- Données dans le Drive : `MyDrive/MLDM_donnees` (`burgers_data_R10.mat` 644 Mo, données ν = 0,001 des auteurs,
  `burgers_toolkit_nu0.01_N256.npz`, `burgers_toolkit_nu0.01_N1024.npz`, `burgers_toolkit_frac_beta1.5_nu0.1_N1024.npz`). Les notebooks le copient
  dans `./data` au démarrage et y sauvegardent les résultats (CSV).
- **RunPod (depuis le 02/12)** : pod GPU (RTX A5000) piloté par Claude en SSH depuis le PC de Secil.
  - Clé SSH : `.ssh_runpod/id_ed25519` dans le dossier du projet sur le PC (**pas sur GitHub**). La clé publique
    (`secil-mldm-runpod`) est dans les réglages RunPod et dans `~/.ssh/authorized_keys` du pod.
  - Adresse du pod : `.ssh_runpod/pod.txt` (sur le PC). IP et port changent si le pod redémarre (onglet Connect →
    « SSH over exposed TCP » ; celle en ssh.runpod.io ne permet pas scp). Le lien Jupyter du pod ne marche pas en script.
  - Script : `runpod/run_peu_de_donnees.py` = cellules 2 à 9 + RÉGLAGES du notebook Peu_de_donnees, **code inchangé**,
    sans la cellule Drive ; les CSV vont dans `./resultats`. Lancement : `python run_peu_de_donnees.py 3` (ou 1, 2).
    Relancer saute les entraînements déjà dans le CSV.
  - Sur le pod : `/workspace/fno/` (script, `data/burgers_li_regenere_v1000_r1024_N2048.mat`,
    `resultats/peu_de_donnees_R1000_partie_3.csv`, journal du run `partie3.log`). Lancé avec nohup (tourne même
    si la connexion coupe). Penser à arrêter le pod à la fin (facturé à l'heure).
  - Suivi : `results/peu_de_donnees_R1000_partie_3.csv` (copie du CSV du pod) et `results/runpod_partie3_suivi.md`.
- Ne jamais faire « Tout exécuter » sur un notebook qui contient plusieurs tests : lancer seulement la cellule voulue.
- Après chaque test : ajouter les lignes dans `results/resultats.csv`
  (date, etape, dataset, modele, epochs, bruit, graine, params_k, erreur_test_pct, betas)
  et une entrée dans le journal de bord.
- Sauvegarde GitHub (public, sans les données ni docs/ ni external/) : https://github.com/SecilClskn/Projet_FNO_fractionnaire
- Docs en ligne : Journal de bord https://claude.ai/artifact/T5rPnCq3Mnt8Mk84561m6V ;
  Résumé pour le binôme https://claude.ai/artifact/DYX9KkWf1hB8KUGi5qM3Qc ;
  Slides 1re présentation https://claude.ai/artifact/4UhtQkTfCnd6qphAMpRDPv ;
  Résumé de l'article https://claude.ai/artifact/7gvNDmSZfJNrPiWvyjCscb.

## Organisation du dossier
- docs/ : sujet du projet et slides du cours
- external/delNO/ : dépôt des auteurs (3 notebooks)
- data/ : données (générées ou téléchargées)
- src/ : code Python (generer_donnees.py : chaleur, chaleur_frac, burgers, allen_cahn → .npz)
- notebooks/ : Etape_B_reproduction_Burgers (tests T1 à T11), T11b_bruit_renouvele_128pts (T11b + T11c),
  Notebook2_reproduction_bruit005, Notebook2_bruit005_test_bruite, Tache2_Burgers_choc (tâche 2),
  Grille_toolkit_Burgers_choc_modele_auteurs (grille A/B/C), Grille_toolkit_PARTIE_D_1024pts,
  Peu_de_donnees_R1000_tel_quel_vs_corrige, Kaggle_Grille_toolkit_PARTIE_A/B/C (pas utilisés)
- runpod/ : scripts pour lancer les notebooks sur RunPod (run_peu_de_donnees.py)
- results/ : resultats.csv, notes de tests, sorties de la grille toolkit (grille_toolkit_*.txt)
- journal_de_bord.md : copie du journal en ligne (mise à jour le 30/11 ; la version en ligne fait foi)
