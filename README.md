# Projet FNO fractionnaire (MLDM, partie 1)

Est-ce que des dérivées fractionnaires apprises, données en entrée d'un FNO, le rendent plus précis
quand il apprend à prédire l'instant suivant u(t) -> u(t + δt) ?

Le contexte complet (sujet, article, plan) est dans CLAUDE.md.

## Avancement
- [x] Comprendre l'article
- [x] Reproduire l'article sur Burgers (code delNO)
- [ ] Préparer les données « un pas »
- [ ] Premier FNO « un pas » + rollout
- [x] Slides de la 1re présentation
- [x] Tâche 2 : Burgers presque en choc (notre benchmark + grille toolkit)
- [ ] Comparaison avec les auteurs : peu de données / ν = 0,001 / 1024 points
- [ ] Tâche 3 : PDE fractionnaires (toolkit)
- [ ] Rapport (13 janvier) et présentation finale (14-15 janvier)

## Ce qui n'est pas dans ce dépôt
- **Données** (`data/`, ~200 Mo) : gardées dans le Drive (`MLDM_donnees`). Regénérables avec
  `src/generer_donnees.py`, `src/generer_burgers_choc*.py` (nos données tâche 2) et `src/generer_toolkit_burgers_N256.py` / `_N1024.py`
  (Burgers ν = 0,01 avec le toolkit du prof). Les données des auteurs (`burgers_data_R10.mat`, ν = 0,001)
  se téléchargent depuis leur dépôt.
- **Code des auteurs** : https://github.com/FaresBMehouachi/delNO (Mehouachi & Jabari, ICML 2026).
- **Sujet et cours** (`docs/`) : documents du cours, non publiés ici.

## Où trouver quoi
- `CLAUDE.md` : contexte complet, résultats principaux, prochaines étapes.
- `journal_de_bord.md` : tous les tests et remarques (copie du journal en ligne).
- `notebooks/` : un notebook par série de tests (lancés sur Google Colab).
- `results/` : `resultats.csv` (toutes les erreurs) et sorties texte des grilles.
