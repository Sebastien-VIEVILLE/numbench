---
name: verifie
description: Vérifie le travail de l'utilisateur sur la sous-case 🧠 ou ✍️ en cours de PLAN.md — pourcentage de complétion, seuil des 90 %, ce qui manque pour finir, et de très légers indices. Ne modifie aucun fichier.
argument-hint: "[X.Y]"
disable-model-invocation: true
disallowed-tools: Edit, Write, NotebookEdit
---

# /verifie — où j'en suis sur la case en cours

Case demandée : « $ARGUMENTS » (vide = la case en cours).

Pendant cette vérification, les outils d'écriture sont retirés : tu ne modifies aucun fichier (pas de commande shell qui écrit non plus) et tu ne coches rien. Tu ne donnes jamais la réponse : ni résultat, ni formule finale, ni dérivation, ni code.

## 1. Trouver la case et la sous-case

- Lis PLAN.md : le §2 « Règles de travail avec Claude Code » et la phase de la case.
- Sans argument : la case en cours est la première case non cochée dans l'**ordre d'exécution** (paragraphe « Ordre d'exécution » en tête de la phase 0 de PLAN.md ; mêmes règles que `/etape`, y compris « à faire avant X.Y » et « après X.Y »).
- La sous-case à vérifier est la première sous-case 🧠 ou ✍️ non cochée de cette case, dans l'ordre où elles apparaissent.
- S'il ne reste aucune sous-case 🧠 ou ✍️ non cochée, la suite revient à Claude : dis-le (« tape `/etape` ») et arrête-toi.

## 2. Ce qu'il fallait faire

Fais la liste des éléments attendus, à partir du texte du plan, pour que le pourcentage ne dépende pas de ton humeur :

- chaque élément demandé par la sous-case, découpé là où le texte sépare par « ; », « , » ou « et », questions comprises (« que remarques-tu ? » est un élément) ;
- 🧠 : une dérivation compte avec ses étapes ; un résultat juste sans les étapes qui y mènent est partiel ;
- ✍️ : en plus, chaque critère ✅ de la case (un élément chacun), la docstring avec le schéma en LaTeX (CLAUDE.md), et, si la case a une étude de convergence, la prédiction écrite dans `notes/X.Y.md` avant de lancer (règle 6 du §2).

## 3. Regarder le travail

- 🧠 : `notes/X.Y.md` (dis-le s'il n'existe pas). Refais chaque calcul toi-même pour juger s'il est juste (un calcul rapide en SymPy est permis, mais n'en montre pas le résultat).
- ✍️ : les fichiers d'implémentation de la case listés dans `.claude/mes-fichiers.txt`, ses tests `tests/test_X_Y_*.py` et la note `notes/X.Y.md`. Lance `.venv\Scripts\python -m pytest tests/test_X_Y_<nom>.py -q` et `.venv\Scripts\python -m ruff check <fichier>`. Si les tests n'existent pas encore, dis-le (`/etape` les écrit avant le code) et juge seulement ce qui est écrit.

## 4. Noter

- Chaque élément vaut 1 (juste et complet), ½ (présent mais incomplet, ou juste mais sans les étapes) ou 0 (absent ou faux). Un élément faux vaut 0 même s'il est long : la règle compte ce qui est **juste**.
- ✍️ : un critère ✅ vaut 1 si son test est vert, 0 s'il est rouge.
- **Complétion** = 100 × (somme des points) / (nombre d'éléments), arrondie à l'entier.
- ≥ 90 % : la sous-case peut être cochée (règle des 90 % de CLAUDE.md). Dis-le, et que `/etape` la finalise (🧠 : compléter et mettre au propre la note, puis cocher ; ✍️ : suite complète verte, puis cocher). Sinon, dis ce qui manque.

## 5. Répondre

1. Une ligne : case, sous-case (type et texte court), fichiers regardés.
2. **Complétion : NN %**, et si le seuil de 90 % est atteint.
3. Un tableau : élément | état (✅ juste, ⚠️ partiel, ❌ manquant, ❌ faux) | points | remarque d'une ligne, avec `fichier:ligne` pour ce qui est faux.
4. **Ce qui manque pour finir** : liste courte, du plus important au moins important.
5. **Indices** : au plus un indice **très léger** par point manquant ou faux — une question ou une direction (« relis quelle fonction porte la dérivée »), jamais le résultat. Pour un indice plus fort : `/indice <point>`.
