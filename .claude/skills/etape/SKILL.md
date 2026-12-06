---
name: etape
description: Fait avancer numbench d'une case de PLAN.md (la suivante dans l'ordre d'exécution, ou celle donnée en argument) en appliquant le protocole du §2 jusqu'à la définition de « fait ».
argument-hint: "[X.Y]"
disable-model-invocation: true
---

# /etape — avancer d'une case de PLAN.md

Case demandée : « $ARGUMENTS » (vide = la première case non cochée dans l'ordre d'exécution).

Une seule case par invocation : ne pas enchaîner sur la suivante.

## 1. Trouver la case

- Lis PLAN.md : le §2 « Règles de travail avec Claude Code » et la phase de la case.
- Sans argument : prends la première case non cochée dans l'**ordre d'exécution**. L'ordre qui fait foi est celui écrit dans PLAN.md (paragraphe « Ordre d'exécution » en tête de la phase 0) ; actuellement : 0.1 → 0.2 → 0.3 → 0.4 → 0.7 → 0.8 → 4.1 → 4.2 → 4.3 → 4.4, puis la phase 1. Une case marquée « à faire avant X.Y » se fait juste avant X.Y (0.5 et 0.6 juste avant 1.5). Une sous-case marquée « après X.Y » se fait juste après X.Y ; la case parente est cochée sans elle.
- Annonce la case, son ou ses types (🧠, ✍️, 🤖 : traiter les sous-cases dans l'ordre où elles apparaissent) et ses critères ✅.

## 2. Garde-fou, toujours en premier

Vérifie que chaque critère ✅ est atteignable : cohérence mathématique, coût de calcul, tolérances numériques (fais un calcul rapide si besoin). Si un critère semble faux ou irréaliste : **arrête-toi** et signale-le à l'utilisateur avec une proposition de correction. Ne jamais ajuster discrètement le problème (paramètres, données, tolérances, solution exacte) pour faire passer un test.

## 3. Selon le type

### 🧠 Maths dans `notes/`
- Explique clairement ce qui est attendu, section par section, sans donner les résultats.
- L'utilisateur écrit `notes/X.Y.md`. Tu relis et tu réponds par des indices, jamais par la dérivation complète.
- Si au moins 90 % de ce qu'il fallait faire est juste : complète et mets au propre la note, coche la sous-case 🧠, et dis précisément ce que tu as ajouté.

### ✍️ Code écrit par l'utilisateur
- Ajoute le ou les fichiers d'implémentation à `.claude/mes-fichiers.txt` (s'ils n'y sont pas).
- Écris d'abord les tests, rouges, à partir des critères ✅, dans `tests/test_X_Y_<nom>.py`.
- Ne JAMAIS écrire l'implémentation, même partiellement, même « pour montrer ». L'aide se fait par indices ; la relecture par `/relecture <fichier>`.
- La case est cochée par l'utilisateur, ou par toi si au moins 90 % est juste et la suite complète verte.

### 🤖 Code écrit par Claude
- **Mode plan d'abord** : plan d'implémentation **et une partie d'explication pour un étudiant** (les notions, le pourquoi, les pièges). Attends la validation avant d'écrire du code.
- Code pour une dimension d quelconque quand c'est naturel ; docstrings en anglais avec le schéma en LaTeX ; suivre les dérivations de `notes/` et signaler toute incohérence au lieu de corriger en silence.

## 4. Définition de « fait » (règle 7 du §2)

1. Chaque critère ✅ est un test permanent dans `tests/test_X_Y_<nom>.py` (tests longs marqués `@pytest.mark.slow`).
2. Si la case produit des nombres : une référence via la fixture `check_reference("X.Y", valeurs)` (tolérances dans `numbench/testing.py`). Création initiale avec `pytest tests/test_X_Y_<nom>.py --update-reference`, couverte par l'accord sur le plan ; ensuite figée.
3. La suite complète est verte : `.venv\Scripts\python -m pytest` (tests lents compris), `ruff check .` et `ruff format --check .`.
4. Coche les cases dans PLAN.md (🤖 : toi ; 🧠 et ✍️ : règle des 90 %).
5. Termine par une section **« Essaie toi-même »** : 2 ou 3 commandes à taper dans le terminal de VS Code (`.venv\Scripts\python ...`) et ce que l'utilisateur doit voir.
6. **Pause** : ne commite pas. Attends le signal de l'utilisateur, puis commit `X.Y : <résumé>`, push, et vérifie la CI.

## Rappels

- Tests et références d'une case validée sont figés : on corrige le code, pas le test (sinon, demander à l'utilisateur).
- Explique ce que fait chaque nouvel outil ou commande en une ou deux phrases : l'utilisateur apprend en même temps.
