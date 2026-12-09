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
- Sans argument : prends la première case non cochée dans l'**ordre d'exécution**. L'ordre qui fait foi est celui écrit dans PLAN.md (paragraphe « Ordre d'exécution » en tête de la phase 0) ; actuellement : 0.1 → 0.2 → 0.3 → 0.4 → 0.7 → 0.8 → 4.1 (avancée) → 0.5 → 0.6, puis l'ordre du plan (1.1 → … → 1.5, phase 2, phase 3, puis 4.2 → 4.3 → …). Une case marquée « à faire avant X.Y » se fait juste avant X.Y (0.5 et 0.6 juste avant 1.1). Une sous-case marquée « après X.Y » se fait juste après X.Y ; la case parente est cochée sans elle.
- Annonce la case, son ou ses types (🧠, ✍️, 🤖 : traiter les sous-cases dans l'ordre où elles apparaissent) et ses critères ✅.

## 2. Garde-fou, toujours en premier

Vérifie que chaque critère ✅ est atteignable : cohérence mathématique, coût de calcul, tolérances numériques (fais un calcul rapide si besoin). Si un critère semble faux ou irréaliste : **arrête-toi** et signale-le à l'utilisateur avec une proposition de correction. Ne jamais ajuster discrètement le problème (paramètres, données, tolérances, solution exacte) pour faire passer un test.

## 3. Selon le type

### 🧠 Maths dans `notes/`
- Explique clairement ce qui est attendu, section par section, sans donner les résultats.
- Si la case introduit une méthode, sa note suit le modèle `notes/modele-methode.md` : crée le squelette `notes/X.Y.md` (titre « X.Y — <méthode> » et section « ## Dérivation » seule ; « Code », « Figure » et « Ce que j'ai appris » s'ajoutent en fin de case, §4). La dérivation va dans « Dérivation », en sous-sections `###`.
- L'utilisateur écrit `notes/X.Y.md`. Tu relis et tu réponds par des indices, jamais par la dérivation complète.
- Si au moins 90 % de ce qu'il fallait faire est juste : complète et mets au propre la note, coche la sous-case 🧠, et dis précisément ce que tu as ajouté.

### ✍️ Code écrit par l'utilisateur
- Ajoute le ou les fichiers d'implémentation à `.claude/mes-fichiers.txt` (s'ils n'y sont pas).
- Écris un **script d'exploration** `scripts/explore_X_Y.py` : il construit un problème typique de la case comme le font les tests, puis affiche chaque donnée dont le code aura besoin — où la lire (`problem.nu`, `problem.bc["xmin"].g`…), son type, sa forme — et montre les appels avec les bonnes formes (points `(d, n)`, `t = None` en stationnaire) ainsi que la forme attendue des résultats. Aucune partie de l'implémentation. Donne la commande pour le lancer et ce qu'il affiche.
- Écris d'abord les tests, rouges, dans `tests/test_X_Y_<nom>.py`, à partir des critères ✅ :
  - en tête, des **tests intermédiaires** `test_stepN_<nom>` (N = 1, 2, …), un par petite fonction, dans l'ordre où l'écrire, avec des valeurs attendues calculées à la main sur de petits cas ; la docstring du fichier donne le nom et la signature de chaque fonction. L'utilisateur avance étape par étape avec `pytest tests/test_X_Y_<nom>.py -k step1`, puis `step2`… S'il préfère découper autrement, adapte les tests intermédiaires tant qu'ils ne sont pas commités ;
  - ensuite, les tests des critères ✅ et de l'interface.
  L'ensemble couvre la majorité des cas testables (critères ✅, cas limites, interface attendue, entrées invalides) : dès que tous les tests passent, la sous-case est validée.
- Ne JAMAIS écrire l'implémentation, même partiellement, même « pour montrer ». L'aide se fait par indices ; la relecture par `/relecture <fichier>`.
- Dès que tous les tests de la case passent (sauf celui de la référence, créée au §4) : la sous-case ✍️ est validée, coche-la, et prends la suite :
  1. garde une copie du fichier ✍️ (dans le scratchpad) pour comparer ensuite ;
  2. écris les docstrings en anglais avec le schéma en LaTeX, en suivant `notes/X.Y.md` ;
  3. traduis en anglais les noms français (fonctions, variables, paramètres, messages d'erreur) ;
  4. ne change **rien d'autre** au code : ni la logique, ni la structure, ni l'algorithme (ruff, lancé par le hook, ne fait que la mise en forme). Un défaut repéré se signale à l'utilisateur, comme en `/relecture`, sans le corriger ;
  5. vérifie que le comportement est identique : tests verts, et mêmes nombres qu'avec la copie (valeurs nodales, erreurs) ;
  6. montre le diff exact à l'utilisateur, puis continue avec la définition de « fait » (§4).

### 🤖 Code écrit par Claude
- **Mode plan d'abord** : plan d'implémentation **et une partie d'explication pour un étudiant** (les notions, le pourquoi, les pièges). Attends la validation avant d'écrire du code.
- Code pour une dimension d quelconque quand c'est naturel ; docstrings en anglais avec le schéma en LaTeX ; suivre les dérivations de `notes/` et signaler toute incohérence au lieu de corriger en silence.

## 4. Définition de « fait » (règle 7 du §2)

1. Chaque critère ✅ est un test permanent dans `tests/test_X_Y_<nom>.py` (tests longs marqués `@pytest.mark.slow`).
2. Si la case produit des nombres : une référence via la fixture `check_reference("X.Y", valeurs)` (tolérances dans `numbench/testing.py`). Création initiale avec `pytest tests/test_X_Y_<nom>.py --update-reference`, couverte par l'accord sur le plan (🤖) ; pour une case ✍️, demande l'accord explicite de l'utilisateur (CLAUDE.md) ; ensuite figée.
3. La suite complète est verte : `.venv\Scripts\python -m pytest` (tests lents compris), `ruff check .` et `ruff format --check .`.
4. Coche les cases dans PLAN.md (🤖 : toi ; 🧠 : règle des 90 % ; ✍️ : tous les tests de la case verts).
5. **Page de méthode** (si la case en a une, voir 🧠) : complète `notes/X.Y.md` selon le modèle. « Code » : liens GitHub vers l'implémentation et les tests, puis le passage clé relié à la section de la dérivation qu'il code. « Figure » : produite par un script de la case dans `results/X.Y/`, copiée dans `notes/figures/`, avec une légende et la commande qui la régénère. Demande ensuite à l'utilisateur ses 3 à 5 points pour « Ce que j'ai appris » : c'est lui qui les écrit ; s'ils ne sont pas prêts, la section attend. La construction du site est vérifiée par `tests/test_0_6_site.py` ; aperçu : `.venv\Scripts\python -m zensical serve`.
6. Termine par une section **« Essaie toi-même »** : 2 ou 3 commandes à taper dans le terminal de VS Code (`.venv\Scripts\python ...`) et ce que l'utilisateur doit voir.
7. **Pause** : ne commite pas. Attends le signal de l'utilisateur, puis commit `X.Y : <résumé>`, push, et vérifie la CI.

## Rappels

- Tests et références d'une case validée sont figés : on corrige le code, pas le test (sinon, demander à l'utilisateur).
- Explique ce que fait chaque nouvel outil ou commande en une ou deux phrases : l'utilisateur apprend en même temps.
