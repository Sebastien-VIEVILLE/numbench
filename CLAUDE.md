# Règles du projet numbench
- Python ≥ 3.11, NumPy, SciPy (sparse, linalg), SymPy (MMS), matplotlib, PyVista (3D), PyTorch (SciML, extra [sciml]), pytest, ruff.
- Aucune bibliothèque EF/VF toute faite (FEniCS, scikit-fem, Firedrake, Clawpack…). gmsh (API Python) + meshio = seule aide pour la géométrie. Les solveurs linéaires de SciPy servent de référence ; CG et multigrille du projet sont codés à la main.
- SciML : PyTorch seul. PINN et couche spectrale du FNO codés à la main (pas de DeepXDE, neuraloperator, PhysicsNeMo…). Graines fixées partout.
- Cases ✍️ de PLAN.md : ne JAMAIS écrire l'implémentation. Claude écrit les tests (avant le code, en couvrant la majorité des cas testables : critères ✅, cas limites, interface, entrées invalides), donne des indices, relit. Dès que tous les tests de la case passent, la sous-case ✍️ est validée et Claude prend la suite : docstrings (anglais, schéma LaTeX) et noms français traduits en anglais, sans rien changer d'autre au code (vérifier : tests verts, résultats identiques, diff montré), puis fin de la case (référence 🔒 avec mon accord explicite, suite complète, cases cochées, « Essaie toi-même », pause avant commit).
- Écrire le code pour une dimension d quelconque quand c'est naturel (grilles cartésiennes, éléments simplexes).
- Interface commune dans numbench/core/. Chaque solveur calcule ses erreurs avec sa propre quadrature (Solution.error) ; Solution.evaluate sert aux figures.
- Toute méthode a un test de convergence par solution manufacturée : ordre observé à ±0.15 de l'ordre théorique.
- Non-régression : tests et références d'une case validée sont figés. Ne jamais les modifier pour faire passer du code ; corriger le code. Si un changement de test semble justifié, me le demander.
- Références (tests/reference/) : rtol 1e−6 par défaut (calculs directs ; CI Linux et poste Windows ont des BLAS différents) ; solveur itératif : rtol = max(1e−6, 100 × tolérance d'arrêt), nombres d'itérations à ±1 ; SciML : tolérance large. Jamais de temps CPU, de nombre de threads ni de valeur dépendante de la machine dans une référence (les temps vont dans results/).
- Avant d'écrire les tests d'une case, vérifier que chaque critère ✅ est atteignable : cohérence mathématique, coût de calcul, tolérances numériques. Si un critère semble faux ou irréaliste, s'arrêter et me le signaler avec une proposition de correction. Ne jamais ajuster discrètement le problème (paramètres, données, tolérances, choix de la solution exacte) pour faire passer un test.
- Une case n'est cochée que si la suite complète `pytest` est verte.
- Au début de chaque case ✍️, Claude fournit aussi un script d'exploration de l'interface (`scripts/explore_X_Y.py` : un problème construit comme dans les tests, où lire chaque donnée, types et formes, aucune partie de l'implémentation) et, en tête du fichier de tests, des tests intermédiaires `test_stepN_<nom>` sur les petites fonctions, dans l'ordre où les écrire (`pytest tests/test_X_Y_<nom>.py -k step1`, puis `step2`…).
- Code, docstrings et README en anglais ; notes/ en français. Docstrings avec le schéma en LaTeX (fichiers ✍️ : écrites par Claude une fois les tests verts).
- Quand une dérivation est dans notes/, l'implémentation la suit ; signaler toute incohérence au lieu de corriger en silence.
- Une sous-case 🧠 est cochée par moi ou par Claude uniquement si Claude valide qu'au moins 90 % de ce qu'il fallait faire est juste ; une sous-case ✍️ est validée dès que tous les tests de la case passent ; Claude coche les cases 🤖 une fois la définition de « fait » remplie.
- Fin de chaque case : une section « Essaie toi-même » (2 ou 3 commandes à taper, avec ce que je dois voir).
- Pause avant chaque commit (et push) : je lance les tests et relis le code ; Claude ne commite qu'à mon signal.

## Environnement (Windows)
- Python n'est pas dans le PATH : utiliser l'environnement virtuel du projet, `.venv\Scripts\python.exe` (créé à partir d'Anaconda, Python 3.12).
- Installation : `.venv\Scripts\python -m pip install -e ".[dev]"` (ajouter `sciml` pour PyTorch).
- Tests : `.venv\Scripts\python -m pytest` ; lint : `.venv\Scripts\python -m ruff check .` et `.venv\Scripts\python -m ruff format --check .`
- Tests nommés `tests/test_X_Y_<nom>.py` (X.Y = numéro de case de PLAN.md). Tests longs marqués `@pytest.mark.slow` ; tests rapides : `.venv\Scripts\python -m pytest -m "not slow"`.
- Références : fixture `check_reference("X.Y", valeurs)` (tests/conftest.py, logique dans numbench/testing.py). `pytest --update-reference` réécrit tests/reference/ : uniquement avec mon accord explicite, puis relire `git diff tests/reference`.
- Outillage Claude Code (`.claude/`, versionné) : skills `/etape [X.Y]`, `/relecture <fichier>`, `/verifie [X.Y]` (complétion d'une sous-case : 🧠 seuil des 90 %, ✍️ tous les tests verts), `/indice [X.Y] [point]` (indices gradués, jamais la solution), `/publication` ; hooks de `.claude/settings.json` : confirmation avant de modifier un fichier ✍️ (`.claude/mes-fichiers.txt`), un test commité ou une référence ; ruff après chaque édition de `.py` ; en fin de tour, les tests figés doivent être verts.
- Hook git pre-commit versionné (`.githooks/pre-commit` : ruff + `pytest -m "not slow"`), à activer une fois par clone : `git config core.hooksPath .githooks`. Ne jamais le contourner (`--no-verify`).
