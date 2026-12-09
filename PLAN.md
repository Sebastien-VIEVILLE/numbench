# numbench — Banc d'essai des méthodes numériques

**Objectif :** implémenter moi-même les grandes familles de méthodes de discrétisation d'EDP — différences finies (DF), volumes finis (VF), éléments finis (EF), méthodes spectrales — sur **une même famille de problèmes**, les confronter aux méthodes d'**apprentissage scientifique** (PINN, opérateurs neuronaux), **comparer rigoureusement** (précision, ordre, coût, conservation, monotonie, souplesse géométrique) et publier le tout : dépôt GitHub propre, site de notes, série de posts LinkedIn illustrés.

**Double cible :** sortir avec les compétences attendues en **industrie de la simulation** (solveurs creux, maillages, vérification, CI, performance, modèles de substitution) **et** en **thèse** (dérivations, analyse de stabilité et de convergence, rédaction).

**Durée :** tronc commun ≈ 40 jours de travail effectifs. Je travaille à côté de l'alternance et des cours, donc le calendrier se compte en jours de travail, pas en semaines. Les bonus seulement si j'ai de l'avance.

**Légende**
- 🧠 Maths à la main dans `notes/`, **avant** tout code
- ✍️ Code écrit **par moi** (Claude écrit les tests avant et relit ; quand ils passent tous, il écrit les docstrings, traduit les noms en anglais et finit la case)
- 🤖 Code écrit **par Claude** (je relis)
- ✅ Critère d'acceptation (test pytest)
- 🔒 Non-régression : critères figés en tests permanents + référence enregistrée + suite complète verte
- 🚀 Publication (tag git + README + page du site + visuel) ; post LinkedIn pour v0.2, v0.4, v0.6 et v1.0, facultatif pour les autres

---

## Tableau de bord

- [ ] **Phase 0** — Infrastructure, tests, outillage Claude Code (4 j)
- [ ] **Phase 1** — Différences finies 1D (5 j) → 🚀 v0.1
- [ ] **Phase 2** — Volumes finis 1D et chocs (5 j) → 🚀 v0.2
- [ ] **Phase 3** — 2D cartésien et solveurs linéaires (5½ j) → 🚀 v0.3
- [ ] **Phase 4** — Éléments finis (8 j) → 🚀 v0.4
- [ ] **Phase 5** — Méthodes spectrales (2½ j) → 🚀 v0.5
- [ ] **Phase 6** — Apprentissage scientifique, SciML (6 j) → 🚀 v0.6
- [ ] **Phase 7** — Campagne de comparaison et bilan (4 j) → 🚀 v1.0
- [ ] Bonus (voir fin du plan)

### Jalons (jours de travail effectifs cumulés)

| Jalon | Jours cumulés |
|---|---|
| Phase 0 et 4.1 (avancée) | 5½ |
| v0.1 | 10½ |
| v0.2 | 15½ |
| v0.3 | 21 |
| v0.4 | 27½ |
| v0.5 | 30 |
| v0.6 | 36 |
| v1.0 | 40 |

**Règle de coupe** : si j'ai dépassé 24 jours de travail effectifs à la fin de la phase 3 (3 jours de marge, 4.1 comprise), couper dans cet ordre : multigrille 2D en 3.3 (garder le 1D et CG+ILU) → DF en marches d'escalier (cas D, 7.1) → 5.2 (Tchebychev) → 6.2 (PINN inverse). Ce qui est coupé passe en bonus ; si c'est une méthode de la matrice de 7.1, sa case devient ⏸. On ne coupe jamais : les tests 🔒, la phase 4, le FNO, les publications (tag + README + site).

### Compétences visées

| Compétence | Industrie | Thèse | Où |
|---|---|---|---|
| Dériver et analyser un schéma (Taylor, Von Neumann, forme faible) | ★ | ★★★ | toutes les 🧠 |
| Vérification (MMS, ordres observés, non-régression) | ★★★ | ★★ | 0.3, 0.4, 0.7, partout |
| Algèbre linéaire creuse, CG, multigrille | ★★★ | ★★ | phase 3 |
| Maillages non structurés, EF | ★★★ | ★★ | phase 4 |
| Lois de conservation, chocs, limiteurs | ★★★ (CFD) | ★★ | phase 2 |
| Stabilisation (SUPG) | ★★ | ★★★ | 4.2, 4.5 |
| Spectral, convergence exponentielle | ★ | ★★★ | phase 5 |
| SciML (PINN, opérateurs neuronaux, problèmes inverses) | ★★ (substituts, jumeaux numériques) | ★★★ (sujet très actif) | phase 6 |
| Ingénierie logicielle (CI, packaging, reproductibilité, outillage IA) | ★★★ | ★★ | 0.1, 0.7, 0.8, 7.2 |
| Communication scientifique (rapport, site, posts) | ★★ | ★★★ | 🚀, 7.3 |

---

## 1. Le problème modèle (et pourquoi celui-là)

Advection-diffusion scalaire sur $\Omega \subset \mathbb{R}^d$ ($d$ = 1, 2, voire 3 en bonus) :

$$\partial_t u + \mathbf{a}(\mathbf{x},t)\cdot\nabla u - \nu \Delta u = f \quad \text{dans } \Omega \times (0,T)$$

avec condition initiale et conditions aux limites (Dirichlet, Neumann, périodiques), et sa version stationnaire. Dans tous nos cas $\nabla\cdot\mathbf{a} = 0$, donc $\mathbf{a}\cdot\nabla u = \nabla\cdot(\mathbf{a}u)$ : la forme conservative des VF s'applique directement.

Paramètre clé : le **nombre de Péclet de maille** $\mathrm{Pe}_h = |\mathbf{a}|\,h/(2\nu)$.
- $\mathrm{Pe}_h \ll 1$ : diffusif, lisse, elliptique ou parabolique → terrain des EF et du spectral ;
- $\mathrm{Pe}_h \gg 1$ : dominé par l'advection, quasi hyperbolique, fronts raides → terrain des VF et de l'upwind.

**Pourquoi c'est le bon choix :**
- **linéaire** → solutions exactes, solutions manufacturées faciles, analyse de Von Neumann applicable ;
- **un seul paramètre** fait passer d'un régime à l'autre, exactement l'axe sur lequel les méthodes diffèrent ;
- c'est le **prototype scalaire** de ce qui tourne dans les codes industriels (transport de température, d'espèces, de grandeurs turbulentes) et un **sujet de recherche toujours actif** (stabilisation, schémas qui préservent le principe du maximum, et aujourd'hui SciML : les couches limites sont un point faible connu des PINN).

**Ce qu'elle ne montre pas, et comment on le couvre :**

| Limite | Ajout |
|---|---|
| Pas de non-linéarité ni de chocs | Burgers $\partial_t u + \partial_x(u^2/2) = 0$ — phase 2 ; réutilisé (version visqueuse) pour le FNO en 6.3 |
| Vitesse constante peu réaliste | $\mathbf{a}(\mathbf{x})$ : rotation (disque de Zalesak, 3.4) ; écoulement potentiel autour d'un obstacle, calculé par mon propre solveur EF (4.6) |
| Pas de système d'EDP ni d'ondes | Bonus B3 : Saint-Venant 1D (rupture de barrage) |
| Pas de contrainte d'incompressibilité, pas de mécanique des structures | Ouvertures après le projet : Stokes, élasticité |

---

## 2. Règles de travail avec Claude Code

1. **Une case = une session.** Commande `/etape` (ou `/etape 2.3`) : Claude lit PLAN.md, prend la première case non cochée **dans l'ordre d'exécution** (une case marquée « à faire avant X.Y » attend X.Y) et applique le protocole ci-dessous.
2. **Garde-fou : critère irréaliste = on s'arrête.** Avant d'écrire les tests d'une case, vérifier que chaque critère ✅ est atteignable : cohérence mathématique, coût de calcul, tolérances numériques. Si un critère semble faux ou irréaliste, s'arrêter et me le signaler avec une proposition de correction. Ne jamais ajuster discrètement le problème (paramètres, données, tolérances, choix de la solution exacte) pour faire passer un test.
3. **Mode plan d'abord** pour toute case 🤖 : plan d'implémentation, rédaction d'une partie d'explication pour un étudiant, validation, puis code.
4. **Case ✍️** : Claude écrit d'abord les tests (rouges) à partir des critères ✅, en couvrant la majorité des cas testables (cas limites, interface, entrées invalides) ; je code jusqu'au vert ; `/relecture` (bugs, style, vectorisation) **sans réécrire**. S'il me faut de l'aide : des indices, pas la solution. Dès que tous les tests de la case passent, la sous-case ✍️ est validée et Claude prend la suite : docstrings (anglais, schéma LaTeX) et noms français traduits en anglais, **sans rien changer d'autre au code**, puis la fin de la case (🔒 avec mon accord pour la référence, cases cochées, « Essaie toi-même », pause avant commit). Pour m'aider à avancer, Claude fournit au début de chaque case ✍️ un **script d'exploration** `scripts/explore_X_Y.py` (un problème construit comme dans les tests : où lire chaque donnée, avec son type et sa forme, sans rien de l'implémentation) et, en tête du fichier de tests, des **tests intermédiaires** `test_stepN_<nom>` sur les petites fonctions, dans l'ordre où les écrire (`pytest … -k step1`, puis `step2`…).
5. **Case 🧠** : j'écris la dérivation dans `notes/` ; Claude la vérifie, il ne la produit pas. S'il juge qu'au moins 90 % de ce qu'il fallait faire est juste, il peut compléter et mettre au propre la note, puis cocher la case.
6. **Prédire avant de lancer** : avant chaque étude de convergence, j'écris dans `notes/` l'ordre attendu et où ça devrait osciller, puis je compare.
7. **Définition de « fait » (🔒), pour toute case de code :**
   1. chaque critère ✅ est un test permanent dans `tests/test_X_Y_<nom>.py` ;
   2. si la case produit des nombres (tableau d'erreurs, masse, vitesse de choc…), une **référence** est enregistrée dans `tests/reference/X.Y.json` et comparée à tolérance serrée : un changement silencieux de résultat est détecté même si l'ordre reste bon. Tolérances :
      - rtol 1e−6 par défaut pour les résultats issus de calculs directs (la CI tourne sous Linux, moi sous Windows, avec des BLAS différents) ;
      - résultat qui passe par un solveur itératif (CG, GMRES, multigrille) : rtol = max(1e−6, 100 × tolérance d'arrêt du solveur) ; un nombre d'itérations se compare à ±1 près (tolérance absolue) ;
      - SciML : tolérance large, adaptée à la case ;
      - jamais de temps CPU, de nombre de threads ou de valeur dépendante de la machine dans une référence (les temps vont dans `results/`, pas dans `tests/reference/`) ;
   3. la **suite complète** est verte (`pytest`, tests lents compris), pas seulement les tests de la case ;
   4. case cochée, puis **pause avant le commit** : je lance les tests et relis le code ; commit `X.Y : <résumé>` (et push) seulement à mon signal.

   Ensuite, ces tests et références sont **figés** : les modifier exige mon accord explicite (le hook de garde le demande). Si une case future casse un test figé, on corrige le code, pas le test.
8. **Deux vitesses de tests** : `pytest -m "not slow"` (< 1 min, lancé automatiquement par les hooks et avant chaque commit) ; `pytest` complet (études de convergence, SciML) avant de cocher une case et dans la CI à chaque push.
9. **Essaie toi-même** : chaque case se termine par une section courte, 2 ou 3 commandes à taper, avec ce que je dois voir.

### Bloc à copier dans `CLAUDE.md`

```markdown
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
```

---

## 3. Arborescence cible

```
numbench/
├── CLAUDE.md, PLAN.md, README.md, CHANGELOG.md, pyproject.toml, mkdocs.yml
├── .githooks/pre-commit         # ruff + tests rapides avant chaque commit (git config core.hooksPath .githooks)
├── .github/workflows/ci.yml     # ruff + pytest complet + déploiement du site
├── .claude/
│   ├── settings.json            # hooks (versionné)
│   ├── hooks/                   # scripts Python appelés par les hooks
│   ├── mes-fichiers.txt         # liste des fichiers ✍️ protégés
│   └── skills/
│       ├── etape/SKILL.md
│       ├── relecture/SKILL.md
│       └── publication/SKILL.md
├── notes/                       # mes dérivations = source du site (Zensical)
├── notebooks/                   # démos Colab interactives
├── numbench/
│   ├── core/       # Problem, Solver, Solution, normes, convergence, MMS
│   ├── mesh/       # grilles cartésiennes d-D, maillages triangulaires (gmsh/meshio)
│   ├── linalg/     # CG, préconditionneurs, multigrille
│   ├── fd/  fv/  fem/  spectral/   (dg/ en bonus)
│   ├── sciml/      # PINN, FNO
│   ├── viz/        # animations, comparaisons, rendu 3D
│   └── bench/      # cas tests, campagne
├── tests/
│   ├── reference/  # résultats de référence figés (un JSON par case)
│   └── test_X_Y_*.py
├── scripts/
└── results/        # CSV et figures générés (non versionnés sauf figures du README)
```

---

## Phase 0 — Infrastructure, tests, outillage Claude Code (4 j)

**Ordre d'exécution :** 0.1 → 0.2 → 0.3 → 0.4 → 0.7 → 0.8 → 4.1 → **0.5 → 0.6** → puis l'ordre du plan : phase 1 (1.1 → … → 1.5), phase 2, phase 3, phase 4 à partir de 4.2, etc. Les cases 0.5 et 0.6 passent avant 1.1 : la visualisation sert dès la phase 1 (voir ses solutions, les oscillations de 1.2) et le site affiche les notes au fur et à mesure.

**Case 4.1 avancée** (révision d'un contrôle d'éléments finis, passé) ; les autres cases suivent l'ordre du plan. Une sous-case marquée « après X.Y » dépend d'une case pas encore faite : elle se fait juste après X.Y, et la case parente est cochée sans elle (la sous-case reste ouverte jusque-là).

- [x] **0.1 Squelette du dépôt** 🤖 (½ j)
  - [x] Dépôt **hors de OneDrive** (la synchro gêne git et les environnements virtuels), ex. `C:\dev\numbench` ; y déplacer PLAN.md
  - [x] git, arborescence, `pyproject.toml` (`pip install -e .` et extra `[sciml]`), pytest, ruff, `.gitignore`, `CLAUDE.md`
  - [x] CI GitHub Actions : ruff + pytest à chaque push, badge dans le README
  - ✅ `pytest` passe (0 test, 0 erreur) ; CI verte
- [x] **0.2 Interface commune** 🤖 (½ j)
  - [x] `Problem` : domaine, `a(x, t)` (fonction), `nu`, `f(x, t)`, `u0`, conditions aux limites, `T`, `u_exact` facultative
  - [x] `Solver.solve(problem, resolution, dt=None) -> Solution`
  - [x] `Solution` : nb de ddl, valeurs, temps CPU, `evaluate(x)` (figures), `error(u_exact, norm)` (quadrature propre à la méthode)
  - ✅ un `DummySolver` qui renvoie la solution exacte donne une erreur nulle
  - [x] 🔒 non-régression
- [x] **0.3 Normes et études de convergence** (½ j)
  - [x] 🧠 normes L², L∞, semi-norme H¹ pour nœuds / cellules / éléments ; pourquoi pondérer par $h^d$ ; pourquoi une norme aux nœuds est trompeuse pour les EF (superconvergence nodale)
  - [x] 🤖 `core/convergence.py` : tableau (h, ddl, erreurs, temps), ordre observé (régression log-log + raffinements successifs), export CSV, tracé log-log avec pente de référence
  - ✅ sur une erreur synthétique $e = C h^2$, ordre détecté 2 ± 0.01
  - [x] 🔒 non-régression
- [x] **0.4 Solutions manufacturées** (½ j)
  - [x] 🧠 calculer f à la main pour $u = \sin(\pi x)\sin(\pi y)e^{-t}$, avec $\mathbf a$ constant puis $\mathbf a = (-(y-\tfrac12),\, x-\tfrac12)$
  - [x] 🤖 `core/mms.py` : SymPy → fonctions NumPy
  - ✅ le f de SymPy coïncide avec mon calcul en quelques points
  - [x] 🔒 non-régression
- [x] **0.5 Visualisation** 🤖 (½ j) (à faire avant 1.1)
  - [x] `viz/` : style unique des figures ; animation 1D de N méthodes côte à côte ; champ 2D animé ; export GIF (pillow) et MP4 (si ffmpeg)
  - ✅ un script produit un GIF de démonstration à partir d'une solution exacte
- [ ] **0.6 Site de notes** 🤖 (½ j) (à faire avant 1.1)
  - [ ] Zensical (successeur de MkDocs Material, même `mkdocs.yml`) + MathJax sur `notes/`, déployé sur GitHub Pages par la CI
  - [ ] modèle de page par méthode : dérivation → code → figure → ce que j'ai appris
  - ✅ le site est en ligne avec une page de test contenant une équation
- [x] **0.7 Filet de non-régression** 🤖 (½ j)
  - [x] marqueur pytest `slow` ; convention `tests/test_X_Y_<nom>.py`
  - [x] utilitaire `check_reference("X.Y", valeurs, rtol=1e-6)` qui compare à `tests/reference/X.Y.json` (tolérances du §2, règle 7.2 : rtol plus large pour les solveurs itératifs et le SciML, tolérance absolue pour les nombres d'itérations) ; option `pytest --update-reference` (utilisée seulement avec mon accord)
  - [x] hook git pre-commit (`.githooks/pre-commit`, activé par `git config core.hooksPath .githooks`) : ruff + `pytest -m "not slow"` avant chaque commit — protège aussi mes propres commits ✍️
  - ✅ **sabotage volontaire** : modifier un coefficient du `DummySolver` fait échouer la suite (test de référence rouge), le remettre la fait repasser
- [x] **0.8 Outillage Claude Code : skills et hooks** 🤖 (½ j)
  - [x] skill `/etape [X.Y]` : lit PLAN.md, trouve la case (dans l'ordre d'exécution), identifie son type (🧠/✍️/🤖) et applique le protocole du §2 jusqu'à la définition de « fait » (tests, référence, suite complète, coche, commit). **Première étape** : vérifier que chaque critère ✅ est atteignable (garde-fou du §2, règle 2) et s'arrêter sinon
  - [x] skill `/relecture <fichier>` : relit un fichier ✍️ — bugs, cas limites, vectorisation, cohérence avec la dérivation de `notes/` — avec des indices, jamais de réécriture
  - [x] skill `/publication` : squelette vide, rempli en 1.5
  - [x] hook PostToolUse (Edit|Write sur `*.py`) : `ruff format` + `ruff check --fix` sur le fichier modifié
  - [x] hook PreToolUse (Edit|Write, et Bash) : **demande ma confirmation** avant toute modification d'un fichier listé dans `.claude/mes-fichiers.txt` (✍️), d'un test déjà commité, ou d'une référence de `tests/reference/` — y compris par une commande Bash contenant `--update-reference`
  - [x] hook Stop : si des `.py` (ou `pyproject.toml`, `tests/reference/`) ont changé, lance `pytest -m "not slow"` sur les tests déjà commités (figés) ; si c'est rouge, Claude ne peut pas terminer son tour et doit corriger (garde anti-boucle : 3 tentatives). Les nouveaux tests d'une case en cours ne sont pas lancés (rouges exprès en ✍️) ; si un fichier ✍️ est en cours d'écriture, le hook prévient seulement
  - [x] `.claude/settings.json` et `.claude/skills/` versionnés (ils montrent sur GitHub comment le travail avec l'IA est encadré) ; `settings.local.json` ignoré
  - ✅ `/etape` apparaît dans Claude Code ; une tentative d'édition d'un fichier ✍️ déclenche une demande de confirmation ; un test volontairement rouge empêche Claude de finir son tour

## Phase 1 — Différences finies 1D (5 j)

- [ ] **1.1 Poisson 1D** (½ j)
  - [ ] 🧠 schéma centré à 3 points, erreur de troncature (Taylor), matrice symétrique définie positive
  - [ ] ✍️ `fd/poisson1d.py`, Dirichlet, matrices creuses
  - ✅ ordre 2 en L² et L∞
  - [ ] 🔒 non-régression
- [ ] **1.2 Advection-diffusion stationnaire : centré vs upwind** (1 j)
  - [ ] 🧠 solution exacte de $a u' - \nu u'' = 0$, u(0)=0, u(1)=1, **écrite avec $e^{a(x-1)/\nu}$** (sinon $e^{a/\nu}$ déborde pour Pe ≳ 700 ; reprise en 4.2) ; oscillations du centré si Pe_h > 1 (suite récurrente) ; upwind = centré + diffusion numérique $|a|h/2$
  - [ ] ✍️ les deux schémas
  - [ ] 🤖 script : solutions pour Pe_h ∈ {0.5, 1, 5, 50}
  - ✅ centré d'ordre 2 et upwind d'ordre 1 (régime lisse) ; upwind monotone pour tout Pe_h
  - [ ] 🔒 non-régression
- [ ] **1.3 Stabilité de Von Neumann** (1 j)
  - [ ] 🧠 facteurs d'amplification d'Euler explicite centré, Euler implicite, Crank-Nicolson ; conditions sur $\nu\,dt/h^2$ et $a\,dt/h$
  - [ ] 🤖 script qui trace $|G(\theta)|$ et le compare à mes formules
  - ✅ les courbes numériques coïncident avec ma dérivation
  - [ ] 🔒 non-régression
- [ ] **1.4 Instationnaire 1D : trois intégrateurs** (1½ j)
  - [ ] ✍️ `fd/advdiff1d.py` : Euler explicite, Euler implicite, Crank-Nicolson ; conditions périodiques et Dirichlet
  - ✅ ordre en temps 1 (Euler) et 2 (CN) à h fixe petit
  - ✅ l'explicite **explose** juste au-dessus de ma limite de stabilité et reste borné juste en dessous
  - [ ] 🔒 non-régression
- [ ] **1.5 🚀 v0.1 — « Pourquoi ton schéma oscille »** (1 j) — après 0.5 et 0.6
  - [ ] 🤖 notebook Colab : curseur sur Pe_h, centré vs upwind vs solution exacte
  - [ ] 🤖 compléter la skill `/publication vX.Y` : régénère figures et GIF, met à jour README, page du site et CHANGELOG, vérifie la suite complète, tag, et propose un plan de post à partir des `notes/` et de l'historique git de la version (j'écris le post)
  - [ ] 🤖 `/publication v0.1` : README (but, figure, liens Colab et site), page du site, tag
  - [ ] ✍️ (facultatif) post LinkedIn #1 : le Péclet de maille en une figure

## Phase 2 — Volumes finis 1D et chocs (5 j)

- [ ] **2.1 Advection 1D : upwind, Lax-Friedrichs, Lax-Wendroff** (1 j)
  - [ ] 🧠 intégration sur une cellule, forme conservative $u_i^{n+1} = u_i^n - \frac{dt}{h}(F_{i+1/2} - F_{i-1/2})$, condition CFL, théorème de Godunov (schéma linéaire monotone ⇒ ordre ≤ 1)
  - [ ] ✍️ `fv/advection1d.py`, périodique
  - ✅ masse conservée à 1e−12 ; ordres 1 / 1 / 2 sur solution lisse ; dépassement > 0 pour Lax-Wendroff sur un créneau
  - [ ] 🔒 non-régression
- [ ] **2.2 MUSCL et limiteurs** (1½ j)
  - [ ] 🧠 reconstruction linéaire par morceaux, propriété TVD, limiteurs minmod et van Leer, SSP-RK2
  - [ ] ✍️ MUSCL + SSP-RK2
  - ✅ ordre ≈ 2 en L¹ sur solution lisse avec van Leer ; aux extrema (toujours présents en périodique), écrêtage par le limiteur et perte d'ordre en L∞ mesurés et documentés ; variation totale non croissante sur un créneau
  - [ ] 🔒 non-régression
- [ ] **2.3 Burgers : chocs et détentes** (1½ j)
  - [ ] 🧠 solution faible, Rankine-Hugoniot ($s = (u_L+u_R)/2$), condition d'entropie, solveur de Riemann exact (flux de Godunov)
  - [ ] ✍️ Godunov + MUSCL pour Burgers
  - ✅ vitesse du choc = Rankine-Hugoniot à 1 % près ; détente transsonique ($u_L=-1$, $u_R=1$) : erreur L¹ par rapport à $x/t$ qui tend vers 0 (pas de choc non entropique)
  - [ ] 🔒 non-régression
- [ ] **2.4 🚀 v0.2 — « Même équation, trois réponses »** (1 j)
  - [ ] 🤖 GIF : créneau advecté par upwind (diffuse), Lax-Wendroff (oscille), MUSCL van Leer (net), solution exacte en pointillés → **visuel principal en tête du README**
  - [ ] 🤖 GIF : formation d'un choc (Burgers, sinus initial)
  - [ ] 🤖 `/publication v0.2` ; ✍️ post #2

## Phase 3 — 2D cartésien et solveurs linéaires (5½ j)

- [ ] **3.1 Grilles cartésiennes en dimension d** 🤖 (1 j)
  - [ ] `mesh/cartesian.py` pour d = 1, 2, 3 ; Laplacien par sommes de Kronecker ; DF 2D advection-diffusion avec champ de vitesse $\mathbf a(\mathbf x)$ variable + Crank-Nicolson (sert aussi au disque de Zalesak en 7.1, où le DF centré oscillera fortement : c'est ce qu'on veut montrer)
  - ✅ ordre 2 en espace sur solution manufacturée 2D, avec $\mathbf a$ constant puis le champ de rotation de 0.4 ; le même code tourne en 3D sur une petite grille
  - [ ] 🔒 non-régression
- [ ] **3.2 Gradient conjugué** (1 j)
  - [ ] 🧠 pourquoi CG pour une matrice SDP ; conditionnement $\kappa \sim h^{-2}$ du Laplacien ; nombre d'itérations $\sim \sqrt{\kappa}$
  - [ ] ✍️ `linalg/cg.py`
  - ✅ tolérance d'arrêt 1e−12 sur le résidu relatif (résidu mis à jour par récurrence : le résidu vrai plafonne vers ε·κ ≈ 6e−12 en 256²) ; écart relatif à `spsolve` ≤ κ(h) × 1e−12 sur des grilles jusqu'à 256², avec κ(h) = cot²(πh/2) exact pour le Laplacien à 5 points (l'écart est borné par κ × résidu, et κ ∼ h⁻² : ≈ 2,7e4 en 256²) ; nombre d'itérations ∝ 1/h mesuré
  - [ ] 🔒 non-régression
- [ ] **3.3 Préconditionnement et multigrille** (1½ j)
  - [ ] 🧠 lisseurs (Jacobi pondéré, Gauss-Seidel), restriction / prolongation, cycle en V, pourquoi le coût est O(N)
  - [ ] ✍️ multigrille géométrique 1D
  - [ ] 🤖 extension 2D et utilisation comme préconditionneur de CG
  - ✅ nombre d'itérations du multigrille indépendant de h (±2) ; tableau temps / itérations : direct, CG, CG+ILU (SciPy), CG+multigrille, jusqu'à 1024²
  - [ ] 🔒 non-régression
- [ ] **3.4 VF cartésiens : disque de Zalesak et advection-diffusion** 🤖 (1½ j)
  - [ ] MUSCL 2D (flux en x et en y sur le même état), champ de rotation $\mathbf a(\mathbf x)$
  - [ ] vitesses évaluées au centre des faces : pour la rotation solide, $a_x$ ne dépend que de y et $a_y$ que de x, donc la divergence discrète est exactement nulle et un état constant est préservé
  - ✅ masse conservée à 1e−12 ; après un tour, erreur L¹ MUSCL < upwind ; dépassement du [min, max] initial < 1 % avec limiteur
  - ✅ un champ constant reste constant à 1e−13 après un tour (valeur entrante aux bords = cette constante : le champ de rotation n'est pas nul sur le bord du carré)
  - [ ] advection-diffusion en dimension d (cas A, C et E de 7.1 ; reprise par Burgers visqueux en 6.3) : flux diffusif à deux points, diffusion implicite, advection MUSCL + SSP-RK2 explicite ; conditions périodiques et Dirichlet (cellules fantômes) ; état stationnaire (cas C) atteint par marche en temps
  - ✅ ordre 2 en espace, en L¹, sur solutions manufacturées (`core/mms.py`) périodiques et Dirichlet ; ordre en temps fixé par le découpage (Lie : 1, Strang : 2) ; ν = 0 redonne le MUSCL sans diffusion (en 1D, celui de 2.2) à 1e−12 près
  - [ ] 🔒 non-régression
- [ ] **3.5 🚀 v0.3 — « Faire tourner un disque entaillé »** (½ j)
  - [ ] 🤖 GIF Zalesak (upwind vs MUSCL minmod vs MUSCL van Leer) + courbe « temps de résolution vs N » des solveurs linéaires
  - [ ] 🤖 `/publication v0.3` ; ✍️ post #3 (facultatif)

## Phase 4 — Éléments finis (8 j)

La case 4.1 a été faite avant la phase 1 (révision d'un contrôle) ; les suivantes reprennent l'ordre du plan (voir l'ordre d'exécution en tête de la phase 0).

- [x] **4.1 P1 en 1D** (1½ j)
  - [x] 🧠 forme faible de $-\nu u'' + a u' = f$, espace $H^1_0$, fonctions chapeau, matrices élémentaires de rigidité, d'advection et de masse à la main ; comparaison avec le DF centré de 1.2 (pas encore codé : écrire le schéma centré sur papier) : que remarques-tu ?
  - [x] ✍️ `fem/p1_1d.py` : boucle sur les éléments, quadrature de Gauss pour f, Dirichlet par élimination
  - ✅ ordre 2 en L², 1 en semi-norme H¹ (erreurs par quadrature, pas aux nœuds)
  - [x] 🔒 non-régression
- [ ] **4.2 SUPG en 1D** (1 j)
  - [ ] 🧠 solution exacte de la couche limite $a u' - \nu u'' = 0$, u(0)=0, u(1)=1, écrite avec $e^{a(x-1)/\nu}$ (déjà dérivée en 1.2 : la reprendre) ; pourquoi Galerkin oscille si Pe_h > 1 ; formulation SUPG ; $\tau = \frac{h}{2|a|}\left(\coth \mathrm{Pe}_h - \frac{1}{\mathrm{Pe}_h}\right)$ ; montrer que SUPG P1 donne la solution nodale exacte
  - [ ] ✍️ ajout du terme SUPG
  - [ ] 🤖 figure « couche limite » **(après 3.4)** : DF centré, DF upwind, VF MUSCL (3.4), EF Galerkin, EF SUPG, Pe de 1 à 10⁴ (complétée en 5.2 et 6.1, reprise dans le cas C)
  - ✅ erreur nodale < 1e−10 sur la couche limite pour Pe_h de 0.1 à 100
  - [ ] 🔒 non-régression
- [ ] **4.3 Maillages 2D** 🤖 (½ j)
  - [ ] gmsh : carré ; carré troué ; canal avec obstacle circulaire ; taille paramétrable ; lecture meshio ; nœuds, triangles, arêtes de bord étiquetées
  - ✅ aires > 0 ; somme des aires = aire du polygone à 1e−10
  - [ ] 🔒 non-régression
- [ ] **4.4 P1 2D : Poisson** (1½ j)
  - [ ] 🧠 triangle de référence, jacobien, gradients des fonctions de base, matrice de rigidité élémentaire, entièrement à la main
  - [ ] ✍️ « matrice élémentaire d'un triangle », en boucle lisible
  - [ ] 🤖 assemblage vectorisé (tous les éléments en un bloc NumPy puis `coo_matrix`), écrit pour des simplexes en dimension d ; Dirichlet et Neumann ; résolution directe
  - [ ] 🤖 résolution par mon CG **(après 3.2)**
  - ✅ assemblage vectorisé identique à ma version en boucle ; ordre 2 en L², 1 en H¹ sur le carré **et** le carré troué
  - [ ] 🔒 non-régression
- [ ] **4.5 Advection-diffusion : Galerkin vs SUPG (2D et 1D périodique)** 🤖 (2 j)
  - [ ] termes d'advection ($\mathbf a(\mathbf x)$ quelconque) et SUPG ; instationnaire avec CN (matrice de masse) ; solveur direct ou GMRES (matrice non symétrique)
  - ✅ ordre 2 en L² en régime diffusif ; pour Pe_h = 100, dépassements Galerkin vs SUPG **mesurés et documentés** (objectif SUPG < 5 %, non bloquant : SUPG garde de petites oscillations près des couches)
  - [ ] EF P1 1D périodique instationnaire (cas A et B de 7.1, figure 5.3) : maillage de segments (simplexes 1D) dont le dernier nœud est identifié au premier ; même assemblage en dimension d, même SUPG, même Crank-Nicolson
  - ✅ ordre 2 en L² (erreur par quadrature) sur solution manufacturée périodique 1D
  - [ ] 🔒 non-régression
- [ ] **4.6 Panache autour d'un obstacle** (1 j)
  - [ ] 🧠 écoulement potentiel : $\mathbf a = \nabla\varphi$, $\Delta\varphi = 0$, φ imposé en entrée et en sortie, $\partial_n\varphi = 0$ sur les parois et l'obstacle
  - [ ] 🤖 φ calculé avec mon solveur 4.4 ($\mathbf a$ constant par élément), puis transport d'un polluant émis en amont (SUPG + CN)
  - ✅ débit entrant = débit sortant à 1 % près sur le maillage fin ; concentration dans [0, 1] à 5 % près
  - [ ] 🔒 non-régression
- [ ] **4.7 🚀 v0.4 — « Un polluant autour d'un obstacle »** (½ j)
  - [ ] 🤖 GIF du panache (Galerkin qui oscille vs SUPG) + **vue 3D** : surface $u(x, y, t)$ animée (PyVista)
  - [ ] 🤖 `/publication v0.4` ; ✍️ post #4

## Phase 5 — Méthodes spectrales (2½ j)

- [ ] **5.1 Fourier 1D** (1 j)
  - [ ] 🧠 dérivation dans l'espace de Fourier, solution exacte mode par mode, aliasing (règle des 2/3) ; solution exacte pour $u_0 = \exp(\sin 2\pi x)$ : ses coefficients de Fourier s'expriment avec les fonctions de Bessel modifiées $I_k(1)$, donc $u(x, t)$ est une série exacte (`scipy.special.iv`, $|k| \le 40$ suffit)
  - [ ] ✍️ `spectral/fourier.py` : FFT, facteur intégrant (exact en temps pour ce problème linéaire)
  - ✅ avec $u_0 = \exp(\sin 2\pi x)$, erreur ≈ précision machine avant N = 64, comparée à la solution exacte en série de Bessel (ν > 0) ; la courbe erreur vs N est tracée en semi-log
  - ✅ créneau en advection pure (ν = 0, facteur intégrant exact), initialisé par ses **coefficients de Fourier exacts** (série tronquée, pas d'échantillonnage : l'interpolant d'un créneau échantillonné dépasse de ≈ 14 % ou ≈ 3 % selon la position du saut par rapport aux nœuds) : le dépassement maximal, mesuré sur l'interpolant trigonométrique évalué sur une grille 8× plus fine (zero-padding), reste ≈ 9 % et ne diminue pas quand N augmente. Avec ν > 0, le dépassement disparaît pour t > 0 : le documenter dans `notes/`
  - [ ] 🔒 non-régression
- [ ] **5.2 Collocation de Tchebychev 1D** (1 j)
  - [ ] 🧠 points de Gauss-Lobatto, matrice de dérivation, phénomène de Runge
  - [ ] ✍️ couche limite de 1.2 avec Dirichlet ; ajout à la figure « couche limite » de 4.2
  - ✅ convergence exponentielle pour Pe modéré ; nombre de points nécessaire en fonction de Pe documenté
  - [ ] 🔒 non-régression
- [ ] **5.3 🚀 v0.5 — « Exponentiel vs algébrique »** (½ j)
  - [ ] 🤖 figure erreur vs ddl sur des problèmes lisses — panneau principal : problème du cas A ($u_0 = \exp(\sin 2\pi x)$ ; paramètres fixés ici et repris tels quels en 7.1) avec DF (1.4), VF (3.4), EF (4.5) et Fourier (5.1) ; second panneau : couche limite à Pe ≈ 1 (cas C) avec DF (1.2), EF (4.1) et Tchebychev (5.2) — des droites contre des courbes qui plongent
  - [ ] 🤖 `/publication v0.5` ; ✍️ post #5 (facultatif)

## Phase 6 — Apprentissage scientifique, SciML (6 j)

Fil rouge : **où le ML apporte-t-il vraiment quelque chose face à des solveurs que je maîtrise ?** Comparaison honnête, coût d'entraînement compris.

- [ ] **6.1 PINN : problème direct** (2 j)
  - [ ] 🧠 principe : réseau $u_\theta(x)$, perte = résidu de l'EDP aux points de collocation (dérivées par différentiation automatique) + conditions aux limites ; lien avec la collocation de 5.2 ; biais spectral des réseaux et pourquoi il gêne les couches limites
  - [ ] ✍️ `sciml/pinn.py` en PyTorch pour la couche limite 1D (prise en main de PyTorch incluse)
  - [ ] 🤖 ajout du PINN à la figure « couche limite »
  - ✅ graine fixée : erreur L² < 1e−2 pour Pe = 1 ; dégradation mesurée et documentée pour Pe = 10, 100 ; comparaison erreur / temps avec SUPG (nodalement exact en 4.2)
  - [ ] 🤖 PINN 2D sur le carré troué (cas D de 7.1) : points de collocation tirés dans le domaine, sans maillage ; s'appuie sur `sciml/pinn.py` (✍️) sans le modifier
  - ✅ graine fixée : erreur L² < 1e−2 sur la solution manufacturée de 4.4 ; erreur et temps (entraînement compris) comparés à EF P1 (4.4) sur le même problème
  - [ ] 🔒 non-régression (tests marqués `slow`, tolérances adaptées)
- [ ] **6.2 PINN : problème inverse** (1 j)
  - [ ] 🧠 retrouver ν à partir de quelques mesures bruitées de u ; pourquoi c'est là que les PINN sont compétitifs (pas de maillage, données et physique dans la même perte)
  - [ ] ✍️ ν devient un paramètre entraînable, advection-diffusion instationnaire 1D sur le problème du cas A (périodique, $u_0 = \exp(\sin 2\pi x)$ ; la série de Bessel de 5.1 fournit les mesures synthétiques)
  - [ ] 🤖 méthode classique de référence : moindres carrés (`scipy.optimize`) autour de mon solveur DF de 1.4
  - ✅ ν retrouvé à 5 % près avec 20 mesures bruitées à 1 % ; précision et temps comparés à la méthode classique
  - ✅ problème direct (ν connu) sur le cas A : erreur L² mesurée et documentée (case PINN × A de 7.1)
  - [ ] 🔒 non-régression
- [ ] **6.3 Opérateur neuronal de Fourier (FNO) pour Burgers** (2½ j)
  - [ ] 🧠 apprendre l'opérateur $u_0 \mapsto u(T)$ plutôt qu'une solution ; couche de convolution spectrale (FFT + troncature des modes : lien direct avec la phase 5) ; le FNO tronque les modes de Fourier, il ne peut donc pas représenter un choc (Gibbs, cf. 5.1). L'entraînement se fait sur Burgers visqueux $\partial_t u + \partial_x(u^2/2) = \nu\,\partial_{xx} u$, avec ν de l'ordre de 0.1 comme dans le benchmark original de Li et al.
  - [ ] 🤖 Burgers visqueux : flux de Godunov de 2.3 branché sur l'advection-diffusion VF de 3.4 (diffusion implicite, sinon pas de temps ∝ h²/ν), dans un module séparé qui ne modifie pas le code ✍️ de 2.3
    - ✅ ordre observé sur solution manufacturée de Burgers visqueux (`core/mms.py`), mesuré en L¹ ; convergence vers une solution de référence fine
    - ✅ ν = 0 redonne le solveur de 2.3 à 1e−12 près (donnée régulière, avant la formation du choc)
  - [ ] 🤖 jeu de données généré par ce solveur visqueux (~1000 conditions initiales aléatoires régulières) sur 1024 points, sous-échantillonné à 256 pour le FNO ; séparation entraînement / test
  - [ ] ✍️ couche de convolution spectrale 1D
  - [ ] 🤖 reste du réseau, entraînement (Colab GPU si le CPU est trop lent)
  - ✅ erreur relative L² de test < 10 % ; temps d'inférence vs solveur ; **seuil de rentabilité** (nombre de requêtes à partir duquel génération des données + entraînement + inférence < solveur seul) ; comportement sur des cas à ν plus petit, jusqu'au Burgers non visqueux avec choc, documenté (on s'attend à des oscillations de Gibbs autour du choc)
  - [ ] 🔒 non-régression
- [ ] **6.4 🚀 v0.6 — « Le machine learning remplace-t-il les solveurs ? »** (½ j)
  - [ ] 🤖 figures : PINN vs SUPG quand Pe augmente ; PINN vs EF P1 sur le carré troué ; FNO vs MUSCL sur un cas de test ; courbe de rentabilité
  - [ ] 🤖 `/publication v0.6` ; ✍️ post #6

## Phase 7 — Campagne de comparaison et bilan (4 j)

- [ ] **7.1 Cas tests** 🤖 (1 j) — `bench/cases.py`

  | Cas | Description | Favoris attendus |
  |---|---|---|
  | A — Lisse périodique | $u_0 = \exp(\sin 2\pi x)$, solution exacte en série de Bessel de 5.1 ($\sin(2\pi x)$ serait représenté exactement dès N = 3 : la figure 5.3 ne montrerait aucune courbe) | Spectral |
  | B — Front raide | créneau 1D advecté avec ν très petit ; disque de Zalesak en 2D | VF MUSCL |
  | C — Couche limite | stationnaire 1D, Pe de 1 à 10⁴ (figure de 4.2 complétée) | upwind / SUPG / Tchebychev ; PINN en difficulté |
  | D — Géométrie complexe | diffusion sur carré troué, solution manufacturée ; DF volontairement en « marches d'escalier » | EF P1 |
  | E — Grande grille régulière | diffusion 2D instationnaire, Dirichlet, jusqu'à 1024² | DF + multigrille |

  Matrice méthodes × cas prévue (avec la case de PLAN.md qui fournit le solveur) :

  | Cas | DF | VF | EF | Spectral | PINN |
  |---|---|---|---|---|---|
  | A | ✅ 1.4 | ✅ 3.4 | ✅ 4.5 | ✅ Fourier 5.1 | ✅ 6.2 |
  | B 1D | ✅ 1.4 | ✅ 2.2, 3.4 | ✅ 4.5 | ✅ Fourier 5.1 | ❌ |
  | B 2D | ✅ 3.1 | ✅ 3.4 | ✅ 4.5 | ❌ | ❌ |
  | C | ✅ 1.2 | ✅ 3.4 | ✅ 4.1, 4.2 | ✅ Tchebychev 5.2 | ✅ 6.1 |
  | D | ✅ 7.1 (marches d'escalier) | ⏸ B7 | ✅ 4.4 | ❌ | ✅ 6.1 |
  | E | ✅ 3.1, 3.3 | ✅ 3.4 | ✅ 4.5 | ⏸ B6 | ❌ |

  ✅ testé · ❌ inadapté par nature (justifié dans `notes/`) · ⏸ non codé, renvoyé en bonus (signalé explicitement dans le rapport). Justifications prévues des ❌ : PINN sur un front raide (le résidu fort de l'EDP n'a pas de sens sur une discontinuité ; biais spectral) ; spectral sur Zalesak (champ de rotation non périodique, solution discontinue) ; spectral sur le carré troué (une base spectrale globale exige un domaine tensoriel) ; PINN sur E (le cas mesure le passage à l'échelle d'un solveur sur grille : sans objet pour un PINN). Le FNO n'entre pas dans la matrice : c'est un modèle de substitution appris sur une famille de problèmes, comparé à MUSCL sur Burgers en 6.3.

  - ✅ toutes les cases « testé » de la matrice tournent ; chaque « inadapté » est justifié dans `notes/`, chaque « non codé » renvoie à un bonus ; aucune case vide ni ambiguë ; perte d'ordre des DF en marches d'escalier mesurée
  - [ ] 🔒 non-régression
- [ ] **7.2 Métriques et automatisation** 🤖 (1 j)
  - [ ] erreurs L² et L∞ vs h **et** vs ddl ; ordre observé ; **erreur vs temps CPU** (entraînement compris pour le SciML) ; conservation de la masse ; dépassements ; variation totale (cas B)
  - [ ] `scripts/run_benchmark.py` : matrice méthodes × cas → CSV dans `results/` + une figure par cas
  - ✅ une seule commande reproduit toutes les figures ; graines, versions des bibliothèques et machine enregistrées
- [ ] **7.3 Rapport** 🧠 (1½ j)
  - [ ] `notes/rapport.md` : pour chaque méthode, forces et faiblesses **démontrées par mes figures** ; tableau de décision « quelle méthode pour quel problème », SciML inclus, construit sur la matrice de 7.1 : chaque ❌ y est justifié, chaque ⏸ signalé explicitement comme non codé
- [ ] **7.4 🚀 v1.0** (½ j)
  - [ ] 🤖 `/publication v1.0` : README final (GIF en tête, tableau de décision, liens site et Colab)
  - [ ] ✍️ post bilan (carrousel PDF LinkedIn des 6 meilleures figures) ; éventuellement un post « comment j'ai encadré Claude Code pour apprendre sans tricher » (skills, hooks, cases ✍️)

---

## Bonus (par ordre de valeur)

- [ ] **B1 — Panache 3D** (1½ j) : grille 3D de 3.1, VF MUSCL + diffusion, isosurfaces / rendu volumique PyVista → le visuel LinkedIn le plus fort
- [ ] **B2 — Galerkin discontinu 1D, p = 0 à 4** (3 j) — profil thèse
  - [ ] 🧠 base de Legendre, flux upwind, matrice de masse diagonale, SSP-RK3, CFL ≈ 1/(2p+1)
  - [ ] ✍️ `dg/advection1d.py`
  - ✅ ordre p+1 ; p = 0 identique à l'upwind VF de 2.1
  - [ ] 🔒 non-régression
- [ ] **B3 — Saint-Venant 1D** (2–3 j) — profil CFD industrie : système hyperbolique, flux HLL, rupture de barrage vs solution exacte
- [ ] **B4 — SciML avancé** (2–3 j) — profil thèse : solveur DF différentiable (PyTorch) et méthode adjointe dérivée à la main pour le problème inverse de 6.2 ; ou DeepONet comparé au FNO
- [ ] **B5 — EF P2** (1½ j) : ✅ ordre 3 en L²
- [ ] **B6 — Spectral 2D** (1 j) : Fourier 2D (½ j), ✅ convergence exponentielle en 2D ; Tchebychev 2D par produit tensoriel, sur le principe des sommes de Kronecker de 3.1 (½ j), ✅ convergence exponentielle sur le cas E → remplit la case Spectral × E (⏸) de 7.1
- [ ] **B7 — VF 2D non structuré, ordre 1** (2 j) : flux diffusif à deux points ; perte de consistance documentée sur maillage non admissible (gmsh ne garantit pas des triangles aigus) → remplit la case VF × D (⏸) de 7.1
- [ ] **B8 — Performance** : Numba sur 2 noyaux (½ j) ; C++17 + pybind11 + Eigen seulement si je veux du C++ sur mon CV (3 j) ; ✅ résultats identiques à 1e−12, tableau d'accélération
- [ ] **B9 — EF P1 3D (tétraèdres)** (2 j) : extension directe si l'assemblage 4.4 est bien écrit en dimension d

## Ouvertures (après le projet, pour orienter industrie vs thèse)

- **Stokes** (Taylor-Hood P2-P1, condition inf-sup) → porte d'entrée de la mécanique des fluides incompressibles
- **Élasticité linéaire 2D** → calcul de structures
- **Estimation d'erreur a posteriori + raffinement adaptatif** → très « thèse »
- **Modèles de substitution pour l'optimisation et la quantification d'incertitudes** → là où le SciML est le plus rentable en industrie
