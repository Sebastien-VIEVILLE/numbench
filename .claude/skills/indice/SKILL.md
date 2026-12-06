---
name: indice
description: Donne un indice gradué (orientation, méthode, amorce) pour avancer sur la sous-case 🧠 ou ✍️ en cours de PLAN.md, ou sur un point précis, sans jamais donner la réponse. Ne modifie aucun fichier.
argument-hint: "[X.Y] [point précis]"
disable-model-invocation: true
disallowed-tools: Edit, Write, NotebookEdit
---

# /indice — un coup de pouce, pas la solution

Demande : « $ARGUMENTS » (vide = le prochain point à faire de la case en cours). Elle peut commencer par un numéro de case X.Y, puis nommer un point précis (« advection », « comparaison DF », « test d'ordre H1 »…).

Pendant cette skill, les outils d'écriture sont retirés : tu ne modifies aucun fichier.

## 1. Où on en est

- Même recherche que `/verifie` : sans X.Y, la première case non cochée dans l'**ordre d'exécution** de PLAN.md (paragraphe en tête de la phase 0), puis sa première sous-case 🧠 ou ✍️ non cochée.
- S'il ne reste aucune sous-case 🧠 ou ✍️ non cochée, la suite revient à Claude : dis-le (« tape `/etape` ») et arrête-toi.
- Regarde le travail : 🧠 → `notes/X.Y.md` ; ✍️ → les fichiers de la case listés dans `.claude/mes-fichiers.txt`, ses tests `tests/test_X_Y_*.py` (lance-les pour voir lesquels sont rouges) et la note.
- Le point visé : celui des arguments ; sinon le premier élément de la sous-case qui n'est pas fait ou pas juste, dans l'ordre du plan (pour ✍️ : le premier test rouge).

## 2. Le niveau de l'indice

1. **Orientation** : quelle notion, quelle partie de la note ou du code regarder, quelle question se poser.
2. **Méthode** : les étapes à suivre, sans les effectuer.
3. **Amorce** : la première étape faite, ou le même raisonnement sur un exemple voisin qui n'est pas celui demandé ; pour ✍️, ce que vérifie le test rouge et la ligne où le code s'écarte de la note.

Commence au niveau 1. Si un indice a déjà été donné sur le même point dans cette conversation, monte d'un niveau (au plus 3). Si l'utilisateur demande un niveau (« niveau 2 »), donne celui-là.

## 3. Règles

- Jamais le résultat final, la formule demandée, la dérivation complète, ni de code (même partiel, même du pseudo-code qui se recopie ligne à ligne). Nommer une notion, une fonction NumPy/SciPy ou une propriété à vérifier est permis.
- Si le travail contient une erreur sur ce point, montre où (`fichier:ligne`) et quoi revérifier, pas la correction.
- Un seul point par invocation (deux s'ils sont liés), en 3 à 6 lignes.
- Termine par une question à laquelle l'utilisateur peut répondre, ou une vérification qu'il peut faire seul (une propriété que son résultat doit satisfaire).
- Dernière ligne : « Indice niveau N/3 — retape `/indice <point>` pour un indice plus fort » (au niveau 3 : « c'est l'indice le plus fort ; ensuite, `/verifie` »).
