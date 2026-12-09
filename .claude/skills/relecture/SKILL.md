---
name: relecture
description: Relit un fichier ✍️ écrit par l'utilisateur (bugs, cas limites, vectorisation, cohérence avec la dérivation de notes/) et répond par des indices, sans jamais réécrire le code.
argument-hint: "<fichier>"
disable-model-invocation: true
disallowed-tools: Edit, Write, NotebookEdit
---

# /relecture — relire un fichier ✍️ sans le réécrire

Fichier à relire : $ARGUMENTS

Pendant cette relecture, les outils d'écriture sont retirés : tu ne modifies aucun fichier.

1. Lis le fichier, la case de PLAN.md correspondante, ses tests (`tests/test_X_Y_*.py`) et la dérivation dans `notes/X.Y.md`.
2. Lance les tests de la case : `.venv\Scripts\python -m pytest tests/test_X_Y_<nom>.py -q`, et dis lesquels sont rouges.
3. Cherche, dans cet ordre :
   - les bugs : indices, signes, conditions aux limites, pas de temps, formes des tableaux ;
   - les cas limites : n petit, dimension d quelconque, ν = 0, entrées invalides ;
   - les écarts avec la dérivation de `notes/` ;
   - la vectorisation NumPy : boucles Python évitables, copies inutiles ;
   - la lisibilité : noms clairs, découpage en fonctions. Docstrings et traduction des noms en anglais : ne pas les reprocher, Claude les fait une fois les tests verts (CLAUDE.md).
4. Réponds par une liste numérotée, du plus grave au moins grave. Pour chaque point : `fichier:ligne`, le problème en une phrase, puis un **indice** (une question ou une piste). Jamais le code corrigé, ni diff, ni réécriture, même partielle.
5. Termine par 2 ou 3 choses bien faites et la prochaine chose à essayer.
