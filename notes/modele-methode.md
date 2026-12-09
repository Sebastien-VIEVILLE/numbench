# Modèle de page par méthode

Chaque méthode du banc d'essai a sa page, en quatre temps : **dérivation → code → figure →
ce que j'ai appris**. Pour en créer une, copier ce fichier dans `notes/X.Y.md` (X.Y : le
numéro de la case dans PLAN.md), écrire le titre « X.Y — Nom de la méthode », puis
remplacer le texte de chaque section. La page apparaît seule dans le menu. Les exemples
ci-dessous viennent de la case 4.1 (éléments finis P1 en 1D).

## Dérivation

Les maths faites à la main, avant le code (case 🧠) : le problème, le schéma ou la forme
faible, l'analyse (consistance, stabilité, ordre attendu). En sous-sections numérotées :

````markdown
### 4. Matrices élémentaires

**Rigidité** $\nu\int\lambda_l'\lambda_k'\,dx$ :

$$A_r = \frac{\nu}{h_e}\begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix}$$
````

Pour la syntaxe des équations et les pièges à éviter, voir la
[page de test](test-equations.md).

## Code

Les liens vers l'implémentation et ses tests, puis le passage clé : quelques lignes au
plus, reliées à la section de la dérivation qu'elles codent.

````markdown
- Implémentation : [`numbench/fem/p1_1d.py`](https://github.com/Sebastien-VIEVILLE/numbench/blob/main/numbench/fem/p1_1d.py) (✍️)
- Tests : [`tests/test_4_1_p1_1d.py`](https://github.com/Sebastien-VIEVILLE/numbench/blob/main/tests/test_4_1_p1_1d.py)

La matrice de rigidité élémentaire de la section 4 :

```python
def stiffness_matrix(nu, h):
    return np.array([[nu / h, -nu / h], [-nu / h, nu / h]])
```
````

## Figure

Une figure produite par un script de la case (dans `results/X.Y/`), copiée dans
`notes/figures/` pour le site. La légende dit ce qu'il faut voir et donne la commande qui
régénère la figure.

````markdown
![Erreurs L² et H¹ en fonction de h : pentes 2 et 1](figures/4.1-convergence.png)

*Erreurs L² et H¹ en échelle log-log, avec les pentes de référence 2 et 1.
Régénérer : `python scripts/<script de la case>.py`.*
````

## Ce que j'ai appris

Trois à cinq points, écrits à la fin de la case : ce qui a surpris, ce qui a résisté,
l'ordre prédit contre l'ordre observé, le lien avec une autre méthode. C'est la matière
des posts.
