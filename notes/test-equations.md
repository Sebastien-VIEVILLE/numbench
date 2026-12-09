# Page de test : équations

Cette page vérifie que les équations des notes arrivent intactes jusqu'à MathJax, qui les
affiche dans le navigateur. Elle sert aussi d'aide-mémoire : pour chaque cas délicat, la
source, puis le rendu.

Deux vérifications automatiques la lisent. `tests/test_0_6_site.py` construit le site et
retrouve chaque équation, mot pour mot, dans le HTML. Après chaque déploiement, la CI
vérifie que cette page est en ligne et contient l'équation du problème modèle.

## Le problème modèle

```latex
$$\partial_t u + \mathbf a\cdot\nabla u - \nu\,\Delta u = f \quad \text{dans } \Omega\times(0, T)$$
```

$$\partial_t u + \mathbf a\cdot\nabla u - \nu\,\Delta u = f \quad \text{dans } \Omega\times(0, T)$$

Un bloc `$$…$$` commence une ligne, avec une ligne vide avant et après ; il peut s'étendre
sur plusieurs lignes.

## En ligne

`$\mathrm{Pe}_h = |\mathbf a|\,h/(2\nu)$` donne $\mathrm{Pe}_h = |\mathbf a|\,h/(2\nu)$.

Pas d'espace juste après le `$` ouvrant, ni juste avant le `$` fermant : `$ x $` n'est pas
une équation.

## Les caractères que le Markdown mangerait

Sans protection, le Markdown lirait `_` et `*` comme de l'italique, et `\` comme un
caractère d'échappement : `\{` perdrait sa barre oblique, `\\` en perdrait une.

- indices et étoile : $u_h^* = \sum_j U_j\,\varphi_j$ et $a_i * b_j$ ;
- accolades : $\{x \in \Omega : u(x) > 0\}$ ;
- norme : $\|e\|_{L^2}$ ;
- inégalités : $0 < h \le 1$.

## Plusieurs lignes

`\\` termine une ligne ; `&` sépare les colonnes d'une matrice ou marque le point
d'alignement.

```latex
$$A_r = \frac{\nu}{h_e}\begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix}$$
```

$$A_r = \frac{\nu}{h_e}\begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix}$$

$$\varphi_j(x) = \begin{cases}
(x - x_{j-1})/h & \text{sur } [x_{j-1}, x_j],\\
(x_{j+1} - x)/h & \text{sur } [x_j, x_{j+1}],\\
0 & \text{ailleurs.}
\end{cases}$$

$$\begin{aligned}
\|e\|_{L^2}^2 &= \int_\Omega e^2\,d\mathbf x \\
&\approx \sum_T |T| \sum_q \hat w_q\, e(\mathbf x_q)^2
\end{aligned}$$

## Dans un titre : la semi-norme $H^1$

Les maths d'un titre `##` s'affichent aussi dans la table des matières. Le titre `#` de la
page reste sans maths : il sert de titre au menu et à l'onglet du navigateur, qui
n'affichent que du texte.

## Dans un tableau

`|` sépare les colonnes, même entre deux `$` : écrire `\lvert … \rvert` et
`\lVert … \rVert` au lieu de `|…|` et `\|…\|`.

| Norme | Définition |
|---|---|
| $L^2$ | $\lVert e \rVert_{L^2} = \big(\int_\Omega e^2\,d\mathbf x\big)^{1/2}$ |
| $H^1$ | $\lvert e \rvert_{H^1} = \lVert \nabla e \rVert_{L^2}$ |

## Dans un encadré

!!! note "Forme conservative"
    Si $\nabla\cdot\mathbf a = 0$, alors $\mathbf a\cdot\nabla u = \nabla\cdot(\mathbf a u)$.

## Les règles

- `$…$` en ligne, sans espace contre les `$` ;
- `$$…$$` en bloc, avec une ligne vide avant et après ;
- pas de dollar littéral dans le texte : il serait pris pour une équation (écrire
  « dollars ») ;
- dans un tableau, `\lvert`, `\rvert`, `\lVert` et `\rVert` au lieu de `|` ;
- pas de maths dans le titre `#`.
