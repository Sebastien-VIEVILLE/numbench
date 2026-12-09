---
title: Accueil
---

# numbench

Banc d'essai des méthodes numériques pour les équations aux dérivées partielles :
différences finies, volumes finis, éléments finis, méthodes spectrales et apprentissage
scientifique (PINN, opérateurs neuronaux), codés à la main et comparés sur **une même
famille de problèmes** : précision, ordre de convergence, coût, conservation, monotonie,
souplesse géométrique.

## Le problème modèle

Advection-diffusion scalaire sur un domaine $\Omega \subset \mathbb R^d$ :

$$\partial_t u + \mathbf a\cdot\nabla u - \nu\,\Delta u = f \quad \text{dans } \Omega\times(0, T),$$

avec une condition initiale et des conditions aux limites (Dirichlet, Neumann ou
périodiques), et sa version stationnaire. Un seul paramètre fait passer d'un régime à
l'autre, le **nombre de Péclet de maille** $\mathrm{Pe}_h = |\mathbf a|\,h/(2\nu)$ :

- $\mathrm{Pe}_h \ll 1$ : régime diffusif, solution lisse, terrain des éléments finis et
  des méthodes spectrales ;
- $\mathrm{Pe}_h \gg 1$ : advection dominante, fronts raides, terrain des volumes finis et
  des schémas décentrés.

## Les notes

Chaque note porte le numéro d'une case du
[plan de travail](https://github.com/Sebastien-VIEVILLE/numbench/blob/main/PLAN.md). Les
maths y sont faites à la main, avant le code. La page d'une méthode suit le
[modèle](modele-methode.md) : dérivation, code, figure, ce que j'ai appris.

Le code, les tests et l'historique sont sur
[GitHub](https://github.com/Sebastien-VIEVILLE/numbench).
