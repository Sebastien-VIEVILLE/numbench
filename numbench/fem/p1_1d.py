r"""P1 finite elements in 1D for the stationary advection-diffusion problem (step 4.1).

.. math::
    -\nu u'' + a u' = f \quad \text{on } ]x_0, x_N[, \qquad u(x_0) = \alpha, \quad u(x_N) = \beta,

with constant :math:`\nu > 0` and :math:`a`. Galerkin method with the hat functions
:math:`\varphi_j` of a mesh :math:`x_0 < x_1 < \dots < x_N`: find
:math:`u_h = \sum_j U_j \varphi_j`, with :math:`U_0 = \alpha` and :math:`U_N = \beta`, such that
for every interior node :math:`i`

.. math::
    \int \nu\, u_h' \varphi_i' \,dx + \int a\, u_h' \varphi_i \,dx = \int f \varphi_i \,dx .

Derivation in notes/4.1.md: weak form (section 2), element matrices (section 4), Dirichlet
conditions by elimination (section 6).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from numbench.core.boundary import Dirichlet
from numbench.core.domain import Box
from numbench.core.fields import ConstantField
from numbench.core.problem import Problem
from numbench.core.solver import Solution, Solver


@dataclass(eq=False, kw_only=True)
class P1Solution1D(Solution):
    r"""Continuous piecewise linear function :math:`u_h` on a 1D mesh.

    ``nodes`` holds the mesh nodes :math:`x_0 < \dots < x_N` and ``values`` the nodal values
    :math:`U_j = u_h(x_j)`, boundary nodes included.
    """

    nodes: np.ndarray = field(repr=False)

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        r"""Value of :math:`u_h` at points ``x`` of shape ``(1, ...)``; returns shape ``(...)``.

        On the element :math:`[x_e, x_{e+1}]` that contains :math:`x`,

        .. math:: u_h(x) = U_e\,\lambda_1(x) + U_{e+1}\,\lambda_2(x).

        Points outside the mesh are extrapolated from the first or the last element.
        """
        e = np.searchsorted(self.nodes, x, side="left") - 1
        e = np.clip(e, 0, len(self.nodes) - 2)
        l1, l2 = lambdaP1_1d(x, self.nodes[e], self.nodes[e + 1])
        return np.squeeze(l1 * self.values[e] + l2 * self.values[e + 1], axis=0)

    def error(self, u_exact, norm="L2", *, grad_u_exact=None):
        r"""Error in the L2 norm or the H1 seminorm, by Gauss quadrature on each element.

        The error is measured between the nodes, not at the nodes (notes/0.3.md, section 2.3):

        .. math::
            \|u_h - u\|_{L^2}^2 \approx \sum_e \sum_{q=1}^{3} w_q^e
                \big(u_h(x_q^e) - u(x_q^e)\big)^2,
            \qquad
            |u_h - u|_{H^1}^2 \approx \sum_e \sum_{q=1}^{2} w_q^e
                \big(u_h'|_e - u'(x_q^e)\big)^2 .

        3 Gauss points in L2: at leading order the squared error has degree 4 on each element.
        2 points in H1: :math:`u_h'` is constant on each element, the squared error has degree
        2. ``grad_u_exact`` is required for ``norm="H1semi"``; any other norm raises
        ``ValueError``.
        """
        if norm not in ["L2", "H1semi"]:
            raise ValueError(f"unknown norm {norm!r}")
        if norm == "H1semi" and grad_u_exact is None:
            raise ValueError("grad_u_exact is required for H1semi norm")

        total = 0.0
        for e in range(len(self.nodes) - 1):
            xi, xj = self.nodes[e], self.nodes[e + 1]

            if norm == "L2":
                points, weights = gaussP1(xi, xj, n_points=3)
                points = points[None, :]
                uh = self.evaluate(points)
                u = u_exact(points, self.t)
                total += np.sum(weights * (uh - u) ** 2)

            else:  # "H1semi"
                points, weights = gaussP1(xi, xj, n_points=2)
                points = points[None, :]
                duh = (
                    self.values[e] * dLambdaP1_1d(xi, xj)[0]
                    + self.values[e + 1] * dLambdaP1_1d(xi, xj)[1]
                )
                du = grad_u_exact(points, self.t)[0]
                total += np.sum(weights * (duh - du) ** 2)

        return np.sqrt(total)


class P1Solver1D(Solver):
    r"""P1 Galerkin finite elements for :math:`-\nu u'' + a u' = f` in 1D, Dirichlet at both ends.

    ``solve(problem, n)`` uses a uniform mesh of ``n`` elements of the interval of
    ``problem.domain``, :math:`h = L / n`:

    1. assemble the matrix and the load vector of all nodes, element by element
       (:func:`assemble`);
    2. eliminate the Dirichlet data :math:`\alpha, \beta` (:func:`eliminate_dirichlet`) and
       solve the :math:`(n - 1) \times (n - 1)` system for the interior nodal values;
    3. put :math:`U_0 = \alpha` and :math:`U_N = \beta` back: the solution holds the
       :math:`n + 1` nodal values.

    Only stationary 1D problems with constant :math:`\nu > 0` and :math:`a` and Dirichlet
    conditions at both ends; any other problem raises ``ValueError``.
    """

    def _solve(self, problem: Problem, resolution: int, dt: float | None) -> P1Solution1D:
        domain = problem.domain
        if not isinstance(domain, Box):
            raise ValueError("P1Solver1D only supports Box domains")
        if not problem.is_stationary:
            raise ValueError("The problem should be stationary")
        if problem.nu <= 0:
            raise ValueError("nu should not be 0")
        if not isinstance(problem.bc["xmin"], Dirichlet) or not isinstance(
            problem.bc["xmax"], Dirichlet
        ):
            raise ValueError("The boundary conditions should be Dirichlet")
        if not isinstance(problem.a, ConstantField):
            raise ValueError("a should be constant")

        if domain.dim != 1:
            raise ValueError("P1Solver1D only supports 1D problems")
        n = resolution
        alpha = problem.bc["xmin"].g(np.array([[domain.lower[0]]]), None)[0]
        beta = problem.bc["xmax"].g(np.array([[domain.upper[0]]]), None)[0]
        h = (domain.upper[0] - domain.lower[0]) / n
        nodes = np.linspace(domain.lower[0], domain.upper[0], n + 1)
        A, b = assemble(problem.nu, problem.a.value[0], nodes, problem.f)
        A, b = eliminate_dirichlet(A, b, n, alpha, beta)
        u_values = np.linalg.solve(A, b)
        u_values = np.concatenate([[alpha], u_values, [beta]])
        return P1Solution1D(
            values=u_values,
            ndof=u_values.size,
            h=h,
            t=problem.T,
            nodes=nodes,
        )


def lambdaP1_1d(x, xi, xj):
    r"""The two local basis functions of the element :math:`[x_i, x_j]` at ``x``.

    .. math:: \lambda_1(x) = \frac{x - x_j}{x_i - x_j}, \qquad
              \lambda_2(x) = \frac{x - x_i}{x_j - x_i}.
    """
    l1 = (x - xj) / (xi - xj)
    l2 = (x - xi) / (xj - xi)
    return l1, l2


def dLambdaP1_1d(xi, xj):
    r"""Derivatives of the local basis functions, constant on the element :math:`[x_i, x_j]`.

    .. math:: \lambda_1' = \frac{1}{x_i - x_j}, \qquad \lambda_2' = \frac{1}{x_j - x_i}.
    """
    dl1 = 1 / (xi - xj)
    dl2 = 1 / (xj - xi)
    return dl1, dl2


def gaussP1(xi, xj, n_points=2):
    r"""Gauss-Legendre points and weights on :math:`[x_i, x_j]`, with 2 or 3 points.

    Rule on :math:`[0, 1]`, mapped by :math:`x = x_i + \xi\,(x_j - x_i)` with weights
    :math:`\hat w_q\,|x_j - x_i|`:

    - 2 points: :math:`\xi = \tfrac12 \mp \tfrac{1}{2\sqrt3}`, :math:`\hat w = \tfrac12,
      \tfrac12`; exact up to degree 3;
    - 3 points: :math:`\xi = \tfrac12 \mp \tfrac12\sqrt{3/5}, \tfrac12`,
      :math:`\hat w = \tfrac{5}{18}, \tfrac{8}{18}, \tfrac{5}{18}`; exact up to degree 5.
    """
    if n_points == 2:
        weights = np.array([0.5, 0.5])
        points = np.array([0.5 - (1 / (2 * 3**0.5)), 0.5 + (1 / (2 * 3**0.5))])
    elif n_points == 3:
        weights = np.array([5 / 18, 4 / 9, 5 / 18])
        points = np.array([0.5 * (1 - np.sqrt(3 / 5)), 0.5, 0.5 * (1 + np.sqrt(3 / 5))])
    else:
        raise ValueError("n_points must be either 2 or 3")
    weights = weights * abs(xi - xj)
    points = points * (xj - xi) + xi
    return points, weights


def stiffness_matrix(nu, h):
    r"""Element stiffness matrix :math:`\nu \int \lambda_l' \lambda_k' \,dx` (row k, column l).

    .. math:: \frac{\nu}{h} \begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix}
    """
    return np.array([[nu / h, -nu / h], [-nu / h, nu / h]])


def advection_matrix(a):
    r"""Element advection matrix :math:`a \int \lambda_l' \lambda_k \,dx` (row k, column l).

    .. math:: \frac{a}{2} \begin{pmatrix} -1 & 1 \\ -1 & 1 \end{pmatrix}

    It does not depend on the element size :math:`h`.
    """
    return np.array([[-a / 2, a / 2], [-a / 2, a / 2]])


def assemble(nu, a, nodes, f):
    r"""Matrix and load vector of the Galerkin system for all the nodes, boundaries included.

    Loop over the elements :math:`[x_e, x_{e+1}]`, :math:`h_e = x_{e+1} - x_e`: the element
    matrix and the two element loads

    .. math::
        A^e = \frac{\nu}{h_e} \begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix}
            + \frac{a}{2} \begin{pmatrix} -1 & 1 \\ -1 & 1 \end{pmatrix},
        \qquad
        F^e_k = \int_{x_e}^{x_{e+1}} f\,\lambda_k \,dx \quad (k = 1, 2)

    are added at the global indices :math:`e` and :math:`e + 1`. :math:`F^e_k` uses Gauss with
    2 points: exact when :math:`f` has degree 2 or less. ``f(x, t)`` is a field (points of
    shape ``(1, ...)``), called with ``t = None``. ``nodes`` may be non-uniform. Rows 0 and N
    are not equations of the problem: see :func:`eliminate_dirichlet`.
    """
    A = np.zeros((len(nodes), len(nodes)))
    b = np.zeros(len(nodes))
    Ac = advection_matrix(a)
    for i in range(len(nodes) - 1):
        points, weights = gaussP1(nodes[i], nodes[i + 1], n_points=2)
        b[i] += np.sum(
            (f(points[None, :], None) * lambdaP1_1d(points, nodes[i], nodes[i + 1])[0]) * weights
        )
        b[i + 1] += np.sum(
            (f(points[None, :], None) * lambdaP1_1d(points, nodes[i], nodes[i + 1])[1]) * weights
        )

        h = nodes[i + 1] - nodes[i]
        A[i : i + 2, i : i + 2] += stiffness_matrix(nu, h) + Ac

    return A, b


def eliminate_dirichlet(A, b, n, u0, un):
    r"""Dirichlet conditions by elimination (notes/4.1.md, section 6).

    With :math:`I = \{1, \dots, n - 1\}` the interior nodes and :math:`B = \{0, n\}`, returns
    the reduced system

    .. math:: A_{II}\,U_I = F_I - A_{IB}\,U_B, \qquad U_B = (u_0, u_n):

    :math:`U_0` only appears in row 1 and :math:`U_n` in row :math:`n - 1`. ``n`` is the number
    of elements. ``b`` is modified in place.
    """
    b[1] -= A[1, 0] * u0
    b[n - 1] -= A[n - 1, n] * un
    A = A[1:n, 1:n]
    b = b[1:n]
    return A, b
