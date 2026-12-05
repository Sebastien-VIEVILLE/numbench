"""Common interface: Problem, Solver, Solution, norms, convergence studies, MMS."""

from numbench.core.boundary import BoundaryCondition, Dirichlet, Neumann, Periodic
from numbench.core.convergence import (
    ConvergenceStudy,
    convergence_study,
    local_orders,
    observed_order,
)
from numbench.core.domain import Box, Domain
from numbench.core.dummy import DummySolution, DummySolver
from numbench.core.fields import ConstantField, as_field
from numbench.core.mms import Manufactured
from numbench.core.problem import Problem
from numbench.core.solver import NORMS, Norm, Solution, Solver

__all__ = [
    "NORMS",
    "BoundaryCondition",
    "Box",
    "ConstantField",
    "ConvergenceStudy",
    "Dirichlet",
    "Domain",
    "DummySolution",
    "DummySolver",
    "Manufactured",
    "Neumann",
    "Norm",
    "Periodic",
    "Problem",
    "Solution",
    "Solver",
    "as_field",
    "convergence_study",
    "local_orders",
    "observed_order",
]
