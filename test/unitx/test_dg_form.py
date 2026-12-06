import pytest

import basix.ufl
import ufl
from ufl.algorithms.apply_derivatives import apply_derivatives

from dolfin_dg import hyper_tensor_product, homogeneity_tensor

cells = {"interval": 1, "triangle": 2, "tetrahedron": 3}
families = ["P", "DP"]
poly_os = [1, 2]


def _function_space(family, cell, p):
    mesh = ufl.Mesh(basix.ufl.element("P", cell, 1, shape=(cells[cell],)))
    element = basix.ufl.element(
        "P", cell, p, discontinuous=(family == "DP"))
    return ufl.FunctionSpace(mesh, element), cells[cell]


scalar_spaces = [_function_space(family, cell, p)
                 for family in families
                 for cell in cells
                 for p in poly_os]


@pytest.fixture
def F1():
    def F_v(u, grad_u):
        return grad_u
    return F_v


@pytest.mark.parametrize("V,cell_dim", scalar_spaces)
def test_linear_homogeneity_tensor(V, cell_dim, F1):
    u = ufl.Coefficient(V)
    G = homogeneity_tensor(F1, u)
    G = apply_derivatives(G)

    assert G == ufl.Identity(cell_dim)


@pytest.mark.parametrize("V,cell_dim", scalar_spaces)
def test_linear_homogeneity_tensor_product(V, cell_dim, F1):
    u = ufl.Coefficient(V)
    G = homogeneity_tensor(F1, u)
    F = hyper_tensor_product(G, ufl.grad(u))
    F = apply_derivatives(F)

    grad_u = ufl.dot(ufl.Identity(cell_dim), ufl.grad(u))

    assert F == grad_u
