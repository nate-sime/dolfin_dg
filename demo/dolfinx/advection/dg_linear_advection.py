import dolfinx
import numpy as np
import ufl
from mpi4py import MPI

import dolfin_dg.dolfinx
import dolfin_dg.hdg_form

comm = MPI.COMM_WORLD


poly_o = 2
n_eles = [8, 16, 32]
l2errors_u = np.zeros_like(n_eles, dtype=np.double)
l2errors_p = np.zeros_like(n_eles, dtype=np.double)
hs = np.zeros_like(n_eles, dtype=np.double)


for run_no, n_ele in enumerate(n_eles):

    mesh = dolfinx.mesh.create_unit_square(
        comm, n_ele, n_ele, cell_type=dolfinx.mesh.CellType.triangle,
        ghost_mode=dolfinx.mesh.GhostMode.shared_facet)
    V = dolfinx.fem.functionspace(mesh, ("DG", poly_o))

    u = dolfinx.fem.Function(V)
    v = ufl.TestFunction(V)

    x = ufl.SpatialCoordinate(mesh)
    u_soln = ufl.exp(x[0] - x[1])
    b = dolfinx.fem.Constant(mesh, np.array((1, 1), dtype=np.double))

    n = ufl.FacetNormal(mesh)

    # First order terms
    def F_c(_, flux):
        return b * flux

    # Local Lax-Friedrichs flux using the flux Jacobian eigenvalues b . n
    ho = dolfin_dg.operators.HyperbolicOperator(
        mesh, V, dolfin_dg.DGDirichletBC(ufl.ds, u_soln), F_c,
        lambdas=ufl.dot(b, n))
    F = ho.generate_fem_formulation(u, v)

    # Volume source
    f = ufl.div(F_c(u_soln, u_soln))
    F += - f * v * ufl.dx

    J = ufl.derivative(F, u)

    problem = dolfinx.fem.petsc.NonlinearProblem(
        F, u, J=J, petsc_options_prefix="advection_",
        petsc_options={
            "snes_monitor": None,
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps"})
    problem.solve()

    l2error_u = comm.allreduce(
        dolfinx.fem.assemble_scalar(dolfinx.fem.form(
            (u - u_soln) ** 2 * ufl.dx)),
        op=MPI.SUM) ** 0.5

    h_measure = mesh.h(
        2, np.arange(mesh.topology.index_map(2).size_local, dtype=np.int32))
    hmin = mesh.comm.allreduce(h_measure.min(), op=MPI.MIN)
    hs[run_no] = hmin
    l2errors_u[run_no] = l2error_u

print(l2errors_u)
rates_u = np.log(l2errors_u[:-1] / l2errors_u[1:]) / np.log(hs[:-1] / hs[1:])
print("rates u: %s" % str(rates_u))
