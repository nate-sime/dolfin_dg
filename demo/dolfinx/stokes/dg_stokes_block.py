import basix.ufl
import dolfinx.mesh
import dolfinx.fem
import dolfinx.fem.petsc
import numpy as np
import ufl
from mpi4py import MPI
from petsc4py import PETSc

import dolfin_dg.dolfinx


# Printing alias which flushes in parallel processing
def info(msg):
    PETSc.Sys.Print(msg)


comm = MPI.COMM_WORLD
p_order = 2
dirichlet_id, neumann_id = 1, 2


# a priori known velocity and pressure solutions
def u_analytical(x):
    vals = np.zeros((mesh.geometry.dim, x.shape[1]))
    vals[0] = -(x[1] * np.cos(x[1]) + np.sin(x[1])) * np.exp(x[0])
    vals[1] = x[1] * np.sin(x[1]) * np.exp(x[0])
    return vals


def p_analytical(x):
    return 2.0 * np.exp(x[0]) * np.sin(x[1]) + 1.5797803888225995912 / 3.0


# PETSc matrix and vector kinds corresponding to each matrix type
petsc_kind = {
    dolfin_dg.dolfinx.MatrixType.monolithic: None,
    dolfin_dg.dolfinx.MatrixType.block: PETSc.Vec.Type.MPI,
    dolfin_dg.dolfinx.MatrixType.nest: PETSc.Vec.Type.NEST}

# Run convergence rate experiment on all matrix types
for matrixtype in list(dolfin_dg.dolfinx.MatrixType):
    l2errors_u = []
    l2errors_p = []
    hs = []

    for run_no, n in enumerate([8, 16, 32]):
        mesh = dolfinx.mesh.create_unit_square(
            comm, n, n,
            cell_type=dolfinx.mesh.CellType.triangle,
            ghost_mode=dolfinx.mesh.GhostMode.shared_facet)

        h_measure = mesh.h(
            2, np.arange(
                mesh.topology.index_map(2).size_local, dtype=np.int32))
        hmin = comm.allreduce(h_measure.min(), op=MPI.MIN)

        # Higher order FE spaces for interpolation of the true solution
        V_high = dolfinx.fem.functionspace(
            mesh, ("DG", p_order + 2, (mesh.geometry.dim,)))
        Q_high = dolfinx.fem.functionspace(mesh, ("DG", p_order + 1))

        u_soln = dolfinx.fem.Function(V_high)
        u_soln.interpolate(u_analytical)

        p_soln = dolfinx.fem.Function(Q_high)
        p_soln.interpolate(p_analytical)

        # Problem FE spaces and FE functions
        Ve = basix.ufl.element(
            "DG", mesh.basix_cell(), p_order, shape=(mesh.geometry.dim,))
        Qe = basix.ufl.element("DG", mesh.basix_cell(), p_order-1)

        if not matrixtype.is_block_type():
            W = dolfinx.fem.functionspace(
                mesh, basix.ufl.mixed_element([Ve, Qe]))
            U = dolfinx.fem.Function(W)
            u, p = ufl.split(U)
            dU = ufl.TrialFunction(W)
            VV = ufl.TestFunction(W)
            v, q = ufl.split(VV)
        else:
            V = dolfinx.fem.functionspace(mesh, Ve)
            Q = dolfinx.fem.functionspace(mesh, Qe)
            u, p = dolfinx.fem.Function(V), dolfinx.fem.Function(Q)
            U = [u, p]
            du, dp = ufl.TrialFunction(V), ufl.TrialFunction(Q)
            v, q = ufl.TestFunction(V), ufl.TestFunction(Q)

        # Label Dirichlet and Neumann boundary components
        dirichlet_facets = dolfinx.mesh.locate_entities_boundary(
            mesh, mesh.topology.dim - 1,
            lambda x: np.logical_or(np.isclose(x[0], 0.0),
                                    np.isclose(x[1], 0.0)))
        neumann_facets = dolfinx.mesh.locate_entities_boundary(
            mesh, mesh.topology.dim - 1,
            lambda x: np.logical_or(np.isclose(x[0], 1.0),
                                    np.isclose(x[1], 1.0)))

        bc_facet_ids = np.concatenate((dirichlet_facets, neumann_facets))
        bc_idxs = np.concatenate((np.full_like(dirichlet_facets, dirichlet_id),
                                  np.full_like(neumann_facets, neumann_id)))
        sorted_idx = np.argsort(bc_facet_ids)
        facets = dolfinx.mesh.meshtags(
            mesh, mesh.topology.dim - 1,
            bc_facet_ids[sorted_idx], bc_idxs[sorted_idx])
        ds = ufl.Measure("ds", subdomain_data=facets)
        dsD, dsN = ds(dirichlet_id), ds(neumann_id)

        # Stokes system nonlinear viscosity model and viscous flux
        def eta(u):
            return 1 + 1e-1 * ufl.dot(u, u)

        def F_v(u, grad_u, p_local=None):
            if p_local is None:
                p_local = p
            return 2*eta(u)*ufl.sym(grad_u) - p_local*ufl.Identity(
                mesh.geometry.dim)

        # Formulate weak BCs
        facet_n = ufl.FacetNormal(mesh)
        gN = F_v(u_soln, ufl.grad(u_soln), p_soln)*facet_n
        bcs = [dolfin_dg.DGDirichletBC(dsD, u_soln),
               dolfin_dg.DGNeumannBC(dsN, gN)]
        f = -ufl.div(F_v(u_soln, ufl.grad(u_soln), p_soln))

        # Residual, Jacobian and preconditioner FE formulations
        stokes = dolfin_dg.operators.StokesOperator(None, None, bcs, None)
        F = stokes.generate_fem_formulation(u, v, p, q, eta)
        F -= ufl.inner(f, v) * ufl.dx
        if matrixtype.is_block_type():
            F = dolfin_dg.block.extract_rows(F, [v, q])

        J = dolfin_dg.derivative_block(F, U)

        P = None
        if matrixtype is dolfin_dg.dolfinx.MatrixType.nest:
            P = [[J[0][0], J[0][1]],
                 [J[1][0], (2 * eta(u))**-1 * dp * q * ufl.dx]]

        # Setup the nonlinear problem and its SNES solver. A direct solver is
        # used for the monolithic and block matrices, and a fieldsplit
        # preconditioned Krylov solver for the nest matrix.
        if matrixtype is dolfin_dg.dolfinx.MatrixType.nest:
            petsc_options = {
                "snes_monitor": None,
                "ksp_type": "fgmres",
                "ksp_rtol": 1e-12,
                "pc_type": "fieldsplit",
                "pc_fieldsplit_type": "additive"}
        else:
            petsc_options = {
                "snes_monitor": None,
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps"}

        problem = dolfinx.fem.petsc.NonlinearProblem(
            F, U, J=J, P=P, kind=petsc_kind[matrixtype],
            petsc_options_prefix=f"stokes_{matrixtype.name}_",
            petsc_options=petsc_options)
        snes = problem.solver

        if matrixtype is dolfin_dg.dolfinx.MatrixType.nest:
            ksp_u, ksp_p = snes.getKSP().getPC().getFieldSplitSubKSP()
            ksp_u.setType("preonly")
            ksp_u.getPC().setType("hypre")
            ksp_p.setType("preonly")
            ksp_p.getPC().setType("hypre")

        # Solve and check convergence
        problem.solve()
        snes_converged = snes.getConvergedReason()
        ksp_converged = snes.getKSP().getConvergedReason()
        if snes_converged < 1 or ksp_converged < 1:
            info(f"SNES converged reason: {snes_converged}")
            info(f"KSP converged reason: {ksp_converged}")

        # Compute error
        l2error_u = comm.allreduce(
            dolfinx.fem.assemble_scalar(
                dolfinx.fem.form((u - u_soln) ** 2 * ufl.dx)),
            op=MPI.SUM) ** 0.5
        l2error_p = comm.allreduce(
            dolfinx.fem.assemble_scalar(
                dolfinx.fem.form((p - p_soln) ** 2 * ufl.dx)),
            op=MPI.SUM) ** 0.5

        hs.append(hmin)
        l2errors_u.append(l2error_u)
        l2errors_p.append(l2error_p)

    # Compute convergence rates
    l2errors_u = np.array(l2errors_u)
    l2errors_p = np.array(l2errors_p)
    hs = np.array(hs)

    hrates = np.log(hs[:-1] / hs[1:])
    rates_u = np.log(l2errors_u[:-1] / l2errors_u[1:]) / hrates
    rates_p = np.log(l2errors_p[:-1] / l2errors_p[1:]) / hrates
    info(f"{matrixtype} u error l2: {l2errors_u}")
    info(f"{matrixtype} rates u: {rates_u}")
    info(f"{matrixtype} p error l2: {l2errors_p}")
    info(f"{matrixtype} rates p: {rates_p}")
