import numpy as np
from mpi4py import MPI

import dolfinx
import dolfinx.fem.petsc
import ufl


class ConvergenceTest:

    def __init__(self, meshes, element, TOL=0.1):
        self.meshes = meshes
        self.TOL = TOL
        self.element = element

    def u_soln(self, V):
        pass

    def generate_form(self, mesh, V, u, v):
        pass

    def run_test(self):
        n_runs = len(self.meshes)
        error0 = np.zeros(n_runs)
        hsizes = np.zeros(n_runs)

        run_count = 0
        for mesh in self.meshes:
            V = dolfinx.fem.functionspace(mesh, self.element)
            u, v = dolfinx.fem.Function(V), ufl.TestFunction(V)
            gD = self.u_soln(V)
            F = self.generate_form(mesh, V, u, v)

            du = ufl.TrialFunction(V)
            J = ufl.derivative(F, u, du)

            problem = dolfinx.fem.petsc.NonlinearProblem(
                F, u, J=J, petsc_options_prefix="dolfin_dg_test_",
                petsc_options={
                    "snes_rtol": 1e-14,
                    "snes_atol": 1e-14,
                    "ksp_type": "preonly",
                    "pc_type": "lu",
                    "pc_factor_mat_solver_type": "mumps"})
            problem.solve()

            error0[run_count] = self.compute_error_norm0(gD, u)

            h_measure = mesh.h(
                mesh.topology.dim,
                np.arange(mesh.topology.index_map(mesh.topology.dim).size_local,
                          dtype=np.int32))
            hmax = mesh.comm.allreduce(h_measure.max(), op=MPI.MAX)
            hsizes[run_count] = hmax
            run_count += 1

        rate0 = np.log(error0[0:-1]/error0[1:])/np.log(hsizes[0:-1]/hsizes[1:])

        self.check_norm0_rates(rate0)

    def compute_error_norm0(self, u_soln, u):
        mesh = u.function_space.mesh
        l2error_u = mesh.comm.allreduce(
            dolfinx.fem.assemble_scalar(
                dolfinx.fem.form((u - u_soln) ** 2 * ufl.dx)),
            op=MPI.SUM) ** 0.5
        return l2error_u

    def check_norm0_rates(self, rate0):
        expected_rate = float(self.element.degree + 1)
        assert rate0[0] > expected_rate - self.TOL