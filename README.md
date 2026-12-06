# dolfin_dg

![unit tests badge](https://github.com/nate-sime/dolfin_dg/actions/workflows/run_tests.yml/badge.svg
)

`dolfin_dg` provides utility functions for the automatic generation of nonlinear
DG FEM formulations using [UFL](https://github.com/FEniCS/ufl).

`dolfin_dg` derives its name from original development with the legacy DOLFIN
component of the FEniCS project, which is no longer supported. The core
components of `dolfin_dg` now solely depend on UFL.

`dolfin_dg` has been successfully employed with:

* [DOLFINx](https://github.com/FEniCS/dolfinx)
* [Firedrake](https://www.firedrakeproject.org/)
* [dune-fem](https://www.dune-project.org/modules/dune-fem/)

## Specifically, what does it do?

Consider the nonlinear conservation equation

$$
\nabla \cdot \mathcal{L}(u; \nabla u) = f
$$

Here $\mathcal{L}(\cdot; \cdot)$ is a semilinear operator (nonlinear in the first argument and linear in the
second). The semilinear residual weak formulation, subject to appropriate
boundary conditions, reads: find $u \in V$ such that

$$
\mathcal{N}(u; v) = \int_D \mathcal{L}(u; \nabla u) : \nabla v \; \mathrm{d}x - \int_{\partial D} \mathcal{L}(u; \nabla u) \cdot n \cdot v \; \mathrm{d} s - \int_D f \cdot v \; \mathrm{d} x \equiv 0 \quad \forall v \in V.
$$

The DG FEM formulation of the above equation is notoriously verbose to define.
Programming the code to compute the DG FEM approximation $u_h \in V_h$ is a large
task. `dolfin_dg` provides utility functions for the automatic formulation of
the DG FEM discretisation of the weak formulation. These functions work with
UFL to facilitate simple implementation and efficient computation of the DG
approximation of nonlinear FEM problems.


## More details and citing

Paul Houston and Nathan Sime,  
*Automatic symbolic computation for discontinuous Galerkin finite element methods*,  
[SIAM Journal on Scientific Computing, 2018, 40(3), C327–C357](https://doi.org/10.1137/17M1129751)  
([arXiv](https://arxiv.org/abs/1804.02338))


Nathan Sime and Cian R. Wilson,  
*Automatic weak imposition of free slip boundary conditions via Nitsche's method: application to
nonlinear problems in geodynamics*  
([arXiv](https://arxiv.org/abs/2001.10639))


## Dependencies

* Python 3.10 or newer
* [UFL](https://github.com/FEniCS/ufl) 2023.1.0 or newer
* [NumPy](https://numpy.org/)

##### Optional dependencies

* For `dolfin_dg.dolfinx` and the `dolfinx` demos: the core components of the 
  [FEniCSx project](https://fenicsproject.org/). Tested with DOLFINx v0.11.0.
* For `firedrake` support the core components of the [Firedrake
  project](https://www.firedrakeproject.org/)


## Installation

Navigate to the `dolfin_dg` directory and install with

```bash
pip install .
```

UFL and NumPy are installed automatically if missing. Optional extras are
available:

```bash
pip install ".[dolfinx]"  # checks for a compatible DOLFINx, petsc4py and mpi4py
pip install ".[test]"     # pytest, for running the unit tests
pip install ".[docs]"     # Sphinx, for building the documentation
```

DOLFINx itself is best installed beforehand by following the
[FEniCSx installation instructions](https://fenicsproject.org/download/).

## Versioning

The major and minor version of `dolfin_dg` match the DOLFINx release it is
developed and tested against, e.g. `dolfin_dg` 0.11.x supports DOLFINx 0.11.
The patch version is incremented for `dolfin_dg`'s own fixes.

This scheme replaces the earlier independent numbering, so these versions sort
*below* the older `1.0.0` tag. `1.0.0` is the last tagged release from before
legacy DOLFIN support was removed.

## Contributors

* Nate Sime <nsime@carnegiescience.edu>
* Paul Houston <Paul.Houston@nottingham.ac.uk>
* Patrick E. Farrell <patrick.farrell@maths.ox.ac.uk>
* Robert Klöfkorn <robert.klofkorn@math.lu.se>

## License

GNU Lesser General Public License, version 3 only (SPDX: `LGPL-3.0-only`). See
`COPYING.LESSER` for the LGPL v3 text and `COPYING` for the GPL v3 text it
supplements.