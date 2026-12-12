# Run in parallel with zero MPI boilerplate:
#   PYTHONPATH=src OMP_NUM_THREADS=1 mpirun -n 4 python mwe.py
import numpy as np
from mpi4py import MPI
from dolfinx import mesh
from preprocessing.config import MaterialConfig
from materials.vumat_material import VUMATMaterialModel
from solvers.explicit_driver import ExplicitDynamicsSolver

comm = MPI.COMM_WORLD
domain = mesh.create_box(
    comm, [[0.0, 0.0, 0.0], [1e-2, 1e-2, 5e-2]], [4, 4, 10],
    cell_type=mesh.CellType.hexahedron,
)

# 1. Bind any compiled Abaqus-compatible VUMAT shared library directly
mat = MaterialConfig(rho=8960.0, E=124.0e9, nu=0.34)
model = VUMATMaterialModel(
    material=mat,
    lib_path="src/materials/libvumat_jc.so",
    props=[124e9, 0.34, 90e6, 292e6, 0.31, 0.025, 1.0,       # np.array([E, nu, A, B, n, C, epsdot0,\
           1.09, 293.0, 1356.0, mat.rho*383.0, 0.9],         # m, T_ref, T_melt, material.rho * cp, chi]
    nstatev = 3,
    ndim=3,
)

# 2. Configure 3D finite-strain explicit solver (F-bar + bulk viscosity)
sim = ExplicitDynamicsSolver(
    domain=domain, material=mat, constitutive_model=model,
    nlgeom=True, f_bar=True, bulk_viscosity=True,   # b1=0.06, b2=1.2 by default
    dirichlet_bcs=[(2, lambda x: np.abs(x[:, 2]) < 1e-9)],
    v0=lambda x: np.column_stack([np.zeros(len(x)), np.zeros(len(x)),
                                  np.full(len(x), -150.0)]),
)

# 3. Run explicit time integration (adaptive CFL; pass dt=... for fixed step)
u, history = sim.run(t_end=40.0e-6, cfl=0.1)
if comm.rank == 0:
    h = history[-1]
    print(f"t={h['t']*1e6:.1f} us | KE={h['KE']:.2f} J | "
          f"IE={h['IE']:.2f} J | PD={h['PD']:.2f} J | err={h['err']:.2e}")