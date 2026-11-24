"""
Gate 1c benchmark: 1-to-1 verification of FEniCSx-VUMAT against Abaqus/Explicit
for 60% uniaxial plane-strain compression under both NLGEOM=ON and NLGEOM=OFF.

Usage:
    1. Run now to generate FEniCSx reference CSVs and Abaqus .inp decks:
           python benchmarks/gate1c_abaqus_benchmark.py --generate
    2. Run later in Abaqus/Explicit:
           abaqus job=gate1c_nlgeom_on  user=src/materials/vumat_profiled_latest.f double=both
           abaqus job=gate1c_nlgeom_off user=src/materials/vumat_profiled_latest.f double=both
    3. Export Abaqus history (t, ux, s11, s22, s33, rf1) to CSV and compare:
           python benchmarks/gate1c_abaqus_benchmark.py --compare \
               --fenics output/gate1c/fenics_nlgeom_on.csv \
               --abaqus output/gate1c/abaqus_nlgeom_on.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh

import sys
from pathlib import Path

# ensure repo root and src are on python path
_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.preprocessing.config import MaterialConfig
from src.preprocessing.constants import PROXIMALEND
from src.preprocessing.fem_fields import FieldBuilder
from src.materials.df_small_strain import SmallStrainDFModel
from src.solvers.explicit_forces import ExplicitForceAssembler


def make_benchmark_material() -> MaterialConfig:
    # aluminum-foam constitutive parameters for deshpande-fleck / peric model (deshpande & fleck 2000, peric 1993)
    E = 1.0e9
    nu = 0.25
    return MaterialConfig(
        rho=500.0,
        E=E,
        nu=nu,
        sigma_pl=10.0e6,
        alpha_df=2.12,
        hardening_params={},
        elas_mod=E,
        elas_pr=nu,
        plas_pr=0.0,
        alfa=2.12,
        beta=1.0,
        rate_mu=1.0e-4,
        rate_eta=1.0,
        var_a=3.444e6,
        var_b=0.511e6,
        var_d=0.05,
        var_e=20,
        var_p=1.5,
        c1=0.0,
        c2=0.0,
        c3=0.0,
        c4=0.0,
        c0=10.0e6,
    )


def run_fenics_uniaxial_compression(
    finite_strain: bool,
    out_csv: Path,
    target_disp: float = -0.6,
    total_time: float = 2.0e-4,
    n_steps: int = 2000,
) -> tuple[SmallStrainDFModel, MaterialConfig]:
    # single 1m x 1m q1 plane-strain quadrilateral element
    domain = mesh.create_unit_square(
        MPI.COMM_WORLD,
        1,
        1,
        cell_type=mesh.CellType.quadrilateral,
    )

    fdim = domain.topology.dim - 1
    left_facets = mesh.locate_entities_boundary(
        domain, fdim, lambda x: np.isclose(x[0], 0.0)
    )
    facet_tags = mesh.meshtags(
        domain,
        fdim,
        left_facets,
        np.full(len(left_facets), PROXIMALEND, dtype=np.int32),
    )

    material = make_benchmark_material()
    fields = FieldBuilder(domain, element_degree=1, finite_strain=finite_strain)
    fields.build()

    material_model = SmallStrainDFModel(material)
    assembler = ExplicitForceAssembler(
        domain=domain,
        facet_tags=facet_tags,
        fields=fields,
        material_model=material_model,
        material=material,
    )

    u = fem.Function(fields.V, name="u")
    assembler.build_cached_forms(u)

    num_cells = domain.topology.index_map(domain.topology.dim).size_local
    n_qp = 4
    state = {
        "stress": np.zeros((num_cells, n_qp, 6), dtype=np.float64),
        "statev": np.zeros((num_cells, n_qp, material_model.nstatev), dtype=np.float64),
        "enerintern": np.zeros((num_cells, n_qp), dtype=np.float64),
        "enerinelas": np.zeros((num_cells, n_qp), dtype=np.float64),
        "density": np.full((num_cells, n_qp), material.rho, dtype=np.float64),
    }

    coords = fields.V.tabulate_dof_coordinates()
    right_nodes = np.isclose(coords[:, 0], 1.0)
    dt = total_time / n_steps

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "ux", "s11", "s22", "s33", "rf1", "enerintern", "enerinelas"])

        u_prev = np.zeros_like(u.x.array)
        for step in range(1, n_steps + 1):
            t_np1 = step * dt
            ux_val = target_disp * (step / n_steps)

            # prescribe homogeneous uniaxial plane-strain ramp u_x = ux_val * X, u_y = 0
            u.interpolate(lambda x: np.vstack((ux_val * x[0], np.zeros_like(x[1]))))
            assembler.du.x.array[:] = u.x.array - u_prev
            u_prev[:] = u.x.array

            # update co-rotational stress via vumat and assemble pk1 or small-strain internal force (holzapfel 2000 ch 3)
            assembler.update_stress_with_vumat(
                dt=dt,
                constitutive_state=state,
                steptime=(step - 1) * dt,
                totaltime=(step - 1) * dt,
            )
            f_int = assembler.assemble_internal_force()
            f_arr = f_int.array.reshape(-1, 2)

            s11 = float(np.mean(state["stress"][:, :, 0]))
            s22 = float(np.mean(state["stress"][:, :, 1]))
            s33 = float(np.mean(state["stress"][:, :, 2]))
            rf1 = float(np.sum(f_arr[right_nodes, 0]))
            e_int = float(np.mean(state["enerintern"]))
            e_inel = float(np.mean(state["enerinelas"]))

            if step % 10 == 0 or step == n_steps:
                writer.writerow([t_np1, ux_val, s11, s22, s33, rf1, e_int, e_inel])

    return material_model, material


def write_abaqus_inp(
    inp_path: Path,
    nlgeom: bool,
    material_model: SmallStrainDFModel,
    material: MaterialConfig,
    target_disp: float = -0.6,
    total_time: float = 2.0e-4,
) -> None:
    # extract props vector dynamically if exposed by material_model
    props = getattr(material_model, "props", None)
    if props is None:
        props_lines = "** TODO: paste PROPS array from df_small_strain.py (8 values per line)"
        nprops = 0
    else:
        props_arr = np.asarray(props, dtype=np.float64).ravel()
        nprops = len(props_arr)
        chunks = [props_arr[i : i + 8] for i in range(0, nprops, 8)]
        props_lines = "\n".join(", ".join(f"{v:.10e}" for v in c) for c in chunks)

    nlgeom_flag = "YES" if nlgeom else "NO"
    inp_text = f"""*HEADING
Gate 1c single-element uniaxial plane-strain compression (NLGEOM={nlgeom_flag})
*NODE
1, 0.0, 0.0
2, 1.0, 0.0
3, 1.0, 1.0
4, 0.0, 1.0
*ELEMENT, TYPE=CPE4R, ELSET=EALL
1, 1, 2, 3, 4
*NSET, NSET=LEFT
1, 4
*NSET, NSET=RIGHT
2, 3
*NSET, NSET=ALLN
1, 2, 3, 4
*SOLID SECTION, ELSET=EALL, MATERIAL=AL_FOAM
1.0,
*MATERIAL, NAME=AL_FOAM
*DENSITY
{material.rho:.10e},
*DEPVAR
{material_model.nstatev},
*USER MATERIAL, CONSTANTS={nprops}
{props_lines}
*AMPLITUDE, NAME=RAMP
0.0, 0.0, {total_time:.10e}, 1.0
*STEP, NLGEOM={nlgeom_flag}
*DYNAMIC, EXPLICIT
, {total_time:.10e}
*BOUNDARY
LEFT, 1, 1, 0.0
ALLN, 2, 2, 0.0
*BOUNDARY, AMPLITUDE=RAMP
RIGHT, 1, 1, {target_disp:.10e}
*OUTPUT, HISTORY, NUMBER INTERVAL=200
*ELEMENT OUTPUT, ELSET=EALL
S11, S22, S33, SENER, PENER
*NODE OUTPUT, NSET=RIGHT
U1, RF1
*END STEP
"""
    inp_path.parent.mkdir(parents=True, exist_ok=True)
    inp_path.write_text(inp_text)


def compare_csvs(fenics_csv: Path, abaqus_csv: Path) -> None:
    # load and interpolate abaqus history onto fenics time grid for quantitative error metrics
    f_data = np.genfromtxt(fenics_csv, delimiter=",", names=True)
    a_data = np.genfromtxt(abaqus_csv, delimiter=",", names=True)

    print(f"Comparing {fenics_csv.name} vs {abaqus_csv.name}")
    for col in ("s11", "s22", "s33", "rf1"):
        a_interp = np.interp(f_data["t"], a_data["t"], a_data[col])
        diff = f_data[col] - a_interp
        l2_rel = np.linalg.norm(diff) / max(np.linalg.norm(a_interp), 1.0e-12)
        linf_rel = np.max(np.abs(diff)) / max(np.max(np.abs(a_interp)), 1.0e-12)
        print(f"  {col:>4s} | rel L2 = {l2_rel:.3e} | rel Linf = {linf_rel:.3e}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--fenics", type=Path)
    parser.add_argument("--abaqus", type=Path)
    parser.add_argument("--outdir", type=Path, default=Path("output/gate1c"))
    args = parser.parse_args()

    if args.generate:
        for nlgeom, tag in ((True, "nlgeom_on"), (False, "nlgeom_off")):
            csv_path = args.outdir / f"fenics_{tag}.csv"
            inp_path = args.outdir / f"gate1c_{tag}.inp"
            model, mat = run_fenics_uniaxial_compression(finite_strain=nlgeom, out_csv=csv_path)
            write_abaqus_inp(inp_path, nlgeom=nlgeom, material_model=model, material=mat)
            print(f"Generated {csv_path} and {inp_path}")

    if args.compare:
        if not args.fenics or not args.abaqus:
            raise ValueError("Provide both --fenics and --abaqus CSV paths.")
        compare_csvs(args.fenics, args.abaqus)


if __name__ == "__main__":
    main()