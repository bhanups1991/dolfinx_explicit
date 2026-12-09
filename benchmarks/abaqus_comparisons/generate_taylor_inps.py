"""
Generate 1-to-1 Abaqus/Explicit .inp files for the 3D OFHC Copper Taylor Anvil
benchmark (Johnson & Holmquist, 1988) using the exact Gmsh Hex8 O-grid.

Cases generated:
  taylor_adiab_c3d8_bv.inp          : Coarse (n_rad=6, n_ax=32, 3,456 cells), adiabatic (m=1.09, chi=0.9), C3D8, BV, t_end=80 us
  taylor_adiab_c3d8_bv_fine20us.inp : Fine   (n_rad=12, n_ax=64, 27,648 cells), adiabatic (m=1.09, chi=0.9), C3D8, BV, t_end=20 us

PROPS layout matches vumat_jc.f & VUMATMaterialModel.from_johnson_cook:
  [E, nu, A, B, n, C, epsdot0, m, T_ref, T_melt, rho*cp, chi]
"""

import argparse
from pathlib import Path
import gmsh
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]


def build_gmsh_ogrid(radius=3.8e-3, length=25.4e-3, n_rad=6, n_ax=32):
    """Build the exact 3-patch Hex8 O-grid and return (node_ids, coords, elem_ids, conn)."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("taylor_quarter")

    a = 0.45 * radius
    c = radius / np.sqrt(2.0)

    p0 = gmsh.model.geo.addPoint(0.0, 0.0, 0.0)
    p1 = gmsh.model.geo.addPoint(a, 0.0, 0.0)
    p2 = gmsh.model.geo.addPoint(a, a, 0.0)
    p3 = gmsh.model.geo.addPoint(0.0, a, 0.0)
    p4 = gmsh.model.geo.addPoint(radius, 0.0, 0.0)
    p5 = gmsh.model.geo.addPoint(c, c, 0.0)
    p6 = gmsh.model.geo.addPoint(0.0, radius, 0.0)

    l01 = gmsh.model.geo.addLine(p0, p1)
    l12 = gmsh.model.geo.addLine(p1, p2)
    l23 = gmsh.model.geo.addLine(p2, p3)
    l30 = gmsh.model.geo.addLine(p3, p0)
    l14 = gmsh.model.geo.addLine(p1, p4)
    l25 = gmsh.model.geo.addLine(p2, p5)
    l36 = gmsh.model.geo.addLine(p3, p6)
    a45 = gmsh.model.geo.addCircleArc(p4, p0, p5)
    a56 = gmsh.model.geo.addCircleArc(p5, p0, p6)

    s1 = gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop([l01, l12, l23, l30])])
    s2 = gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop([l14, a45, -l25, -l12])])
    s3 = gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop([l25, a56, -l36, -l23])])

    n_pts = n_rad + 1
    for line in (l01, l12, l23, l30, l14, l25, l36, a45, a56):
        gmsh.model.geo.mesh.setTransfiniteCurve(line, n_pts)
    for surf in (s1, s2, s3):
        gmsh.model.geo.mesh.setTransfiniteSurface(surf)
        gmsh.model.geo.mesh.setRecombine(2, surf)

    gmsh.model.geo.extrude(
        [(2, s1), (2, s2), (2, s3)],
        0.0,
        0.0,
        length,
        numElements=[n_ax],
        recombine=True,
    )
    gmsh.model.geo.synchronize()
    gmsh.model.mesh.generate(3)

    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    coords = node_coords.reshape(-1, 3)

    elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements(3)
    hex_idx = list(elem_types).index(5)
    eids = elem_tags[hex_idx]
    conn = elem_node_tags[hex_idx].reshape(-1, 8)

    gmsh.finalize()
    return node_tags.astype(int), coords, eids.astype(int), conn.astype(int)


def _write_nset(f, name, ids):
    f.write(f"*NSET, NSET={name}\n")
    for i in range(0, len(ids), 16):
        f.write(", ".join(str(x) for x in ids[i : i + 16]) + "\n")


def _jc_props_ofhc_copper(rho: float, m: float, chi: float) -> list[float]:
    E = 124.0e9
    nu = 0.34
    A = 90.0e6
    B = 292.0e6
    n = 0.31
    C = 0.025
    epsdot0 = 1.0
    T_ref = 293.0
    T_melt = 1356.0
    cp = 383.0
    rho_cp = rho * cp
    return [E, nu, A, B, n, C, epsdot0, m, T_ref, T_melt, rho_cp, chi]


def write_inp(
    out_path: Path,
    node_ids,
    coords,
    eids,
    conn,
    elem_type="C3D8",
    m=1.09,
    chi=0.9,
    bv=True,
    v0=190.0,
    t_end=80.0e-6,
):
    tol = 1e-9
    xsym = node_ids[np.abs(coords[:, 0]) < tol]
    ysym = node_ids[np.abs(coords[:, 1]) < tol]
    anvil = node_ids[np.abs(coords[:, 2]) < tol]
    free_z = node_ids[coords[:, 2] >= tol]
    top_nodes = node_ids[np.abs(coords[:, 2] - np.max(coords[:, 2])) < tol]

    rho = 8960.0
    props = _jc_props_ofhc_copper(rho=rho, m=m, chi=chi)
    nstatev = 3 if m > 0.0 else 2
    bv_lin, bv_quad = (0.06, 1.2) if bv else (0.0, 0.0)
    hist_dt = t_end / 200.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write("*HEADING\n")
        f.write(f"Taylor Anvil 3D | {elem_type} | m={m} | chi={chi} | BV={bv}\n")
        f.write("*NODE\n")
        for nid, (x, y, z) in zip(node_ids, coords):
            f.write(f"{nid}, {x:.12e}, {y:.12e}, {z:.12e}\n")

        f.write(f"*ELEMENT, TYPE={elem_type}, ELSET=ROD\n")
        for eid, row in zip(eids, conn):
            f.write(f"{eid}, " + ", ".join(str(n) for n in row) + "\n")

        _write_nset(f, "XSYM", xsym)
        _write_nset(f, "YSYM", ysym)
        _write_nset(f, "ANVIL", anvil)
        _write_nset(f, "FREE_Z", free_z)
        _write_nset(f, "TOP_NODES", top_nodes)

        f.write("*SOLID SECTION, ELSET=ROD, MATERIAL=OFHC_CU\n")
        f.write("*MATERIAL, NAME=OFHC_CU\n")
        f.write(f"*DENSITY\n{rho:.10e},\n")
        f.write(f"*DEPVAR\n{nstatev},\n")

        f.write(f"*USER MATERIAL, CONSTANTS={len(props)}\n")
        for i in range(0, len(props), 8):
            f.write(", ".join(f"{p:.10e}" for p in props[i : i + 8]) + "\n")

        f.write("*INITIAL CONDITIONS, TYPE=VELOCITY\n")
        f.write(f"FREE_Z, 3, {-v0:.10e}\n")
        f.write("*STEP, NAME=IMPACT, NLGEOM=YES\n")
        f.write("*DYNAMIC, EXPLICIT\n")
        f.write(f", {t_end:.10e}\n")

        f.write("*BULK VISCOSITY\n")
        f.write(f"{bv_lin}, {bv_quad}\n")
        f.write("*BOUNDARY\n")
        f.write("XSYM, 1, 1, 0.0\n")
        f.write("YSYM, 2, 2, 0.0\n")
        f.write("ANVIL, 3, 3, 0.0\n")

        f.write("*OUTPUT, FIELD, NUMBER INTERVAL=80\n")
        f.write("*NODE OUTPUT\nU,\n")
        f.write(f"*OUTPUT, HISTORY, TIME INTERVAL={hist_dt:.10e}\n")
        f.write("*ENERGY OUTPUT\nALLKE, ALLIE, ALLPD, ALLAE, ETOTAL\n")
        f.write("*END STEP\n")

    print(f"Wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Abaqus Taylor anvil input decks (coarse & fine).")
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path(__file__).resolve().parent / "inps",
        help="Target directory for generated .inp files",
    )
    parser.add_argument(
        "--tier",
        choices=("coarse", "fine", "all"),
        default="all",
        help="Which mesh tier deck(s) to generate",
    )
    args = parser.parse_args()

    if args.tier in ("coarse", "all"):
        node_ids, coords, eids, conn = build_gmsh_ogrid(n_rad=6, n_ax=32)
        write_inp(
            args.outdir / "taylor_adiab_c3d8_bv.inp",
            node_ids,
            coords,
            eids,
            conn,
            elem_type="C3D8",
            m=1.09,
            chi=0.9,
            bv=True,
            t_end=80.0e-6,
        )

    if args.tier in ("fine", "all"):
        node_ids_f, coords_f, eids_f, conn_f = build_gmsh_ogrid(n_rad=12, n_ax=64)
        write_inp(
            args.outdir / "taylor_adiab_c3d8_bv_fine20us.inp",
            node_ids_f,
            coords_f,
            eids_f,
            conn_f,
            elem_type="C3D8",
            m=1.09,
            chi=0.9,
            bv=True,
            t_end=20.0e-6,
        )


if __name__ == "__main__":
    main()
