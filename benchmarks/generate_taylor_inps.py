"""
Generate 1-to-1 Abaqus/Explicit .inp files for the 3D OFHC Copper Taylor Anvil
benchmark (Johnson & Holmquist, 1988) using the exact Gmsh Hex8 O-grid.

Cases generated:
  1. taylor_iso_c3d8.inp       : Isothermal (chi=0), C3D8, no bulk viscosity
  2. taylor_adiab_c3d8_bv.inp  : Adiabatic (chi=0.9), C3D8, with bulk viscosity
  3. taylor_adiab_c3d8r.inp    : Adiabatic (chi=0.9), C3D8R, no bulk viscosity
  4. taylor_adiab_c3d8r_bv.inp : Adiabatic (chi=0.9), C3D8R, with bulk viscosity

NOTE: Verify the *USER MATERIAL PROPS order against src/materials/vumat_jc.f
      (default below: E, nu, A, B, n, C, m, T_ref, T_melt, cp, chi).
"""

from pathlib import Path
import gmsh
import numpy as np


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

    gmsh.model.geo.extrude([(2, s1), (2, s2), (2, s3)], 0.0, 0.0, length, numElements=[n_ax], recombine=True)
    gmsh.model.geo.synchronize()
    gmsh.model.mesh.generate(3)

    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    coords = node_coords.reshape(-1, 3)

    # Gmsh Hex8 (type 5) shares identical local node ordering with Abaqus C3D8/C3D8R
    elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements(3)
    hex_idx = list(elem_types).index(5)
    eids = elem_tags[hex_idx]
    conn = elem_node_tags[hex_idx].reshape(-1, 8)

    gmsh.finalize()
    return node_tags.astype(int), coords, eids.astype(int), conn.astype(int)


def _write_nset(f, name, ids):
    f.write(f"*NSET, NSET={name}\n")
    for i in range(0, len(ids), 16):
        f.write(", ".join(str(x) for x in ids[i:i + 16]) + "\n")


def write_inp(out_path: Path, node_ids, coords, eids, conn, elem_type="C3D8R", chi=0.9, bv=True, v0=190.0, t_end=80.0e-6):
    tol = 1e-9
    xsym = node_ids[np.abs(coords[:, 0]) < tol]
    ysym = node_ids[np.abs(coords[:, 1]) < tol]
    anvil = node_ids[np.abs(coords[:, 2]) < tol]
    free_z = node_ids[coords[:, 2] >= tol]
    top_nodes = node_ids[np.abs(coords[:, 2] - np.max(coords[:, 2])) < tol]

    # OFHC Copper Johnson-Cook PROPS (verify order against vumat_jc.f)
    props = [124.0e9, 0.34, 90.0e6, 292.0e6, 0.31, 0.025, 1.09, 293.0, 1356.0, 383.0, chi]
    bv_lin, bv_quad = (0.06, 1.2) if bv else (0.0, 0.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write("*HEADING\n")
        f.write(f"Taylor Anvil 3D | {elem_type} | chi={chi} | BV={bv}\n")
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
        if elem_type == "C3D8R":
            f.write("*SECTION CONTROLS, NAME=SC1, HOURGLASS=ENHANCED\n")
        f.write("*MATERIAL, NAME=OFHC_CU\n")
        f.write("*DENSITY\n8960.0,\n")
        f.write("*DEPVAR\n4,\n")
        f.write(f"*USER MATERIAL, CONSTANTS={len(props)}\n")
        for i in range(0, len(props), 8):
            f.write(", ".join(f"{p:.6e}" for p in props[i:i + 8]) + "\n")

        f.write("*INITIAL CONDITIONS, TYPE=VELOCITY\n")
        f.write(f"FREE_Z, 3, {-v0:.6f}\n")

        f.write("*STEP, NAME=IMPACT, NLGEOM=YES\n")
        f.write("*DYNAMIC, EXPLICIT\n")
        f.write(f", {t_end:.6e}\n")
        f.write("*BULK VISCOSITY\n")
        f.write(f"{bv_lin}, {bv_quad}\n")
        f.write("*BOUNDARY\n")
        f.write("XSYM, 1, 1, 0.0\n")
        f.write("YSYM, 2, 2, 0.0\n")
        f.write("ANVIL, 3, 3, 0.0\n")
        f.write("*OUTPUT, FIELD, NUMBER INTERVAL=80\n")
        f.write("*NODE OUTPUT\nU,\n")
        f.write("*OUTPUT, HISTORY, NUMBER INTERVAL=200\n")
        f.write("*ENERGY OUTPUT\nALLKE, ALLIE, ALLPD, ALLAE, ETOTAL\n")
        f.write("*END STEP\n")

    print(f"Wrote {out_path}")


if __name__ == "__main__":
    out_dir = Path("abaqus/taylor_anvil/inps")
    node_ids, coords, eids, conn = build_gmsh_ogrid()
    cases = [
        ("taylor_iso_c3d8.inp", "C3D8", 0.0, False),
        ("taylor_adiab_c3d8_bv.inp", "C3D8", 0.9, True),
        ("taylor_adiab_c3d8r.inp", "C3D8R", 0.9, False),
        ("taylor_adiab_c3d8r_bv.inp", "C3D8R", 0.9, True),
    ]
    for fname, etype, chi, bv in cases:
        write_inp(out_dir / fname, node_ids, coords, eids, conn, elem_type=etype, chi=chi, bv=bv)