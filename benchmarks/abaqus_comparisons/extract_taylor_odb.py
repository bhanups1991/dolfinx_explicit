"""
Extract L(t), R_foot(t), KE, IE, PD, and energy_rel_err from Abaqus .odb file
for Taylor Anvil (adiabatic C3D8 + BV).
Run via: abaqus python benchmarks/abaqus_comparisons/extract_taylor_odb.py
"""

import argparse
import csv
import math
import os
from pathlib import Path
from odbAccess import openOdb

_ROOT = Path(__file__).resolve().parents[2]


def _interp_hist(t_val, t_hist, arr):
    for i in range(len(t_hist) - 1):
        if t_hist[i] <= t_val <= t_hist[i + 1]:
            dt_seg = max(t_hist[i + 1] - t_hist[i], 1e-30)
            w = (t_val - t_hist[i]) / dt_seg
            return arr[i] + w * (arr[i + 1] - arr[i])
    return arr[-1] if arr else 0.0


def _get_node_set(asm, inst, set_name):
    if "PART-1-1" in asm.instances and set_name in asm.instances["PART-1-1"].nodeSets:
        return asm.instances["PART-1-1"].nodeSets[set_name]
    if set_name in inst.nodeSets:
        return inst.nodeSets[set_name]
    for candidate_inst in asm.instances.values():
        if set_name in candidate_inst.nodeSets:
            return candidate_inst.nodeSets[set_name]
    return asm.nodeSets[set_name]


def _get_energy_history(step, asm, name):
    # Check standard assembly history region keys across Abaqus versions/models
    for key in ("Assembly ASSEMBLY", "ASSEMBLY"):
        if key in step.historyRegions and name in step.historyRegions[key].historyOutputs:
            return step.historyRegions[key].historyOutputs[name].data

    # Fallback: match any history region whose name starts with Assembly
    for hreg_name, hreg in step.historyRegions.items():
        if hreg_name.startswith("Assembly") and name in hreg.historyOutputs:
            return hreg.historyOutputs[name].data

    # Fallback: sum across all history regions containing the requested energy output
    summed = {}
    for hreg in step.historyRegions.values():
        if name in hreg.historyOutputs:
            for t_val, val in hreg.historyOutputs[name].data:
                summed[t_val] = summed.get(t_val, 0.0) + float(val)
    if summed:
        return sorted(summed.items(), key=lambda x: x[0])

    # Final fallback: compute global KE/IE directly from nodal velocity and element energy if history omitted
    if name in ("ALLKE", "ALLIE"):
        inst = asm.instances["PART-1-1"] if "PART-1-1" in asm.instances else list(asm.instances.values())[0]
        rho = 8960.0
        vol_per_elem = (
            (3.8e-3 ** 2) * (math.pi / 4.0) * 25.4e-3 / max(len(inst.elements), 1)
        )
        m_elem = rho * vol_per_elem
        out = []
        for frame in step.frames:
            t_val = frame.frameValue
            if name == "ALLKE" and "V" in frame.fieldOutputs:
                v_vals = frame.fieldOutputs["V"].values
                ke_tot = 0.0
                for v in v_vals:
                    v2 = float(v.data[0] ** 2 + v.data[1] ** 2 + v.data[2] ** 2)
                    ke_tot += 0.5 * (m_elem / 8.0) * v2
                out.append((t_val, ke_tot))
            elif name == "ALLIE" and "ELSE" in frame.fieldOutputs:
                ie_tot = sum(float(ev.data) for ev in frame.fieldOutputs["ELSE"].values)
                out.append((t_val, ie_tot))
        if out:
            return out

    raise KeyError(
        f"Energy output '{name}' not found in step historyRegions ({list(step.historyRegions.keys())})."
    )


def extract_odb(odb_path, csv_path):
    odb = openOdb(str(odb_path), readOnly=True)
    step = odb.steps["IMPACT"]
    asm = odb.rootAssembly

    inst = asm.instances["PART-1-1"] if "PART-1-1" in asm.instances else list(asm.instances.values())[0]
    top_set = _get_node_set(asm, inst, "TOP_NODES")
    anvil_set = _get_node_set(asm, inst, "ANVIL")

    ke_data = _get_energy_history(step, asm, "ALLKE")
    ie_data = _get_energy_history(step, asm, "ALLIE")
    try:
        pd_data = _get_energy_history(step, asm, "ALLPD")
    except KeyError:
        pd_data = [(p[0], 0.0) for p in ie_data]

    t_hist = [p[0] for p in ke_data]
    ke_hist = [p[1] for p in ke_data]
    ie_hist = [p[1] for p in ie_data]
    pd_hist = [p[1] for p in pd_data]
    ke0 = ke_hist[0] if (ke_hist and ke_hist[0] > 0.0) else 1.0

    ref_xyz = {n.label: n.coordinates for n in inst.nodes}

    rows = []
    for frame in step.frames:
        t = frame.frameValue
        u_field = frame.fieldOutputs["U"]

        u_top = u_field.getSubset(region=top_set).values
        L_cur = max(ref_xyz[v.nodeLabel][2] + v.data[2] for v in u_top)

        u_anv = u_field.getSubset(region=anvil_set).values
        R_cur = max(
            math.hypot(ref_xyz[v.nodeLabel][0] + v.data[0], ref_xyz[v.nodeLabel][1] + v.data[1])
            for v in u_anv
        )

        ke = _interp_hist(t, t_hist, ke_hist)
        ie = _interp_hist(t, t_hist, ie_hist)
        pd = _interp_hist(t, t_hist, pd_hist)
        rel_err = abs((ke + ie) - ke0) / ke0
        rows.append([t, L_cur, R_cur, ke, ie, pd, rel_err])

    odb.close()
    os.makedirs(str(Path(csv_path).parent), exist_ok=True)
    with open(csv_path, "w") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "L_m", "R_foot_m", "KE_J", "IE_J", "PD_J", "energy_rel_err"])
        w.writerows(rows)
    print("Exported:", csv_path)


def main():
    parser = argparse.ArgumentParser(description="Extract Taylor anvil ODB history to CSV.")
    parser.add_argument(
        "--odb",
        type=Path,
        default=_ROOT / "output/abaqus_comparisons/abaqus_runs/taylor_adiab_c3d8_bv/taylor_adiab_c3d8_bv.odb",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=_ROOT / "output/abaqus_comparisons/abaqus_taylor_adiab_c3d8_bv_history.csv",
    )
    args, _ = parser.parse_known_args()

    if not args.odb.exists():
        raise FileNotFoundError(f"ODB not found: {args.odb}")
    extract_odb(args.odb, args.out_csv)


if __name__ == "__main__":
    main()