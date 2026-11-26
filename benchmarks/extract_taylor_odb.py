"""
Extract L(t), R_foot(t), KE, IE, PD, and energy_rel_err from Abaqus .odb files.
Run via: abaqus python abaqus/taylor_anvil/extract_taylor_odb.py
"""

import csv
import math
import os
from odbAccess import openOdb


def extract_odb(odb_path, csv_path):
    odb = openOdb(odb_path, readOnly=True)
    step = odb.steps["IMPACT"]
    asm = odb.rootAssembly

    # Reference coordinates for TOP_NODES and ANVIL
    top_set = asm.nodeSets["TOP_NODES"]
    anvil_set = asm.nodeSets["ANVIL"]

    # History energies
    hreg = step.historyRegions["Assembly ASSEMBLY"]
    t_hist = [p[0] for p in hreg.historyOutputs["ALLKE"].data]
    ke_hist = [p[1] for p in hreg.historyOutputs["ALLKE"].data]
    ie_hist = [p[1] for p in hreg.historyOutputs["ALLIE"].data]
    pd_hist = [p[1] for p in hreg.historyOutputs["ALLPD"].data]
    ke0 = ke_hist[0] if ke_hist[0] > 0.0 else 1.0

    def interp_hist(t_val, arr):
        for i in range(len(t_hist) - 1):
            if t_hist[i] <= t_val <= t_hist[i + 1]:
                w = (t_val - t_hist[i]) / max(t_hist[i + 1] - t_hist[i], 1e-30)
                return arr[i] + w * (arr[i + 1] - arr[i])
        return arr[-1]

    # Build node coordinate lookup from first instance
    inst = list(asm.instances.values())[0]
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

        ke = interp_hist(t, ke_hist)
        ie = interp_hist(t, ie_hist)
        pd = interp_hist(t, pd_hist)
        rel_err = abs((ke + ie) - ke0) / ke0
        rows.append([t, L_cur, R_cur, ke, ie, pd, rel_err])

    odb.close()
    with open(csv_path, "w") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "L_m", "R_foot_m", "KE_J", "IE_J", "PD_J", "energy_rel_err"])
        w.writerows(rows)
    print("Exported:", csv_path)


if __name__ == "__main__":
    base = "abaqus/taylor_anvil/inps"
    for name in ["taylor_iso_c3d8", "taylor_adiab_c3d8_bv", "taylor_adiab_c3d8r", "taylor_adiab_c3d8r_bv"]:
        odb_p = os.path.join(base, name + ".odb")
        if os.path.exists(odb_p):
            extract_odb(odb_p, os.path.join(base, name + ".csv"))