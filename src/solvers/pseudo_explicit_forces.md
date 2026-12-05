FUNCTION compute_characteristic_lengths(domain):
    tdim ← topological dimension of domain (2 or 3)
    fdim ← tdim - 1
    n_local_cells ← local cell count on current MPI rank

    IF n_local_cells == 0:
        RETURN empty float64 array, max_aspect_ratio = 1.0

    cell_name ← UFL cell name ("hexahedron", "tetrahedron", "quadrilateral", "triangle", ...)
    EXTRACT reference coordinates x, geometry dofmap, cell-to-facet and facet-to-vertex maps

    ALLOCATE L_e[0 .. n_local_cells - 1] = 0.0
    ALLOCATE ar_est[0 .. n_local_cells - 1] = 1.0

    HELPER _facet_area(facet_idx):
        pts ← coordinates of vertices belonging to facet_idx (clamped to gdim)
        IF gdim == 3:
            IF 4 vertices (quad face):
                RETURN area(tri(pts[0], pts[1], pts[2])) + area(tri(pts[0], pts[2], pts[3]))
            IF 3 vertices (tri face):
                RETURN area(tri(pts[0], pts[1], pts[2]))
        ELSE IF gdim == 2 AND 2 vertices:
            RETURN Euclidean length ||pts[1] - pts[0]||
        RETURN 0.0

    HELPER _cell_volume(cell_idx):
        pts ← coordinates of geometry DOFs of cell_idx (clamped to gdim)
        IF gdim == 3:
            IF cell_name == "hexahedron" AND 8 vertices:
                c ← centroid mean(pts, axis=0)
                v ← 0.0
                FOR each facet f incident to cell_idx:
                    IF f has 4 vertices f_pts:
                        FOR each edge (i, j) around f_pts:
                            v += |dot(c - f_pts[i], cross(f_pts[i] - c, f_pts[j] - c))| / 6.0
                RETURN max(0.5 * v, 1e-30)
            IF cell_name == "tetrahedron" AND 4 vertices:
                RETURN |dot(pts[1] - pts[0], cross(pts[2] - pts[0], pts[3] - pts[0]))| / 6.0
        ELSE IF gdim == 2:
            IF cell_name == "quadrilateral" AND 4 vertices:
                RETURN 0.5*|cross(pts[1]-pts[0], pts[2]-pts[0])| + 0.5*|cross(pts[2]-pts[0], pts[3]-pts[0])|
            IF cell_name == "triangle" AND 3 vertices:
                RETURN 0.5 * |cross(pts[1] - pts[0], pts[2] - pts[0])|
        RETURN 1e-30

    FOR idx = 0 TO n_local_cells - 1:
        meas ← _cell_volume(idx)
        areas ← [ _facet_area(f) for f in incident_facets(idx) ]
        f_max ← max(max(areas), 1e-30)
        f_sum ← max(sum(areas), 1e-30)

        IF tdim == 3 AND cell_name == "hexahedron":
            L_e[idx] ← meas / f_max               # Through-thickness proxy for elongated Hex8
        ELSE IF tdim == 3 AND cell_name == "tetrahedron":
            L_e[idx] ← min(3.0 * meas / f_max, 6.0 * meas / f_sum)   # Altitude & inscribed sphere bound
        ELSE IF tdim == 2 AND cell_name == "quadrilateral":
            L_e[idx] ← meas / f_max
        ELSE IF tdim == 2 AND cell_name == "triangle":
            L_e[idx] ← min(2.0 * meas / f_max, 4.0 * meas / f_sum)
        ELSE:
            L_e[idx] ← meas ** (1.0 / max(tdim, 1))

        span ← max bounding-box extent across cell DOFs
        ar_est[idx] ← max(span / max(L_e[idx], 1e-30), 1.0)

    global_max_ar ← MPI_ALLREDUCE(max(ar_est), op = MPI.MAX) across domain.comm
    RETURN L_e, global_max_ar
END FUNCTION










CLASS ExplicitForceAssembler:

    METHOD __init__(domain, facet_tags, fields, material_model, material,
                  f_bar=False, bulk_viscosity=False, b1=0.06, b2=1.2,
                  stress_rate="green_naghdi"):
        STORE domain, facet_tags, fields, material_model, material
        STORE f_bar, bulk_viscosity, b1, b2

        COMPUTE dilatational wave speed c_d from (E, nu, rho)
        L_e_1d, max_ref_aspect_ratio ← compute_characteristic_lengths(domain)
        self.L_e_cells ← reshape L_e_1d to (n_local_cells, 1)

        NORMALIZE mode ← lowercase(stress_rate)
        IF mode NOT IN {"green_naghdi", "jaumann"}:
            RAISE ValueError(mode)
        self.stress_rate ← mode
        self._jaumann_Q ← None
        self._current_step ← -1
        self._current_t ← 0.0

        IF rank == 0 AND max_ref_aspect_ratio > 4.0:
            LOG info message with max_ref_aspect_ratio and cell type

        INITIALIZE UFL measures dx, ds, dim, _forms_built = False, lambda_min_local = 1.0
    END METHOD


    METHOD build_cached_forms(u):
        IF self._forms_built:
            RETURN

        STORE self.u = u, test function v, increment function du
        IF fields.finite_strain:
            F_ufl ← I + grad(u)
            eps_u ← 0.5 * (F_ufl.T * F_ufl - I)
        ELSE:
            eps_u ← fields.eps(u)
            epsinc_ufl ← fields.eps(du)

        CREATE Lagrange tensor space W_tensor and DG0 tensor space W_sigma_dg
        CREATE quadrature element space W_sigma_q (degree = 2) and fields sigma_q, epsinc_q
        COMPUTE n_qp per cell

        IF NOT fields.finite_strain:
            BUILD epsinc_q_expression
        BUILD eps_q and eps_q_expression

        IF fields.finite_strain:
            BUILD F_q and F_q_expression

        BUILD visualization functions (sigma_dg, eps_dg, sigma_projection, eps_projection, epsinc_projection)
          and their interpolation expressions

        ASSEMBLE reusable internal force form f_int using inner(sigma_q, grad(v)) * dx_quad
          (or inner(sigma_q, eps(v)) * dx_quad in small strain)

        BUILD external boundary traction form external_form on ds(PROXIMALEND)
        PRECOMPUTE f_ext_unit_owned for unit x-traction so runtime scaling avoids re-assembling UFL
        ASSEMBLE time-invariant lumped mass vector m_array from rho * q * dx with reverse ghost update
        PRECOMPUTE _cell_volumes on DG0 space for fast energy integration

        self._forms_built ← True
    END METHOD










METHOD assemble_external_force(traction):
        REQUIRE self._forms_built
        SET self.traction.value ← (traction, 0.0, ...)
        ZERO local buffer of f_ext (including ghosts)
        ASSEMBLE external_form into f_ext
        MPI reverse-scatter ADD_VALUES ghost contributions to f_ext
        RETURN f_ext
    END METHOD


    METHOD get_external_force_owned(traction):
        REQUIRE self._forms_built
        RETURN traction * self.f_ext_unit_owned
    END METHOD


    METHOD assemble_internal_force():
        REQUIRE self._forms_built
        ZERO local buffer of f_int (including ghosts)
        ASSEMBLE internal_form into f_int
        MPI reverse-scatter ADD_VALUES ghost contributions to f_int
        RETURN f_int
    END METHOD


    METHOD assemble_mass_lumped():
        REQUIRE self._forms_built
        RETURN self.m_array
    END METHOD


    METHOD compute_internal_energy(constitutive_state, du_array=None, project_fields=False):
        REQUIRE self._forms_built
        EXTRACT enerintern, enerinelas, density for locally owned cells (n_cells, n_qp)
        VALIDATE array shapes against (n_cells, n_qp)

        ie_local ← dot(_cell_volumes, mean(density * enerintern, axis=1))
        e_inelas_local ← dot(_cell_volumes, mean(density * enerinelas, axis=1))

        ie ← MPI_ALLREDUCE(ie_local, MPI.SUM)
        e_inelas ← MPI_ALLREDUCE(e_inelas_local, MPI.SUM)

        IF project_fields:
            INTERPOLATE eps_q, average to eps_dg[:n_cells], scatter_forward
            IF du_array is provided:
                UPDATE du.x.array
            INTERPOLATE eps_projection and sigma_projection
            RETURN ie, e_inelas, sigma_projection, eps_projection

        RETURN ie, e_inelas, None, None
    END METHOD










METHOD update_stress_with_vumat(dt, constitutive_state, steptime=0.0, totaltime=0.0):
        n_cells ← local cell count; n_total ← n_cells + ghost cell count
        n_comp ← dim * dim; n_qp ← quadrature points per cell
        vumat_kinematics ← empty dict
        active_frame_3x3 ← None

        IF fields.finite_strain:
            INTERPOLATE F_q from F_q_expression
            F_new ← F_q[:n_cells, :, :].copy()

            # Guard 1: Check raw deformation gradient Jacobian before F-bar / decomposition
            det_F_raw ← det(reshape F_new to (-1, dim, dim))
            check_jacobian_validity(det_F_raw, domain, step=_current_step, t=totaltime,
                                    stage="explicit_forces:F_raw", comm=domain.comm)

            F_raw ← F_new
            IF f_bar:
                F_new, J_bar ← apply_f_bar(F_raw, dim=domain.geometry.dim)
                # Guard 2: Check projected Jacobian J_bar for inversion
                check_jacobian_validity(J_bar, domain, step=_current_step, t=totaltime,
                                        stage="explicit_forces:J_bar", comm=domain.comm)

            IF "defgrad" NOT IN constitutive_state:
                constitutive_state["defgrad"] ← identity tensor broadcast to (n_cells, n_qp, n_comp)
            F_old ← constitutive_state["defgrad"]

            _, U_old, J_old ← polar_decomposition(F_old, dim)
            R_new, U_new, J_new ← polar_decomposition(F_new, dim)

            J_mid ← 0.5 * (J_old + J_new)
            density_current ← material.rho / J_mid
            self.lambda_min_local ← min_principal_stretch(U_new, dim)

            # Default corotational strain increment (Green-Naghdi)
            straininc_voigt ← corotational_strain_increment(F_old, F_new, dim)

            # Optional Jaumann objective stress-rate path
            IF self.stress_rate == "jaumann":
                F_old_3 ← embed_3x3(F_old)
                F_new_3 ← embed_3x3(F_new)
                dL_3 ← (F_new_3 - F_old_3) @ inv(F_old_3)
                dD_3 ← 0.5 * (dL_3 + transpose(dL_3))
                dW_3 ← 0.5 * (dL_3 - transpose(dL_3))

                IF self._jaumann_Q is None OR shape != (n_cells, n_qp, 3, 3):
                    self._jaumann_Q ← identity 3x3 broadcast to (n_cells, n_qp, 3, 3)

                Q_prev ← self._jaumann_Q.copy()
                _, self._jaumann_Q ← jaumann_step_rotation(dW_3, Q_prev)
                Q_mid ← 0.5 * (Q_prev + self._jaumann_Q)

                d_eps_hat_3, active_frame_3x3 ← corotate_strain_and_stress(
                    "jaumann", dD_3, dt=1.0, Q_curr=self._jaumann_Q, Q_mid=Q_mid
                )
                straininc_voigt ← sym3x3_to_voigt(d_eps_hat_3).reshape(-1, 6)

            PACK defgradold, defgradnew, stretchold, stretchnew into vumat_kinematics

        ELSE (small-strain mode):
            INTERPOLATE epsinc_q from epsinc_q_expression
            MAP epsinc[:n_cells] to 6-component Voigt array [xx, yy, zz, xy, yz, zx]

        VALIDATE shapes of stress, statev, enerintern, enerinelas, density
        FLATTEN state arrays and call material_model.stress_and_state_update(...)
        COMMIT updated stressnew_voigt, statenew, enerinternnew, enerinelasnew in-place

        sigma_q ← sigma_q[:n_cells, :, :]
        sigma_dg ← sigma_dg[:n_cells, :]

        IF fields.finite_strain:
            F_old[:] ← F_new
            stress_for_pk1 ← stressnew_voigt

            IF bulk_viscosity AND dt > 0.0:
                eps_v_dot ← (eps_xx_inc + eps_yy_inc + eps_zz_inc) / dt
                L_e ← self.L_e_cells * (J_new ** (1.0 / dim))
                p_lin ← b1 * rho_qp * c_d * L_e * eps_v_dot
                p_quad ← -(b2 ** 2) * rho_qp * (L_e ** 2) * (min(eps_v_dot, 0.0) ** 2)
                ADD (p_lin + p_quad) to normal Voigt stress components [0, 1, 2]

            F_pullback ← F_raw IF f_bar ELSE F_new
            J_pullback ← J_bar IF f_bar ELSE J_new

            IF self.stress_rate == "jaumann" AND active_frame_3x3 is not None:
                # Push corotated stress to spatial frame via Q, then express in polar R_new basis for PK1
                sigma_spatial_3 ← push_forward_stress(voigt_to_sym3x3(stress_for_pk1), active_frame_3x3)
                sigma_polar_3 ← R_new_3.T @ sigma_spatial_3 @ R_new_3
                stress_for_pk1 ← sym3x3_to_voigt(sigma_polar_3).reshape(-1, 6)

            P_new, sigma_spatial ← corotational_to_pk1(stress_for_pk1, F_pullback, R_new, J_pullback, dim)
            sigma_q[:, :, :] ← P_new
            sigma_dg[:, :] ← mean(sigma_spatial, axis=1)

        ELSE (small-strain mode):
            MAP Voigt stressnew_voigt to tensor components in sigma_q
            sigma_dg[:, :] ← mean(sigma_q, axis=1)

        SCATTER sigma_dg forward across MPI ghosts
    END METHOD

END CLASS





