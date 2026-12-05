ALGORITHM: ExplicitDynamicsSolver (DOLFINx + VUMAT)

DEFINE exception SolverInstabilityError (runtime instability or non-finite state)

FUNCTION deformed_cell_centroid(domain, cell_idx, u_vec):
    TRY:
        gdofs <- geometry DOF indices of cell_idx
        IF gdofs is empty:
            RETURN "(n/a)"
        coords <- reference coordinates of gdofs (dimension gdim)
        IF u_vec is provided AND u_vec covers gdofs:
            u_2d <- reshape u_vec to (-1, gdim)
            coords <- coords + u_2d[gdofs, :gdim]
        centroid <- mean of coords along axis 0
        RETURN formatted string "(c_0, c_1, ...)"
    EXCEPT:
        RETURN "(n/a)"

FUNCTION run_preflight_checks(domain, material, material_model, f_bar, bulk_viscosity,
                             nlgeom, dt_init, dt_crit_est, lumped_mass, comm):
    warnings <- empty list
    errors <- empty list

    # Validate continuum material parameters
    IF material.rho is set AND (not finite OR rho <= 0):
        APPEND error to errors
    IF material.E is set AND (not finite OR E <= 0):
        APPEND error to errors
    IF material.nu is set AND (not finite OR |nu| >= 0.5):
        APPEND error to errors

    # Validate VUMAT properties and state variable count
    IF material_model is set:
        IF props is set AND any entry is not finite:
            APPEND error to errors
        IF nstatev is set AND nstatev < 0:
            APPEND error to errors

    # Check lumped mass positivity across all MPI ranks
    IF lumped_mass is set:
        local_min_m <- min(lumped_mass) or +inf
        global_min_m <- ALLREDUCE_MIN(local_min_m, comm)
        IF not finite OR global_min_m <= 0:
            APPEND error to errors

    # Check mesh/formulation stability & locking caveats
    cell_name <- topology cell name of domain (or "")
    IF f_bar AND cell_name == "tetrahedron":
        APPEND warning about Tet4 F-bar over-constraint to warnings
    IF material.nu is set AND finite AND nu >= 0.45 AND (not f_bar OR not bulk_viscosity):
        APPEND warning about near-incompressibility to warnings
    IF not nlgeom:
        APPEND warning about large strains/rotations with nlgeom=False to warnings
    IF dt_init is set AND dt_crit_est is set AND finite AND dt_crit_est > 0:
        ratio <- dt_init / dt_crit_est
        IF ratio > 1.0:
            APPEND warning that dt_init exceeds critical wave time step to warnings

    # Synchronize across MPI ranks and report from rank 0
    any_error <- ALLREDUCE_LOR(1 if errors non-empty else 0, comm)
    IF comm.rank == 0:
        PRINT each w in warnings
    IF any_error:
        err_msg <- BROADCAST(errors[0] if comm.rank == 0 else "", root=0, comm)
        IF comm.rank == 0:
            RAISE ValueError(err_msg)
        BARRIER(comm)

FUNCTION check_runtime_instability(step, t, ke, ie, ext_work, drift_limit, lambda_min,
                                   lambda_min_warn_threshold, stress_arr, domain,
                                   u_vec, offending_cell_local, comm):
    ke_ok <- (ke is None) OR is_finite(ke)
    ie_ok <- (ie is None) OR is_finite(ie)
    work_ok <- is_finite(ext_work)
    stress_ok <- (stress_arr is None) OR (size(stress_arr) == 0) OR all_finite(stress_arr)

    local_nonfinite <- 1 if not (ke_ok AND ie_ok AND work_ok AND stress_ok) else 0
    global_nonfinite <- ALLREDUCE_LOR(local_nonfinite, comm)

    local_blowup <- 0
    rel_drift <- 0.0
    IF ke is not None AND ie is not None:
        total_e <- ke + ie
        denom <- max(|ke + ie - ext_work|, |ke|, |ie|, 1.0)
        rel_drift <- |total_e - ext_work| / denom
        IF is_finite(rel_drift) AND rel_drift > drift_limit AND denom > 1.0:
            local_blowup <- 1
    global_blowup <- ALLREDUCE_LOR(local_blowup, comm)

    IF global_nonfinite OR global_blowup:
        has_loc <- 1 if ((local_nonfinite OR local_blowup) AND domain is not None AND offending_cell_local >= 0) else 0
        origin <- ALLREDUCE_MIN(comm.rank if has_loc else comm.size, comm)
        loc_str <- ""
        IF origin < comm.size:
            raw_loc <- ("rank=" + origin + ", cell=" + offending_cell_local +
                        ", x=" + deformed_cell_centroid(domain, offending_cell_local, u_vec)) if comm.rank == origin else ""
            loc_str <- BROADCAST(raw_loc, root=origin, comm)
        reason <- "Non-finite (NaN/Inf) state/energy" if global_nonfinite else "Runaway energy drift"
        IF comm.rank == 0:
            RAISE SolverInstabilityError(reason + step + t + ke + ie + loc_str + suggestion)
        BARRIER(comm)

    IF lambda_min is not None AND is_finite(lambda_min):
        global_lam_min <- ALLREDUCE_MIN(lambda_min, comm)
        IF global_lam_min < lambda_min_warn_threshold AND comm.rank == 0:
            loc_str <- (", cell=" + offending_cell_local +
                        ", x=" + deformed_cell_centroid(domain, offending_cell_local, u_vec)) if (domain is not None AND offending_cell_local >= 0) else ""
            PRINT warning for severe local compression at step, t, global_lam_min, and loc_str

CLASS ExplicitDynamicsSolver:
    CONSTRUCTOR(domain, material, constitutive_model, nlgeom, f_bar, bulk_viscosity,
                b1, b2, dirichlet_bcs, v0, facet_tags):
        STORE comm <- domain.comm, domain, material, model <- constitutive_model, nlgeom
        BUILD facet-to-cell connectivity; create empty facet_tags if None
        BUILD FEM function spaces via FieldBuilder(domain, finite_strain=nlgeom)
        CREATE displacement Function u on V
        CREATE ExplicitForceAssembler and build cached internal force forms for u
        EXTRACT rank-local DOFs, lumped mass slice m_own, and local dof coordinates
        ASSEMBLE fixed_dofs from dirichlet_bcs predicates
        INITIALIZE v_init from v0(coords) (or zeros) with fixed_dofs set to 0
        ALLOCATE local quadrature-point state arrays: stress, statev, enerintern, enerinelas, density

    METHOD run(t_end, cfl, dt, sample_every):
        h_loc <- min(assembler.L_e_cells) or +inf
        h_min <- ALLREDUCE_MIN(h_loc, comm)
        c_d <- assembler.c_d (or 1.0)
        dt_wave_crit <- (h_min / c_d) if (is_finite(h_min) AND c_d > 0) else None
        dt_base <- (cfl * h_min / c_d) if (dt is None) else float(dt)

        v_half <- copy(v_init)
        ke0 <- ALLREDUCE_SUM(0.5 * dot(m_own, v_half * v_half), comm)
        t <- 0.0; step <- 0; dt_prev <- dt_base
        history <- empty list
        tol <- 1e-15 * max(1.0, t_end)

        CALL run_preflight_checks(...)

        WHILE t < t_end - tol:
            IF dt is None:
                lam_min <- ALLREDUCE_MIN(assembler.lambda_min_local, comm)
                dt_cur <- min(dt_base * max(lam_min, 0.1), t_end - t)
            ELSE:
                lam_min <- None
                dt_cur <- min(dt_base, t_end - t)

            # Leapfrog position advance and Dirichlet BC enforcement
            u_local[:n_own] <- u_local[:n_own] + dt_cur * v_half
            u_local[fixed_dofs] <- 0.0
            SCATTER_FORWARD(u)

            t <- t + dt_cur
            step <- step + 1

            # Constitutive VUMAT update and global internal force assembly
            CALL assembler.update_stress_with_vumat(dt=dt_cur, constitutive_state=state, steptime=t, totaltime=t)
            ZERO local form of assembler.f_int
            ASSEMBLE vector assembler.internal_form into assembler.f_int
            GHOST_UPDATE(assembler.f_int, ADD_VALUES, REVERSE)

            # Central-difference acceleration and staggered velocity updates
            a <- -assembler.f_int_local[:n_own] / m_own
            a[fixed_dofs] <- 0.0
            v_sync <- v_half + 0.5 * dt_cur * a
            v_half <- v_half + 0.5 * (dt_prev + dt_cur) * a
            v_half[fixed_dofs] <- 0.0
            dt_prev <- dt_cur

            # Periodic energy and dissipation logging
            ke_cur <- None; ie_cur <- None
            IF step == 1 OR (step mod sample_every == 0) OR t >= t_end - tol:
                ke_cur <- ALLREDUCE_SUM(0.5 * dot(m_own, v_sync * v_sync), comm)
                ie_cur, pd, _, _ <- assembler.compute_internal_energy(state)
                err <- |(ke_cur + ie_cur) - ke0| / max(ke0, 1e-12)
                APPEND {"step": step, "t": t, "KE": ke_cur, "IE": ie_cur, "PD": pd, "err": err} to history

            CALL check_runtime_instability(...)

        RETURN u, history