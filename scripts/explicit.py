# ---
# main
# ---
from pathlib import Path
import sys
import numpy as np
from mpi4py import MPI

# Add the project's fixed src directory to Python's import search path.
src_path = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(src_path))

from preprocessing.config import GeometryConfig, MaterialConfig, TimeConfig, LoadConfig, OutputConfig, SolverConfig
from solvers.simulation_explicit import FoamPlaneStrainSimulationExplicit
from postprocessing.plot_distal_end_history import Foam2DPlotter


def main():
    geometry = GeometryConfig(length=25e-3, 
                              height=25e-3, 
                              nx=100,
                              ny=100)
    
    material = MaterialConfig(rho=204,
                              
                            # not used by vumat. kept for backward compatibility with first implemented elastic material model.
                              E=5e6,                    
                              nu=0.3,
                              sigma_pl=0.15,
                              alpha_df=1.58,
                              hardening_params={},
                            
                            # following params required by vumat prop
                              elas_mod = 71.4e6,        
                              elas_pr = 0.18,
                              plas_pr = 0.0,
                              alfa = 2.12,              # computed for nu_p = 0.0 using the equations 5c and 5d in VP model paper
                              beta = 2.12,              # not used in associative, or is same as alfa
                              rate_mu = 0.01,
                              rate_eta = 0.1,

                              var_a = 3.444e6,
                              var_b = 0.511e6,
                              var_d = 0.05,
                              var_e = 20,
                              var_p = 1.5,

                              c1 = 8.668,
                              c2 = -14.21,
                              c3 = 13.3,
                              c4 = -3.453,
                              c0 = 3.602 
                              )

    time_cfg = TimeConfig(t_end=0.2e-3,
                          dt_maximum=3e-7,
                          save_every=1
                         )
    
    load_cfg = LoadConfig(pulse_type="rectangular",
                          p_max=10e6,
                          rise_time=0.01e-3,
                          pulse_duration=0.1e-3,
                          extra_params={})
    
    output_cfg = OutputConfig(output_dir=src_path.parent / "output",
                              save_fields=True,
                              save_csv=True,
                              plot_xt=False
                              )

    solver_cfg = SolverConfig(solvertype="explicit",
                              finite_strain=True)


    sim = FoamPlaneStrainSimulationExplicit(geometry, material, time_cfg, load_cfg, output_cfg, solver_cfg)
    sim.run()
    

    # Post-run plotting and peak extraction (rank 0 only)
    if MPI.COMM_WORLD.rank == 0:
    
        # plot distal end longitudinal stress vs time
        plotter = Foam2DPlotter(
                                    output_cfg.output_dir,
                                    solver_cfg,
                                    length=geometry.length,
                                    elastic_wave_speed=sim.elastic_wave_speed,
                                    sigma_ref=load_cfg.p_max,
                                )

        plotter.plot_distal_stress(show=True, save_png=True)


        
        # Extract the first major distal-end stress peak
        from postprocessing.detect_distal_peak import DistalPeakExtractor

        # Use the same detection start time as detect_distal_peak_after.py
        characteristic_time = geometry.length / sim.elastic_wave_speed
        t_min = 1.2 * characteristic_time

        print(f"\nDistal peak detection start: t/t_c = {t_min/characteristic_time:.2f}")

        # Read the recorder histories
        scalar_data = sim.recorder.scalar_data
        time_history = np.asarray(scalar_data["time"], dtype=float)
        stress_history = np.asarray(scalar_data["sigma_xx_endwall"], dtype=float)

        distal_response = DistalPeakExtractor(sim)

        # Derivative-based detection
        sig_amp = distal_response.extract(t_min=t_min)
        active_event = distal_response.rise_event
        active_time = distal_response.time_1st_peak
        active_stress = distal_response.sigma_xx_peak

        # Legacy local-maximum detection over the same time interval
        mask = time_history >= t_min

        # NOTE that calling extract_legacy method resets all values to None and recalculates using the legacy method
        legacy_response = DistalPeakExtractor(
                                                time=time_history[mask],
                                                sigma_xx=stress_history[mask],
                                                p_max=load_cfg.p_max,
                                            )

        sig_amp_legacy = legacy_response.extract_legacy(
                                                            min_amp=0.0,
                                                            max_amp=10.0,
                                                            prominence_fraction=0.05,
                                                            min_prominence=0.1,
                                                        )

        legacy_time = legacy_response.time_1st_peak
        legacy_stress = legacy_response.sigma_xx_peak
        
        if sig_amp is None:
            print("\nNo qualifying first-major distal stress event was detected.")

        else:
            print("\nDerivative based peak detection:")
            print(f"  Classification:          {active_event.kind}")

            print(f"  First peak time:          {active_time*1e3:.3f} ms")
            print(f"  Distal peak stress:       {active_stress:.3e} Pa")
            print(f"  Stress amplification:    {sig_amp:.3g}")

            if sig_amp_legacy is not None:
                print("\nLocal maximum based detection:")
                print(f"  First peak time:          {legacy_time*1e3:.3f} ms")
                print(f"  Distal peak stress:       {legacy_stress:.3e} Pa")
                print(f"  Stress amplification:    {sig_amp_legacy:.3g}")
            else:
                print("  Legacy method: no local maximum found.")

            if active_event.t_hump is not None:
                print("\nDerivative based hump detection:")
                print(
                    f"  Next local hump (diagnostic):  "
                    f"t={active_event.t_hump*1e3:.3f} ms, "
                    f"amp={active_event.amp_hump:.3g}"
                )
        

if __name__ == "__main__":
    main()
