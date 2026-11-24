! ============================================================================
! Fortran-C interoperability bridge between Python/ctypes and Abaqus VUMAT.
!
! Call chain and data flow during each explicit time step:
!   1. vumat_update_block()           [src/materials/vumat_wrapper.py]
!        |  Passes raw C pointers to persistent Fortran-contiguous (order="F")
!        |  NumPy buffers, scalar values by reference, and a null-terminated
!        |  ASCII C string for cmname.
!        v
!   2. vumat_pywrap()                 [this module, exported via bind(C)]
!        |  Receives C-ABI arguments, converts cmname(*) -> CHARACTER(len=80),
!        |  and forwards all array addresses directly (zero-copy) to VUMAT.
!        v
!   3. VUMAT()                        [e.g., src/materials/vumat_df.f]
!        |  Integrates constitutive equations across K = 1..NBLOCK (OpenMP)
!        |  and writes updated stress, SDVs, and energies directly into the
!        |  output buffers owned by vumat_wrapper.py.
!        v
!   Returns control to vumat_wrapper.py -> VUMATMaterialModel -> ExplicitForceAssembler.
! ============================================================================
module vumat_pywrap_mod
  use iso_c_binding, only: c_char, c_null_char
  implicit none
  private
  public :: vumat_pywrap

  ! Working precision: 64-bit IEEE double (matches numpy.float64 and
  ! gfortran -fdefault-real-8 -fdefault-double-8 / Abaqus double=both).
  integer, parameter :: wp = kind(1.0d0)

contains

  ! --------------------------------------------------------------------------
  ! C-ABI entry point invoked by Python ctypes (_lib.vumat_pywrap).
  !
  ! Information received from Python (read-only):
  !   - Dimensions & time : nblock, ndir, nshr, nstatev, nfieldv, nprops,
  !                         lanneal, steptime, totaltime, dt, cmname
  !   - Material & state at t_n : coordmp, charlength, props, density,
  !                         straininc, relspininc, tempold, stretchold,
  !                         defgradold, fieldold, stressold, stateold,
  !                         enerinternold, enerinelasold
  !   - Updated kinematics at t_{n+1} : tempnew, stretchnew, defgradnew, fieldnew
  !
  ! Information written by VUMAT and returned in-place to Python:
  !   - Updated constitutive response at t_{n+1} :
  !       stressnew, statenew, enerinternnew, enerinelasnew
  ! --------------------------------------------------------------------------
  subroutine vumat_pywrap( &
       nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal, &
       steptime, totaltime, dt, cmname, coordmp, charlength, &
       props, density, straininc, relspininc, &
       tempold, stretchold, defgradold, fieldold, &
       stressold, stateold, enerinternold, enerinelasold, &
       tempnew, stretchnew, defgradnew, fieldnew, &
       stressnew, statenew, enerinternnew, enerinelasnew) &
       bind(C, name="vumat_pywrap")

    ! Scalar dimensions and time increments (passed by reference from ctypes)
    integer, intent(in) :: nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal
    real(wp), intent(in) :: steptime, totaltime, dt

    ! Null-terminated C string from Python (ctypes.c_char_p)
    character(kind=c_char), intent(in) :: cmname(*)

    ! Material properties and integration-point state at t_n (read by VUMAT)
    real(wp), intent(in) :: coordmp(nblock,*), charlength(nblock)
    real(wp), intent(in) :: props(nprops), density(nblock)
    real(wp), intent(in) :: straininc(nblock, ndir+nshr), relspininc(nblock, nshr)
    real(wp), intent(in) :: tempold(nblock), stretchold(nblock, ndir+nshr)
    real(wp), intent(in) :: defgradold(nblock, ndir+nshr+nshr)
    real(wp), intent(in) :: fieldold(nblock, nfieldv)
    real(wp), intent(in) :: stressold(nblock, ndir+nshr), stateold(nblock, nstatev)
    real(wp), intent(in) :: enerinternold(nblock), enerinelasold(nblock)

    ! Updated kinematics and field variables at t_{n+1} (computed by kinematics.py, read by VUMAT)
    real(wp), intent(in) :: tempnew(nblock), stretchnew(nblock, ndir+nshr)
    real(wp), intent(in) :: defgradnew(nblock, ndir+nshr+nshr)
    real(wp), intent(in) :: fieldnew(nblock, nfieldv)

    ! Constitutive outputs at t_{n+1} (written in-place by VUMAT into Python's buffers)
    real(wp), intent(out) :: stressnew(nblock, ndir+nshr), statenew(nblock, nstatev)
    real(wp), intent(out) :: enerinternnew(nblock), enerinelasnew(nblock)

    ! Standard Abaqus VUMAT expects a space-padded 80-character Fortran string
    character(len=80) :: cmname_str
    integer :: i

    ! Convert null-terminated C string -> space-padded Fortran CHARACTER(len=80)
    cmname_str = " "
    do i = 1, 80
      if (cmname(i) == c_null_char) exit
      cmname_str(i:i) = cmname(i)
    end do

    ! Forward directly to the linked external Abaqus VUMAT subroutine (zero-copy)
    call VUMAT( &
         nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal, &
         steptime, totaltime, dt, cmname_str, coordmp, charlength, &
         props, density, straininc, relspininc, &
         tempold, stretchold, defgradold, fieldold, &
         stressold, stateold, enerinternold, enerinelasold, &
         tempnew, stretchnew, defgradnew, fieldnew, &
         stressnew, statenew, enerinternnew, enerinelasnew)

  end subroutine vumat_pywrap

end module vumat_pywrap_mod