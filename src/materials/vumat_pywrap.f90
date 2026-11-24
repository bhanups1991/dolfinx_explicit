module vumat_pywrap_mod
  use iso_c_binding, only: c_char
  implicit none
  private
  public :: vumat_pywrap

  ! Match the VABA_PARAM.INC precision
  integer, parameter :: wp = kind(1.0d0)

contains

  ! C-compatible wrapper around the existing VUMAT.
  subroutine vumat_pywrap( &
       nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal, &
       steptime, totaltime, dt, cmname, coordmp, charlength, &
       props, density, straininc, relspininc, &
       tempold, stretchold, defgradold, fieldold, &
       stressold, stateold, enerinternold, enerinelasold, &
       tempnew, stretchnew, defgradnew, fieldnew, &
       stressnew, statenew, enerinternnew, enerinelasnew) &
       bind(C, name="vumat_pywrap")

    integer, intent(in) :: nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal
    real(wp), intent(in) :: steptime, totaltime, dt
    character(kind=c_char), intent(in) :: cmname(*)
    real(wp), intent(in) :: coordmp(nblock,*), charlength(nblock)
    real(wp), intent(in) :: props(nprops), density(nblock)
    real(wp), intent(in) :: straininc(nblock, ndir+nshr), relspininc(nblock, nshr)
    real(wp), intent(in) :: tempold(nblock), stretchold(nblock, ndir+nshr)
    real(wp), intent(in) :: defgradold(nblock, ndir+nshr+nshr)
    real(wp), intent(in) :: fieldold(nblock, nfieldv)
    real(wp), intent(in) :: stressold(nblock, ndir+nshr), stateold(nblock, nstatev)
    real(wp), intent(in) :: enerinternold(nblock), enerinelasold(nblock)

    real(wp), intent(in) :: tempnew(nblock), stretchnew(nblock, ndir+nshr)
    real(wp), intent(in) :: defgradnew(nblock, ndir+nshr+nshr)
    real(wp), intent(in) :: fieldnew(nblock, nfieldv)
    real(wp), intent(in) :: stressnew(nblock, ndir+nshr), statenew(nblock, nstatev)
    real(wp), intent(in) :: enerinternnew(nblock), enerinelasnew(nblock)

    character(len=80) :: cmname_str

    ! Convert C string to Fortran string (simple version: assume "AL_FOAM")
    cmname_str = "AL_FOAM"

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