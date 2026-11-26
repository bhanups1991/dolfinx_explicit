C ======================================================================
C Compressible Neo-Hookean Hyperelastic VUMAT (Abaqus/Explicit standard)
C
C Strain energy density (Bonet & Wood, 2008; Haider et al., 2017):
C   Psi = (mu/2)*(tr(C) - 3) - mu*ln(J) + (lambda/2)*(ln(J))^2
C Co-rotational Cauchy stress (with C = U^2, U = STRETCHNEW, J = det(U)):
C   sigma_hat = (mu/J)*(U^2 - I) + (lambda*ln(J)/J)*I
C
C PROPS(1) = E   (Young's modulus, Pa)
C PROPS(2) = nu  (Poisson's ratio)
C STATENEW(K,1) = J = det(U)
C
C References:
C   Lee, Gil, & Bonet (2013), DOI: 10.1016/j.compstruc.2012.12.008
C   Haider, Lee, Gil, & Bonet (2017), DOI: 10.1002/nme.5293
C ======================================================================
      SUBROUTINE VUMAT (
C READ ONLY -
     1 NBLOCK, NDIR, NSHR, NSTATEV, NFIELDV, NPROPS, LANNEAL,
     2 STEPTIME, TOTALTIME, DT, CMNAME, COORDMP, CHARLENGTH,
     3 PROPS, DENSITY, STRAININC, RELSPININC,
     4 TEMPOLD, STRETCHOLD, DEFGRADOLD, FIELDOLD,
     5 STRESSOLD, STATEOLD, ENERINTERNOLD, ENERINELASOLD,
     6 TEMPNEW, STRETCHNEW, DEFGRADNEW, FIELDNEW,
C WRITE ONLY -
     7 STRESSNEW, STATENEW, ENERINTERNNEW, ENERINELASNEW )
C
      IMPLICIT NONE
C
      INTEGER NBLOCK, NDIR, NSHR, NSTATEV, NFIELDV, NPROPS, LANNEAL
      REAL*8 STEPTIME, TOTALTIME, DT
      CHARACTER*80 CMNAME
      REAL*8 COORDMP(NBLOCK,*), CHARLENGTH(NBLOCK), PROPS(NPROPS),
     1       DENSITY(NBLOCK), STRAININC(NBLOCK,NDIR+NSHR),
     2       RELSPININC(NBLOCK,NSHR), TEMPOLD(NBLOCK),
     3       STRETCHOLD(NBLOCK,NDIR+NSHR),
     4       DEFGRADOLD(NBLOCK,NDIR+NSHR+NSHR),
     5       FIELDOLD(NBLOCK,NFIELDV), STRESSOLD(NBLOCK,NDIR+NSHR),
     6       STATEOLD(NBLOCK,NSTATEV), ENERINTERNOLD(NBLOCK),
     7       ENERINELASOLD(NBLOCK), TEMPNEW(NBLOCK),
     8       STRETCHNEW(NBLOCK,NDIR+NSHR),
     9       DEFGRADNEW(NBLOCK,NDIR+NSHR+NSHR),
     &       FIELDNEW(NBLOCK,NFIELDV),
     1       STRESSNEW(NBLOCK,NDIR+NSHR), STATENEW(NBLOCK,NSTATEV),
     2       ENERINTERNNEW(NBLOCK), ENERINELASNEW(NBLOCK)
C
      INTEGER K
      REAL*8 E_MOD, NU, MU, LAMBDA
      REAL*8 U11, U22, U33, U12, U23, U31
      REAL*8 C11, C22, C33, C12, C23, C31
      REAL*8 DET_U, LN_J, INV_J, FAC_ISO, TR_C, PSI
      REAL*8 ZERO, HALF, ONE, TWO, THREE
      PARAMETER ( ZERO = 0.D0, HALF = 0.5D0, ONE = 1.D0,
     1            TWO = 2.D0, THREE = 3.D0 )
C
      E_MOD  = PROPS(1)
      NU     = PROPS(2)
      MU     = E_MOD / (TWO * (ONE + NU))
      LAMBDA = E_MOD * NU / ((ONE + NU) * (ONE - TWO * NU))
C
      DO 100 K = 1, NBLOCK
        U11 = STRETCHNEW(K,1)
        U22 = STRETCHNEW(K,2)
        U33 = STRETCHNEW(K,3)
        U12 = STRETCHNEW(K,4)
        IF (NSHR .EQ. 1) THEN
          U23 = ZERO
          U31 = ZERO
        ELSE
          U23 = STRETCHNEW(K,5)
          U31 = STRETCHNEW(K,6)
        END IF
C
C       Right Cauchy-Green tensor C = U^2 (symmetric)
        C11 = U11*U11 + U12*U12 + U31*U31
        C22 = U12*U12 + U22*U22 + U23*U23
        C33 = U31*U31 + U23*U23 + U33*U33
        C12 = U11*U12 + U12*U22 + U31*U23
        C23 = U12*U31 + U22*U23 + U23*U33
        C31 = U11*U31 + U12*U23 + U31*U33
C
C       Jacobian J = det(U)
        DET_U = U11*(U22*U33 - U23*U23)
     1        - U12*(U12*U33 - U23*U31)
     2        + U31*(U12*U23 - U22*U31)
        DET_U = MAX(DET_U, 1.D-12)
        INV_J = ONE / DET_U
        LN_J  = DLOG(DET_U)
C
C       Co-rotational Cauchy stress sigma_hat = (mu/J)*(C - I) + (lambda*ln(J)/J)*I
        FAC_ISO = (LAMBDA * LN_J - MU) * INV_J
        STRESSNEW(K,1) = MU * INV_J * C11 + FAC_ISO
        STRESSNEW(K,2) = MU * INV_J * C22 + FAC_ISO
        STRESSNEW(K,3) = MU * INV_J * C33 + FAC_ISO
        STRESSNEW(K,4) = MU * INV_J * C12
        IF (NSHR .GT. 1) THEN
          STRESSNEW(K,5) = MU * INV_J * C23
          STRESSNEW(K,6) = MU * INV_J * C31
        END IF
C
C       Exact specific hyperelastic strain energy Psi / rho_0
        TR_C = C11 + C22 + C33
        PSI  = HALF * MU * (TR_C - THREE) - MU * LN_J
     1       + HALF * LAMBDA * LN_J * LN_J
        ENERINTERNNEW(K) = PSI / DENSITY(K)
        ENERINELASNEW(K) = ZERO
C
        IF (NSTATEV .GE. 1) THEN
          STATENEW(K,1) = DET_U
        END IF
 100  CONTINUE
      RETURN
      END