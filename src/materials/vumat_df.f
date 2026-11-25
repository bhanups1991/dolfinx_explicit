C USER SUBROUTINE VUMAT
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
      REAL*8 SIGMA(6), S_DEVIA(6), D_SIGMA(6),
     1       STRAININC_ELAS(6), STRAININC_PLAS(6),
     2       D_SIGMA_ELAS_PRED(6), D_SIGMA_PLAS_CORR(6),
     3       Z_NORMAL_DEVIA(6), Z_NORMAL_VOL(6), Z_NORMAL(6),
     4       Z_NORMAL_HAT(6), VOIGT_EYE(6),
     5       SIGMA_MATX(3,3), SIGMA_PK1_MATX(3,3),
     6       F_TRANSPOSE(3,3), F_TRANSPOSE_INV(3,3)
C
      INTEGER K, JJ, NEWTON_ITER, MAX_NEWTON_ITER, ITER_USED, NCOMP
C
      REAL*8 ELAS_MOD, ELAS_PR, PLAS_PR, ALFA, BETA, RATE_MU, RATE_ETA,
     1       VAR_A, VAR_B, VAR_D, VAR_E, VAR_P, C1, C2, C3, C4, C0,
     2       TWO_G, THREE_G, LAMDA, TRACE, TRACE_P, S_HYDRO,
     3       SMISES, SIGMA_HAT, EQ_PLAS, DEQPLAS, DG, YIELD_FUNC,
     4       YIELD_STRESS, YIELD_SLOPE, Z_NORMAL_NORM, ZNN,
     5       A0, A00, A1, A2, A3, A4, A8,
     6       SHATTR, SHATNP1, SIGMA_HAT_NP1, S_HYDRO_NP1, SMISES_NP1,
     7       RESIDUAL, d_RESIDUAL, TOLERANCE,
     8       STRESSPOWER, YIELDOLD, YIELDNEW, PLASTICWORKINC, DET_F
C
      REAL*8 ZERO, ONE, TWO, THIRD, HALF, OP5, THREE
      PARAMETER ( ZERO = 0.D0, ONE = 1.D0, TWO = 2.D0,
     1            THIRD = 1.D0 / 3.D0, HALF = 0.5D0, OP5 = 1.5D0,
     2            THREE = 3.D0 )
C
      ELAS_MOD = PROPS(1)
      ELAS_PR  = PROPS(2)
      PLAS_PR  = PROPS(3)
      ALFA     = PROPS(4)
      BETA     = PROPS(5)
      RATE_MU  = PROPS(6)
      RATE_ETA = PROPS(7)
      VAR_A    = PROPS(8)
      VAR_B    = PROPS(9)
      VAR_D    = PROPS(10)
      VAR_E    = PROPS(11)
      VAR_P    = PROPS(12)
      C1       = PROPS(13)
      C2       = PROPS(14)
      C3       = PROPS(15)
      C4       = PROPS(16)
      C0       = PROPS(17)
C
      A8      = ONE / (ONE + ((ALFA**2) / 9.D0))
      TWO_G   = ELAS_MOD / (ONE + ELAS_PR)
      LAMDA   = ELAS_PR * TWO_G / (ONE - TWO * ELAS_PR)
      THREE_G = OP5 * TWO_G
C
      MAX_NEWTON_ITER = 100
      NCOMP = NDIR + NSHR
C
***********************************************************
C STEP 1: ELASTIC PREDICTION
C CHUNKING (OpenMP threading) managed by vumat_pywrap.f90
***********************************************************
      DO 100 K = 1, NBLOCK
        DO JJ = 1, NCOMP
          STRESSNEW(K,JJ) = STRESSOLD(K,JJ)
        END DO
        DO JJ = 1, NSTATEV
          STATENEW(K,JJ) = STATEOLD(K,JJ)
        END DO
        ENERINTERNNEW(K) = ENERINTERNOLD(K)
        ENERINELASNEW(K) = ENERINELASOLD(K)
C
C       Zero-initialize 6-component work arrays (safe for 2D NCOMP=4)
        DO JJ = 1, 6
          SIGMA(JJ)             = ZERO
          S_DEVIA(JJ)           = ZERO
          D_SIGMA_ELAS_PRED(JJ) = ZERO
          D_SIGMA_PLAS_CORR(JJ) = ZERO
          D_SIGMA(JJ)           = ZERO
          STRAININC_ELAS(JJ)    = ZERO
          STRAININC_PLAS(JJ)    = ZERO
          Z_NORMAL_DEVIA(JJ)    = ZERO
          Z_NORMAL_VOL(JJ)      = ZERO
          Z_NORMAL(JJ)          = ZERO
          Z_NORMAL_HAT(JJ)      = ZERO
          VOIGT_EYE(JJ)         = ZERO
        END DO
C
        ITER_USED = 0
C
        TRACE = STRAININC(K,1) + STRAININC(K,2) + STRAININC(K,3)
C
        DO JJ = 1, NDIR
          D_SIGMA_ELAS_PRED(JJ) = TWO_G * STRAININC(K,JJ) + LAMDA * TRACE
          VOIGT_EYE(JJ)         = ONE
        END DO
        DO JJ = NDIR + 1, NCOMP
          D_SIGMA_ELAS_PRED(JJ) = TWO_G * STRAININC(K,JJ)
          VOIGT_EYE(JJ)         = ZERO
        END DO
C
C       COMPUTE TRIAL STRESS
        DO JJ = 1, NCOMP
          SIGMA(JJ) = STRESSOLD(K,JJ) + D_SIGMA_ELAS_PRED(JJ)
        END DO
C
C       COMPUTE TRIAL HYDROSTATIC AND DEVIATORIC STRESS
        S_HYDRO = (SIGMA(1) + SIGMA(2) + SIGMA(3)) / THREE
        DO JJ = 1, NDIR
          S_DEVIA(JJ) = SIGMA(JJ) - S_HYDRO
        END DO
        DO JJ = NDIR + 1, NCOMP
          S_DEVIA(JJ) = SIGMA(JJ)
        END DO
C
        SMISES        = VM(SIGMA)
        SIGMA_HAT     = SIGHAT(SIGMA, A8, ALFA)
        SIGMA_HAT_NP1 = SIGMA_HAT
C
        EQ_PLAS = MAX(STATEOLD(K,4), ZERO)
C
        IF (EQ_PLAS .LE. 1.D-6) THEN
          YIELD_STRESS = VAR_A
          YIELD_SLOPE  = -VAR_A * VAR_E * VAR_D
        ELSE
          YIELD_STRESS = YSTRS(EQ_PLAS, VAR_A, VAR_B, VAR_D, VAR_E, VAR_P)
          YIELD_SLOPE  = YSLPE(EQ_PLAS, VAR_A, VAR_B, VAR_D, VAR_E, VAR_P)
        END IF
C
C       COMPUTE TRIAL YIELD FUNCTION
        YIELD_FUNC = SIGMA_HAT - YIELD_STRESS
C
************************************************************************
C STEP 2: CHECK IF Y.F. > 0 OR <= 0
************************************************************************
        IF (YIELD_FUNC .LE. ZERO) THEN
          DG      = ZERO
          DEQPLAS = ZERO
          EQ_PLAS = MAX(STATEOLD(K,4), ZERO)
          GOTO 200
        END IF
C
************************************************************************
C STEP 3: COMPUTE THE PLASTIC MULTIPLIER (NEWTON-RAPHSON ITERATION)
************************************************************************
        A0 = SMISES**2
        A1 = (ALFA * S_HYDRO)**2
        A2 = TWO * DSQRT(A0 + A1) * DSQRT(ONE / A8)
        DO JJ = 1, NDIR
          Z_NORMAL_DEVIA(JJ) = (THREE * S_DEVIA(JJ)) / A2
          Z_NORMAL_VOL(JJ)   = (TWO / THREE) * (ALFA * ALFA * S_HYDRO) / A2
          Z_NORMAL(JJ)       = Z_NORMAL_DEVIA(JJ) + Z_NORMAL_VOL(JJ)
        END DO
        DO JJ = NDIR + 1, NCOMP
          Z_NORMAL_DEVIA(JJ) = (THREE * S_DEVIA(JJ)) / A2
          Z_NORMAL_VOL(JJ)   = ZERO
          Z_NORMAL(JJ)       = Z_NORMAL_DEVIA(JJ)
        END DO
C
        Z_NORMAL_NORM = NORM2(Z_NORMAL(1:NCOMP))
        DO JJ = 1, NCOMP
          Z_NORMAL_HAT(JJ) = Z_NORMAL(JJ) / Z_NORMAL_NORM
        END DO
C
C       Solve single-equation viscoplastic update (Peric flow rule)
        DG      = ZERO
        EQ_PLAS = MAX(STATEOLD(K,4), ZERO)
        TOLERANCE = 1.D-8 * MAX(DABS(VAR_A), DABS(SIGMA_HAT), ONE)
C
        DO NEWTON_ITER = 1, MAX_NEWTON_ITER
          ITER_USED = NEWTON_ITER
          EQ_PLAS   = MAX(STATEOLD(K,4), ZERO) + DG
          IF (EQ_PLAS .LE. 1.D-6) THEN
            YIELD_STRESS = VAR_A
            YIELD_SLOPE  = -VAR_A * VAR_E * VAR_D
          ELSE
            YIELD_STRESS = YSTRS(EQ_PLAS, VAR_A, VAR_B, VAR_D, VAR_E, VAR_P)
            YIELD_SLOPE  = YSLPE(EQ_PLAS, VAR_A, VAR_B, VAR_D, VAR_E, VAR_P)
          END IF
C
          A0          = THREE_G * DG
          A00         = ONE + (ALFA * ALFA / 9.D0)
          A1          = LAMDA * (ALFA**2) * DG
          ZNN         = Z_NORMAL_NORM
          A3          = (DT / ((RATE_MU * DG) + DT))**RATE_ETA
          A4          = (RATE_MU * RATE_ETA) / ((RATE_MU * DG) + DT)
          SHATTR      = SIGMA_HAT
          S_HYDRO_NP1 = S_HYDRO * (ONE - A1 / (THREE * A00 * SHATTR * ZNN))
          SMISES_NP1  = SMISES * (ONE - A0 / (A00 * SHATTR * ZNN))
          SHATNP1     = DSQRT((SMISES_NP1**2) + ((ALFA * S_HYDRO_NP1)**2))
     &                  / DSQRT(A00)
          SIGMA_HAT_NP1 = SHATNP1
C
          RESIDUAL = SHATNP1 * A3 - YIELD_STRESS
          IF (DABS(RESIDUAL) .LT. TOLERANCE) GOTO 300
C
          d_RESIDUAL = -A3 * (ONE / (SHATTR * MAX(SHATNP1, 1.D-16)
     &                 * A00 * A00 * ZNN))
     &                 * (SMISES * SMISES_NP1 * THREE_G
     &                 + THIRD * LAMDA * (ALFA**4) * S_HYDRO * S_HYDRO_NP1)
     &                 - SHATNP1 * A3 * A4 - YIELD_SLOPE
C
          IF (DABS(d_RESIDUAL) .LT. 1.D-30) GOTO 300
          DG = MAX(ZERO, DG - RESIDUAL / d_RESIDUAL)
        END DO
C
************************************************************************
C STEP 4: COMPUTE PLASTIC STRAIN AND UPDATED STRESS
************************************************************************
 300    DO JJ = 1, NCOMP
          STRAININC_PLAS(JJ) = DG * Z_NORMAL_HAT(JJ)
        END DO
C
        TRACE_P = STRAININC_PLAS(1) + STRAININC_PLAS(2) + STRAININC_PLAS(3)
C
        DO JJ = 1, NDIR
          D_SIGMA_PLAS_CORR(JJ) = TWO_G * STRAININC_PLAS(JJ) + LAMDA * TRACE_P
        END DO
        DO JJ = NDIR + 1, NCOMP
          D_SIGMA_PLAS_CORR(JJ) = TWO_G * STRAININC_PLAS(JJ)
        END DO
C
        DO JJ = 1, NCOMP
          STRAININC_ELAS(JJ) = STRAININC(K,JJ) - STRAININC_PLAS(JJ)
          D_SIGMA(JJ)        = D_SIGMA_ELAS_PRED(JJ) - D_SIGMA_PLAS_CORR(JJ)
          SIGMA(JJ)          = STRESSOLD(K,JJ) + D_SIGMA(JJ)
        END DO
C
        DEQPLAS = DG
        EQ_PLAS = MAX(STATEOLD(K,4), ZERO) + DEQPLAS
C
************************************************************************
C STEP 5: STORE/UPDATE STRESS, STATE VARIABLES, AND SPECIFIC ENERGIES
************************************************************************
 200    DO JJ = 1, NCOMP
          STRESSNEW(K,JJ) = SIGMA(JJ)
        END DO
C
        IF (EQ_PLAS .LE. 1.D-6) THEN
          YIELD_STRESS = VAR_A
          YIELD_SLOPE  = -VAR_A * VAR_E * VAR_D
        ELSE
          YIELD_STRESS = YSTRS(EQ_PLAS, VAR_A, VAR_B, VAR_D, VAR_E, VAR_P)
          YIELD_SLOPE  = YSLPE(EQ_PLAS, VAR_A, VAR_B, VAR_D, VAR_E, VAR_P)
        END IF
C
C       Compute PK1 stress diagnostic P = J * sigma * F^(-T)
        F_TRANSPOSE(:,:) = ZERO
        F_TRANSPOSE(1,1) = DEFGRADNEW(K,1)
        F_TRANSPOSE(2,2) = DEFGRADNEW(K,2)
        F_TRANSPOSE(3,3) = DEFGRADNEW(K,3)
        F_TRANSPOSE(1,2) = DEFGRADNEW(K,4)
        IF (NSHR .EQ. 1) THEN
          F_TRANSPOSE(2,1) = DEFGRADNEW(K,5)
        ELSE
          F_TRANSPOSE(2,3) = DEFGRADNEW(K,5)
          F_TRANSPOSE(3,1) = DEFGRADNEW(K,6)
          F_TRANSPOSE(2,1) = DEFGRADNEW(K,7)
          F_TRANSPOSE(3,2) = DEFGRADNEW(K,8)
          F_TRANSPOSE(1,3) = DEFGRADNEW(K,9)
        END IF
C
        DET_F           = DET(F_TRANSPOSE)
        F_TRANSPOSE_INV = MAT_INV_3BY3(F_TRANSPOSE)
C
        SIGMA_MATX(1,1) = SIGMA(1)
        SIGMA_MATX(2,2) = SIGMA(2)
        SIGMA_MATX(3,3) = SIGMA(3)
        SIGMA_MATX(1,2) = SIGMA(4)
        SIGMA_MATX(2,1) = SIGMA(4)
        SIGMA_MATX(2,3) = SIGMA(5)
        SIGMA_MATX(3,2) = SIGMA(5)
        SIGMA_MATX(3,1) = SIGMA(6)
        SIGMA_MATX(1,3) = SIGMA(6)
C
        SIGMA_PK1_MATX  = DET_F * MATMUL(SIGMA_MATX, F_TRANSPOSE_INV)
C
        STATENEW(K,1)  = YIELD_STRESS
        STATENEW(K,2)  = YIELD_SLOPE
        STATENEW(K,3)  = DG
        STATENEW(K,4)  = EQ_PLAS
C
        STATENEW(K,5)  = SIGMA_PK1_MATX(1,1)
        STATENEW(K,6)  = SIGMA_PK1_MATX(2,2)
        STATENEW(K,7)  = SIGMA_PK1_MATX(3,3)
        STATENEW(K,8)  = SIGMA_PK1_MATX(1,2)
        STATENEW(K,9)  = SIGMA_PK1_MATX(2,3)
        STATENEW(K,10) = SIGMA_PK1_MATX(3,1)
        STATENEW(K,11) = SIGMA_PK1_MATX(2,1)
        STATENEW(K,12) = SIGMA_PK1_MATX(3,2)
        STATENEW(K,13) = SIGMA_PK1_MATX(1,3)
        STATENEW(K,14) = DET_F
C
        STATENEW(K,15) = STATEOLD(K,15) + STRAININC_PLAS(1)
        STATENEW(K,16) = STATEOLD(K,16) + STRAININC_PLAS(2)
        STATENEW(K,17) = STATEOLD(K,17) + STRAININC_PLAS(3)
        STATENEW(K,18) = STATEOLD(K,18) + STRAININC_PLAS(4)
        STATENEW(K,19) = STATEOLD(K,19) + STRAININC_PLAS(5)
        STATENEW(K,20) = STATEOLD(K,20) + STRAININC_PLAS(6)
C
        STATENEW(K,21) = STATEOLD(K,21) + SIGMA_HAT_NP1 * DEQPLAS
        STATENEW(K,22) = STATEOLD(K,22) + SOT_DDP_SOT(
     &                   VOIGT_TO_SOT(SIGMA),
     &                   VOIGT_TO_SOT(STRAININC_PLAS))
        STATENEW(K,23) = DBLE(ITER_USED)
        STATENEW(K,24) = SIGMA_HAT
C
C       UPDATE SPECIFIC INTERNAL ENERGY
        IF (NSHR .EQ. 1) THEN
          STRESSPOWER = HALF * (
     &      (STRESSOLD(K,1) + STRESSNEW(K,1)) * STRAININC(K,1) +
     &      (STRESSOLD(K,2) + STRESSNEW(K,2)) * STRAININC(K,2) +
     &      (STRESSOLD(K,3) + STRESSNEW(K,3)) * STRAININC(K,3) +
     &      TWO * (STRESSOLD(K,4) + STRESSNEW(K,4)) * STRAININC(K,4))
        ELSE
          STRESSPOWER = HALF * (
     &      (STRESSOLD(K,1) + STRESSNEW(K,1)) * STRAININC(K,1) +
     &      (STRESSOLD(K,2) + STRESSNEW(K,2)) * STRAININC(K,2) +
     &      (STRESSOLD(K,3) + STRESSNEW(K,3)) * STRAININC(K,3) +
     &      TWO * (STRESSOLD(K,4) + STRESSNEW(K,4)) * STRAININC(K,4) +
     &      TWO * (STRESSOLD(K,5) + STRESSNEW(K,5)) * STRAININC(K,5) +
     &      TWO * (STRESSOLD(K,6) + STRESSNEW(K,6)) * STRAININC(K,6))
        END IF
C
        ENERINTERNNEW(K) = ENERINTERNOLD(K) + STRESSPOWER / DENSITY(K)
C
C       UPDATE DISSIPATED INELASTIC SPECIFIC ENERGY
        YIELDOLD       = STATEOLD(K,1)
        YIELDNEW       = STATENEW(K,1)
        PLASTICWORKINC = HALF * (YIELDOLD + YIELDNEW) * DEQPLAS
        ENERINELASNEW(K) = ENERINELASOLD(K) + PLASTICWORKINC / DENSITY(K)
C
 100  CONTINUE
      RETURN
C
      CONTAINS
C
      FUNCTION HYD(A)
        REAL*8 A(6), HYD
        HYD = (A(1) + A(2) + A(3)) / 3.D0
        RETURN
      END FUNCTION
C
      FUNCTION DEV(A)
        REAL*8 A(6), TEMP(6), DEV(6)
        INTEGER I1
        DO I1 = 1, 3
          TEMP(I1) = A(I1) - HYD(A)
        END DO
        DO I1 = 4, 6
          TEMP(I1) = A(I1)
        END DO
        DEV = TEMP
        RETURN
      END FUNCTION
C
      FUNCTION VM(A)
        REAL*8 A(6), T1, T2, T3, T4, VM
        T1 = (A(1) - A(2))**2
        T2 = (A(2) - A(3))**2
        T3 = (A(3) - A(1))**2
        T4 = 6.D0 * (A(4)**2 + A(5)**2 + A(6)**2)
        VM = DSQRT((T1 + T2 + T3 + T4) / 2.D0)
        RETURN
      END FUNCTION
C
      FUNCTION SIGHAT(A, A8_IN, ALFA_IN)
        REAL*8 A(6), SIGHAT, MISES, A8_IN, ALFA_IN
        MISES  = VM(A)
        SIGHAT = DSQRT(A8_IN * ((MISES**2) + ((ALFA_IN * HYD(A))**2)))
        RETURN
      END FUNCTION
C
      FUNCTION PSI(A, BETA_IN)
        REAL*8 A(6), PSI, MISES, HYDRO, BETA_IN
        MISES = VM(A)
        HYDRO = HYD(A)
        PSI   = DSQRT((MISES**2) + ((BETA_IN * HYDRO)**2))
        RETURN
      END FUNCTION
C
      FUNCTION YSTRS(EHAT, VA, VB, VD, VE, VP)
        REAL*8 YSTRS, EHAT, VA, VB, VD, VE, VP
        YSTRS = VA * DEXP(EHAT * VE * (EHAT - VD))
     &        + (EHAT**(0.5D0)) * VB * DLOG(EHAT + VP)
        RETURN
      END FUNCTION
C
      FUNCTION YSLPE(EHAT, VA, VB, VD, VE, VP)
        REAL*8 YSLPE, EHAT, VA, VB, VD, VE, VP
        YSLPE = (EHAT**(0.5D0) * VB) / (EHAT + VP)
     &        + (VB * DLOG(EHAT + VP)) / (2.D0 * EHAT**(0.5D0))
     &        + VA * DEXP(EHAT * VE * (EHAT - VD))
     &        * (VE * (EHAT - VD) + EHAT * VE)
        RETURN
      END FUNCTION
C
      FUNCTION MAT_INV_3BY3(A)
        REAL*8 A(3,3), MAT_INV_3BY3(3,3), DETINV
        DETINV = 1.D0 / (A(1,1)*A(2,2)*A(3,3) - A(1,1)*A(2,3)*A(3,2)
     &         - A(1,2)*A(2,1)*A(3,3) + A(1,2)*A(2,3)*A(3,1)
     &         + A(1,3)*A(2,1)*A(3,2) - A(1,3)*A(2,2)*A(3,1))
        MAT_INV_3BY3(1,1) = +DETINV * (A(2,2)*A(3,3) - A(2,3)*A(3,2))
        MAT_INV_3BY3(2,1) = -DETINV * (A(2,1)*A(3,3) - A(2,3)*A(3,1))
        MAT_INV_3BY3(3,1) = +DETINV * (A(2,1)*A(3,2) - A(2,2)*A(3,1))
        MAT_INV_3BY3(1,2) = -DETINV * (A(1,2)*A(3,3) - A(1,3)*A(3,2))
        MAT_INV_3BY3(2,2) = +DETINV * (A(1,1)*A(3,3) - A(1,3)*A(3,1))
        MAT_INV_3BY3(3,2) = -DETINV * (A(1,1)*A(3,2) - A(1,2)*A(3,1))
        MAT_INV_3BY3(1,3) = +DETINV * (A(1,2)*A(2,3) - A(1,3)*A(2,2))
        MAT_INV_3BY3(2,3) = -DETINV * (A(1,1)*A(2,3) - A(1,3)*A(2,1))
        MAT_INV_3BY3(3,3) = +DETINV * (A(1,1)*A(2,2) - A(1,2)*A(2,1))
        RETURN
      END FUNCTION
C
      FUNCTION DET(A)
        REAL*8 A(3,3), DET
        DET = A(1,1)*A(2,2)*A(3,3) - A(1,1)*A(2,3)*A(3,2)
     &      - A(1,2)*A(2,1)*A(3,3) + A(1,2)*A(2,3)*A(3,1)
     &      + A(1,3)*A(2,1)*A(3,2) - A(1,3)*A(2,2)*A(3,1)
        RETURN
      END FUNCTION
C
      FUNCTION SOT_DDP_SOT(SOT_A, SOT_B)
        INTEGER J_IDX, K_IDX
        REAL*8 SOT_A(3,3), SOT_B(3,3), SOT_DDP_SOT
        SOT_DDP_SOT = 0.D0
        DO J_IDX = 1, 3
          DO K_IDX = 1, 3
            SOT_DDP_SOT = SOT_DDP_SOT + SOT_A(J_IDX,K_IDX) * SOT_B(J_IDX,K_IDX)
          END DO
        END DO
        RETURN
      END FUNCTION
C
      FUNCTION VOIGT_TO_SOT(A)
        REAL*8 A(6), B(3,3), VOIGT_TO_SOT(3,3)
        B(1,1) = A(1)
        B(2,2) = A(2)
        B(3,3) = A(3)
        B(1,2) = A(4)
        B(2,1) = A(4)
        B(2,3) = A(5)
        B(3,2) = A(5)
        B(3,1) = A(6)
        B(1,3) = A(6)
        VOIGT_TO_SOT = B
        RETURN
      END FUNCTION
C
      END