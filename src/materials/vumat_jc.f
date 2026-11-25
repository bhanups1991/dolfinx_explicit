      SUBROUTINE VUMAT(
     1  NBLOCK, NDIR, NSHR, NSTATEV, NFIELDV, NPROPS, LANNEAL,
     2  STEPTIME, TOTALTIME, DT, CMNAME, COORDMP, CHARLENGTH,
     3  PROPS, DENSITY, STRAININC, RELSPININC,
     4  TEMPOLD, STRETCHOLD, DEFGRADOLD, FIELDOLD,
     5  STRESSOLD, STATEOLD, ENERINTERNOLD, ENERINELASOLD,
     6  TEMPNEW, STRETCHNEW, DEFGRADNEW, FIELDNEW,
     7  STRESSNEW, STATENEW, ENERINTERNNEW, ENERINELASNEW )
C
C     Standard Abaqus/Explicit VUMAT: Isothermal / Adiabatic Rate-Dependent
C     Johnson-Cook J2 Plasticity (Radial Return Mapping).
C
C     PROPS(1)  = E       (Young's modulus)
C     PROPS(2)  = nu      (Poisson's ratio)
C     PROPS(3)  = A       (Initial yield stress)
C     PROPS(4)  = B       (Hardening modulus)
C     PROPS(5)  = n       (Hardening exponent)
C     PROPS(6)  = C       (Strain-rate sensitivity)
C     PROPS(7)  = epsdot0 (Reference plastic strain rate)
C     PROPS(8)  = m       (Thermal softening exponent; 0 => isothermal)
C     PROPS(9)  = T_ref   (Reference temperature, K)
C     PROPS(10) = T_melt  (Melting temperature, K)
C     PROPS(11) = rho*cp  (Volumetric heat capacity, J/(m^3 K))
C     PROPS(12) = chi     (Taylor-Quinney fraction, e.g. 0.9)
C
C     STATEV(1) = equivalent plastic strain (ep_bar)
C     STATEV(2) = equivalent plastic strain rate (ep_dot)
C     STATEV(3) = temperature T (K, when USE_THERM is true)
C
      IMPLICIT NONE
      INTEGER NBLOCK, NDIR, NSHR, NSTATEV, NFIELDV, NPROPS, LANNEAL
      REAL*8 STEPTIME, TOTALTIME, DT
      CHARACTER*80 CMNAME
      REAL*8 COORDMP(NBLOCK,*), CHARLENGTH(NBLOCK), PROPS(NPROPS)
      REAL*8 DENSITY(NBLOCK), STRAININC(NBLOCK,NDIR+NSHR)
      REAL*8 RELSPININC(NBLOCK,NSHR), TEMPOLD(NBLOCK)
      REAL*8 STRETCHOLD(NBLOCK,NDIR+NSHR)
      REAL*8 DEFGRADOLD(NBLOCK,NDIR+NSHR+NSHR)
      REAL*8 FIELDOLD(NBLOCK,NFIELDV)
      REAL*8 STRESSOLD(NBLOCK,NDIR+NSHR), STATEOLD(NBLOCK,NSTATEV)
      REAL*8 ENERINTERNOLD(NBLOCK), ENERINELASOLD(NBLOCK)
      REAL*8 TEMPNEW(NBLOCK), STRETCHNEW(NBLOCK,NDIR+NSHR)
      REAL*8 DEFGRADNEW(NBLOCK,NDIR+NSHR+NSHR)
      REAL*8 FIELDNEW(NBLOCK,NFIELDV)
      REAL*8 STRESSNEW(NBLOCK,NDIR+NSHR), STATENEW(NBLOCK,NSTATEV)
      REAL*8 ENERINTERNNEW(NBLOCK), ENERINELASNEW(NBLOCK)
C
      INTEGER K, ITER, MAX_ITER
      REAL*8 E, NU, JC_A, JC_B, JC_N, JC_C, EPSDOT0
      REAL*8 TWO_G, THREE_G, LAMDA, THIRD, HALF
      REAL*8 TR_DEPS, S11, S22, S33, S12, S23, S31, P_TR
      REAL*8 D11, D22, D33, D12, D23, D31, Q_TR
      REAL*8 EP_OLD, EP_NEW, DEP, DEP_MAX, EP_EFF
      REAL*8 RATE, RATE_FAC, dRATE_dDEP
      REAL*8 SY_STATIC, dSY_dEP, SY, RES, dRES, SCALE
      REAL*8 SM11, SM22, SM33, SM12, SM23, SM31, WORK, D_INEL
      REAL*8 JC_M, T_REF, T_MELT, RHO_CP, CHI
      REAL*8 T_OLD, T_NEW, T_STAR, THERM_FAC
      LOGICAL USE_THERM
      PARAMETER (THIRD = 1.D0/3.D0, HALF = 0.5D0, MAX_ITER = 30)
C
      E       = PROPS(1)
      NU      = PROPS(2)
      JC_A    = PROPS(3)
      JC_B    = PROPS(4)
      JC_N    = PROPS(5)
      JC_C    = PROPS(6)
      EPSDOT0 = PROPS(7)
C
      TWO_G   = E / (1.D0 + NU)
      THREE_G = 1.5D0 * TWO_G
      LAMDA   = NU * TWO_G / (1.D0 - 2.D0 * NU)
C
      USE_THERM = (NPROPS .GE. 12) .AND. (PROPS(8) .GT. 0.D0)
     &            .AND. (NSTATEV .GE. 3)
      IF (USE_THERM) THEN
        JC_M   = PROPS(8)
        T_REF  = PROPS(9)
        T_MELT = PROPS(10)
        RHO_CP = PROPS(11)
        CHI    = PROPS(12)
      END IF
C
      DO 100 K = 1, NBLOCK
C       1. Elastic trial stress (STRAININC shear components are tensorial)
        TR_DEPS = STRAININC(K,1) + STRAININC(K,2) + STRAININC(K,3)
        S11 = STRESSOLD(K,1) + LAMDA * TR_DEPS + TWO_G * STRAININC(K,1)
        S22 = STRESSOLD(K,2) + LAMDA * TR_DEPS + TWO_G * STRAININC(K,2)
        S33 = STRESSOLD(K,3) + LAMDA * TR_DEPS + TWO_G * STRAININC(K,3)
        S12 = STRESSOLD(K,4) + TWO_G * STRAININC(K,4)
        S23 = STRESSOLD(K,5) + TWO_G * STRAININC(K,5)
        S31 = STRESSOLD(K,6) + TWO_G * STRAININC(K,6)
C
        P_TR = THIRD * (S11 + S22 + S33)
        D11  = S11 - P_TR
        D22  = S22 - P_TR
        D33  = S33 - P_TR
        D12  = S12
        D23  = S23
        D31  = S31
C
        Q_TR = DSQRT(1.5D0 * (D11*D11 + D22*D22 + D33*D33
     &              + 2.D0 * (D12*D12 + D23*D23 + D31*D31)))
C
        EP_OLD = STATEOLD(K,1)
        SY_STATIC = JC_A + JC_B * (MAX(EP_OLD, 0.D0)**JC_N)
        DEP  = 0.D0
        RATE = 0.D0
C
        IF (USE_THERM) THEN
          T_OLD = STATEOLD(K,3)
          IF (T_OLD .LE. 0.D0) T_OLD = T_REF
          T_STAR = (T_OLD - T_REF) / (T_MELT - T_REF)
          T_STAR = MIN(MAX(T_STAR, 0.D0), 0.999D0)
          THERM_FAC = 1.D0 - (T_STAR**JC_M)
        ELSE
          T_OLD = 0.D0
          THERM_FAC = 1.D0
        END IF
C
        SY = SY_STATIC * THERM_FAC
C
C       2. Check yield and run Newton-Raphson radial return if plastic
        IF (Q_TR .GT. SY_STATIC * THERM_FAC) THEN
          DEP_MAX = Q_TR / THREE_G
          DEP = (Q_TR - SY_STATIC * THERM_FAC) / THREE_G
          DO 50 ITER = 1, MAX_ITER
            EP_NEW = EP_OLD + DEP
            EP_EFF = MAX(EP_NEW, 1.D-12)
            SY_STATIC = JC_A + JC_B * (EP_EFF**JC_N)
            dSY_dEP   = JC_B * JC_N * (EP_EFF**(JC_N - 1.D0))
C
            IF (DT .GT. 0.D0 .AND. JC_C .GT. 0.D0) THEN
              RATE = DEP / DT
              IF (RATE .GT. EPSDOT0) THEN
                RATE_FAC   = 1.D0 + JC_C * DLOG(RATE / EPSDOT0)
                dRATE_dDEP = JC_C / MAX(DEP, 1.D-16)
              ELSE
                RATE_FAC   = 1.D0
                dRATE_dDEP = 0.D0
              END IF
            ELSE
              RATE = 0.D0
              RATE_FAC   = 1.D0
              dRATE_dDEP = 0.D0
            END IF
C
            SY   = SY_STATIC * RATE_FAC * THERM_FAC
            RES  = Q_TR - THREE_G * DEP - SY
            IF (DABS(RES) .LE. 1.D-10 * MAX(JC_A, Q_TR)) GOTO 60
C
            dRES = -THREE_G - (dSY_dEP * RATE_FAC
     &             + SY_STATIC * dRATE_dDEP) * THERM_FAC
            DEP  = MIN(MAX(0.D0, DEP - RES / dRES), DEP_MAX)
   50     CONTINUE
   60     CONTINUE
C
          SCALE = MAX(0.D0, 1.D0 - THREE_G * DEP / Q_TR)
          S11 = P_TR + SCALE * D11
          S22 = P_TR + SCALE * D22
          S33 = P_TR + SCALE * D33
          S12 = SCALE * D12
          S23 = SCALE * D23
          S31 = SCALE * D31
        END IF
C
C       3. Commit stress, state variables, and specific energies
        STRESSNEW(K,1) = S11
        STRESSNEW(K,2) = S22
        STRESSNEW(K,3) = S33
        STRESSNEW(K,4) = S12
        STRESSNEW(K,5) = S23
        STRESSNEW(K,6) = S31
C
        STATENEW(K,1) = EP_OLD + DEP
        STATENEW(K,2) = RATE
        IF (USE_THERM) THEN
          T_NEW = T_OLD + (CHI / RHO_CP) * SY * DEP
          STATENEW(K,3) = MIN(T_NEW, T_MELT)
        END IF
C
        SM11 = HALF * (STRESSOLD(K,1) + S11)
        SM22 = HALF * (STRESSOLD(K,2) + S22)
        SM33 = HALF * (STRESSOLD(K,3) + S33)
        SM12 = HALF * (STRESSOLD(K,4) + S12)
        SM23 = HALF * (STRESSOLD(K,5) + S23)
        SM31 = HALF * (STRESSOLD(K,6) + S31)
C
        WORK = SM11*STRAININC(K,1) + SM22*STRAININC(K,2)
     &       + SM33*STRAININC(K,3) + 2.D0 * (SM12*STRAININC(K,4)
     &       + SM23*STRAININC(K,5) + SM31*STRAININC(K,6))
        D_INEL = SY * DEP
C
        ENERINTERNNEW(K) = ENERINTERNOLD(K) + WORK / DENSITY(K)
        ENERINELASNEW(K) = ENERINELASOLD(K) + D_INEL / DENSITY(K)
  100 CONTINUE
      RETURN
      END