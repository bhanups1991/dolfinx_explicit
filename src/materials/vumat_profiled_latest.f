C USER SUBROUTINE VUMAT
      SUBROUTINE VUMAT (
C READ ONLY -
     *     NBLOCK, NDIR, NSHR, NSTATEV, NFIELDV, NPROPS, LANNEAL,
     *     STEPTIME, TOTALTIME, DT, CMNAME, COORDMP, CHARLENGTH,
     *     PROPS, DENSITY, STRAININC, RELSPININC,
     *     TEMPOLD, STRETCHOLD, DEFGRADOLD, FIELDOLD,
     *     STRESSOLD, STATEOLD, ENERINTERNOLD, ENERINELASOLD,
     *     TEMPNEW, STRETCHNEW, DEFGRADNEW, FIELDNEW,
C WRITE ONLY -
     *     STRESSNEW, STATENEW, ENERINTERNNEW, ENERINELASNEW )
C
        !  INCLUDE 'VABA_PARAM.INC'
		!  IMPLICIT REAL(A-H,O-Z)
C
         DIMENSION COORDMP(NBLOCK,*), CHARLENGTH(NBLOCK), PROPS(NPROPS),
     1        DENSITY(NBLOCK), STRAININC(NBLOCK,NDIR+NSHR),
     2        RELSPININC(NBLOCK,NSHR), TEMPOLD(NBLOCK),
     3        STRETCHOLD(NBLOCK,NDIR+NSHR),
     4        DEFGRADOLD(NBLOCK,NDIR+NSHR+NSHR),
     5        FIELDOLD(NBLOCK,NFIELDV), STRESSOLD(NBLOCK,NDIR+NSHR),
     6        STATEOLD(NBLOCK,NSTATEV), ENERINTERNOLD(NBLOCK),
     7        ENERINELASOLD(NBLOCK), TEMPNEW(NBLOCK),
     8        STRETCHNEW(NBLOCK,NDIR+NSHR),
     9        DEFGRADNEW(NBLOCK,NDIR+NSHR+NSHR),
     1        FIELDNEW(NBLOCK,NFIELDV),
     2        STRESSNEW(NBLOCK,NDIR+NSHR), STATENEW(NBLOCK,NSTATEV),
     3        ENERINTERNNEW(NBLOCK), ENERINELASNEW(NBLOCK)
C
         DIMENSION DDSDDE_ELAS(6,6),NORMAL(NDIR+NSHR),SIGMA(NDIR+NSHR),
     *        S_DEVIA(6), ELAS_PREDICTOR(6), D_SIGMA(6),
     *        PLAS_CORRECTOR(6), STRAININC_ELAS(6),STRAININC_PLAS(6),
     *        D_SIGMA_ELAS_PRED(6), D_SIGMA_PLAS_CORR(6), C_DOT_N(6),
     *        Z_NORMAL_DEVIA(6), S_DEVIA_NP1(6), SIGMA_NP1(6),
     *        Z_NORMAL_VOL(6),Z_NORMAL(NDIR+NSHR),
     *        TERM1(9),TERM2(9),TERM3(9),Z_NORMAL_HAT(6),
     *        TERM3DT(9),ROTATION(9),SIGMA_MATX(3,3),
     *        ROTATIONNEW(9), ROTATIONOLD(9),VOIGT_EYE(6),
     *        DRNRT(9), SIGDR(9),S_DEVIA_TR(6),
     *        D_ROTATION(9), RNSIG(9),SIGMA_PK1_MATX(3,3)	 
!
         REAL*8, DIMENSION(3,3):: F_TRANSPOSE,F_TRANSPOSE_INV
!
         INTEGER NEWTON_ITER,MAX_NEWTON_ITER,YF_ITER,MAX_YF_ITER,JJ,
     *           FID         

         REAL*8 SMISES, CHANGE_IN_YIELD_R, DG, YIELD_FUNC,
     *        SIG_Y0_PLUS_R, DG_NUMER, DG_DENOMI,
     *        LIN_HARD_SLOPE, TRACE_DELTA_EPSILON,TRACE_STRAININC,
     *        R_NEW, DELTA_R, EQ_PLAS, DEQPLAS, TOLERANCE, RESIDUAL,
     *		  RESIDUAL_T1, RESIDUAL_T2, RESIDUAL_T3, d_RESIDUAL, 
     *        d_RESIDUAL_T1, d_RESIDUAL_T2, d_RESIDUAL_T3,LAMDA,
     *		  A_YIELD_SLOPE, RATE_MU, RATE_ETA, A33,A44,A55,A66,
     *        RATE_D, RATE_N, A1, A2, A3, A4, A5, A6, A7, A8, RES_T1,
     *		  RES_T2, RES_T3, d_RES_T1, d_RES_T2, d_RES_T3, COEF_1,
     *		  COEF_2, COEF_3, d_COEF_1, d_COEF_2, d_COEF_3, ROOT_1,
     *		  ROOT_2, FAC, YIELD_STRESS, YIELD_SLOPE, Z_INI_YIELD_STRS,
     *		  ALFA, BETA, SIGMA_HAT, Z_J2,ELAS_PR, Z_NORMAL_NORM,
     *        SMISES_NP1, S_HYDRO_NP1, PLAS_PR, DEQPLAS_DEV,
     *        SIGMA_HAT_NP1, DEQPLAS_HYD, Z_LL, Z_UL, Z_EPS_D,
     *        ELAS_MOD,FOAM_YIELD_RATIO,HARD_SOFT_SLOPE,ZNN, 
     *        POST_YIELD_CURVATURE, REL_DENS, base_mat_density,
     *        base_mat_elas_mod, base_mat_ini_yield, A0, S_HYDRO_TR,
     *        EPS_1, EPS_2, EPS_3, EPS_4, DEQPLAS_e, FACTOR_MISSING,
     *        rel_rho_range, rel_rho_maxloc, rel_rho_gradation,ZCOORD,
     *        VAR_A, VAR_B, VAR_E, VAR_D, VAR_n, VAR_P, VAR_Q,
     *        A00, SHATTR, SHATNP1, C1,C2,C3,C4,C0      
!
C=======================================================================
C PROFILER ONLY -- ORIGINAL CONSTITUTIVE LOGIC AND GOTO FLOW UNCHANGED
C=======================================================================
         REAL*8 TPROF0, TPROF1, TPROF2, TPROF3, TPROF4, TPROF5
         REAL*8 TPROF_TOTAL, TPROF_INIT, TPROF_NEWTON
         REAL*8 TPROF_UPDATE, TPROF_ENERGY
         INTEGER TPROF_CALLS, TPROF_PLASTIC, TPROF_NEWTON_ITERS
         SAVE TPROF_TOTAL, TPROF_INIT, TPROF_NEWTON
     *        TPROF_UPDATE, TPROF_ENERGY, TPROF_CALLS
     *        TPROF_PLASTIC, TPROF_NEWTON_ITERS
         DATA TPROF_TOTAL /0.D0/, TPROF_INIT /0.D0/
         DATA TPROF_NEWTON /0.D0/, TPROF_UPDATE /0.D0/
         DATA TPROF_ENERGY /0.D0/
         DATA TPROF_CALLS /0/, TPROF_PLASTIC /0/
         DATA TPROF_NEWTON_ITERS /0/
		 CHARACTER*80 CMNAME
         PARAMETER ( ZERO = 0.D0, ONE = 1.D0, TWO = 2.D0,
     *        THIRD = 1.D0 / 3.D0, HALF = 0.5D0, OP5 = 1.5D0,
     *        THREE = 3.D0 )
*
        ELAS_MOD                = PROPS(1)
        ELAS_PR      	        = PROPS(2)
        PLAS_PR      	        = PROPS(3)
		ALFA                    = PROPS(4)
        BETA                    = PROPS(5)
        RATE_MU 		        = PROPS(6)
		RATE_ETA 	            = PROPS(7)
        VAR_A                   = PROPS(8)
        VAR_B                   = PROPS(9)
        VAR_D                   = PROPS(10)
        VAR_E                   = PROPS(11)
        VAR_P                   = PROPS(12)
        C1                      = PROPS(13)
        C2                      = PROPS(14)
        C3                      = PROPS(15)
        C4                      = PROPS(16)
        C0                      = PROPS(17)
!        
		A8          = ONE/(1+((ALFA**2)/9.D0))
!		
		TWO_G       = ELAS_MOD / ( ONE + ELAS_PR )
		LAMDA       = ELAS_PR * TWO_G / ( ONE - TWO * ELAS_PR )
		THREE_G     = OP5 * TWO_G    
!
		MAX_NEWTON_ITER = 100
*       
*       
***********************************************************
* STEP 1: ELASTIC PREDICTION
***********************************************************
        CALL CPU_TIME(TPROF0)
        DO 100 K = 1, NBLOCK
            CALL CPU_TIME(TPROF1)
        DO JJ = 1, NDIR+NSHR
            STRESSNEW(K,JJ) = STRESSOLD(K,JJ)
            STRETCHNEW(K,JJ) = STRETCHOLD(K,JJ)
            END DO

            DO JJ = 1, NDIR+NSHR+NSHR
            DEFGRADNEW(K,JJ) = DEFGRADOLD(K,JJ)
            END DO

            DO JJ = 1, NSTATEV
            STATENEW(K,JJ) = STATEOLD(K,JJ)
            END DO

            DO JJ = 1, NFIELDV
            FIELDNEW(K,JJ) = FIELDOLD(K,JJ)
            END DO

            TEMPNEW(K) = TEMPOLD(K)
            ENERINTERNNEW(K) = ENERINTERNOLD(K)
            ENERINELASNEW(K) = ENERINELASOLD(K)
! ---------------
            TRACE = STRAININC(K,1)
     &            + STRAININC(K,2)
     &            + STRAININC(K,3)
!
			DO JJ = 1, NDIR
	 			D_SIGMA_ELAS_PRED(JJ) = TWO_G*STRAININC(K,JJ)
     &								  + LAMDA*TRACE
                VOIGT_EYE(JJ) = 1.D0
			ENDDO
!
			DO JJ = NDIR+1, NDIR+NSHR
				D_SIGMA_ELAS_PRED(JJ) = TWO_G*STRAININC(K,JJ)
                VOIGT_EYE(JJ) = 0.D0
			ENDDO
! ---------------
			! COMPUTE TRIAL STRESS
			DO JJ = 1, NDIR+NSHR
				SIGMA(JJ) = STRESSOLD(K,JJ) + D_SIGMA_ELAS_PRED(JJ)
			ENDDO
!			
			! COMPUTE TRIAL HYDRO STRESS
			S_HYDRO = (SIGMA(1) + SIGMA(2) + SIGMA(3))/THREE
!			
            ! COMPUTE TRIAL DEVIATIORIC STRESS
			DO JJ = 1,NDIR
				S_DEVIA(JJ)  = SIGMA(JJ) - S_HYDRO
			ENDDO
			DO JJ = NDIR+1,NDIR+NSHR
				S_DEVIA(JJ)  = SIGMA(JJ)
			ENDDO
!
			SMISES	    = VM(SIGMA)
			SIGMA_HAT   = SIGHAT(SIGMA,A8,ALFA)
!			
			IF (TOTALTIME.LE.DT) THEN
				EQ_PLAS = 0.D0
                ! PRINT*,'PROPS:',PROPS(6:7)
			ELSE
                ! RECALL EQ_PLAS
    			EQ_PLAS = STATEOLD(K,4)
			ENDIF
!
            IF ((EQ_PLAS).LE.1E-6) THEN
                ! USE ANALYTICALLY COMPUTED VALUES VIA LIMIT
                YIELD_STRESS = VAR_A
                YIELD_SLOPE  = - VAR_A*VAR_E*VAR_D
            ELSE
                YIELD_STRESS = YSTRS(EQ_PLAS,
     *					       VAR_A, VAR_B, VAR_D, VAR_E, VAR_P)
                YIELD_SLOPE  = YSLPE(EQ_PLAS,
     *					       VAR_A, VAR_B, VAR_D, VAR_E, VAR_P)
            ENDIF
            ! YIELD_STRESS = YSTRS_POLY4(C1,C2,C3,C4,C0,EQ_PLAS)
            ! YIELD_SLOPE = YSLPE_POLY4(C1,C2,C3,C4,C0,EQ_PLAS)
!
			! COMPUTE TRIAL YIELD FUNCTION BASED ON TRIAL VALUES
			YIELD_FUNC = SIGMA_HAT - YIELD_STRESS
            CALL CPU_TIME(TPROF2)
            TPROF_INIT = TPROF_INIT + (TPROF2 - TPROF1)
!
!
!			
************************************************************************
* STEP 2: CHECK IF Y.F. > 0 OR < 0 
************************************************************************
*			
 250        IF (YIELD_FUNC.LE.0.0) THEN
                TPROF_PLASTIC = TPROF_PLASTIC + 1
!				
				DO JJ = 1, NDIR+NSHR
					STRAININC_PLAS(JJ) = 0.D0
				ENDDO
				
				DG      = 0.D0
				DEQPLAS = 0.D0
				EQ_PLAS = STATEOLD(K,4) + DEQPLAS
				
				GOTO 200

			ELSE
			ENDIF
*
************************************************************************
* STEP 3: COMPUTE THE PLASTIC MULTIPLIER (NEWTON-RAPHSON ITERATION)
************************************************************************
!
			! COMPUTING TRIAL NORMAL.
	        A0 = SMISES**2
			A1 = (ALFA*S_HYDRO)**2
			A2 = 2.D0*SQRT(A0 + A1)*SQRT(1/A8)
			DO JJ = 1,NDIR	
				Z_NORMAL_DEVIA(JJ) = (THREE*S_DEVIA(JJ))/A2 
	 			Z_NORMAL_VOL(JJ) = (TWO/THREE)*(ALFA*ALFA*S_HYDRO)/A2
	 			Z_NORMAL(JJ)   = Z_NORMAL_DEVIA(JJ) + Z_NORMAL_VOL(JJ)
			ENDDO
			DO JJ = NDIR+1,NDIR+NSHR
				Z_NORMAL_DEVIA(JJ) = (THREE*S_DEVIA(JJ))/A2 
	 			Z_NORMAL_VOL(JJ)   = 0.D0
	 			Z_NORMAL(JJ)  = Z_NORMAL_DEVIA(JJ) + Z_NORMAL_VOL(JJ)
			ENDDO
			
			Z_NORMAL_NORM = NORM2(Z_NORMAL)
			
			DO JJ = 1, NDIR+NSHR
				Z_NORMAL_HAT(JJ) = Z_NORMAL(JJ)/Z_NORMAL_NORM
			ENDDO
			
*======================================================================
*Solving the sigle equation viscoplastic update for DF model 
*(with Peric type viscoplastic flow rule)
*======================================================================
!
			! INITIALIZE ZERO PLASTIC MULTIPLIER. INITIALIZE EQ_PLAS FROM PREVIOUS INCREMENT.
			! set initial guess to 0.0
            DG = 0.0                    ! set this once again because stateold(k,3) was not being read correctly!!! was leading to excessive distortion!!! not sure why???
            EQ_PLAS = STATEOLD(K,4)
            ! set initial guess to previous converged value (this results in faster convergence)
            ! DG = STATEOLD(K,3)
			! EQ_PLAS = STATEOLD(K,4)
!
            CALL CPU_TIME(TPROF3)
            DO NEWTON_ITER = 1, MAX_NEWTON_ITER
    !             PRINT*,'ITER,DG,EQ_PLAS,YF,SOLDK4',
    !  *          NEWTON_ITER,DG,EQ_PLAS,YIELD_FUNC,STATEOLD(K,4)
!                
                EQ_PLAS = STATEOLD(K,4) + DG
                IF ((EQ_PLAS).LE.1E-6) THEN
                    ! USE ANALYTICALLY COMPUTED VALUES VIA LIMIT
                    YIELD_STRESS = VAR_A
                    YIELD_SLOPE  = - VAR_A*VAR_E*VAR_D
                ELSE
                    YIELD_STRESS = YSTRS(EQ_PLAS,
     *					       VAR_A, VAR_B, VAR_D, VAR_E, VAR_P)
                    YIELD_SLOPE  = YSLPE(EQ_PLAS,
     *					       VAR_A, VAR_B, VAR_D, VAR_E, VAR_P)
                ENDIF
                ! YIELD_STRESS = YSTRS_POLY4(C1,C2,C3,C4,C0,EQ_PLAS)
                ! YIELD_SLOPE = YSLPE_POLY4(C1,C2,C3,C4,C0,EQ_PLAS)
!    
!
*------------------------ FOR RESIDUAL
*------------------------ FOR dRESIDUAL
                A0      = THREE_G*DG
                A00     = (1+(ALFA*ALFA/9.D0))
				A1      = LAMDA*(ALFA**2)*DG
				ZNN     = Z_NORMAL_NORM
                A3      = (DT/((RATE_MU*DG) + DT))**RATE_ETA
                A4      = (RATE_MU*RATE_ETA)/((RATE_MU*DG)+DT)
                SHATTR   = SIGMA_HAT
    !             SHATTR  = SQRT((SMISES**2)+((ALFA*S_HYDRO)**2))/
    !  *                    (SQRT(A00))
				S_HYDRO_NP1 = S_HYDRO*(1-A1/(THREE*A00*SHATTR*ZNN))
				SMISES_NP1  = SMISES*(1-A0/(A00*SHATTR*ZNN))
				SHATNP1     = SQRT((SMISES_NP1**2)+
     *				          ((ALFA*S_HYDRO_NP1)**2))/
     *                        (SQRT(A00))
                SIGMA_HAT_NP1 = SHATNP1
*------------------------
                RESIDUAL = SHATNP1*A3 - YIELD_STRESS
                d_RESIDUAL = -A3*(1.D0/(SHATTR*SHATNP1*A00*A00*ZNN))*
     *                       (SMISES*SMISES_NP1*THREE_G + (1/3.D0)*
     *                       LAMDA*(ALFA**4)*S_HYDRO*S_HYDRO_NP1)-
     *                       SHATNP1*A3*A4 - YIELD_SLOPE
*------------------------
                ! print*,'before-------',DG
				DG =	DG - RESIDUAL / d_RESIDUAL
                ! print*,'after--',DG
*------------------------
!
!
    !            PRINT*,'ITER,DG,EQ_PLAS,RES,dRES,ABS(RES/dRES),ZNN:',
    !  *          NEWTON_ITER,DG,EQ_PLAS,RESIDUAL,d_RESIDUAL,
    !  *          ABS(RESIDUAL/d_RESIDUAL),Z_NORMAL_NORM
    !             PRINT*,'ITER,DG,EQ_PLAS,YF,SOLDK4',
    !  *          NEWTON_ITER,DG,EQ_PLAS,YIELD_FUNC,STATEOLD(K,4)
!
                ! BOTH THE FOLLOWING CONDITIONS WORK. THE FIRST ONE IS MORE ACCURATE / ROBUST.                           
                TOLERANCE = 1E-8
                IF(ABS(RESIDUAL).LT.TOLERANCE)THEN
				! IF(ABS(RESIDUAL/d_RESIDUAL).LT.TOLERANCE)THEN
    !                 PRINT*,'ITER,DG,EQ_PLAS,YF,SOLDK4',
    !  *          NEWTON_ITER,DG,EQ_PLAS,YIELD_FUNC,STATEOLD(K,4)
                    ! PRINT*,'--------------------------CONVERGED'
                    ! PRINT*,''				
                
                    GOTO 300

                ELSE IF(NEWTON_ITER.GE.MAX_NEWTON_ITER)THEN
!                    PRINT*,'***Warning: Max iters reached.'
                    
                ENDIF 				
			ENDDO
            CALL CPU_TIME(TPROF4)
            TPROF_NEWTON = TPROF_NEWTON + (TPROF4 - TPROF3)
            TPROF_NEWTON_ITERS = TPROF_NEWTON_ITERS +
     *           MIN(NEWTON_ITER,MAX_NEWTON_ITER)
!
************************************************************************
* STEP 4: COMPUTE VARIABLES TO BE STORED FOR NEXT TIME INCREMENT
************************************************************************
*
				! COMPUTE PLASTIC STRAIN INCREMENTS USING CORRECT DG AND TRIAL NORMAL.
				! BECAUSE NORMAL REMAINS THE SAME AS MENTIONED ABOVE.		
 300            DO JJ = 1,NDIR+NSHR
					STRAININC_PLAS(JJ) = DG * Z_NORMAL_HAT(JJ)
				ENDDO

				TRACE_P = STRAININC_PLAS(1)
     &             		+ STRAININC_PLAS(2)
     &             		+ STRAININC_PLAS(3)
				
				! COMPUTE PLASTIC CORRECTOR STRESS INCREMENT TENSOR
				DO JJ = 1,NDIR
					D_SIGMA_PLAS_CORR(JJ) = TWO_G*STRAININC_PLAS(JJ)
     &                         		      + LAMDA*TRACE_P	
				ENDDO
				DO JJ = NDIR+1,NDIR+NSHR
					D_SIGMA_PLAS_CORR(JJ) = TWO_G*STRAININC_PLAS(JJ)
				ENDDO

				! COMPUTE ELASTIC STRAIN INCREMENT.
				! AND CORRECT STRESS INCREMENT.
				! AND UPDATED STRESS TENSOR
				DO JJ = 1,NDIR+NSHR
					STRAININC_ELAS(JJ) = STRAININC(K,JJ)
     &					 - STRAININC_PLAS(JJ)
	 				D_SIGMA(JJ) = D_SIGMA_ELAS_PRED(JJ)
     &					 - D_SIGMA_PLAS_CORR(JJ)
	 				SIGMA(JJ) = STRESSOLD(K,JJ) + D_SIGMA(JJ)
				ENDDO
!                
!
                ! DEQPLAS = (DG/Z_NORMAL_NORM)
                DEQPLAS = DG
				EQ_PLAS = STATEOLD(K,4) + DEQPLAS
!				
!
************************************************************************
* STEP 5: STORE/UPDATE STATE VARIABLES TO BE RECALLED IN NEXT TIME INCREMENT 
************************************************************************
*
				! STORE STRESSES FOR NEXT ITERATION.
				! STORE/UPDATE STRESS TENSOR. END SUBROUTINE.
            CALL CPU_TIME(TPROF3)
 200            DO JJ = 1, NDIR+NSHR
					STRESSNEW(K,JJ) = SIGMA(JJ)
				ENDDO
!				
                IF ((EQ_PLAS).LE.1E-6) THEN
                    ! USE ANALYTICALLY COMPUTED VALUES VIA LIMIT
                    YIELD_STRESS = VAR_A
                    YIELD_SLOPE  = - VAR_A*VAR_E*VAR_D
                ELSE
                    YIELD_STRESS = YSTRS(EQ_PLAS,
     *					       VAR_A, VAR_B, VAR_D, VAR_E, VAR_P)
                    YIELD_SLOPE  = YSLPE(EQ_PLAS,
     *					       VAR_A, VAR_B, VAR_D, VAR_E, VAR_P)
                ENDIF
                ! YIELD_STRESS = YSTRS_POLY4(C1,C2,C3,C4,C0,EQ_PLAS)
                ! YIELD_SLOPE = YSLPE_POLY4(C1,C2,C3,C4,C0,EQ_PLAS)
!    
!
                ! COMPUTE PK1 (NOMINAL STRESS) FROM CAUCHY STRESS: P = J*S*(TRANSPOSE(F^(-1))
                ! FORTRAN NOTATION: F(COL, ROW)
                ! USUAL MATRIX NOTATION: F(ROW, COL)
                ! SUBSTITUTING USUAL NOTATION DIRECTLY INTO FORTRAN NOTATION WILL DO THE TRANSPOSE DIRECTLY. HENCE THE NAME.
                ! DEFGRADNEW ABQ LIST IN USUAL NOTATION: 11, 22, 33, 12, 23, 31, 21, 32, 13
                F_TRANSPOSE(1,1) = DEFGRADNEW(K,1)
                F_TRANSPOSE(2,2) = DEFGRADNEW(K,2)
                F_TRANSPOSE(3,3) = DEFGRADNEW(K,3)
                F_TRANSPOSE(1,2) = DEFGRADNEW(K,4)
                F_TRANSPOSE(2,3) = DEFGRADNEW(K,5)
                F_TRANSPOSE(3,1) = DEFGRADNEW(K,6)
                F_TRANSPOSE(2,1) = DEFGRADNEW(K,7)
                F_TRANSPOSE(3,2) = DEFGRADNEW(K,8)
                F_TRANSPOSE(1,3) = DEFGRADNEW(K,9)
!
                F_TRANSPOSE_INV  = MAT_INV_3BY3(F_TRANSPOSE)
!
                ! SIGMA_MATX ABAQUS LIST IN USUAL NOTATION: 11, 22, 33, 12, 23, 31
                ! ONCE AGAIN, PUTTIN DIRECTLY WILL TRANSPOSE SIGMA. BUT NO PROBLEM. SIGMA IS CAUCHY STRESS. SYMMETRIC.
                SIGMA_MATX(1,1)  = SIGMA(1)
                SIGMA_MATX(2,2)  = SIGMA(2)
                SIGMA_MATX(3,3)  = SIGMA(3)
                SIGMA_MATX(1,2)  = SIGMA(4)
                SIGMA_MATX(2,3)  = SIGMA(5)
                SIGMA_MATX(3,1)  = SIGMA(6)
                SIGMA_MATX(2,1)  = SIGMA(4)
                SIGMA_MATX(3,2)  = SIGMA(5)
                SIGMA_MATX(1,3)  = SIGMA(6)
!
			    SIGMA_PK1_MATX   = DET(F_TRANSPOSE) * MATMUL(SIGMA_MATX,
     *                         F_TRANSPOSE_INV)
			
                ! STORE/UPDATE STATE VARIABLES. END SUBROUTINE.
				STATENEW(K,1)    = YIELD_STRESS
				STATENEW(K,2)    = YIELD_SLOPE
				STATENEW(K,3)    = DG
				STATENEW(K,4)    = EQ_PLAS

                STATENEW(K,5) 	 = SIGMA_PK1_MATX(1,1)
                STATENEW(K,6)	 = SIGMA_PK1_MATX(2,2)
                STATENEW(K,7)	 = SIGMA_PK1_MATX(3,3)
                STATENEW(K,8)	 = SIGMA_PK1_MATX(1,2)
                STATENEW(K,9)	 = SIGMA_PK1_MATX(2,3)
                STATENEW(K,10)	 = SIGMA_PK1_MATX(3,1)
                STATENEW(K,11)	 = SIGMA_PK1_MATX(2,1)
                STATENEW(K,12)	 = SIGMA_PK1_MATX(3,2)
                STATENEW(K,13)	 = SIGMA_PK1_MATX(1,3)
                STATENEW(K,14)	 = DET(F_TRANSPOSE)
!
                STATENEW(K,15)   = STATEOLD(K,15)  + STRAININC_PLAS(1)
                STATENEW(K,16)   = STATEOLD(K,16)  + STRAININC_PLAS(2)
                STATENEW(K,17)   = STATEOLD(K,17)  + STRAININC_PLAS(3)
                STATENEW(K,18)   = STATEOLD(K,18)  + STRAININC_PLAS(4)
                STATENEW(K,19)   = STATEOLD(K,19)  + STRAININC_PLAS(5)
                STATENEW(K,20)   = STATEOLD(K,20)  + STRAININC_PLAS(6)
!
                STATENEW(K,21)   = STATEOLD(K,21)+SIGMA_HAT_NP1*DEQPLAS                 ! WORK VIA SIGMA_HAT * DEQPLAS
                STATENEW(K,22)   = STATEOLD(K,22) + SOT_DDP_SOT(                        ! WORK FROM SIGMA:DSTRAIN_PLAS
     *                    VOIGT_TO_SOT(SIGMA),VOIGT_TO_SOT(
     *                    STRAININC_PLAS))
                STATENEW(K,23)   = ITER
                STATENEW(K,24)   = SIGMA_HAT

!
!
            CALL CPU_TIME(TPROF4)
            TPROF_UPDATE = TPROF_UPDATE + (TPROF4 - TPROF3)
* UPDATE THE SPECIFIC INTERNAL ENERGY -
            CALL CPU_TIME(TPROF5)
                IF ( NSHR .EQ. 1 ) THEN
                  STRESSPOWER = HALF * (
     *            ( STRESSOLD(K,1) + STRESSNEW(K,1) ) * STRAININC(K,1) +
     *            ( STRESSOLD(K,2) + STRESSNEW(K,2) ) * STRAININC(K,2) +
     *            ( STRESSOLD(K,3) + STRESSNEW(K,3) ) * STRAININC(K,3) +
     *            ( STRESSOLD(K,4) + STRESSNEW(K,4) ) * STRAININC(K,4) +
     *            TWO*(STRESSOLD(K,4) + STRESSNEW(K,4)) * STRAININC(K,4))
                ELSE
                  STRESSPOWER = HALF * (
     *            ( STRESSOLD(K,1) + STRESSNEW(K,1) ) * STRAININC(K,1) +
     *            ( STRESSOLD(K,2) + STRESSNEW(K,2) ) * STRAININC(K,2) +
     *            ( STRESSOLD(K,3) + STRESSNEW(K,3) ) * STRAININC(K,3) +
     *            TWO*( STRESSOLD(K,4) + STRESSNEW(K,4) )*STRAININC(K,4)+
     *            TWO*( STRESSOLD(K,5) + STRESSNEW(K,5) )*STRAININC(K,5)+
     *            TWO*( STRESSOLD(K,6) + STRESSNEW(K,6) )*STRAININC(K,6))
                END IF
                
                ENERINTERNNEW(K) = ENERINTERNOLD(K) + 
     *			   STRESSPOWER / DENSITY(K)
*
* UPDATE THE DISSIPATED INELASTIC SPECIFIC ENERGY -
               YIELDOLD = STATEOLD(K,1)
			   YIELDNEW = STATENEW(K,1)
               PLASTICWORKINC = HALF * ( YIELDOLD + YIELDNEW )*DEQPLAS
               ENERINELASNEW(K) = ENERINELASOLD(K)
     *              + PLASTICWORKINC / DENSITY(K)
            CALL CPU_TIME(TPROF2)
            TPROF_ENERGY = TPROF_ENERGY + (TPROF2 - TPROF5)
            ! END DO
         	! END IF
*
        ! WRITE(*,*) 'VUMAT EXECUTION DONE.*****************************'
 100    CONTINUE
        CALL CPU_TIME(TPROF2)
        TPROF_TOTAL = TPROF_TOTAL + (TPROF2 - TPROF0)
        TPROF_CALLS = TPROF_CALLS + 1

        IF (TPROF_CALLS .EQ. 10000) THEN
            WRITE(*,*) ' '
            WRITE(*,*) '================================================='
            WRITE(*,*) 'VUMAT FORTRAN PROFILER'
            WRITE(*,*) '================================================='
            WRITE(*,*) 'VUMAT calls              = ', TPROF_CALLS
            WRITE(*,*) 'Total VUMAT CPU time     = ', TPROF_TOTAL
            WRITE(*,*) 'Initialization/trial     = ', TPROF_INIT
            WRITE(*,*) 'Newton iteration         = ', TPROF_NEWTON
            WRITE(*,*) 'Post-Newton/state update = ', TPROF_UPDATE
            WRITE(*,*) 'Energy update            = ', TPROF_ENERGY
            IF (TPROF_PLASTIC .GT. 0) THEN
                WRITE(*,*) 'Plastic blocks            = ', TPROF_PLASTIC
                WRITE(*,*) 'Average Newton iterations = ',
     *            DBLE(TPROF_NEWTON_ITERS)/DBLE(TPROF_PLASTIC)
            ENDIF
            WRITE(*,*) '================================================='
            WRITE(*,*) ' '
        ENDIF
        RETURN
        CONTAINS
!-------
!
!-------
		FUNCTION HYD(A)
			DIMENSION A(6)
			REAL*8 HYD
			HYD = (A(1) + A(2) + A(3)) / 3.D0
      	RETURN
      	END FUNCTION
!-------
!
!-------
		FUNCTION DEV(A)
			DIMENSION A(6), TEMP(6), DEV(6)
			INTEGER I1
			DO I1 = 1, 3
				TEMP(I1)  = A(I1) - HYD(A)
			ENDDO
			DO I1 = 4, 6
				TEMP(I1)  = A(I1)
			ENDDO
			DEV = TEMP
      	RETURN
      	END FUNCTION
!-------
!
!-------
		FUNCTION VM(A)
			DIMENSION A(6)
			REAL*8 T1, T2, T3, T4, VM
         	T1    = (A(1) - A(2))**2
			T2    = (A(2) - A(3))**2
			T3    = (A(3) - A(1))**2
			T4    = 6*(A(4)**2 + A(5)**2 + A(6)**2)
			VM    = SQRT((T1 + T2 + T3 + T4)/2.D0)
		RETURN
		END FUNCTION
!-------
!
!-------
		FUNCTION SIGHAT(A, A8, ALFA)
			DIMENSION A(6)
			REAL*8 SIGHAT, MISES, A8, ALFA
         	MISES = VM(A)
			SIGHAT= SQRT(A8*((MISES**2)+((ALFA*HYD(A))**2)))
		RETURN
		END FUNCTION
!-------
!
!-------
        FUNCTION PSI(A, BETA)
			DIMENSION A(6)
			REAL*8 MISES, HYDRO, BETA
         	MISES = VM(A)
            HYDRO = HYD(A)
			PSI = SQRT( (MISES**2) + ( (BETA*HYDRO)**2 ) )
		RETURN
		END FUNCTION
!-------
!
!-------
        FUNCTION YSTRS(EHAT, VAR_A, VAR_B, VAR_D, VAR_E, VAR_P)
			REAL*8 YSTRS, EHAT, VAR_A, VAR_B, VAR_D, VAR_E, VAR_P
            YSTRS = VAR_A*EXP(EHAT*VAR_E
     &              *(EHAT - VAR_D)) + 
     &              (EHAT**(0.5))*VAR_B*
     &              LOG(EHAT + VAR_P)
		RETURN
		END FUNCTION
!-------
!
!-------
		FUNCTION YSLPE(EHAT, VAR_A, VAR_B, VAR_D, VAR_E, VAR_P)
			REAL*8 YSLPE, EHAT, VAR_A, VAR_B, VAR_D, VAR_E, VAR_P
            YSLPE = (EHAT**(0.5)*VAR_B)/
     &				(EHAT + VAR_P) + 
     &				(VAR_B*LOG(EHAT + VAR_P))/
     &				(2*EHAT**(0.5)) + VAR_A*
     &				EXP(EHAT*VAR_E*(EHAT - 
     &				VAR_D))*(VAR_E*(EHAT - 
     &				VAR_D) + EHAT*VAR_E)
        RETURN
        END FUNCTION
!-------
!
!-------
        FUNCTION YSTRS_POLY4(C1,C2,C3,C4,C0,EQ_PLAS)
            REAL*8 C1,C2,C3,C4,C0,EQ_PLAS,YSTRS_POLY4
			YSTRS_POLY4  = C1*(EQ_PLAS**4)
     *            		 + C2*(EQ_PLAS**3)
     *                   + C3*(EQ_PLAS**2)
     *                   + C4*(EQ_PLAS) + C0
        RETURN
        END FUNCTION
!-------
!
!-------
        FUNCTION YSLPE_POLY4(C1,C2,C3,C4,C0,EQ_PLAS)
            REAL*8 C1,C2,C3,C4,C0,EQ_PLAS,YSLPE_POLY4
            YSLPE_POLY4  = 4*C1*(EQ_PLAS**3)
     *            		 + 3*C2*(EQ_PLAS**2)
     *                   + 2*C3*(EQ_PLAS)
     *                   + C4
        RETURN
        END FUNCTION
!-------
!
!-------
		FUNCTION MAT_INV(dR)
			REAL*8, DIMENSION(2,2)::MAT_INV, dR
			REAL*8 DETINV
				DETINV 		 = 1/(dR(1,1)*dR(2,2) - dR(1,2)*dR(2,1))
				MAT_INV(1,1) = +DETINV * dR(2,2)
				MAT_INV(2,1) = -DETINV * dR(2,1)
				MAT_INV(1,2) = -DETINV * dR(1,2)
				MAT_INV(2,2) = +DETINV * dR(1,1)
!				
				!-------
				! FOR LOW VALUES OF MU AND ETA, THE FOLLOWING DERIVATIVES BECOME VERY LARGE ~ 1E+15 LEADING TO DETINV ~ 0.
				!-------
!				
				! PRINT*, dR(1,1), dR(2,1)
				! PRINT*,DETINV
				! PRINT*,''
!
			RETURN
			END FUNCTION
!-------
!
!-------
		FUNCTION MAT_INV_3BY3(A)
			REAL*8, DIMENSION(3,3)::MAT_INV_3BY3, A
			REAL*8 DETINV
			DETINV = 1/(A(1,1)*A(2,2)*A(3,3) - A(1,1)*A(2,3)*A(3,2)
     *             - A(1,2)*A(2,1)*A(3,3) + A(1,2)*A(2,3)*A(3,1)
     *			   + A(1,3)*A(2,1)*A(3,2) - A(1,3)*A(2,2)*A(3,1))
!
			MAT_INV_3BY3(1,1) = +DETINV*(A(2,2)*A(3,3)-A(2,3)*A(3,2))
			MAT_INV_3BY3(2,1) = -DETINV*(A(2,1)*A(3,3)-A(2,3)*A(3,1))
			MAT_INV_3BY3(3,1) = +DETINV*(A(2,1)*A(3,2)-A(2,2)*A(3,1))
			MAT_INV_3BY3(1,2) = -DETINV*(A(1,2)*A(3,3)-A(1,3)*A(3,2))
			MAT_INV_3BY3(2,2) = +DETINV*(A(1,1)*A(3,3)-A(1,3)*A(3,1))
			MAT_INV_3BY3(3,2) = -DETINV*(A(1,1)*A(3,2)-A(1,2)*A(3,1))
			MAT_INV_3BY3(1,3) = +DETINV*(A(1,2)*A(2,3)-A(1,3)*A(2,2))
			MAT_INV_3BY3(2,3) = -DETINV*(A(1,1)*A(2,3)-A(1,3)*A(2,1))
			MAT_INV_3BY3(3,3) = +DETINV*(A(1,1)*A(2,2)-A(1,2)*A(2,1))
		END FUNCTION
!-------
!
!-------
		FUNCTION DET(A)
			REAL*8, DIMENSION(3,3)::A
			REAL*8 DET
			DET = A(1,1)*A(2,2)*A(3,3) - A(1,1)*A(2,3)*A(3,2)
     *          - A(1,2)*A(2,1)*A(3,3) + A(1,2)*A(2,3)*A(3,1)
     *          + A(1,3)*A(2,1)*A(3,2) - A(1,3)*A(2,2)*A(3,1)
		END FUNCTION
!-------
!
!-------
        ! DOUBLE DOT PRODUCT OF A SECOND ORDER TENSOR WITH ANOTHER SECOND ORDER TENSOR
        FUNCTION SOT_DDP_SOT(SOT_A, SOT_B)
            INTEGER J, K
            DIMENSION SOT_A(3, 3), SOT_B(3,3)
            REAL*8 SOT_DDP_SOT
!         
            DO J = 1, 3
                DO K = 1, 3
                        SOT_DDP_SOT = SOT_DDP_SOT +
     *                                SOT_A(J,K) * SOT_B(J,K)
                ENDDO
            ENDDO
        RETURN
        END FUNCTION
!-------
!
!-------
        ! CONVERTING VOIGT NOTATION TO TENSOR / MATRIX NOTATION
        ! ORDER OF COMPONENTS IN ABAQUS: 11, 22, 33, 12, 13, 23
        ! SEARCH "Convention used for stress and strain components"...
        ! IN ABAQUS DOCUMENTATION ANALYSIS MANUAL SECTION 1.2.2
        FUNCTION VOIGT_TO_SOT(A)
            DIMENSION A(6), B(3, 3), VOIGT_TO_SOT(3,3)

            B(1,1) = A(1)
            B(2,2) = A(2)
            B(3,3) = A(3)
            
            B(1,2) = A(4)
            B(2,1) = A(4)
            
            B(1,3) = A(5)
            B(3,1) = A(5)
            
            B(2,3) = A(6)
            B(3,2) = A(6)

            VOIGT_TO_SOT = B
        RETURN
        END FUNCTION
!-------
!
!-------
		END
!
