# cd ~/Work_old/foam_2d_analysis_fenics/src/foamwave
# rm -f vumat.o vumat_pywrap.o libvumat.so
# gfortran -O2 -g -fPIC -shared -ffixed-line-length-none -fdefault-real-8 -fdefault-double-8 vumat_old_updated_associative.f vumat_pywrap.f90 -o libvumat.so
# nm -D libvumat.so | grep vumat_pywrap
# cd ../

rm -f vumat.o vumat_pywrap.o libvumat.so && \
gfortran -O2 -g -fPIC -shared \
    -ffixed-line-length-none \
    -fdefault-real-8 \
    -fdefault-double-8 \
    vumat_profiled_latest.f \
    vumat_pywrap.f90 \
    -o libvumat.so && \
nm -D libvumat.so | grep vumat_pywrap
cd ../