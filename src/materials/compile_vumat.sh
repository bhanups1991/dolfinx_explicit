# # remove old compiled code
# rm -f vumat.o vumat_pywrap.o libvumat.so && \

# # fresh compilation with double precision
# gfortran -O2 -g -fPIC -shared \
#     -ffixed-line-length-none \
#     -fdefault-real-8 \
#     -fdefault-double-8 \
#     vumat_profiled_latest.f \
#     vumat_pywrap.f90 \
#     -o libvumat.so && \
# nm -D libvumat.so | grep vumat_pywrap
# cd ../




cd src/materials/

rm -f vumat_df.o vumat_pywrap.o libvumat.so && \

gfortran -O3 -fopenmp -fPIC -shared \
    -ffixed-line-length-none \
    -fdefault-real-8 \
    -fdefault-double-8 \
    vumat_df.f \
    vumat_pywrap.f90 \
    -o libvumat.so && \
nm -D libvumat.so | grep vumat_pywrap
echo 'vumat_df compiled'

gfortran -O3 -fopenmp -fPIC -shared \
    -ffixed-line-length-none \
    -fdefault-real-8 \
    -fdefault-double-8 \
    vumat_jc.f vumat_pywrap.f90 \
    -o libvumat_jc.so
nm -D libvumat_jc.so | grep vumat_pywrap
echo 'vumat_jc compiled'

gfortran -O3 -fopenmp -fPIC -shared \
    -ffixed-line-length-none \
    -fdefault-real-8 \
    -fdefault-double-8 \
    vumat_nh.f vumat_pywrap.f90 \
    -o libvumat_nh.so
nm -D libvumat_nh.so | grep vumat_pywrap
echo 'vumat_nh compiled'

cd ../..

