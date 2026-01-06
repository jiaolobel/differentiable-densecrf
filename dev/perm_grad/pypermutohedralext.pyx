# distutils: language = c++
# cython: language_level = 3

from libcpp cimport bool

cdef extern from "permutohedralext.h":
    cdef cppclass Permutohedral:
        int M_
        Permutohedral(int N, int d, int *os, float *ws, int *blur_neighbors) except +
        void init(const float *feature) except +
        void compute(const float *inp, const int value_size, const bool reversal, float *out) except +
        void splat(const double *inp, const int value_size, double *value) except +
        void dsplat_dx(const double *dvalue, const int value_size, double *dinp) except +
        void blur(double *value, const int value_size, const bool reversal) except +
        void dblur_dx(double *dvalue, const int value_size, const bool reversal) except +
        void slice(const double *value, const int value_size, double *out) except + 
        void dslice_dx(const double *dout, const int value_size, double *dvalue) except +

cdef class PyPermutohedralExt:
    cdef Permutohedral *lattice

    def __cinit__(self, int N, int d, int[:] os, float[:] ws, int[:] blur_neighbors) -> None:
        self.lattice = new Permutohedral(N, d, &os[0], &ws[0], &blur_neighbors[0])

    def __dealloc__(self):
        del self.lattice

    def get_M_(self):
        return self.lattice.M_

    def init(self, float[:] feature):
        self.lattice.init(&feature[0])

    def compute(self, float[:] inp, int value_size, bool reversal, float[:] out):
        self.lattice.compute(&inp[0], value_size, reversal, &out[0])

    def splat(self, double[:] inp, int value_size, double[:] value):
        self.lattice.splat(&inp[0], value_size, &value[0])
    
    def dsplat_dx(self, double[:] dvalue, int value_size, double[:] dinp):
        self.lattice.dsplat_dx(&dvalue[0], value_size, &dinp[0])

    def blur(self, double[:] value, int value_size, bool reversal):
        self.lattice.blur(&value[0], value_size, reversal)

    def dblur_dx(self, double[:] dvalue, int value_size, bool reversal):
        self.lattice.dblur_dx(&dvalue[0], value_size, reversal)

    def slice(self, double[:] value, int value_size, double[:] out):
        self.lattice.slice(&value[0], value_size, &out[0])

    def dslice_dx(self, double[:] dout, int value_size, double[:] dvalue):
        self.lattice.dslice_dx(&dout[0], value_size, &dvalue[0])
        