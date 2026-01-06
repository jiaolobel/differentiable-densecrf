# distutils: language = c++
# cython: language_level = 3

from libcpp cimport bool

cdef extern from "diffpermutohedral_nonrev.h":
    cdef cppclass Permutohedral:
        Permutohedral(int N, int d) except +
        void init(const float *feature) except +
        void compute(const float *inp, const int value_size, const bool reversal, float *out) except +
        void ffcompute(const double *inp, const int value_size, const bool reversal, double *out) except +
        void ffgradient(const double *dout, const int vd, const bool reversal, double *dinp) except +
        void ffgradient_nonrev(const double *dout, const int vd, const bool reversal, double *dinp) except +
        void gradient(const float *dout, const int vd, const bool reversal, float *dinp) except +
        void eval_ffcompute_numerical_gradient(double *inp, const int vd, const bool reversal, const double *dout, double *gradinp) except +
        void eval_compute_numerical_gradient(float *inp, const int vd, const bool reversal, const float *dout, float *gradinp) except +
        

cdef class PyDiffPermutohedral:
    cdef Permutohedral *lattice

    def __cinit__(self, int N, int d) -> None:
        self.lattice = new Permutohedral(N, d)

    def __dealloc__(self):
        del self.lattice

    def init(self, float[:] feature):
        self.lattice.init(&feature[0])

    def compute(self, float[:] inp, int value_size, bool reversal, float[:] out):
        self.lattice.compute(&inp[0], value_size, reversal, &out[0])

    def ffcompute(self, double[:] inp, int value_size, bool reversal, double[:] out):
        self.lattice.ffcompute(&inp[0], value_size, reversal, &out[0])

    def ffgradient(self, double[:] dout, int vd, bool reversal, double[:] dinp):
        self.lattice.ffgradient(&dout[0], vd, reversal, &dinp[0])

    def ffgradient_nonrev(self, double[:] dout, int vd, bool reversal, double[:] dinp):
        self.lattice.ffgradient_nonrev(&dout[0], vd, reversal, &dinp[0])

    def gradient(self, float[:] dout, int vd, bool reversal, float[:] dinp):
        self.lattice.gradient(&dout[0], vd, reversal, &dinp[0])

    def eval_ffcompute_numerical_gradient(self, double[:] inp, int vd, bool reversal, double[:] dout, double[:] gradinp):
        self.lattice.eval_ffcompute_numerical_gradient(&inp[0], vd, reversal, &dout[0], &gradinp[0])

    def eval_compute_numerical_gradient(self, float[:] inp, int vd, bool reversal, float[:] dout, float[:] gradinp):
        self.lattice.eval_compute_numerical_gradient(&inp[0], vd, reversal, &dout[0], &gradinp[0])
        