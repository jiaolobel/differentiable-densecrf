# distutils: language = c++
# cython: language_level = 3
# distutils: sources = [diffpermutohedralx.cpp, ]

from libcpp cimport bool

cdef extern from "diffpermutohedralx.h":
    cdef cppclass Permutohedral:
        Permutohedral(int N, int d, int n_thread, bool reversal) except +

        # Sequential computation
        void seqinit(const float *feature) except +
        void seqcompute(const float *inp, const int vd, float *out) except +
        void seqgradient(const float *dout, const int vd, float *dinp) except +

        void ffseqcompute(const double *inp, const int vd, double *out) except + 
        void ffseqgradient(const double *dout, const int vd, double *dinp) except + 

        # Multi-thread computation
        void mtinit(const float *feature) except +
        void mtcompute(const float *inp, const int vd, float *out) except +

        # Multi-thread gradient
        void mtgradient(const float *dout, const int vd, float *dinp) except +
        void ffmtgradient(const double *dout, const int vd, double *dinp) except +

        # For validation
        void eval_ffseqcompute_numerical_gradient(double *inp, const int vd, const double *dout, double *gradinp) except +
        void eval_seqcompute_numerical_gradient(float *inp, const int vd, const float *dout, float *gradinp) except +
        void mteval_ffseqcompute_numerical_gradient(const double *inp, const int vd, const double *dout, double *gradinp) except +
        

cdef class PyPermutohedral:
    cdef Permutohedral *lattice

    def __cinit__(self, int N, int d, int n_thread, bool reversal) -> None:
        self.lattice = new Permutohedral(N, d, n_thread, reversal)

    def __dealloc__(self):
        del self.lattice

    def seqinit(self, float[:] feature):
        self.lattice.seqinit(&feature[0])

    def seqcompute(self, float[:] inp, int vd, float[:] out):
        self.lattice.seqcompute(&inp[0], vd, &out[0])

    def seqgradient(self, float[:] dout, int vd, float[:] dinp):
        self.lattice.seqgradient(&dout[0], vd, &dinp[0])
    
    def ffseqcompute(self, double[:] inp, int vd, double[:] out):
        self.lattice.ffseqcompute(&inp[0], vd, &out[0])

    def ffseqgradient(self, double[:] dout, int vd, double[:] dinp):
        self.lattice.ffseqgradient(&dout[0], vd, &dinp[0])

    # multi-thread init and compute
    def mtinit(self, float[:] feature):
        self.lattice.mtinit(&feature[0])

    def mtcompute(self, float[:] inp, int vd, float[:] out):
        self.lattice.mtcompute(&inp[0], vd, &out[0])

    # multi-thread gradient
    def mtgradient(self, float[:] dout, int vd, float[:] dinp):
        self.lattice.mtgradient(&dout[0], vd, &dinp[0])

    def ffmtgradient(self, double[:] dout, int vd, double[:] dinp):
        self.lattice.ffmtgradient(&dout[0], vd, &dinp[0])

    def eval_ffseqcompute_numerical_gradient(self, double[:] inp, int vd, double[:] dout, double[:] gradinp):
        self.lattice.eval_ffseqcompute_numerical_gradient(&inp[0], vd, &dout[0], &gradinp[0])

    def eval_seqcompute_numerical_gradient(self, float[:] inp, int vd, float[:] dout, float[:] gradinp):
        self.lattice.eval_seqcompute_numerical_gradient(&inp[0], vd, &dout[0], &gradinp[0])

    def mteval_ffseqcompute_numerical_gradient(self, double[:] inp, int vd, double[:] dout, double[:] gradinp):
        self.lattice.mteval_ffseqcompute_numerical_gradient(&inp[0], vd, &dout[0], &gradinp[0])