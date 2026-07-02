// 2025.01.06 create `ffgradient` and `gradient`.

#ifndef PERMUTOHEDRAL_H
#define PERMUTOHEDRAL_H

#include <iostream>
#include <stdbool.h>
#include <string.h>
#include <vector>

#include <thread>

using namespace std;

class Permutohedral {
  private:
    int N_ = 0, d_ = 0, d1_ = 0, M_ = 0;
    float alpha_ = 0.f;

    int n_thread_ = 1;
    int tN_ = 0;

    bool reversal_ = false;

    int *os_ = NULL;
    float *ws_ = NULL;

    int *blur_neighbors_ = NULL;

  public:
    Permutohedral(int N, int d, int n_thread = 1, bool reversal = false);

    // Sequential computation
    void seqinit(const float *feature);
    void seqcompute(const float *inp, const int vd, float *out);
    void seqgradient(const float *dout, const int vd, float *dinp);

    void ffseqcompute(const double *inp, const int vd,
                      double *out); // for double data
    void ffseqgradient(const double *dout, const int vd,
                       double *dinp); // for double data

    // Multi-thread computation
    void tinit(const float *tfeature, int threadi, short *tkey);
    void mtinit(const float *feature);
    void mtcompute(const float *inp, const int vd, float *out);

    // 2026.06.26 Multi-thread gradient for float data
    void mtgradient(const float *dout, const int vd, float *dinp);
    // 2026.06.29 Multi-thread gradient for double data
    void ffmtgradient(const double *dout, const int vd, double *dinp);

    // For validation
    void eval_ffseqcompute_numerical_gradient(double *inp, const int vd,
                                              const double *dout,
                                              double *gradinp);
    void eval_seqcompute_numerical_gradient(float *inp, const int vd,
                                            const float *dout, float *gradinp);
    // For validation
    void mteval_ffseqcompute_numerical_gradient(const double *inp, const int vd,
                                                const double *dout,
                                                double *gradinp);

    void delete_blurneighbors_();

    ~Permutohedral();
};

#endif