#include <cmath>
#include <iostream>
#include <stdbool.h>
#include <string.h>
#include <vector>

using namespace std;

// int M_ = 5;
// int vd_ = 2;
// int pd_ = 1;
// int pd1_ = pd_ + 1;

const int M_ = 5;
const int vd_ = 1;
const int pd_ = 5;
const int pd1_ = pd_ + 1;

int blur_neighbors_[pd1_ * M_ * 2] = {
    0,
};

void gen_bneighbors(int *blur_neighbors_) {
    for (int j = 0; j < pd1_; j++) {
        for (int i = 0; i < M_ + 2; i++) {
            blur_neighbors_[j * M_ * 2 + i * 2 + 0] = rand() % (M_) + 1;
            blur_neighbors_[j * M_ * 2 + i * 2 + 1] = rand() % (M_) + 1;

            printf("n1: %d, n2: %d\n", blur_neighbors_[j * M_ * 2 + i * 2 + 0],
                   blur_neighbors_[j * M_ * 2 + i * 2 + 1]);
        }
    }
}

void gen_inp(double *x) {
    for (int i = 0; i < M_ + 2; i++) {
        for (int v = 0; v < vd_; v++) {
            x[i * vd_ + v] = rand() % 10;
        }
    }
}

void gen_df(double *dblur) {
    for (int i = 0; i < M_; i++) {
        for (int v = 0; v < vd_; v++) {
            dblur[(i + 1) * vd_ + v] = rand() % 10;
        }
    }
}

// void blur(const double *inp, double *out) {
//     double *value = new double[(M_ + 2) * vd_];
//     double *buffer = new double[(M_ + 2) * vd_];
//     fill(buffer, buffer + (M_ + 2) * vd_, 0.0);

//     for (int i = 0; i < M_ + 2; i++) {
//         for (int v = 0; v < vd_; v++) {
//             value[i * vd_ + v] = inp[i * vd_ + v];
//         }
//     }

//     // Blurring
//     for (int j = 0; j < pd1_; j++) {
//         for (int i = 0; i < M_; i++) {
//             int n1 = blur_neighbors_[j * M_ * 2 + i * 2 + 0];
//             int n2 = blur_neighbors_[j * M_ * 2 + i * 2 + 1];
//             for (int v = 0; v < vd_; v++) {
//                 buffer[(i + 1) * vd_ + v] =
//                     value[(i + 1) * vd_ + v] +
//                     0.5 * (value[n1 * vd_ + v] + value[n2 * vd_ + v]);
//             }
//         }

//         // results should be used for the next convolution.
//         double *tmp = buffer;
//         buffer = value;
//         value = tmp;
//     }

//     for (int i = 0; i < M_ + 2; i++) {
//         for (int v = 0; v < vd_; v++) {
//             out[i * vd_ + v] = value[i * vd_ + v];
//         }
//     }

//     delete[] buffer;
//     delete[] value;
// }

void blur(const double *inp, double *out) {
    double *buffer = new double[(M_ + 2) * vd_];
    fill(buffer, buffer + (M_ + 2) * vd_, 0.0);

    for (int i = 0; i < M_ + 2; i++) {
        for (int v = 0; v < vd_; v++) {
            out[i * vd_ + v] = inp[i * vd_ + v];
        }
    }

    // Blurring
    for (int j = 0; j < pd1_; j++) {
        for (int i = 0; i < M_; i++) {
            int n1 = blur_neighbors_[j * M_ * 2 + i * 2 + 0];
            int n2 = blur_neighbors_[j * M_ * 2 + i * 2 + 1];
            for (int v = 0; v < vd_; v++) {
                buffer[(i + 1) * vd_ + v] =
                    out[(i + 1) * vd_ + v] +
                    0.5 * (out[n1 * vd_ + v] + out[n2 * vd_ + v]);
            }
        }

        // results should be used for the next convolution.
        // double *tmp = buffer;
        // buffer = value;
        // value = tmp;
        for (int i = 0; i < M_; i++) {
            for (int v = 0; v < vd_; v++) {
                out[(i + 1) * vd_ + v] = buffer[(i + 1) * vd_ + v];
            }
        }
    }

    // for (int i = 0; i < M_ + 2; i++) {
    //     for (int v = 0; v < vd_; v++) {
    //         out[i * vd_ + v] = value[i * vd_ + v];
    //     }
    // }

    delete[] buffer;
}

void nblur(const double *inp, double *out) {
    double *buffer = new double[(M_ + 2) * vd_];

    for (int i = 0; i < M_ + 2; i++) {
        for (int v = 0; v < vd_; v++) {
            out[i * vd_ + v] = inp[i * vd_ + v];
        }
    }

    for (int j = 0; j < pd1_; j++) {
        for (int i = 0; i < M_; i++) {
            for (int v = 0; v < vd_; v++) {
                buffer[(i + 1) * vd_ + v] =
                    out[(i + 1) * vd_ + v] +
                    0.5 * (out[i * vd_ + v] + out[(i + 2) * vd_ + v]);
            }
        }
        for (int i = 0; i < M_ + 2; i++) {
            for (int v = 0; v < vd_; v++) {
                out[i * vd_ + v] = buffer[i * vd_ + v];
            }
        }
    }

    delete[] buffer;
}

void dnblur_dx(const double *dout, double *dinp) {
    double *dbuffer = new double[(M_ + 2) * vd_];

    for (int i = 0; i < M_ + 2; i++) {
        for (int v = 0; v < vd_; v++) {
            dinp[i * vd_ + v] = dout[i * vd_ + v];
        }
    }

    for (int j = pd_; j >= 0; j--) {
        fill(dbuffer, dbuffer + (M_ + 2) * vd_, 0.0);
        for (int i = 0; i < M_; i++) {
            for (int v = 0; v < vd_; v++) {
                dbuffer[(i + 0) * vd_ + v] += 0.5 * dinp[(i + 1) * vd_ + v];
                dbuffer[(i + 2) * vd_ + v] += 0.5 * dinp[(i + 1) * vd_ + v];
                dbuffer[(i + 1) * vd_ + v] += 1.0 * dinp[(i + 1) * vd_ + v];
            }
        }
        for (int i = 0; i < M_ + 2; i++) {
            for (int v = 0; v < vd_; v++) {
                dinp[i * vd_ + v] = dbuffer[i * vd_ + v];
            }
        }
    }

    delete[] dbuffer;
}

void dblur_dx(const double *dout, double *dinp) {
    // double *dvalue = new double[(M_ + 2) * vd_];
    double *dbuffer = new double[(M_ + 2) * vd_];

    for (int i = 0; i < M_ + 2; i++) {
        for (int v = 0; v < vd_; v++) {
            dinp[i * vd_ + v] = dout[i * vd_ + v];
        }
    }

    for (int j = pd_; j >= 0; j--) {
        fill(dbuffer, dbuffer + (M_ + 2) * vd_, 0.0);

        for (int i = 0; i < M_; i++) {
            int n1 = blur_neighbors_[j * M_ * 2 + i * 2 + 0];
            int n2 = blur_neighbors_[j * M_ * 2 + i * 2 + 1];

            for (int v = 0; v < vd_; v++) {
                dbuffer[n1 * vd_ + v] += 0.5 * dinp[(i + 1) * vd_ + v];
                dbuffer[n2 * vd_ + v] += 0.5 * dinp[(i + 1) * vd_ + v];
                dbuffer[(i + 1) * vd_ + v] += dinp[(i + 1) * vd_ + v];
            }
        }
        for (int i = 0; i < M_ + 2; i++) {
            for (int v = 0; v < vd_; v++) {
                dinp[i * vd_ + v] = dbuffer[i * vd_ + v];
            }
        }
    }

    delete[] dbuffer;
}

// void dblur_dx(const double *dout, double *dinp) {
//     // v2
//     double *dbuffer = new double[(M_ + 2) * vd_];

//     for (int i = 0; i < M_ + 2; i++) {
//         for (int v = 0; v < vd_; v++) {
//             dinp[i * vd_ + v] = dout[i * vd_ + v];
//         }
//     }

//     for (int j = pd_; j >= 0; j--) {
//         fill(dbuffer, dbuffer + (M_ + 2) * vd_, 0.0);
//         for (int i = 0; i < M_; i++) {
//             int n1 = blur_neighbors_[j * M_ * 2 + i * 2 + 0];
//             int n2 = blur_neighbors_[j * M_ * 2 + i * 2 + 1];

//             for (int v = 0; v < vd_; v++) {
//                 // dbuffer[n1 * vd_ + v] += 0.5;
//                 // dbuffer[n2 * vd_ + v] += 0.5;
//                 // dbuffer[(i + 1) * vd_ + v] += 1;
//             }
//         }
//         // for (int i = 0; i < M_; i++) {
//         //     for (int v = 0; v < vd_; v++) {
//         //         dinp[(i + 1) * vd_ + v] *= dbuffer[(i + 1) * vd_ + v];
//         //     }
//         // }
//     }

//     delete[] dbuffer;
// }

void eval_numerical_gradient_array(void (*f)(const double *x, double *y),
                                   double *x, const double *df, double *gradx) {

    double h = 1e-5;
    double *pos = new double[(M_ + 2) * vd_];
    fill(pos, pos + (M_ + 2) * vd_, 0.0);
    double *neg = new double[(M_ + 2) * vd_];
    fill(neg, neg + (M_ + 2) * vd_, 0.0);

    for (int i = 0; i < M_ + 2; i++) {
        for (int v = 0; v < vd_; v++) {
            double oldval = x[i * vd_ + v];
            x[i * vd_ + v] = oldval + h;
            f(x, pos);
            x[i * vd_ + v] = oldval - h;
            f(x, neg);
            x[i * vd_ + v] = oldval;

            double summ = 0;
            for (int i2 = 0; i2 < M_ + 2; i2++) {
                for (int v2 = 0; v2 < vd_; v2++) {
                    summ += (pos[i2 * vd_ + v2] - neg[i2 * vd_ + v2]) *
                            df[i2 * vd_ + v2];
                }
            }
            gradx[i * vd_ + v] = summ / (2 * h);
        }
    }

    delete[] pos;
    delete[] neg;
}

void rel_error(const double *x, const double *y) {
    double err = -1e+6;
    for (int i = 0; i < M_ + 2; i++) {
        for (int v = 0; v < vd_; v++) {
            double tmp;
            double numerator = abs(x[i * vd_ + v] - y[i * vd_ + v]);
            double denominator = abs(x[i * vd_ + v]) + abs(y[i * vd_ + v]);

            if (denominator > 1e-8) {
                tmp = numerator / denominator;
            } else {
                tmp = numerator / 1e-8;
            }

            if (tmp > err) {
                err = tmp;
            }
        }
    }

    printf("relative error: %e\n", err);
}

void square(const double *x, double *y) {
    for (int i = 0; i < M_ + 2; i++) {
        for (int v = 0; v < vd_; v++) {
            y[i * vd_ + v] = x[i * vd_ + v] * x[i * vd_ + v];
        }
    }
}

void dsquare_dx(const double *x, const double *dsquare, double *dx) {
    for (int i = 0; i < M_ + 2; i++) {
        for (int v = 0; v < vd_; v++) {
            dx[i * vd_ + v] = 2 * x[i * vd_ + v] * dsquare[i * vd_ + v];
        }
    }
}

void print(const char *name, const double *x) {
    printf("%s\n", name);
    for (int i = 0; i < M_ + 2; i++) {
        for (int v = 0; v < vd_; v++) {
            printf("%f ", x[i * vd_ + v]);
        }
    }
    printf("\n");
}

int main() {
    // double x[(M_ + 2) * vd_] = {1, 2, 3, 4};
    // double y[(M_ + 2) * vd_];

    // square(x, y);

    // print("x", x);
    // print("y", y);

    // double dx[(M_ + 2) * vd_], gradx[(M_ + 2) * vd_];
    // double dsquare[(M_ + 2) * vd_] = {1, 1, 1, 1};

    // dsquare_dx(x, dsquare, dx);
    // eval_numerical_gradient_array(square, x, dsquare, gradx);

    // print("dx", dx);
    // print("gradx", gradx);
    // rel_error(dx, gradx);

    gen_bneighbors(blur_neighbors_);
    printf("gen_bneighbors\n");

    double x[(M_ + 2) * vd_] = {1, 2, 3, 4, 5, 6, 7};
    double y[(M_ + 2) * vd_];

    gen_inp(x);
    printf("gen_inp\n");

    blur(x, y);
    printf("blur\n");

    print("x", x);
    print("y", y);

    double dx[(M_ + 2) * vd_], gradx[(M_ + 2) * vd_];
    double dblur[(M_ + 2) * vd_] = {0};

    gen_df(dblur);
    print("dblur", dblur);

    dblur_dx(dblur, dx);
    eval_numerical_gradient_array(blur, x, dblur, gradx);

    print("dx", dx);
    print("gradx", gradx);
    rel_error(dx, gradx);

    // dnblur_dx(dblur, dx);
    // eval_numerical_gradient_array(nblur, x, dblur, gradx);
    // print("dx", dx);
    // print("gradx", gradx);
    // rel_error(dx, gradx);
}
