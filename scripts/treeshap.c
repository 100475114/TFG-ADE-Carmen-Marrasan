/*
 * TreeSHAP "path-dependent" (Lundberg et al., 2018/2020, Algorithm 2) para
 * árboles de scikit-learn. Es el mismo algoritmo que usa el paquete shap
 * (TreeExplainer) y fasttreeshap (algorithm="v1") en los notebooks del paper.
 * Se implementa en C porque shap no se puede instalar en el entorno.
 *
 * Compilación (automática desde treeshap.py): gcc -O3 -fopenmp -shared -fPIC treeshap.c -o libtreeshap_c.so
 */
#include <stdlib.h>
#include <string.h>

typedef struct {
    int feature_index;
    double zero_fraction;
    double one_fraction;
    double pweight;
} PathElement;

typedef struct {
    const int *left, *right, *feature;
    const double *threshold, *value, *cover;
} Tree;

static void extend_path(PathElement *up, int ud, double zf, double of, int fi) {
    up[ud].feature_index = fi;
    up[ud].zero_fraction = zf;
    up[ud].one_fraction = of;
    up[ud].pweight = (ud == 0 ? 1.0 : 0.0);
    for (int i = ud - 1; i >= 0; i--) {
        up[i + 1].pweight += of * up[i].pweight * (i + 1) / (double)(ud + 1);
        up[i].pweight = zf * up[i].pweight * (ud - i) / (double)(ud + 1);
    }
}

static void unwind_path(PathElement *up, int ud, int pi) {
    const double of = up[pi].one_fraction;
    const double zf = up[pi].zero_fraction;
    double next = up[ud].pweight;
    for (int i = ud - 1; i >= 0; --i) {
        if (of != 0) {
            const double tmp = up[i].pweight;
            up[i].pweight = next * (ud + 1) / ((i + 1) * of);
            next = tmp - up[i].pweight * zf * (ud - i) / (double)(ud + 1);
        } else {
            up[i].pweight = (up[i].pweight * (ud + 1)) / (zf * (ud - i));
        }
    }
    for (int i = pi; i < ud; ++i) {
        up[i].feature_index = up[i + 1].feature_index;
        up[i].zero_fraction = up[i + 1].zero_fraction;
        up[i].one_fraction = up[i + 1].one_fraction;
    }
}

static double unwound_path_sum(const PathElement *up, int ud, int pi) {
    const double of = up[pi].one_fraction;
    const double zf = up[pi].zero_fraction;
    double next = up[ud].pweight;
    double total = 0;
    for (int i = ud - 1; i >= 0; --i) {
        if (of != 0) {
            const double tmp = next * (ud + 1) / ((i + 1) * of);
            total += tmp;
            next = up[i].pweight - tmp * zf * ((ud - i) / (double)(ud + 1));
        } else if (zf != 0) {
            total += (up[i].pweight / zf) / ((ud - i) / (double)(ud + 1));
        }
    }
    return total;
}

static void recurse(const Tree *t, const double *x, double *phi, int node, int ud,
                    PathElement *parent_up, double pzf, double pof, int pfi,
                    int condition, int cond_feature, double cond_fraction) {
    if (cond_fraction == 0) return;
    PathElement *up = parent_up + ud + 1;
    memcpy(up, parent_up, sizeof(PathElement) * (ud + 1));
    if (condition == 0 || cond_feature != pfi) {
        extend_path(up, ud, pzf, pof, pfi);
    }
    const int split = t->feature[node];
    if (t->left[node] < 0) {  /* hoja */
        for (int i = 1; i <= ud; ++i) {
            const double w = unwound_path_sum(up, ud, i);
            const PathElement *el = &up[i];
            phi[el->feature_index] += w * (el->one_fraction - el->zero_fraction) * t->value[node] * cond_fraction;
        }
        return;
    }
    /* scikit-learn: x <= umbral -> hijo izquierdo */
    const int hot = (x[split] <= t->threshold[node]) ? t->left[node] : t->right[node];
    const int cold = (hot == t->left[node]) ? t->right[node] : t->left[node];
    const double w = t->cover[node];
    const double hzf = t->cover[hot] / w;
    const double czf = t->cover[cold] / w;
    double izf = 1, iof = 1;
    int pi = 0;
    for (; pi <= ud; ++pi) if (up[pi].feature_index == split) break;
    if (pi != ud + 1) {
        izf = up[pi].zero_fraction;
        iof = up[pi].one_fraction;
        unwind_path(up, ud, pi);
        ud -= 1;
    }
    double hcf = cond_fraction, ccf = cond_fraction;
    if (condition > 0 && split == cond_feature) {
        ccf = 0;
        ud -= 1;
    } else if (condition < 0 && split == cond_feature) {
        hcf *= hzf;
        ccf *= czf;
        ud -= 1;
    }
    recurse(t, x, phi, hot, ud + 1, up, hzf * izf, iof, split, condition, cond_feature, hcf);
    recurse(t, x, phi, cold, ud + 1, up, czf * izf, 0, split, condition, cond_feature, ccf);
}

static void tree_shap(const Tree *t, int maxd, const double *x, double *phi,
                      int condition, int cond_feature, PathElement *buf) {
    (void)maxd;
    recurse(t, x, phi, 0, 0, buf, 1, 1, -1, condition, cond_feature, 1);
}

/*
 * Valores SHAP de un conjunto de árboles (suma de las contribuciones de cada
 * árbol multiplicada por scale: 1/n_árboles en un random forest, learning rate
 * en gradient boosting). phi: N x M (sin término de sesgo).
 */
void shap_values(int n_trees, const int *offsets, const int *maxdepth,
                 const int *left, const int *right, const int *feature,
                 const double *threshold, const double *value, const double *cover,
                 const double *X, int N, int M, double scale, double *phi) {
    #pragma omp parallel
    {
        int maxd_all = 0;
        for (int k = 0; k < n_trees; ++k) if (maxdepth[k] > maxd_all) maxd_all = maxdepth[k];
        const int maxd = maxd_all + 2;
        PathElement *buf = (PathElement *)malloc(sizeof(PathElement) * (((maxd * (maxd + 1)) / 2) + 8));
        double *tmp = (double *)malloc(sizeof(double) * (M + 1));
        #pragma omp for schedule(dynamic, 16)
        for (int i = 0; i < N; ++i) {
            const double *x = X + (size_t)i * M;
            double *out = phi + (size_t)i * M;
            for (int k = 0; k < n_trees; ++k) {
                Tree t;
                const int o = offsets[k];
                t.left = left + o; t.right = right + o; t.feature = feature + o;
                t.threshold = threshold + o; t.value = value + o; t.cover = cover + o;
                memset(tmp, 0, sizeof(double) * (M + 1));
                tree_shap(&t, maxd, x, tmp, 0, 0, buf);
                for (int j = 0; j < M; ++j) out[j] += scale * tmp[j];
            }
        }
        free(buf);
        free(tmp);
    }
}

/*
 * Valores de interacción SHAP (igual que shap_interaction_values del paquete
 * shap): inter[i, j, k] con la diagonal = efecto principal. N x M x M.
 */
void shap_interactions(int n_trees, const int *offsets, const int *maxdepth,
                       const int *left, const int *right, const int *feature,
                       const double *threshold, const double *value, const double *cover,
                       const double *X, int N, int M, double scale, double *inter) {
    #pragma omp parallel
    {
        int maxd_all = 0;
        for (int k = 0; k < n_trees; ++k) if (maxdepth[k] > maxd_all) maxd_all = maxdepth[k];
        const int maxd = maxd_all + 2;
        PathElement *buf = (PathElement *)malloc(sizeof(PathElement) * (((maxd * (maxd + 1)) / 2) + 8));
        double *diag = (double *)malloc(sizeof(double) * (M + 1));
        double *on = (double *)malloc(sizeof(double) * (M + 1));
        double *off = (double *)malloc(sizeof(double) * (M + 1));
        char *used = (char *)malloc(M);
        #pragma omp for schedule(dynamic, 4)
        for (int i = 0; i < N; ++i) {
            const double *x = X + (size_t)i * M;
            double *out = inter + (size_t)i * M * M;
            for (int k = 0; k < n_trees; ++k) {
                Tree t;
                const int o = offsets[k];
                t.left = left + o; t.right = right + o; t.feature = feature + o;
                t.threshold = threshold + o; t.value = value + o; t.cover = cover + o;
                memset(used, 0, M);
                for (int n = 0; n < offsets[k + 1] - o; ++n) if (t.left[n] >= 0) used[t.feature[n]] = 1;
                memset(diag, 0, sizeof(double) * (M + 1));
                tree_shap(&t, maxd, x, diag, 0, 0, buf);
                for (int j = 0; j < M; ++j) out[j * M + j] += scale * diag[j];
                for (int j = 0; j < M; ++j) {
                    if (!used[j]) continue;
                    memset(on, 0, sizeof(double) * (M + 1));
                    memset(off, 0, sizeof(double) * (M + 1));
                    tree_shap(&t, maxd, x, on, 1, j, buf);
                    tree_shap(&t, maxd, x, off, -1, j, buf);
                    for (int l = 0; l < M; ++l) {
                        const double val = scale * (on[l] - off[l]) / 2.0;
                        out[j * M + l] += val;
                        out[j * M + j] -= val;
                    }
                }
            }
        }
        free(buf); free(diag); free(on); free(off); free(used);
    }
}
