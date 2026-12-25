/* The closed-form beam of dual_catheter_analytic.py in C, with the robot arm and the head, so that the MPC keeps up
   with the robot. "Eq. n" refers to DUAL_CATHETER_JACOBIAN_DERIVATION.md. dual_catheter_fast.py compiles this file and
   checks it against the Python model.

   Vessel walls can be added: they push on the points of the beam that are outside the free radius around the vessel's centre
   line, like springs. That is one more force on the beam, F, that changes with the position of its point, T = dF/dc. The points
   are the nodes, 5 more between any two of them, and the ends of the magnets. With the nodes alone, up to 10 mm apart, the
   beam could cut through the inside of a tight bend.
   The measures of stability do not count on T: they say how firmly tube and magnets hold the beam while the walls push
   with their present force. Otherwise leaning on a wall, which is far stiffer than the beam, would look like a firm hold.

   theta = [magnet position (3), magnet moment (3), L_inner, L_outer]. Matrices are stored by rows. */
#include <math.h>
#include <string.h>

enum { N = 24, OVERLAP = 14, EXPOSED = N - OVERLAP, NU = 3 * N, NP = 8, PARTS = 6, POINTS = N * PARTS + 2 };
enum { INNER = 0, OUTER = 1 };
static const double MU = 1e-7;

typedef struct {
    double K_inner[3], K_outer[3];      /* torsion, bending, bending stiffness of each tube */
    double moment[2][3], length[2];     /* tip magnets, in the frame of the tube */
    double p0[3], R0[3][3];             /* where the beam starts, and its frame there */
    double wall_free[2], wall_stiffness;/* room for the centre line of each tube, and N/m beyond that */
    const double *wall;                 /* the vessel's centre line: point and d(point)/d(sample) for each sample; NULL: no walls */
    int samples;
} Model;

typedef struct {
    double tips[2][3], nodes[N + 1][3];
    double energy, tip_stiffness, alignment, wall_force, ratios[2], weakest[3];
    double d_tips[2][3][NP], d_log_k[NP], d_ratios[2][NP], d_alignment[NP];
} Shape;

typedef struct {
    int magnet, first, node;
    double B[3], F[3], tau[3], rho[3], m[3], G[3][3], T[3][3];
} Load;

typedef struct {                        /* a point of the beam that a wall pushes on */
    int node, tip;                      /* the node it is fixed to, and which magnet end it is, or -1 */
    double part, c[3], F[3], T[3][3];   /* `part`: how far it is on the way to the next node */
} Touch;

typedef struct {
    double u[N][3], K[N][3], h[N], R[N + 1][3][3], t[N + 1][3], p[N + 1][3], W[N][3][3], turn[N][4], v[N][3];
    double c[2][3], M[2][3], tip[2][3];
    Load load[3];
    Touch touch[POINTS];
    int touching;
    double wall_energy, wall_force;
} Beam;

/* LAPACK's dsyevr, handed over by dual_catheter_fast.py from SciPy. */
typedef void (*Syevr)(char *, char *, char *, int *, double *, int *, double *, double *, int *, int *, double *, int *,
                      double *, double *, int *, int *, double *, int *, int *, int *, int *);
static Syevr syevr;
static double series[5][15];

void prepare(void *lapack_syevr) {
    syevr = (Syevr)lapack_syevr;
    double factorial[34] = {1.0};
    for (int i = 1; i < 34; i++) factorial[i] = factorial[i - 1] * i;
    for (int n = 0; n < 15; n++) {                       /* sin(t)/t, b, c, b'/t, c'/t as power series in t^2 */
        double sign = n % 2 ? -1.0 : 1.0;
        for (int s = 0; s < 3; s++) series[s][n] = sign / factorial[2 * n + 1 + s];
        for (int s = 0; s < 2; s++) series[3 + s][n] = -sign * 2.0 * (n + 1) / factorial[2 * n + 4 + s];
    }
}

/* ---------------------------------------------------------------- small vectors and matrices */
static double dot(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static void cross(const double *a, const double *b, double *out) {
    double x = a[1] * b[2] - a[2] * b[1], y = a[2] * b[0] - a[0] * b[2], z = a[0] * b[1] - a[1] * b[0];
    out[0] = x; out[1] = y; out[2] = z;
}
static void minus(const double *a, const double *b, double *out) { for (int i = 0; i < 3; i++) out[i] = a[i] - b[i]; }
static void apply(const double A[3][3], const double *x, double *out) {
    double y[3] = {dot(A[0], x), dot(A[1], x), dot(A[2], x)};
    memcpy(out, y, sizeof y);
}
static void apply_t(const double A[3][3], const double *x, double *out) {
    double y[3];
    for (int i = 0; i < 3; i++) y[i] = A[0][i] * x[0] + A[1][i] * x[1] + A[2][i] * x[2];
    memcpy(out, y, sizeof y);
}
static void multiply(const double A[3][3], const double B[3][3], double out[3][3]) {
    double C[3][3];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
    memcpy(out, C, sizeof C);
}
/* Column j of a (3, n) array. */
#define COLUMN(A, j) {(A)[0][j], (A)[1][j], (A)[2][j]}
#define PUT(A, j, x) ((A)[0][j] = (x)[0], (A)[1][j] = (x)[1], (A)[2][j] = (x)[2])
#define ADD(A, j, s, x) ((A)[0][j] += (s) * (x)[0], (A)[1][j] += (s) * (x)[1], (A)[2][j] += (s) * (x)[2])

/* ---------------------------------------------------------------- dipole field (Eq. 5) */
static void field(const double *rho, const double *m, double *B) {
    double r2 = dot(rho, rho), r = sqrt(r2), k = MU / (r2 * r), mn = 3.0 * dot(m, rho) / r2;
    for (int i = 0; i < 3; i++) B[i] = k * (mn * rho[i] - m[i]);
}
static void field_gradient(const double *rho, const double *m, double G[3][3]) {
    double r2 = dot(rho, rho), r = sqrt(r2), n[3] = {rho[0] / r, rho[1] / r, rho[2] / r}, mn = dot(m, n), k = 3.0 * MU / (r2 * r2);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
        G[i][j] = k * ((i == j) * mn + m[i] * n[j] + n[i] * m[j] - 5.0 * mn * n[i] * n[j]);
}
static void field_curvature(const double *rho, const double *m, const double *M, double T[3][3]) {
    double r2 = dot(rho, rho), r = sqrt(r2), n[3] = {rho[0] / r, rho[1] / r, rho[2] / r};
    double a = dot(m, n), b = dot(M, n), c = dot(m, M), k = 3.0 * MU / (r2 * r2 * r), q[3];
    for (int i = 0; i < 3; i++) q[i] = a * M[i] + b * m[i];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
        T[i][j] = k * (M[i] * m[j] + m[i] * M[j] + (i == j) * (c - 5.0 * a * b)
                       - 5.0 * (q[i] * n[j] + n[i] * q[j] + c * n[i] * n[j]) + 35.0 * a * b * n[i] * n[j]);
}

/* ---------------------------------------------------------------- vessel walls */
static void centre_line(const Model *model, double s, double *c, double *c1, double *c2) {      /* cubic between the samples */
    int i = (int)fmin(fmax(floor(s), 0.0), model->samples - 2.0);
    const double *a = model->wall + 6 * i, *b = a + 6, x = s - i;
    for (int k = 0; k < 3; k++) {
        double d = b[k] - a[k], p = 3.0 * d - 2.0 * a[3 + k] - b[3 + k], q = a[3 + k] + b[3 + k] - 2.0 * d;
        c[k] = a[k] + x * (a[3 + k] + x * (p + x * q));
        c1[k] = a[3 + k] + x * (2.0 * p + 3.0 * x * q);
        c2[k] = 2.0 * p + 6.0 * x * q;
    }
}

static void touch_walls(const Model *model, Beam *b) {
    b->touching = 0;
    b->wall_energy = b->wall_force = 0.0;
    if (!model->wall) return;
    double last[3] = {0}, reach = INFINITY;                                     /* the point before, and the most that it can be off the centre line */
    for (int n = 1; n <= POINTS; n++) {
        int tip = n <= N * PARTS ? -1 : n == N * PARTS + 1 ? OUTER : INNER, node = tip < 0 ? n / PARTS : tip == OUTER ? OVERLAP : N;
        double part = tip < 0 ? (double)(n % PARTS) / PARTS : 0.0, x[3], step[3];
        double room = model->wall_free[tip < 0 ? n <= OVERLAP * PARTS : tip], nearest = INFINITY, s = 0.0, c[3], c1[3], c2[3], off[3], speed2, size;
        for (int i = 0; i < 3; i++) x[i] = tip < 0 ? b->p[node][i] + (part > 0.0 ? part * b->h[node] * b->t[node][i] : 0.0) : b->tip[tip][i];
        minus(x, last, step);
        reach += sqrt(dot(step, step));
        memcpy(last, x, sizeof last);
        if (reach < room) continue;                                         /* it cannot be at the wall */
        for (int i = 0; i < model->samples; i++) {
            const double *y = model->wall + 6 * i;
            double d = (x[0] - y[0]) * (x[0] - y[0]) + (x[1] - y[1]) * (x[1] - y[1]) + (x[2] - y[2]) * (x[2] - y[2]);
            if (d < nearest) { nearest = d; s = i; }
        }
        for (int k = 0; k < 200; k++) {                                     /* to the closest point of the curve itself; slow in a tight bend */
            centre_line(model, s, c, c1, c2);
            minus(x, c, off);
            speed2 = dot(c1, c1);
            double next = fmin(fmax(s + dot(off, c1) / fmax(speed2 - dot(off, c2), 0.2 * speed2), 0.0), model->samples - 1.0), move = next - s;
            s = next;
            if (fabs(move) < 1e-11) break;
        }
        reach = size = sqrt(dot(off, off));
        double gap = size - room;
        if (gap <= 0.0) continue;
        Touch *q = &b->touch[b->touching++];
        double k = model->wall_stiffness, out[3], bend;
        q->node = node;
        q->tip = tip;
        q->part = part;
        for (int i = 0; i < 3; i++) { q->c[i] = x[i]; out[i] = off[i] / size; q->F[i] = -k * gap * out[i]; }
        bend = dot(c2, out) / speed2;
        bend = bend / fmax(1.0 - size * bend, 0.2);
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
            q->T[i][j] = -k * (out[i] * out[j] + gap * (((i == j) - out[i] * out[j] - c1[i] * c1[j] / speed2) / size - bend * c1[i] * c1[j] / speed2));
        b->wall_energy += 0.5 * k * gap * gap;
        b->wall_force += k * gap;
    }
}

/* ---------------------------------------------------------------- the beam at given strains */
static void build(const Model *model, const double *theta, const double *u, Beam *b) {
    memcpy(b->u, u, sizeof b->u);
    memcpy(b->R[0], model->R0, sizeof b->R[0]);
    memcpy(b->p[0], model->p0, sizeof b->p[0]);
    for (int j = 0; j < N; j++) {
        double h = b->h[j] = j < OVERLAP ? theta[7] / OVERLAP : (theta[6] - theta[7]) / EXPOSED, w[3], q[5], turn[3][3], J[3][3];
        for (int i = 0; i < 3; i++) {
            w[i] = h * b->u[j][i];
            b->K[j][i] = model->K_inner[i] + (j < OVERLAP ? model->K_outer[i] : 0.0);
        }
        double w2 = dot(w, w);
        for (int s = 0; s < 5; s++) {
            q[s] = 0.0;
            for (int n = 14; n >= 0; n--) q[s] = q[s] * w2 + series[s][n];
        }
        memcpy(b->turn[j], q + 1, 4 * sizeof(double));
        const double S[3][3] = {{0, -w[2], w[1]}, {w[2], 0, -w[0]}, {-w[1], w[0], 0}};
        for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) {
            turn[i][k] = (i == k) * (1.0 - q[1] * w2) + q[0] * S[i][k] + q[1] * w[i] * w[k];
            J[i][k] = h * ((i == k) * (1.0 - q[2] * w2) + q[1] * S[i][k] + q[2] * w[i] * w[k]);
        }
        multiply(b->R[j], turn, b->R[j + 1]);
        multiply(b->R[j], J, b->W[j]);                                                                    /* Eq. 3 */
        for (int i = 0; i < 3; i++) {
            b->t[j][i] = -b->R[j][i][0];
            b->p[j + 1][i] = b->p[j][i] + h * b->t[j][i];                                                 /* Eq. 2 */
        }
    }
    for (int i = 0; i < 3; i++) b->t[N][i] = -b->R[N][i][0];
    for (int s = 0; s < 2; s++) {
        int node = s == INNER ? N : OVERLAP;
        for (int i = 0; i < 3; i++) {
            b->c[s][i] = b->p[node][i] + 0.5 * model->length[s] * b->t[node][i];
            b->tip[s][i] = b->p[node][i] + model->length[s] * b->t[node][i];
        }
        apply(b->R[node], model->moment[s], b->M[s]);
    }
    memset(b->v, 0, sizeof b->v);
    for (int l = 0; l < 3; l++) {          /* inner and outer magnet in the external field; inner one in the outer one's */
        Load *q = &b->load[l];
        int s = q->magnet = l == 1 ? OUTER : INNER;
        q->first = l == 2 ? OVERLAP : 0;                                                                  /* Eq. 8 */
        q->node = s == INNER ? N : OVERLAP;
        memcpy(q->m, l == 2 ? b->M[OUTER] : theta + 3, sizeof q->m);
        minus(b->c[s], l == 2 ? b->c[OUTER] : theta, q->rho);
        field(q->rho, q->m, q->B);
        field_gradient(q->rho, q->m, q->G);
        apply(q->G, b->M[s], q->F);
        cross(b->M[s], q->B, q->tau);
        for (int j = q->first; j < q->node; j++) {
            double arm[3], x[3];
            minus(b->c[s], b->p[j + 1], arm);
            cross(arm, q->F, x);
            for (int i = 0; i < 3; i++) b->v[j][i] += q->tau[i] + x[i];
        }
    }
    touch_walls(model, b);
    for (int l = 0; l < b->touching; l++) for (int j = 0; j < b->touch[l].node; j++) {
        double arm[3], x[3];
        minus(b->touch[l].c, b->p[j + 1], arm);
        cross(arm, b->touch[l].F, x);
        for (int i = 0; i < 3; i++) b->v[j][i] += x[i];
    }
}

static double energy_of(const Beam *b) {                                                                  /* Eq. 4 */
    double e = b->wall_energy;
    for (int j = 0; j < N; j++) for (int i = 0; i < 3; i++) e += 0.5 * b->h[j] * b->K[j][i] * b->u[j][i] * b->u[j][i];
    for (int l = 0; l < 3; l++) e -= dot(b->M[b->load[l].magnet], b->load[l].B);
    return e;
}

static void gradient_of(const Beam *b, double *g) {                                                       /* Eq. 6 */
    for (int j = 0; j < N; j++) {
        double x[3];
        apply_t(b->W[j], b->v[j], x);
        for (int i = 0; i < 3; i++) g[3 * j + i] = b->h[j] * b->K[j][i] * b->u[j][i] - x[i];
    }
}

/* d(point x fixed to `node`)/du, for the segments from `first` on; the columns are those of all strains (Eq. 3). */
static void lever(const Beam *b, const double *x, int first, int node, double C[3][NU]) {
    for (int j = 3 * first; j < 3 * node; j++) {
        double w[3] = COLUMN(b->W[j / 3], j % 3), arm[3], y[3];
        minus(x, b->p[j / 3 + 1], arm);
        cross(w, arm, y);
        PUT(C, j, y);
    }
}

static void hessian_of(Beam *b, int firm, double H[NU][NU]) {        /* Eq. 7; `firm`: with the stiffness of the walls */
    memset(H, 0, sizeof(double) * NU * NU);
    for (int l = 0; l < 3; l++) {
        Load *q = &b->load[l];
        const double *M = b->M[q->magnet];
        double C[3][NU], W[3][NU], P[3][NU], Q[3][NU], E[3][NU];
        field_curvature(q->rho, q->m, M, q->T);
        lever(b, b->c[q->magnet], q->first, q->node, C);
        for (int j = 3 * q->first; j < 3 * q->node; j++) {
            double w[3] = COLUMN(b->W[j / 3], j % 3), c[3] = COLUMN(C, j), x[3], y[3], z[3];
            PUT(W, j, w);
            cross(M, w, x); apply(q->G, x, x); PUT(P, j, x);
            apply(q->T, c, y); cross(q->F, w, z);
            for (int i = 0; i < 3; i++) x[i] -= y[i] + z[i];
            PUT(Q, j, x);
            cross(q->B, w, y); cross(M, y, y); PUT(E, j, y);
        }
        for (int j = 3 * q->first; j < 3 * q->node; j++) for (int k = 0; k < 3; k++) {
            const double qk = Q[k][j], ek = E[k][j], ck = C[k][j];
            for (int i = j - j % 3; i < 3 * q->node; i++) H[j][i] += C[k][i] * qk - W[k][i] * ek + P[k][i] * ck;
        }
    }
    for (int l = 0; l < b->touching; l++) {
        const Touch *q = &b->touch[l];
        double C[3][NU];
        lever(b, q->c, 0, q->node, C);
        for (int j = 0; j < 3 * q->node; j++) {
            double w[3] = COLUMN(b->W[j / 3], j % 3), c[3] = COLUMN(C, j), x[3], y[3];
            apply(q->T, c, x); cross(q->F, w, y);
            for (int k = 0; k < 3; k++) { const double qk = firm * x[k] + y[k]; for (int i = j - j % 3; i < 3 * q->node; i++) H[j][i] -= C[k][i] * qk; }
        }
    }
    for (int j = 0; j < N; j++) {
        double b2 = b->turn[j][0], c3 = b->turn[j][1], db = b->turn[j][2], dc = b->turn[j][3], w[3], y[3], wxy[3], h = b->h[j];
        for (int i = 0; i < 3; i++) w[i] = h * b->u[j][i];
        apply_t(b->R[j], b->v[j], y);
        cross(w, y, wxy);
        double wy = dot(w, y), w2 = dot(w, w);
        const double Y[3][3] = {{0, -y[2], y[1]}, {y[2], 0, -y[0]}, {-y[1], y[0], 0}};
        for (int k = 0; k < 3; k++) {
            double x[3] = COLUMN(b->W[j], k), z[3];
            cross(b->v[j], x, z);
            apply_t(b->W[j], z, z);
            for (int i = 0; i < 3; i++)
                H[3 * j + k][3 * j + i] += z[i] + (i == k) * h * b->K[j][i]
                    - h * h * (b2 * Y[i][k] - db * wxy[i] * w[k] + dc * (w[i] * wy - y[i] * w2) * w[k]
                               + c3 * ((i == k) * wy + w[i] * y[k] - 2.0 * y[i] * w[k]));
        }
    }
    for (int j = 0; j < NU; j++) for (int i = j + 1; i < NU; i++) H[i][j] = H[j][i];
}

/* ---------------------------------------------------------------- linear algebra, on the Hessian scaled by the elastic
   stiffness: without magnets it is the identity, and its lowest eigenvalue reaches 0 at a snap */
static void scaling(const Beam *b, double *scale) {
    for (int i = 0; i < NU; i++) scale[i] = 1.0 / sqrt(b->h[i / 3] * b->K[i / 3][i % 3]);
}
static void rescale(double H[NU][NU], const double *scale) {
    for (int i = 0; i < NU; i++) for (int j = 0; j < NU; j++) H[i][j] *= scale[i] * scale[j];
}
static int cholesky(double A[NU][NU]) {                /* lower triangle, in place; 0 if A is not positive definite */
    double inverse[NU];
    for (int i = 0; i < NU; i++) for (int j = 0; j <= i; j++) {
        double s = A[i][j];
        for (int k = 0; k < j; k++) s -= A[i][k] * A[j][k];
        if (j < i) { A[i][j] = s * inverse[j]; continue; }
        if (!(s > 0.0)) return 0;
        A[i][i] = sqrt(s);
        inverse[i] = 1.0 / A[i][i];
    }
    return 1;
}
static void solve_with(const double L[NU][NU], const double *scale, const double *b, double *x) {      /* H x = b */
    for (int i = 0; i < NU; i++) {
        double s = b[i] * scale[i];
        for (int k = 0; k < i; k++) s -= L[i][k] * x[k];
        x[i] = s / L[i][i];
    }
    for (int i = NU - 1; i >= 0; i--) {
        x[i] /= L[i][i];
        for (int k = 0; k < i; k++) x[k] -= L[i][k] * x[i];
    }
    for (int i = 0; i < NU; i++) x[i] *= scale[i];
}
static int eigen(double A[NU][NU], int count, double *values, double vectors[][NU]) {      /* the lowest `count`; destroys A */
    int n = NU, low = 1, found, support[2 * NU], iwork[10 * NU], liwork = 10 * NU, lwork = 26 * NU, info;
    double none = 0.0, tolerance = 0.0, work[26 * NU], all[NU];
    syevr("V", count < NU ? "I" : "A", "U", &n, A[0], &n, &none, &none, &low, &count, &tolerance, &found, all, vectors[0], &n,
          support, work, &lwork, iwork, &liwork, &info);
    memcpy(values, all, count * sizeof(double));
    return info == 0 && found == count;
}

/* ---------------------------------------------------------------- stable shape by damped Newton, as dual_catheter_analytic.solve.
   Returns the number of iterations, or minus that if there is no stable shape. `u` is the start and the result. */
int solve(const Model *model, const double *theta, double *u, double tol, double max_step, int max_iter) {
    Beam b, trial;
    double H[NU][NU], scale[NU], g[NU], step[NU];
    build(model, theta, u, &b);
    scaling(&b, scale);
    for (int iteration = 1; iteration <= max_iter; iteration++) {
        double e = energy_of(&b), size = 0.0, slope = 0.0, fraction = 1.0;
        gradient_of(&b, g);
        hessian_of(&b, 1, H);
        rescale(H, scale);
        double L[NU][NU];
        memcpy(L, H, sizeof L);
        int stable = cholesky(L);
        if (stable) {
            solve_with(L, scale, g, step);
        } else {                                                            /* go down the energy along every eigenvector */
            double values[NU], vectors[NU][NU], x[NU] = {0.0};
            if (!eigen(H, NU, values, vectors)) return -iteration;
            for (int k = 0; k < NU; k++) {
                double along = 0.0;
                for (int i = 0; i < NU; i++) along += vectors[k][i] * scale[i] * g[i];
                along /= fmax(fabs(values[k]), 1e-6);
                for (int i = 0; i < NU; i++) x[i] += along * vectors[k][i];
            }
            for (int i = 0; i < NU; i++) step[i] = scale[i] * x[i];
        }
        for (int i = 0; i < NU; i++) size = fmax(size, fabs(step[i]));
        if (!(size < 1e6)) return -iteration;
        if (size < tol) {
            for (int i = 0; i < NU; i++) u[i] = (&b.u[0][0])[i] - step[i];
            return stable ? iteration : -iteration;
        }
        double shorter = fmin(1.0, max_step / size);
        for (int i = 0; i < NU; i++) { step[i] *= -shorter; slope += g[i] * step[i]; }
        for (;; fraction *= 0.5) {
            for (int i = 0; i < NU; i++) u[i] = (&b.u[0][0])[i] + fraction * step[i];
            build(model, theta, u, &trial);
            if (energy_of(&trial) <= e + 1e-4 * fraction * slope + 1e-12 * fabs(e) || fraction < 1e-8) break;
        }
        b = trial;
    }
    return -max_iter;
}

/* ---------------------------------------------------------------- what the MPC wants to know about a stable shape */
static double weakest(const Beam *b, const double L[NU][NU], const double *scale, double *direction) {   /* 1 / tip stiffness */
    double S[3][NU] = {{0}}, x[NU], A[3][3], best = 0.0;
    lever(b, b->tip[INNER], 0, N, S);
    for (int i = 0; i < 3; i++) {
        solve_with(L, scale, S[i], x);
        for (int k = 0; k < 3; k++) { A[k][i] = 0.0; for (int j = 0; j < NU; j++) A[k][i] += S[k][j] * x[j]; }
    }
    double V[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sweep = 0; sweep < 30; sweep++) for (int p = 0; p < 2; p++) for (int q = p + 1; q < 3; q++) {      /* Jacobi */
        if (fabs(A[p][q]) <= 1e-17 * (fabs(A[p][p]) + fabs(A[q][q]))) continue;
        double z = (A[q][q] - A[p][p]) / (2.0 * A[p][q]), t = (z >= 0 ? 1.0 : -1.0) / (fabs(z) + sqrt(1.0 + z * z));
        double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
        for (int k = 0; k < 3; k++) { double x1 = A[k][p], y1 = A[k][q]; A[k][p] = c * x1 - s * y1; A[k][q] = s * x1 + c * y1; }
        for (int k = 0; k < 3; k++) { double x1 = A[p][k], y1 = A[q][k]; A[p][k] = c * x1 - s * y1; A[q][k] = s * x1 + c * y1; }
        for (int k = 0; k < 3; k++) { double x1 = V[k][p], y1 = V[k][q]; V[k][p] = c * x1 - s * y1; V[k][q] = s * x1 + c * y1; }
    }
    for (int k = 0; k < 3; k++) if (A[k][k] > best) {
        best = A[k][k];
        for (int i = 0; i < 3; i++) direction[i] = V[i][k];
    }
    return best;
}

/* The energy per unit length that a strain change costs without magnets, relative to which the ratios are measured. */
static double ratio_along(const Beam *b, const double H[NU][NU], const double *shape) {
    double top = 0.0, bottom = 0.0;
    for (int i = 0; i < NU; i++) {
        double x = 0.0;
        for (int j = 0; j < NU; j++) x += H[i][j] * shape[j];
        top += shape[i] * x;
        bottom += b->h[i / 3] * b->K[i / 3][i % 3] * shape[i] * shape[i];
    }
    return top / bottom;
}

/* dg/dtheta (Eq. 9-10), and the change of the nodes, frames and tips with theta at fixed strain. */
typedef struct { double g[NP][NU], phi[N + 1][3][NP], dc[2][3][NP], tips[2][3][NP]; } Slopes;

static void parameter_slopes(const Model *model, Beam *b, Slopes *d) {
    static const double dh[2][2] = {{0.0, 1.0 / OVERLAP}, {1.0 / EXPOSED, -1.0 / EXPOSED}};
    double dp[N + 1][3][NP], dM[2][3][NP], dv[N][3][NP];
    memset(d, 0, sizeof *d);
    memset(dp, 0, sizeof dp);
    memset(dv, 0, sizeof dv);
    for (int j = 0; j < N; j++) {
        double bend[3];
        apply(b->R[j], b->u[j], bend);
        for (int k = 6; k < NP; k++) {
            double change = dh[j >= OVERLAP][k - 6], phi[3] = COLUMN(d->phi[j], k), dt[3];
            cross(phi, b->t[j], dt);
            for (int i = 0; i < 3; i++) {
                d->phi[j + 1][i][k] = phi[i] + bend[i] * change;
                dp[j + 1][i][k] = dp[j][i][k] + b->t[j][i] * change + b->h[j] * dt[i];
            }
        }
    }
    for (int s = 0; s < 2; s++) for (int k = 6; k < NP; k++) {
        int node = s == INNER ? N : OVERLAP;
        double phi[3] = COLUMN(d->phi[node], k), x[3] = COLUMN(dp[node], k), dt[3], y[3];
        cross(phi, b->t[node], dt);
        cross(phi, b->M[s], y);
        PUT(dM[s], k, y);
        PUT(d->dc[s], k, x); ADD(d->dc[s], k, 0.5 * model->length[s], dt);
        PUT(d->tips[s], k, x); ADD(d->tips[s], k, model->length[s], dt);
    }
    for (int s = 0; s < 2; s++) for (int k = 0; k < 6; k++) PUT(dM[s], k, ((double[3]){0, 0, 0}));
    for (int l = 0; l < 3; l++) {
        Load *q = &b->load[l];
        const double *M = b->M[q->magnet];
        double swapped[3][3];
        field_gradient(q->rho, M, swapped);
        for (int k = 0; k < NP; k++) {
            double drho[3] = COLUMN(d->dc[q->magnet], k), dm[3] = {0, 0, 0}, turn[3] = COLUMN(dM[q->magnet], k), x[3], y[3], dF[3], dB[3], dtau[3];
            if (l == 2) for (int i = 0; i < 3; i++) { drho[i] -= d->dc[OUTER][i][k]; dm[i] = dM[OUTER][i][k]; }
            else if (k < 3) drho[k] -= 1.0;
            else if (k < 6) dm[k - 3] = 1.0;
            apply(q->T, drho, dF); apply(q->G, turn, x); apply(swapped, dm, y);
            for (int i = 0; i < 3; i++) dF[i] += x[i] + y[i];
            apply(q->G, drho, dB); field(q->rho, dm, x);
            for (int i = 0; i < 3; i++) dB[i] += x[i];
            cross(turn, q->B, dtau); cross(M, dB, x);
            for (int i = 0; i < 3; i++) dtau[i] += x[i];
            for (int j = q->first; j < q->node; j++) {
                double move[3], arm[3];
                for (int i = 0; i < 3; i++) move[i] = d->dc[q->magnet][i][k] - dp[j + 1][i][k];
                minus(b->c[q->magnet], b->p[j + 1], arm);
                cross(move, q->F, x); cross(arm, dF, y);
                for (int i = 0; i < 3; i++) dv[j][i][k] += dtau[i] + x[i] + y[i];
            }
        }
    }
    for (int l = 0; l < b->touching; l++) for (int k = 6; k < NP; k++) {
        const Touch *q = &b->touch[l];
        double dc[3], dF[3], x[3], y[3];
        for (int i = 0; i < 3; i++) dc[i] = q->tip >= 0 ? d->tips[q->tip][i][k] : dp[q->node][i][k] + (q->part > 0.0 ? q->part * (dp[q->node + 1][i][k] - dp[q->node][i][k]) : 0.0);
        apply(q->T, dc, dF);
        for (int j = 0; j < q->node; j++) {
            double move[3], arm[3];
            for (int i = 0; i < 3; i++) move[i] = dc[i] - dp[j + 1][i][k];
            minus(q->c, b->p[j + 1], arm);
            cross(move, q->F, x); cross(arm, dF, y);
            for (int i = 0; i < 3; i++) dv[j][i][k] += x[i] + y[i];
        }
    }
    for (int j = 0; j < N; j++) {
        double pull[3];
        apply_t(b->R[j + 1], b->v[j], pull);
        for (int k = 0; k < NP; k++) {
            double x[3] = COLUMN(dv[j], k), phi[3] = COLUMN(d->phi[j], k), y[3], change = k < 6 ? 0.0 : dh[j >= OVERLAP][k - 6];
            cross(b->v[j], phi, y);
            for (int i = 0; i < 3; i++) x[i] += y[i];
            apply_t(b->W[j], x, x);
            for (int i = 0; i < 3; i++) d->g[k][3 * j + i] = (b->K[j][i] * b->u[j][i] - pull[i]) * change - x[i];
        }
    }
}

/* Values at a stable shape and, depending on `slopes`, their derivatives in theta along the equilibrium: 1 for the tips
   only (Eq. 12), 2 also for ln(tip stiffness), the two lowest stiffness ratios, and the alignment. The derivative along the
   magnet's own moment is left at zero for the stability terms: a robot can turn a magnet, not strengthen it. Where only the
   walls keep the beam in its shape, the tip stiffness is set to a very small one, and the ratio is negative.
   Returns 0 if the shape is not stable. */
static const double HELD_BY_WALL = 1e-6;                                                            /* N/m */
int describe(const Model *model, const double *theta, const double *u, int slopes, Shape *out) {
    Beam b;
    double H[NU][NU], L[NU][NU], scale[NU], shapes[2][NU], alone[NU][NU], copy[NU][NU];
    build(model, theta, u, &b);
    scaling(&b, scale);
    hessian_of(&b, 1, H);
    memcpy(L, H, sizeof L);
    rescale(L, scale);
    memcpy(alone, L, sizeof alone);
    if (!cholesky(L)) return 0;
    if (b.touching) {
        hessian_of(&b, 0, alone);
        rescale(alone, scale);
    }
    memcpy(copy, alone, sizeof copy);
    int held = cholesky(alone);
    memcpy(out->tips, b.tip, sizeof b.tip);
    memcpy(out->nodes, b.p, sizeof b.p);
    out->energy = energy_of(&b);
    out->wall_force = b.wall_force;
    double softness = held ? weakest(&b, alone, scale, out->weakest) : 1.0 / HELD_BY_WALL;
    out->tip_stiffness = 1.0 / softness;
    const Load *q = &b.load[0];
    double size_M = sqrt(dot(b.M[INNER], b.M[INNER])), size_B = sqrt(dot(q->B, q->B));
    out->alignment = dot(b.M[INNER], q->B) / (size_M * size_B);
    if (slopes != 1) {
        if (!eigen(copy, 2, out->ratios, shapes)) return 0;
        for (int s = 0; s < 2; s++) for (int i = 0; i < NU; i++) shapes[s][i] *= scale[i];
    }
    if (!slopes) return 1;

    Slopes d;
    double du[NP][NU], S[2][3][NU] = {{{0}}};
    parameter_slopes(model, &b, &d);
    lever(&b, b.tip[INNER], 0, N, S[INNER]);
    lever(&b, b.tip[OUTER], 0, OVERLAP, S[OUTER]);
    for (int k = 0; k < NP; k++) {
        solve_with(L, scale, d.g[k], du[k]);
        for (int i = 0; i < NU; i++) du[k][i] = -du[k][i];
        for (int s = 0; s < 2; s++) for (int i = 0; i < 3; i++) {
            double x = d.tips[s][i][k];
            for (int j = 0; j < NU; j++) x += S[s][i][j] * du[k][j];
            out->d_tips[s][i][k] = x;
        }
    }
    if (slopes == 1) return 1;

    /* alignment a: da = (M^ x B^).phi + (M^ - a B^).dB / |B| */
    double C[3][NU], Mn[3], Bn[3], MxB[3], across[3];
    lever(&b, b.c[INNER], 0, N, C);
    for (int i = 0; i < 3; i++) { Mn[i] = b.M[INNER][i] / size_M; Bn[i] = q->B[i] / size_B; across[i] = Mn[i] - out->alignment * Bn[i]; }
    cross(Mn, Bn, MxB);
    for (int k = 0; k < NP; k++) {
        double phi[3] = COLUMN(d.phi[N], k), move[3] = COLUMN(d.dc[INNER], k), dB[3], x[3], dm[3] = {0, 0, 0};
        for (int j = 0; j < NU; j++) for (int i = 0; i < 3; i++) {
            phi[i] += b.W[j / 3][i][j % 3] * du[k][j];
            move[i] += C[i][j] * du[k][j];
        }
        if (k < 3) move[k] -= 1.0;
        else if (k < 6) dm[k - 3] = 1.0;
        apply(q->G, move, dB);
        field(q->rho, dm, x);
        for (int i = 0; i < 3; i++) dB[i] += x[i];
        out->d_alignment[k] = dot(MxB, phi) + dot(across, dB) / size_B;
    }

    /* stability: one-sided differences of the exact Hessian along the equilibrium, over shorter steps where stiff walls push */
    double m[3] = {theta[3], theta[4], theta[5]}, strength = sqrt(dot(m, m)), turns[2][3];
    int small = fabs(m[0]) <= fabs(m[1]) && fabs(m[0]) <= fabs(m[2]) ? 0 : fabs(m[1]) <= fabs(m[2]) ? 1 : 2;
    cross(m, ((double[3]){small == 0, small == 1, small == 2}), turns[0]);
    double length = sqrt(dot(turns[0], turns[0]));
    for (int i = 0; i < 3; i++) turns[0][i] /= length;
    cross(m, turns[0], turns[1]);
    for (int i = 0; i < 3; i++) turns[1][i] /= strength;
    memset(out->d_log_k, 0, sizeof out->d_log_k);
    memset(out->d_ratios, 0, sizeof out->d_ratios);
    for (int way = 0; way < 7; way++) {
        double along[NP] = {0}, step = (b.touching ? 0.01 : 1.0) * (way < 3 ? 1e-5 : way < 5 ? 1e-4 * strength : 1e-6), moved[NP], bent[NU], bend[NU] = {0}, x[NU], P[3][NU] = {{0}};
        if (way < 3) along[way] = 1.0;
        else if (way < 5) memcpy(along + 3, turns[way - 3], 3 * sizeof(double));
        else along[way + 1] = 1.0;
        for (int k = 0; k < NP; k++) moved[k] = theta[k] + step * along[k];
        for (int i = 0; i < NU; i++) {
            double change = 0.0;
            for (int k = 0; k < NP; k++) change += du[k][i] * along[k];
            bent[i] = u[i] + step * change;
        }
        Beam near;
        double scale2[NU], H2[NU][NU], L2[NU][NU], softer = 0.0;
        build(model, moved, bent, &near);
        scaling(&near, scale2);
        hessian_of(&near, 0, H2);
        double change[3] = {0, 0, 0};
        if (held) {
            memcpy(L2, H2, sizeof L2);
            rescale(L2, scale2);
            if (!cholesky(L2)) return 0;
            lever(&near, near.tip[INNER], 0, N, P);
            for (int i = 0; i < 3; i++) for (int j = 0; j < NU; j++) bend[j] += out->weakest[i] * P[i][j];
            solve_with(L2, scale2, bend, x);
            for (int j = 0; j < NU; j++) softer += bend[j] * x[j];
            change[0] = -log(softer / softness) / step;
        }
        for (int s = 0; s < 2; s++) change[1 + s] = (ratio_along(&near, H2, shapes[s]) - out->ratios[s]) / step;
        for (int k = 0; k < NP; k++) {
            out->d_log_k[k] += change[0] * along[k];
            for (int s = 0; s < 2; s++) out->d_ratios[s][k] += change[1 + s] * along[k];
        }
    }
    return 1;
}

/* ---------------------------------------------------------------- robot arm: pose of the magnet (4 x 4), axis of the flange,
   and Jacobian [position; rotation]. dh = [a, d, alpha, offset] per joint. */
void arm(const double dh[6][4], const double tool[4][4], const double *q, double T[4][4], double axis[3], double J[6][6]) {
    double F[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}, origin[6][3], z[6][3];
    for (int n = 0; n < 6; n++) {
        for (int i = 0; i < 3; i++) { origin[n][i] = F[i][3]; z[n][i] = F[i][2]; }
        double c = cos(q[n] + dh[n][3]), s = sin(q[n] + dh[n][3]), ca = cos(dh[n][2]), sa = sin(dh[n][2]), a = dh[n][0];
        const double A[4][4] = {{c, -s * ca, s * sa, a * c}, {s, c * ca, -c * sa, a * s}, {0, sa, ca, dh[n][1]}, {0, 0, 0, 1}};
        double X[4][4];
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { X[i][j] = 0; for (int k = 0; k < 4; k++) X[i][j] += F[i][k] * A[k][j]; }
        memcpy(F, X, sizeof F);
    }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { T[i][j] = 0; for (int k = 0; k < 4; k++) T[i][j] += F[i][k] * tool[k][j]; }
    for (int i = 0; i < 3; i++) axis[i] = F[i][2];
    for (int n = 0; n < 6; n++) {
        double reach[3] = {T[0][3] - origin[n][0], T[1][3] - origin[n][1], T[2][3] - origin[n][2]}, x[3];
        cross(z[n], reach, x);
        for (int i = 0; i < 3; i++) { J[i][n] = x[i]; J[3 + i][n] = z[n][i]; }
    }
}

/* ---------------------------------------------------------------- distance from an ellipsoid (negative inside) and the outward
   normal there, as dual_catheter_head_map.Head.distance */
double head_distance(const double *centre, const double *a, const double *point, double *normal) {
    double x[3], y[3], t, outside = 0.0, length = 0.0;
    int small = a[0] <= a[1] && a[0] <= a[2] ? 0 : a[1] <= a[2] ? 1 : 2;
    for (int i = 0; i < 3; i++) { x[i] = point[i] - centre[i]; outside += x[i] * x[i] / (a[i] * a[i]); }
    t = a[small] * fabs(x[small]) - a[small] * a[small];
    if (outside > 1.0 && t < 0.0) t = 0.0;
    for (int n = 0; n < 50; n++) {
        double sum = -1.0, slope = 0.0;
        for (int i = 0; i < 3; i++) { double d = a[i] * a[i] + t, q = a[i] * x[i] / d; sum += q * q; slope += 2.0 * q * q / d; }
        t += sum / slope;
        if (fabs(sum / slope) < 1e-16) break;
    }
    for (int i = 0; i < 3; i++) { y[i] = a[i] * a[i] * x[i] / (a[i] * a[i] + t); normal[i] = y[i] / (a[i] * a[i]); length += normal[i] * normal[i]; }
    length = sqrt(length);
    for (int i = 0; i < 3; i++) normal[i] /= length;
    return (x[0] - y[0]) * normal[0] + (x[1] - y[1]) * normal[1] + (x[2] - y[2]) * normal[2];
}
