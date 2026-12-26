/* The closed-form beam of dual_catheter_analytic.py in C, with the robot arm and the head, so that the MPC keeps up
   with the robot. "Eq. n" refers to DUAL_CATHETER_JACOBIAN_DERIVATION.md. dual_catheter_fast.py compiles this file and
   checks it against the Python model.

   Each segment runs straight, turns at the part `bend_at` of its length, and runs straight again (Eq. 2). The tip magnets have a weight.
   To each other, they are charges on their end faces (Eq. 8).

   Vessel walls can be added (Eq. 14-17): they push on the points of the beam that are outside the free radius around the vessel's
   centre line, like springs. That is one more force on the beam, F, that changes with the position of its point, T = dF/dc. The
   points are the nodes, 5 more between any two of them, and the ends of the magnets. With the nodes alone, up to 10 mm apart, the
   beam could cut through the inside of a tight bend.

   The measures of stability do not count on T: they say how firmly tube and magnets hold the beam while the walls push
   with their present force. Otherwise leaning on a wall, which is far stiffer than the beam, would look like a firm hold.

   theta = [magnet position (3), magnet moment (3), L_inner, L_outer]. Matrices are stored by rows. */
#include <limits.h>
#include <math.h>
#include <string.h>

enum { N = 24, OVERLAP = 14, EXPOSED = N - OVERLAP, NU = 3 * N, NP = 8, PARTS = 6, POINTS = N * PARTS + 2, SAMPLES = 1000, CHARGES = 40 };
enum { INNER = 0, OUTER = 1 };
static const double MU = 1e-7, ROUNDING = 1e-16;       /* J, ROUNDING_J in dual_catheter_analytic.py */

typedef struct { int count; double charge[CHARGES], place[CHARGES][3]; } Faces;                    /* from the magnet's centre, in the frame of the tube */
typedef struct {
    double K_inner[3], K_outer[3];      /* torsion, bending, bending stiffness of each tube */
    double moment[2][3], length[2];     /* tip magnets, in the frame of the tube */
    double weight[2][3], bend_at;       /* their weights, in the frame of the robot */
    Faces faces[2][2];                  /* of the inner and the outer one: few charges, and more for L_inner - L_outer < close_gap */
    double close_gap;
    double p0[3], R0[3][3];             /* where the beam starts, and its frame there */
    double wall_free[2], wall_stiffness;/* room for the centre line of each tube, and N/m beyond that */
    const double *wall;                 /* the vessel's centre line: point and d(point)/d(sample) for each sample; NULL: no walls */
    const float *wall_points;           /* the points once more: all x, all y, all z */
    int samples;
} Model;

typedef struct {
    double tips[2][3], nodes[N + 1][3];
    double energy, tip_stiffness, alignment, wall_force, ratios[2], weakest[3];
    double d_tips[2][3][NP], d_log_k[NP], d_ratios[2][NP], d_alignment[NP], d_wall_force[NP], d_strains[NP][NU];
    double d_beam[3][NP];               /* of the inner tip with the beam itself: ln of the stiffness of each tube, turn and shift of its start */
    double modes[2][NU];                /* the strains that belong to the two ratios, */
    int has_modes;                      /* once they are known */
} Shape;

typedef struct { double B[3], F[3], tau[3], rho[3], G[3][3], T[3][3]; } Load;                       /* a tip magnet in the external field */
typedef struct { double c[3], F[3], T[3][3]; } Push;                                               /* a force F at c that changes by T with c */

typedef struct {                        /* a point of the beam that a wall pushes on */
    int node, tip, segment;             /* the node it is fixed to, which magnet end it is, or -1, and the segment it is in */
    double part, c[3], F[3], T[3][3];   /* `part`: how far it is on the way from the node to the place where the segment bends */
} Touch;

typedef struct {
    double u[N][3], K[N][3], h[N], R[N + 1][3][3], t[N + 1][3], p[N + 1][3], pivot[N][3], W[N][3][3], turn[N][4], v[N][3];
    double c[2][3], M[2][3], tip[2][3];
    Load load[2];
    Push pair[CHARGES];                 /* on each charge of the inner tip magnet, from the outer one */
    int pushes;
    double pair_energy, weight_energy;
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
        int tip = n <= N * PARTS ? -1 : n == N * PARTS + 1 ? OUTER : INNER, node = tip < 0 ? n / PARTS : tip == OUTER ? OVERLAP : N, segment = node;
        double part = tip < 0 ? (double)(n % PARTS) / PARTS : 0.0, x[3], step[3];
        if (part <= model->bend_at) part /= model->bend_at;
        else { part = (1.0 - part) / (1.0 - model->bend_at); node++; }      /* beyond the bend it moves with the next node */
        double room = model->wall_free[tip < 0 ? n <= OVERLAP * PARTS : tip], s, c[3], c1[3], c2[3], off[3], speed2, size;
        union { float squared[SAMPLES]; int order[SAMPLES]; } apart;        /* read as integers, positive numbers keep their order: that is quicker */
        int least = INT_MAX, count = model->samples;
        for (int i = 0; i < 3; i++) x[i] = tip < 0 ? b->p[node][i] + (part > 0.0 ? part * (b->pivot[segment][i] - b->p[node][i]) : 0.0) : b->tip[tip][i];
        const float *y = model->wall_points, at[3] = {(float)x[0], (float)x[1], (float)x[2]};
        minus(x, last, step);
        reach += sqrt(dot(step, step));
        memcpy(last, x, sizeof last);
        if (reach < room) continue;                                         /* it cannot be at the wall */
        for (int i = 0; i < count; i++) {
            float a = at[0] - y[i], b = at[1] - y[count + i], c = at[2] - y[2 * count + i];
            apart.squared[i] = a * a + b * b + c * c;
        }
        for (int i = 0; i < count; i++) least = apart.order[i] < least ? apart.order[i] : least;
        int i = 0;
        while (apart.order[i] != least) i++;
        reach = sqrt(apart.squared[i]) + 1e-7;                              /* the curve is no farther away than its samples */
        if (reach < room) continue;
        s = i;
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
        q->segment = segment;
        q->part = part;
        for (int i = 0; i < 3; i++) { q->c[i] = x[i]; out[i] = off[i] / size; q->F[i] = -k * gap * out[i]; }
        bend = dot(c2, out) / speed2;
        bend = bend / fmax(1.0 - size * bend, 0.01);                        /* 0 where the inside of a bend is so tight that it is an edge */
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
            q->T[i][j] = -k * (out[i] * out[j] + gap * (((i == j) - out[i] * out[j] - c1[i] * c1[j] / speed2) / size - bend * c1[i] * c1[j] / speed2));
        b->wall_energy += 0.5 * k * gap * gap;
        b->wall_force += k * gap;
    }
}

/* ---------------------------------------------------------------- what the outer tip magnet does to the inner one (Eq. 8) */
static int is_close(const Model *model, const double *theta) { return theta[6] - theta[7] < model->close_gap; }

static void push_apart(const Model *model, int close, Beam *b) {
    const Faces *inner = &model->faces[close][INNER], *outer = &model->faces[close][OUTER];
    double y[3][CHARGES], x[3];
    for (int n = 0; n < outer->count; n++) {
        apply(b->R[OVERLAP], outer->place[n], x);
        for (int i = 0; i < 3; i++) y[i][n] = b->c[OUTER][i] + x[i];
    }
    b->pushes = inner->count;
    b->pair_energy = 0.0;
    for (int a = 0; a < inner->count; a++) {
        Push *q = &b->pair[a];
        double k = MU * inner->charge[a], e = 0.0, f0 = 0.0, f1 = 0.0, f2 = 0.0, t = 0.0, t00 = 0.0, t11 = 0.0, t22 = 0.0, t01 = 0.0, t02 = 0.0, t12 = 0.0;
        apply(b->R[N], inner->place[a], x);
        for (int i = 0; i < 3; i++) q->c[i] = x[i] += b->c[INNER][i];
        for (int n = 0; n < outer->count; n++) {
            double d0 = x[0] - y[0][n], d1 = x[1] - y[1][n], d2 = x[2] - y[2][n], r2 = 1.0 / (d0 * d0 + d1 * d1 + d2 * d2);
            double energy = outer->charge[n] * sqrt(r2), push = energy * r2, bend = 3.0 * push * r2;
            e += energy; t += push;
            f0 += push * d0; f1 += push * d1; f2 += push * d2;
            t00 += bend * d0 * d0; t11 += bend * d1 * d1; t22 += bend * d2 * d2;
            t01 += bend * d0 * d1; t02 += bend * d0 * d2; t12 += bend * d1 * d2;
        }
        b->pair_energy += k * e;
        q->F[0] = k * f0; q->F[1] = k * f1; q->F[2] = k * f2;
        q->T[0][0] = k * (t - t00); q->T[1][1] = k * (t - t11); q->T[2][2] = k * (t - t22);
        q->T[0][1] = q->T[1][0] = -k * t01; q->T[0][2] = q->T[2][0] = -k * t02; q->T[1][2] = q->T[2][1] = -k * t12;
    }
}

/* ---------------------------------------------------------------- the beam at given strains */
/* The moment that a force F at c and a moment tau send through the segments from `first` to `node`. */
static void send(Beam *b, int first, int node, const double *c, const double *F, const double *tau) {
    for (int j = first; j < node; j++) {
        double arm[3], x[3];
        minus(c, b->pivot[j], arm);
        cross(arm, F, x);
        for (int i = 0; i < 3; i++) b->v[j][i] += x[i] + (tau ? tau[i] : 0.0);
    }
}

static void build(const Model *model, const double *theta, const double *u, int close, Beam *b) {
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
            b->pivot[j][i] = b->p[j][i] + model->bend_at * h * b->t[j][i];                                /* Eq. 2 */
            b->p[j + 1][i] = b->pivot[j][i] - (1.0 - model->bend_at) * h * b->R[j + 1][i][0];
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
    b->weight_energy = 0.0;
    for (int s = 0; s < 2; s++) {
        Load *q = &b->load[s];
        minus(b->c[s], theta, q->rho);
        field(q->rho, theta + 3, q->B);
        field_gradient(q->rho, theta + 3, q->G);
        apply(q->G, b->M[s], q->F);
        for (int i = 0; i < 3; i++) q->F[i] += model->weight[s][i];          /* it acts at the same point, and does not change */
        b->weight_energy -= dot(model->weight[s], b->c[s]);
        cross(b->M[s], q->B, q->tau);
        send(b, 0, s == INNER ? N : OVERLAP, b->c[s], q->F, q->tau);
    }
    push_apart(model, close, b);
    for (int a = 0; a < b->pushes; a++) send(b, OVERLAP, N, b->pair[a].c, b->pair[a].F, NULL);
    touch_walls(model, b);
    for (int l = 0; l < b->touching; l++) send(b, 0, b->touch[l].node, b->touch[l].c, b->touch[l].F, NULL);
}

static double energy_of(const Beam *b) {                                                                  /* Eq. 4 */
    double e = b->wall_energy + b->pair_energy + b->weight_energy;
    for (int j = 0; j < N; j++) for (int i = 0; i < 3; i++) e += 0.5 * b->h[j] * b->K[j][i] * b->u[j][i] * b->u[j][i];
    for (int s = 0; s < 2; s++) e -= dot(b->M[s], b->load[s].B);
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
        minus(x, b->pivot[j / 3], arm);
        cross(w, arm, y);
        PUT(C, j, y);
    }
}

/* All loads from a point of the beam on, taken together: their force f, and how it and their moment v about that point change when everything
   from there on is moved by dx and turned by dphi as one rigid body: df = S dx + Y' dphi and dv - dphi x v = Y dx + X dphi. */
typedef struct { double f[3], S[3][3], Y[3][3], X[3][3]; } Sum;

static void crossed(const double *r, const double A[3][3], double out[3][3]) {            /* [r]x A */
    for (int j = 0; j < 3; j++) { double x[3] = COLUMN(A, j), y[3]; cross(r, x, y); PUT(out, j, y); }
}
static void then_crossed(const double A[3][3], const double *r, double out[3][3]) {       /* A [r]x */
    for (int i = 0; i < 3; i++) cross(A[i], r, out[i]);
}
static void add_load(Sum *sum, const double *arm, const double *F, const double T[3][3], const Load *q, const double *M) {      /* `q` and M: for a magnet */
    double Y[3][3], Z[3][3], A[3][3];
    crossed(arm, T, Y);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Z[i][j] = 0.0;
    Z[0][1] = -F[2]; Z[0][2] = F[1]; Z[1][0] = F[2]; Z[1][2] = -F[0]; Z[2][0] = -F[1]; Z[2][1] = F[0];
    if (q) {
        double MB = dot(M, q->B);
        crossed(M, q->G, A);
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { Y[i][j] += A[i][j]; Z[i][j] += A[j][i]; sum->X[i][j] += q->B[i] * M[j] - (i == j) * MB; }
    }
    then_crossed(Y, arm, A);
    crossed(arm, Z, Z);
    for (int i = 0; i < 3; i++) {
        sum->f[i] += F[i];
        for (int j = 0; j < 3; j++) { sum->S[i][j] += T[i][j]; sum->Y[i][j] += Y[i][j]; sum->X[i][j] += Z[i][j] - A[i][j]; }
    }
}
static void step_back(Sum *sum, const double *e) {                                        /* to a point that is e nearer to the base */
    double A[3][3], Z[3][3];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Z[i][j] = sum->Y[j][i];
    Z[0][1] -= sum->f[2]; Z[0][2] += sum->f[1]; Z[1][0] += sum->f[2]; Z[1][2] -= sum->f[0]; Z[2][0] -= sum->f[1]; Z[2][1] += sum->f[0];
    crossed(e, sum->S, A);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) sum->Y[i][j] += A[i][j];
    then_crossed(sum->Y, e, A);
    crossed(e, Z, Z);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) sum->X[i][j] += Z[i][j] - A[i][j];
}

/* What the loads `at` the nodes do to the Hessian of the segments from `first` on (Eq. 7 with 18): H_kj = -W_k' (X_k - Y_k [pivot_k - pivot_j]x) W_j
   for k >= j. The work does not depend on how many loads there are. W, V: the columns of W_j and of [pivot_j - p_0]x W_j. `start` gets the derivatives
   of the gradient when the whole beam is turned about its start (3 rows) or moved (3): the same formula with W = I. */
static void add_sums(const Beam *b, const Sum *at, int first, const double W[3][NU], const double V[3][NU], double H[NU][NU], double (*start)[NU]) {
    Sum q = at[N];
    for (int k = N - 1; k >= first; k--) {
        double e[3], Z[3][3], A[3][3], C[3][3];
        minus(b->p[k + 1], b->pivot[k], e);
        step_back(&q, e);
        minus(b->pivot[k], b->p[0], e);
        then_crossed(q.Y, e, Z);
        for (int a = 0; a < 3; a++) for (int j = 0; j < 3; j++) {
            A[a][j] = C[a][j] = 0.0;
            for (int i = 0; i < 3; i++) { A[a][j] += b->W[k][i][a] * (Z[i][j] - q.X[i][j]); C[a][j] -= b->W[k][i][a] * q.Y[i][j]; }
        }
        if (start) for (int a = 0; a < 3; a++) for (int j = 0; j < 3; j++) { start[j][3 * k + a] = A[a][j]; start[3 + j][3 * k + a] = C[a][j]; }
        for (int a = 0; a < 3; a++) {
            double *row = H[3 * k + a], a0 = A[a][0], a1 = A[a][1], a2 = A[a][2], c0 = C[a][0], c1 = C[a][1], c2 = C[a][2];
            for (int i = 3 * first; i < 3 * k + 3; i++)
                row[i] += a0 * W[0][i] + a1 * W[1][i] + a2 * W[2][i] + c0 * V[0][i] + c1 * V[1][i] + c2 * V[2][i];
        }
        minus(b->pivot[k], b->p[k], e);
        step_back(&q, e);
        for (int i = 0; i < 3; i++) {
            q.f[i] += at[k].f[i];
            for (int j = 0; j < 3; j++) { q.S[i][j] += at[k].S[i][j]; q.Y[i][j] += at[k].Y[i][j]; q.X[i][j] += at[k].X[i][j]; }
        }
    }
}

static void hessian_of(const double *theta, Beam *b, int firm, double H[NU][NU], double (*start)[NU]) {      /* Eq. 7; `firm`: with the stiffness of the walls */
    static const double none[3][3] = {{0}};
    Sum at[N + 1], pair[N + 1];
    double W[3][NU], V[3][NU];
    memset(H, 0, sizeof(double) * NU * NU);
    memset(at, 0, sizeof at);
    memset(pair, 0, sizeof pair);
    for (int j = 0; j < N; j++) {
        double base[3], x[3][3];
        minus(b->pivot[j], b->p[0], base);
        crossed(base, b->W[j], x);
        for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) { W[i][3 * j + k] = b->W[j][i][k]; V[i][3 * j + k] = x[i][k]; }
    }
    for (int s = 0; s < 2; s++) {
        Load *q = &b->load[s];
        double arm[3];
        int node = s == INNER ? N : OVERLAP;
        field_curvature(q->rho, theta + 3, b->M[s], q->T);
        minus(b->c[s], b->p[node], arm);
        add_load(&at[node], arm, q->F, q->T, q, b->M[s]);
    }
    for (int a = 0; a < b->pushes; a++) {
        double arm[3];
        minus(b->pair[a].c, b->p[N], arm);
        add_load(&pair[N], arm, b->pair[a].F, b->pair[a].T, NULL, NULL);
    }
    for (int l = 0; l < b->touching; l++) {
        const Touch *q = &b->touch[l];
        double arm[3];
        minus(q->c, b->p[q->node], arm);
        add_load(&at[q->node], arm, q->F, firm ? q->T : none, NULL, NULL);
    }
    add_sums(b, at, 0, W, V, H, start);
    add_sums(b, pair, OVERLAP, W, V, H, NULL);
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
                H[3 * j + i][3 * j + k] += z[i] + (i == k) * h * b->K[j][i]
                    - h * h * (b2 * Y[i][k] - db * wxy[i] * w[k] + dc * (w[i] * wy - y[i] * w2) * w[k]
                               + c3 * ((i == k) * wy + w[i] * y[k] - 2.0 * y[i] * w[k]));
        }
    }
    for (int j = 0; j < NU; j++) for (int i = j + 1; i < NU; i++) H[j][i] = H[i][j];
}

/* ---------------------------------------------------------------- linear algebra, on the Hessian scaled by the elastic
   stiffness: without magnets it is the identity, and its lowest eigenvalue reaches 0 at a snap */
static void scaling(const Beam *b, double *scale) {
    for (int i = 0; i < NU; i++) scale[i] = 1.0 / sqrt(b->h[i / 3] * b->K[i / 3][i % 3]);
}
static void rescale(double H[NU][NU], const double *scale) {
    for (int i = 0; i < NU; i++) for (int j = 0; j < NU; j++) H[i][j] *= scale[i] * scale[j];
}
static int cholesky(double A[NU][NU]) {                /* lower triangle, in place, four columns at a time; 0 if A is not positive definite */
    for (int j = 0; j < NU; j += 4) {
        const double *a = A[j], *b = A[j + 1], *c = A[j + 2], *d = A[j + 3];
        double inverse[4];
        for (int i = j; i < NU; i++) {
            double *row = A[i], x[4] = {0.0};
            for (int k = 0; k < j; k++) { x[0] += row[k] * a[k]; x[1] += row[k] * b[k]; x[2] += row[k] * c[k]; x[3] += row[k] * d[k]; }
            for (int n = 0; n < 4 && j + n <= i; n++) {
                double s = row[j + n] - x[n];
                for (int k = 0; k < n; k++) s -= row[j + k] * A[j + n][j + k];
                if (j + n < i) { row[j + n] = s * inverse[n]; continue; }
                if (!(s > 0.0)) return 0;
                row[i] = sqrt(s);
                inverse[n] = 1.0 / row[i];
            }
        }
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
static void solve_all(const double L[NU][NU], const double *scale, const double b[NP][NU], double x[NP][NU]) {      /* H x = -b for each row */
    double y[NU][NP];
    for (int i = 0; i < NU; i++) {
        for (int n = 0; n < NP; n++) y[i][n] = -b[n][i] * scale[i];
        for (int k = 0; k < i; k++) for (int n = 0; n < NP; n++) y[i][n] -= L[i][k] * y[k][n];
        for (int n = 0; n < NP; n++) y[i][n] /= L[i][i];
    }
    for (int i = NU - 1; i >= 0; i--) {
        for (int n = 0; n < NP; n++) y[i][n] /= L[i][i];
        for (int k = 0; k < i; k++) for (int n = 0; n < NP; n++) y[k][n] -= L[i][k] * y[i][n];
    }
    for (int n = 0; n < NP; n++) for (int i = 0; i < NU; i++) x[n][i] = y[i][n] * scale[i];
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
   Returns the number of iterations, or minus that if there is no stable shape. `u` is the start and the result. `other` may be
   another start, which is taken if its energy is lower: the strains that the Jacobian predicts save half of the iterations. */
int solve(const Model *model, const double *theta, double *u, const double *other, double tol, double max_step, int max_iter) {
    Beam both[2], *b = both, *trial = both + 1;
    double H[NU][NU], L[NU][NU], scale[NU], g[NU], step[NU];
    int close = is_close(model, theta);
    build(model, theta, u, close, b);
    scaling(b, scale);
    double e = energy_of(b);
    if (other) {
        build(model, theta, other, close, trial);
        double less = energy_of(trial);
        if (less < e) { b = trial; trial = both; e = less; }
    }
    for (int iteration = 1; iteration <= max_iter; iteration++) {
        double size = 0.0, slope = 0.0, fraction = 1.0;
        gradient_of(b, g);
        hessian_of(theta, b, 1, H, NULL);
        rescale(H, scale);
        memcpy(L, H, sizeof L);
        int stable = cholesky(L);
        if (!stable) {                                                      /* go down the energy where it curves downwards, too */
            double values[NU], vectors[NU][NU];
            for (int count = 12;; count = NU) {
                memcpy(L, H, sizeof L);
                if (!eigen(L, count, values, vectors)) return -iteration;
                if (count == NU || values[count - 1] > 1e-6) break;
            }
            for (int k = 0; k < NU && values[k] < 1e-6; k++) {
                double change = fmax(fabs(values[k]), 1e-6) - values[k];
                for (int i = 0; i < NU; i++) for (int j = 0; j <= i; j++) H[i][j] += change * vectors[k][i] * vectors[k][j];
            }
            memcpy(L, H, sizeof L);
            if (!cholesky(L)) return -iteration;
        }
        solve_with(L, scale, g, step);
        for (int i = 0; i < NU; i++) size = fmax(size, fabs(step[i]));
        if (!(size < 1e6)) return -iteration;
        const double *here = b->u[0];
        if (size < tol) {
            for (int i = 0; i < NU; i++) u[i] = here[i] - step[i];
            return stable ? iteration : -iteration;
        }
        double shorter = fmin(1.0, max_step / size), less;
        for (int i = 0; i < NU; i++) { step[i] *= -shorter; slope += g[i] * step[i]; }
        for (;; fraction *= 0.5) {
            for (int i = 0; i < NU; i++) u[i] = here[i] + fraction * step[i];
            build(model, theta, u, close, trial);
            less = energy_of(trial);
            if (less <= e + 1e-4 * fraction * slope + ROUNDING || fraction < 1e-8) break;
        }
        Beam *last = b;
        b = trial; trial = last; e = less;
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

/* The stiffness along a strain change, relative to that without magnets. */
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

/* dg/dtheta (Eq. 9-10), and the change of the nodes, bends, frames and tips with theta at fixed strain. */
typedef struct { double g[NP][NU], phi[N + 1][3][NP], p[N + 1][3][NP], pivot[N][3][NP], dc[2][3][NP], tips[2][3][NP]; } Slopes;

static void touch_slope(const Touch *q, const Slopes *d, int k, double *dc) {             /* the same for a point that a wall touches */
    for (int i = 0; i < 3; i++)
        dc[i] = q->tip >= 0 ? d->tips[q->tip][i][k] : d->p[q->node][i][k] + (q->part > 0.0 ? q->part * (d->pivot[q->segment][i][k] - d->p[q->node][i][k]) : 0.0);
}

/* How that moment changes with theta[k], when c moves by dc and F and tau change by dF and dtau. */
static void send_slope(const Beam *b, const Slopes *d, int k, int first, int node, const double *c, const double *dc, const double *F, const double *dF,
                       const double *dtau, double dv[N][3][NP]) {
    for (int j = first; j < node; j++) {
        double move[3], arm[3], x[3], y[3];
        for (int i = 0; i < 3; i++) move[i] = dc[i] - d->pivot[j][i][k];
        minus(c, b->pivot[j], arm);
        cross(move, F, x);
        cross(arm, dF, y);
        for (int i = 0; i < 3; i++) dv[j][i][k] += x[i] + y[i] + (dtau ? dtau[i] : 0.0);
    }
}

static void parameter_slopes(const Model *model, const Beam *b, Slopes *d) {      /* once `hessian_of` has filled in the T of the loads */
    static const double dh[2][2] = {{0.0, 1.0 / OVERLAP}, {1.0 / EXPOSED, -1.0 / EXPOSED}};
    double dM[2][3][NP] = {{{0}}}, dv[N][3][NP], (*dp)[3][NP] = d->p;
    memset(d, 0, sizeof *d);
    memset(dv, 0, sizeof dv);
    for (int j = 0; j < N; j++) {
        double bend[3];
        apply(b->R[j], b->u[j], bend);
        for (int k = 6; k < NP; k++) {
            double change = dh[j >= OVERLAP][k - 6], phi[3] = COLUMN(d->phi[j], k), dt[3], before = model->bend_at, after = 1.0 - before;
            cross(phi, b->t[j], dt);
            for (int i = 0; i < 3; i++) {
                d->pivot[j][i][k] = dp[j][i][k] + before * (b->t[j][i] * change + b->h[j] * dt[i]);
                d->phi[j + 1][i][k] = phi[i] += bend[i] * change;
            }
            cross(phi, b->t[j + 1], dt);
            for (int i = 0; i < 3; i++) dp[j + 1][i][k] = d->pivot[j][i][k] + after * (b->t[j + 1][i] * change + b->h[j] * dt[i]);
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
    for (int s = 0; s < 2; s++) {
        const Load *q = &b->load[s];
        double swapped[3][3];
        field_gradient(q->rho, b->M[s], swapped);
        for (int k = 0; k < NP; k++) {
            double dc[3] = COLUMN(d->dc[s], k), turn[3] = COLUMN(dM[s], k), move[3] = {dc[0] - (k == 0), dc[1] - (k == 1), dc[2] - (k == 2)};
            double dm[3] = {k == 3, k == 4, k == 5}, dF[3], dB[3], dtau[3], x[3], y[3];
            apply(q->G, turn, dF); apply(q->T, move, x); apply(swapped, dm, y);
            for (int i = 0; i < 3; i++) dF[i] += x[i] + y[i];
            apply(q->G, move, dB); field(q->rho, dm, x);
            for (int i = 0; i < 3; i++) dB[i] += x[i];
            cross(turn, q->B, dtau); cross(b->M[s], dB, x);
            for (int i = 0; i < 3; i++) dtau[i] += x[i];
            send_slope(b, d, k, 0, s == INNER ? N : OVERLAP, b->c[s], dc, q->F, dF, dtau, dv);
        }
    }
    for (int k = 6; k < NP; k++) {         /* the charges of the inner magnet feel how they move in the frame of the outer one, and turn with it */
        double dc[3] = COLUMN(d->dc[INNER], k), base[3] = COLUMN(d->dc[OUTER], k), phi[3] = COLUMN(d->phi[N], k), frame[3] = COLUMN(d->phi[OVERLAP], k);
        double F[3] = {0, 0, 0}, dF[3] = {0, 0, 0}, dtau[3] = {0, 0, 0};
        for (int a = 0; a < b->pushes; a++) {
            const Push *q = &b->pair[a];
            double arm[3], from[3], turned[3], move[3], x[3], y[3], z[3];
            minus(q->c, b->c[INNER], arm); minus(q->c, b->c[OUTER], from);
            cross(phi, arm, turned); cross(frame, from, x);
            for (int i = 0; i < 3; i++) move[i] = dc[i] + turned[i] - base[i] - x[i];
            apply(q->T, move, x); cross(frame, q->F, y);
            for (int i = 0; i < 3; i++) x[i] += y[i];
            cross(turned, q->F, y); cross(arm, x, z);
            for (int i = 0; i < 3; i++) { F[i] += q->F[i]; dF[i] += x[i]; dtau[i] += y[i] + z[i]; }
        }
        send_slope(b, d, k, OVERLAP, N, b->c[INNER], dc, F, dF, dtau, dv);
    }
    for (int l = 0; l < b->touching; l++) for (int k = 6; k < NP; k++) {
        const Touch *q = &b->touch[l];
        double dc[3], dF[3];
        touch_slope(q, d, k, dc);
        apply(q->T, dc, dF);
        send_slope(b, d, k, 0, q->node, q->c, dc, q->F, dF, NULL, dv);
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

static double quadratic(const double H[NU][NU], const double *x) {
    double sum = 0.0;
    for (int i = 0; i < NU; i++) {
        double y = 0.0;
        for (int j = 0; j < NU; j++) y += H[i][j] * x[j];
        sum += x[i] * y;
    }
    return sum;
}

/* Values at a stable shape and, depending on `slopes`, their derivatives in theta along the equilibrium: 1 for the strains, the tips (Eq. 12)
   and the push of the walls (Eq. 17), 2 also for ln(tip stiffness), the two lowest stiffness ratios, and the alignment. The derivative along the
   magnet's own moment is left at zero for the stability terms: a robot can turn a magnet, not strengthen it. Where only the
   walls keep the beam in its shape, the tip stiffness is set to a very small one, and the ratio is negative.
   Returns 0 if the shape is not stable. */
static const double HELD_BY_WALL = 1e-6;                                                            /* N/m */
int describe(const Model *model, const double *theta, const double *u, int slopes, Shape *out) {
    Beam b;
    double H[NU][NU], L[NU][NU], alone[NU][NU], scale[NU], beam[NP][NU]; /* `alone`: without the stiffness of the walls */
    int close = is_close(model, theta);
    build(model, theta, u, close, &b);
    scaling(&b, scale);
    hessian_of(theta, &b, 1, H, beam + 2);
    memcpy(L, H, sizeof L);
    rescale(L, scale);
    if (!b.touching) memcpy(alone, L, sizeof alone);
    if (!cholesky(L)) return 0;
    if (b.touching) {
        hessian_of(theta, &b, 0, H, NULL);
        memcpy(alone, H, sizeof alone);
        rescale(alone, scale);
    }
    memcpy(out->tips, b.tip, sizeof b.tip);
    memcpy(out->nodes, b.p, sizeof b.p);
    out->energy = energy_of(&b);
    out->wall_force = b.wall_force;
    if (slopes != 1 && !out->has_modes) {
        double copy[NU][NU];
        memcpy(copy, alone, sizeof copy);
        if (!eigen(copy, 2, out->ratios, out->modes)) return 0;
        for (int s = 0; s < 2; s++) for (int i = 0; i < NU; i++) out->modes[s][i] *= scale[i];
        out->has_modes = 1;
    }
    int held = !b.touching || cholesky(alone);
    const double (*factor)[NU] = b.touching ? alone : L;
    double softness = held ? weakest(&b, factor, scale, out->weakest) : 1.0 / HELD_BY_WALL;
    out->tip_stiffness = 1.0 / softness;
    const Load *q = &b.load[0];
    double size_M = sqrt(dot(b.M[INNER], b.M[INNER])), size_B = sqrt(dot(q->B, q->B));
    out->alignment = dot(b.M[INNER], q->B) / (size_M * size_B);
    if (!slopes) return 1;

    Slopes d;
    double (*du)[NU] = out->d_strains, S[2][3][NU] = {{{0}}}, push[NU] = {0.0};
    parameter_slopes(model, &b, &d);
    solve_all(L, scale, d.g, du);
    lever(&b, b.tip[INNER], 0, N, S[INNER]);
    lever(&b, b.tip[OUTER], 0, OVERLAP, S[OUTER]);
    memset(out->d_wall_force, 0, sizeof out->d_wall_force);
    for (int l = 0; l < b.touching; l++) {                               /* d(k gap) = k n . dc, with -F = k gap n */
        const Touch *t = &b.touch[l];
        double C[3][NU], n[3], dc[3], stiff = -model->wall_stiffness / sqrt(dot(t->F, t->F));
        for (int i = 0; i < 3; i++) n[i] = stiff * t->F[i];
        lever(&b, t->c, 0, t->node, C);
        for (int j = 0; j < 3 * t->node; j++) push[j] += n[0] * C[0][j] + n[1] * C[1][j] + n[2] * C[2][j];
        for (int k = 6; k < NP; k++) { touch_slope(t, &d, k, dc); out->d_wall_force[k] += dot(n, dc); }
    }
    for (int k = 0; k < NP; k++) {
        for (int j = 0; j < NU; j++) out->d_wall_force[k] += push[j] * du[k][j];
        for (int s = 0; s < 2; s++) for (int i = 0; i < 3; i++) {
            double x = d.tips[s][i][k];
            for (int j = 0; j < NU; j++) x += S[s][i][j] * du[k][j];
            out->d_tips[s][i][k] = x;
        }
    }
    double reach[3], change[NP][NU];
    minus(b.tip[INNER], b.p[0], reach);
    for (int j = 0; j < NU; j++) {
        double bend = b.h[j / 3] * b.u[j / 3][j % 3];
        beam[0][j] = model->K_inner[j % 3] * bend;
        beam[1][j] = j < 3 * OVERLAP ? model->K_outer[j % 3] * bend : 0.0;
    }
    solve_all(L, scale, beam, change);
    for (int k = 0; k < NP; k++) {
        double axis[3] = {k == 2 || k == 5, k == 3 || k == 6, k == 4 || k == 7}, move[3] = {0, 0, 0};
        if (k >= 5) memcpy(move, axis, sizeof move);
        else if (k >= 2) cross(axis, reach, move);
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < NU; j++) move[i] += S[INNER][i][j] * change[k][j];
            out->d_beam[i][k] = move[i];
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

    /* stability: one-sided differences of the exact Hessian along the equilibrium, over shorter steps where stiff walls push. The softness of the
       tip is 1/k = s' x with H x = s, so that d(1/k) = 2 ds' x - x' dH x */
    double m[3] = {theta[3], theta[4], theta[5]}, strength = sqrt(dot(m, m)), turns[2][3], s0[NU] = {0.0}, soft[NU] = {0.0}, before = 0.0;
    int small = fabs(m[0]) <= fabs(m[1]) && fabs(m[0]) <= fabs(m[2]) ? 0 : fabs(m[1]) <= fabs(m[2]) ? 1 : 2;
    cross(m, ((double[3]){small == 0, small == 1, small == 2}), turns[0]);
    double length = sqrt(dot(turns[0], turns[0]));
    for (int i = 0; i < 3; i++) turns[0][i] /= length;
    cross(m, turns[0], turns[1]);
    for (int i = 0; i < 3; i++) turns[1][i] /= strength;
    if (held) {
        for (int i = 0; i < 3; i++) for (int j = 0; j < NU; j++) s0[j] += out->weakest[i] * S[INNER][i][j];
        solve_with(factor, scale, s0, soft);
        before = quadratic(H, soft);
    }
    memset(out->d_log_k, 0, sizeof out->d_log_k);
    memset(out->d_ratios, 0, sizeof out->d_ratios);
    for (int way = 0; way < 7; way++) {
        double along[NP] = {0}, step = (b.touching ? 0.1 : 1.0) * (way < 3 ? 1e-6 : way < 5 ? 1e-5 * strength : 1e-7), moved[NP], bent[NU], P[3][NU] = {{0}};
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
        double H2[NU][NU], change[3] = {0, 0, 0};
        build(model, moved, bent, close, &near);
        hessian_of(moved, &near, 0, H2, NULL);
        if (held) {
            double softer = before - quadratic(H2, soft);
            lever(&near, near.tip[INNER], 0, N, P);
            for (int i = 0; i < 3; i++) for (int j = 0; j < NU; j++) softer += 2.0 * out->weakest[i] * (P[i][j] - S[INNER][i][j]) * soft[j];
            change[0] = -softer / softness / step;
        }
        for (int s = 0; s < 2; s++) change[1 + s] = (ratio_along(&near, H2, out->modes[s]) - out->ratios[s]) / step;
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
