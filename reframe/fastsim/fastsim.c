/* Control loop of robosuite 1.4.1 (Panda arms, OSC_POSE, binary gripper) on top of the installed MuJoCo library.
 *
 * robosuite evaluates its operational-space controller in Python at every physics step and calls mj_forward twice before every
 * mj_step.  Here the same arithmetic runs in C.  mode 0 ("exact") makes the same MuJoCo calls as robosuite; mode 1 ("fast") uses
 * mj_step1 / controller / mj_step2, which computes every quantity once.  Both read the observation at the physics step at which
 * robosuite's observables read it, and test success on the same (one physics step old) body positions.
 */
#include <math.h>
#include <string.h>
#include <mujoco/mujoco.h>

#define MAXR 2
#define NJ 7
#define MAXNV 128
enum { LIFT = 0, CAN = 1, SQUARE = 2, TRANSPORT = 3 };

typedef struct {
  int eef_site, eef_body, qpos[NJ], qvel[NJ], act[NJ], gqpos[2], gact[2];
  double tlo[NJ], thi[NJ], gbias[2], gweight[2];
} Robot;

typedef struct {
  int task, nrobot, nsub, mode, obs_dim, act_dim;
  int body[4];            /* lift: cube; can: can; square: nut, peg; transport: payload, trash */
  int geom[4];            /* transport: lid handle, target bin base, trash bin base */
  int n_a, n_b, n_c, n_d; /* transport contact lists: target bin base, payload, trash bin base, trash */
  int la[64], lb[64], lc[64], ld[64];
  double par[8];          /* lift: z limit; can: xlo xhi ylo yhi zlo zhi; square: z limit, xy tolerance */
  double sample_dt, model_dt;
  Robot r[MAXR];
} Cfg;

typedef struct {
  double goal_pos[MAXR][3], goal_ori[MAXR][9], grip[MAXR][2], q0[MAXR][NJ];
  double obs[80];
  double since;           /* time since the observables were last sampled */
  int sampled, t;
} State;

int fs_sizeof_cfg(void) { return (int)sizeof(Cfg); }
int fs_sizeof_state(void) { return (int)sizeof(State); }

/* ---------------------------------------------------------------- small linear algebra (row-major) */
static int inverse(const double *A, double *X, int n) {
  double W[NJ][2 * NJ];
  for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { W[i][j] = A[i * n + j]; W[i][n + j] = (i == j); }
  for (int c = 0; c < n; c++) {
    int p = c;
    for (int i = c + 1; i < n; i++) if (fabs(W[i][c]) > fabs(W[p][c])) p = i;
    if (fabs(W[p][c]) < 1e-300) return 0;
    if (p != c) for (int j = 0; j < 2 * n; j++) { double t = W[c][j]; W[c][j] = W[p][j]; W[p][j] = t; }
    double q = 1.0 / W[c][c];
    for (int j = 0; j < 2 * n; j++) W[c][j] *= q;
    for (int i = 0; i < n; i++) if (i != c) {
      double f = W[i][c];
      if (f != 0) for (int j = c; j < 2 * n; j++) W[i][j] -= f * W[c][j];
    }
  }
  for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) X[i * n + j] = W[i][n + j];
  return 1;
}

/* quaternion (x, y, z, w) to matrix, in single precision as robosuite does */
static void quat2mat_f(const double *qd, double *R) {
  float q[4] = {(float)qd[3], (float)qd[0], (float)qd[1], (float)qd[2]};
  float n = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
  float s = (float)sqrt(2.0 / n);
  for (int i = 0; i < 4; i++) q[i] *= s;
#define Q(a, b) ((double)(q[a] * q[b]))
  R[0] = 1 - Q(2, 2) - Q(3, 3); R[1] = Q(1, 2) - Q(3, 0); R[2] = Q(1, 3) + Q(2, 0);
  R[3] = Q(1, 2) + Q(3, 0); R[4] = 1 - Q(1, 1) - Q(3, 3); R[5] = Q(2, 3) - Q(1, 0);
  R[6] = Q(1, 3) - Q(2, 0); R[7] = Q(2, 3) + Q(1, 0); R[8] = 1 - Q(1, 1) - Q(2, 2);
#undef Q
}

/* rotation matrix to quaternion (x, y, z, w) with w >= 0 */
static void mat2quat(const double *R, double *q) {
  double t[4] = {R[0] - R[4] - R[8], R[4] - R[0] - R[8], R[8] - R[0] - R[4], R[0] + R[4] + R[8]};
  int k = 0;
  for (int i = 1; i < 4; i++) if (t[i] > t[k]) k = i;
  double x, y, z, w;
  if (k == 0) { x = 1 + t[0]; y = R[1] + R[3]; z = R[2] + R[6]; w = R[7] - R[5]; }
  else if (k == 1) { x = R[1] + R[3]; y = 1 + t[1]; z = R[5] + R[7]; w = R[2] - R[6]; }
  else if (k == 2) { x = R[2] + R[6]; y = R[5] + R[7]; z = 1 + t[2]; w = R[3] - R[1]; }
  else { x = R[7] - R[5]; y = R[2] - R[6]; z = R[3] - R[1]; w = 1 + t[3]; }
  double n = sqrt(x * x + y * y + z * z + w * w);
  if (w < 0) n = -n;
  q[0] = x / n; q[1] = y / n; q[2] = z / n; q[3] = w / n;
}

/* ---------------------------------------------------------------- controller */
static void set_goal(const Robot *r, const mjData *d, State *s, int i, const double *a) {
  const double *p = d->site_xpos + 3 * r->eef_site, *R = d->site_xmat + 9 * r->eef_site;
  double v[6];
  for (int j = 0; j < 6; j++) { double c = a[j] > 1 ? 1 : (a[j] < -1 ? -1 : a[j]); v[j] = c * (j < 3 ? 0.05 : 0.5); }
  if (v[3] != 0 || v[4] != 0 || v[5] != 0) {
    double ang = sqrt(v[3] * v[3] + v[4] * v[4] + v[5] * v[5]), q[4], D[9];
    for (int j = 0; j < 3; j++) q[j] = v[3 + j] / ang * sin(ang / 2);
    q[3] = cos(ang / 2);
    quat2mat_f(q, D);
    double *G = s->goal_ori[i];
    for (int a1 = 0; a1 < 3; a1++) for (int b = 0; b < 3; b++)
      G[3 * a1 + b] = D[3 * a1] * R[b] + D[3 * a1 + 1] * R[3 + b] + D[3 * a1 + 2] * R[6 + b];
  }
  for (int j = 0; j < 3; j++) s->goal_pos[i][j] = p[j] + v[j];
}

static void control(const mjModel *m, mjData *d, const Robot *r, State *s, int i, double grip_action) {
  const int nv = m->nv;
  static const double kp = 150.0;
  const double kd = 2 * sqrt(kp), jkp = 10.0, jkv = 2 * sqrt(10.0);
  double jacp[3 * MAXNV], jacr[3 * MAXNV], fullM[MAXNV * MAXNV];
  mj_jacSite(m, d, jacp, jacr, r->eef_site);
  mj_fullM(m, fullM, d->qM);
  double J[6][NJ], M[NJ * NJ], Mi[NJ * NJ], vel[6];
  for (int a = 0; a < 3; a++) {
    vel[a] = vel[3 + a] = 0;
    for (int j = 0; j < nv; j++) { vel[a] += jacp[a * nv + j] * d->qvel[j]; vel[3 + a] += jacr[a * nv + j] * d->qvel[j]; }
    for (int j = 0; j < NJ; j++) { J[a][j] = jacp[a * nv + r->qvel[j]]; J[3 + a][j] = jacr[a * nv + r->qvel[j]]; }
  }
  for (int a = 0; a < NJ; a++) for (int b = 0; b < NJ; b++) M[a * NJ + b] = fullM[r->qvel[a] * nv + r->qvel[b]];
  inverse(M, Mi, NJ);
  double MiJt[NJ][6], L[36], Lp[9], Lo[9], F[36], P[9], O[9];
  for (int a = 0; a < NJ; a++) for (int b = 0; b < 6; b++) { double t = 0; for (int c = 0; c < NJ; c++) t += Mi[a * NJ + c] * J[b][c]; MiJt[a][b] = t; }
  for (int a = 0; a < 6; a++) for (int b = 0; b < 6; b++) { double t = 0; for (int c = 0; c < NJ; c++) t += J[a][c] * MiJt[c][b]; L[a * 6 + b] = t; }
  for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) { Lp[a * 3 + b] = L[a * 6 + b]; Lo[a * 3 + b] = L[(3 + a) * 6 + 3 + b]; }
  inverse(L, F, 6); inverse(Lp, P, 3); inverse(Lo, O, 3);

  const double *pos = d->site_xpos + 3 * r->eef_site, *R = d->site_xmat + 9 * r->eef_site, *G = s->goal_ori[i];
  double f[6], w[6], oe[3] = {0, 0, 0};
  for (int c = 0; c < 3; c++) {                       /* 0.5 * sum of cross(current column, desired column) */
    double x[3] = {R[c], R[3 + c], R[6 + c]}, y[3] = {G[c], G[3 + c], G[6 + c]};
    oe[0] += 0.5 * (x[1] * y[2] - x[2] * y[1]); oe[1] += 0.5 * (x[2] * y[0] - x[0] * y[2]); oe[2] += 0.5 * (x[0] * y[1] - x[1] * y[0]);
  }
  for (int a = 0; a < 3; a++) { f[a] = kp * (s->goal_pos[i][a] - pos[a]) - kd * vel[a]; f[3 + a] = kp * oe[a] - kd * vel[3 + a]; }
  for (int a = 0; a < 3; a++) {
    w[a] = P[a * 3] * f[0] + P[a * 3 + 1] * f[1] + P[a * 3 + 2] * f[2];
    w[3 + a] = O[a * 3] * f[3] + O[a * 3 + 1] * f[4] + O[a * 3 + 2] * f[5];
  }
  double pt[NJ], u[NJ], Fv[6], v6[6];                 /* nullspace torque N^T pt = pt - J^T F (J M^-1) pt */
  for (int a = 0; a < NJ; a++) u[a] = jkp * (s->q0[i][a] - d->qpos[r->qpos[a]]) - jkv * d->qvel[r->qvel[a]];
  for (int a = 0; a < NJ; a++) { pt[a] = 0; for (int b = 0; b < NJ; b++) pt[a] += M[a * NJ + b] * u[b]; }
  for (int b = 0; b < 6; b++) { v6[b] = 0; for (int a = 0; a < NJ; a++) v6[b] += MiJt[a][b] * pt[a]; }
  for (int a = 0; a < 6; a++) { Fv[a] = 0; for (int b = 0; b < 6; b++) Fv[a] += F[a * 6 + b] * v6[b]; }
  for (int a = 0; a < NJ; a++) {
    double t = d->qfrc_bias[r->qvel[a]] + pt[a];
    for (int b = 0; b < 6; b++) t += J[b][a] * (w[b] - Fv[b]);
    t = t > r->thi[a] ? r->thi[a] : (t < r->tlo[a] ? r->tlo[a] : t);
    d->ctrl[r->act[a]] = t;
  }
  double sg = (grip_action > 0) - (grip_action < 0);
  for (int j = 0; j < 2; j++) {
    double g = s->grip[i][j] + (j ? 1.0 : -1.0) * 0.01 * sg;
    s->grip[i][j] = g > 1 ? 1 : (g < -1 ? -1 : g);
    d->ctrl[r->gact[j]] = r->gbias[j] + r->gweight[j] * s->grip[i][j];
  }
}

/* ---------------------------------------------------------------- observations and success */
static int touching(const mjData *d, const int *a, int na, const int *b, int nb) {
  for (int c = 0; c < d->ncon; c++) {
    int g1 = d->contact[c].geom1, g2 = d->contact[c].geom2, i1 = 0, i2 = 0, j1 = 0, j2 = 0;
    for (int i = 0; i < na; i++) { i1 |= a[i] == g1; i2 |= a[i] == g2; }
    for (int i = 0; i < nb; i++) { j1 |= b[i] == g1; j2 |= b[i] == g2; }
    if ((i1 && j2) || (i2 && j1)) return 1;
  }
  return 0;
}

static double *put3(double *o, const double *x) { o[0] = x[0]; o[1] = x[1]; o[2] = x[2]; return o + 3; }
static double *put_quat(double *o, const double *q) { o[0] = q[1]; o[1] = q[2]; o[2] = q[3]; o[3] = q[0]; return o + 4; }
static double *diff3(double *o, const double *a, const double *b) { for (int i = 0; i < 3; i++) o[i] = a[i] - b[i]; return o + 3; }

static void observe(const Cfg *c, const mjData *d, double *o) {
  for (int i = 0; i < c->nrobot; i++) {
    const Robot *r = &c->r[i];
    o = put3(o, d->site_xpos + 3 * r->eef_site);
    o = put_quat(o, d->xquat + 4 * r->eef_body);
    *o++ = d->qpos[r->gqpos[0]]; *o++ = d->qpos[r->gqpos[1]];
  }
  const double *e0 = d->site_xpos + 3 * c->r[0].eef_site, *b0 = d->xpos + 3 * c->body[0];
  if (c->task == TRANSPORT) {
    const double *e1 = d->site_xpos + 3 * c->r[1].eef_site, *b1 = d->xpos + 3 * c->body[1], *lid = d->geom_xpos + 3 * c->geom[0];
    o = put3(o, b0); mat2quat(d->xmat + 9 * c->body[0], o); o += 4;
    o = put3(o, b1); mat2quat(d->xmat + 9 * c->body[1], o); o += 4;
    o = put3(o, lid); mat2quat(d->geom_xmat + 9 * c->geom[0], o); o += 4;
    o = put3(o, d->geom_xpos + 3 * c->geom[1]); o = put3(o, d->geom_xpos + 3 * c->geom[2]);
    o = diff3(o, b0, e0); o = diff3(o, lid, e0); o = diff3(o, b0, e1); o = diff3(o, b1, e1);
    *o++ = touching(d, c->la, c->n_a, c->lb, c->n_b);
    *o++ = touching(d, c->lc, c->n_c, c->ld, c->n_d);
    return;
  }
  o = put3(o, b0);
  o = put_quat(o, d->xquat + 4 * c->body[0]);
  if (c->task == LIFT) { diff3(o, e0, b0); return; }
  /* object pose in the gripper frame */
  double qe[4], qo[4], Re[9], Ro[9], Rr[9], v[3];
  put_quat(qe, d->xquat + 4 * c->r[0].eef_body); put_quat(qo, d->xquat + 4 * c->body[0]);
  quat2mat_f(qe, Re); quat2mat_f(qo, Ro);
  for (int i = 0; i < 3; i++) v[i] = (double)(float)b0[i] - (double)(float)e0[i];
  for (int i = 0; i < 3; i++) {
    o[i] = Re[i] * v[0] + Re[3 + i] * v[1] + Re[6 + i] * v[2];
    for (int j = 0; j < 3; j++) Rr[3 * i + j] = Re[i] * Ro[j] + Re[3 + i] * Ro[3 + j] + Re[6 + i] * Ro[6 + j];
  }
  mat2quat(Rr, o + 3);
}

static int success(const Cfg *c, const mjData *d) {
  const double *b = d->xpos + 3 * c->body[0], *e = d->site_xpos + 3 * c->r[0].eef_site;
  if (c->task == LIFT) return b[2] > c->par[0];
  if (c->task == TRANSPORT) return touching(d, c->la, c->n_a, c->lb, c->n_b) && touching(d, c->lc, c->n_c, c->ld, c->n_d);
  double dx = e[0] - b[0], dy = e[1] - b[1], dz = e[2] - b[2];
  int released = 1 - tanh(10.0 * sqrt(dx * dx + dy * dy + dz * dz)) < 0.6;
  if (c->task == CAN)
    return released && c->par[0] < b[0] && b[0] < c->par[1] && c->par[2] < b[1] && b[1] < c->par[3] && c->par[4] < b[2] && b[2] < c->par[5];
  const double *p = d->xpos + 3 * c->body[1];
  return released && fabs(b[0] - p[0]) < c->par[1] && fabs(b[1] - p[1]) < c->par[1] && b[2] < c->par[0];
}

/* ---------------------------------------------------------------- stepping */
static void tick_observables(const Cfg *c, const mjData *d, State *s) {   /* robosuite's Observable.update, same float arithmetic */
  s->since += c->model_dt;
  if (!s->sampled && c->sample_dt >= s->since) { observe(c, d, s->obs); s->sampled = 1; }
  if (s->since >= c->sample_dt) {
    if (!s->sampled) observe(c, d, s->obs);
    s->since = fmod(s->since, c->sample_dt);
    s->sampled = 0;
  }
}

void fs_copy(const mjModel *m, mjData *dst, const mjData *src) { mj_copyData(dst, m, src); }
void fs_observe(const Cfg *c, const mjData *d, double *obs) { observe(c, d, obs); }
int fs_success(const Cfg *c, const mjData *d) { return success(c, d); }

/* one environment step (nsub physics steps); returns success */
int fs_step(const mjModel *m, mjData *d, const Cfg *c, State *s, const double *action) {
  for (int k = 0; k < c->nsub; k++) {
    if (c->mode == 0) mj_forward(m, d); else mj_step1(m, d);
    for (int i = 0; i < c->nrobot; i++) {
      const double *a = action + 7 * i;
      if (c->mode == 0) mj_forward(m, d);
      if (k == 0) set_goal(&c->r[i], d, s, i, a);
      control(m, d, &c->r[i], s, i, a[6]);
    }
    if (c->mode == 0) mj_step(m, d); else mj_step2(m, d);
    tick_observables(c, d, s);
  }
  s->t++;
  return success(c, d);
}

/* Execute up to he actions; stop at success or at episode step tmax.  Returns the number of executed steps.
 * trace (may be NULL): per executed step object position (3), gripper position (3), success (1). */
int fs_chunk(const mjModel *m, mjData *d, const Cfg *c, State *s, const double *actions, int he, int tmax, int *succ, double *trace) {
  *succ = 0;
  for (int i = 0; i < he; i++) {
    *succ = fs_step(m, d, c, s, actions + i * c->act_dim);
    if (trace) {
      put3(trace + 7 * i, d->xpos + 3 * c->body[0]);
      put3(trace + 7 * i + 3, d->site_xpos + 3 * c->r[0].eef_site);
      trace[7 * i + 6] = *succ;
    }
    if (*succ || s->t >= tmax) return i + 1;
  }
  return he;
}
