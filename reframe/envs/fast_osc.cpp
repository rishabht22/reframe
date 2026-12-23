// Fast inner loop for robosuite 1.4.1 single-arm environments with a Panda arm and OSC_POSE control.
//
// One robosuite control step runs 25 physics substeps, and each substep evaluates the operational-space controller in
// Python and calls mj_forward three times on the same position and velocity. This file runs the same loop in C++:
//   1. mj_forward                                        (robosuite: sim.forward() in MujocoEnv.step)
//   2. a second forward with the old control             (robosuite: Controller.update())
//   3. controller torque and gripper command, then mj_step
// Calls 2 and 3 reuse the position and velocity stages of call 1 (mj_forwardSkip), which cannot have changed. The
// constraint solver still runs three times, because each run updates the warm start of the next one.
// tests/envs/test_fast_env.py compares the result with robosuite's own loop.
#include <mujoco/mujoco.h>
#include <cmath>
#include <cstring>
#include <vector>

namespace {
constexpr int NJ = 7;

// Inverse of a small symmetric positive-definite matrix through its Cholesky factor.
bool spd_inverse(const double* A, double* out, int n) {
  double L[NJ * NJ] = {0};
  for (int i = 0; i < n; i++)
    for (int j = 0; j <= i; j++) {
      double s = A[i * n + j];
      for (int k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      if (i == j) {
        if (s <= 0) return false;
        L[i * n + i] = std::sqrt(s);
      } else {
        L[i * n + j] = s / L[j * n + j];
      }
    }
  for (int c = 0; c < n; c++) {
    double y[NJ];
    for (int i = 0; i < n; i++) {
      double s = (i == c) ? 1.0 : 0.0;
      for (int k = 0; k < i; k++) s -= L[i * n + k] * y[k];
      y[i] = s / L[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
      double s = y[i];
      for (int k = i + 1; k < n; k++) s -= L[k * n + i] * out[k * n + c];
      out[i * n + c] = s / L[i * n + i];
    }
  }
  return true;
}
}  // namespace

extern "C" {

struct OscState {
  int site, grip_act[2], arm_act[NJ], arm_dof[NJ], arm_qpos[NJ];
  double kp, kd, null_kp;       // task gains and the null-space joint gain
  double pos_scale, ori_scale;  // action in [-1, 1] to metres and radians
  double q_init[NJ];            // null-space posture
  double goal_pos[3], goal_ori[9];
  double grip[2];               // integrated gripper command
};

// Runs substeps [first, last) of one control step. The goal is set at substep 0. Returns 0, or 1 if a matrix is singular.
int osc_substeps(const mjModel* m, mjData* d, OscState* st, const double* action, int first, int last) {
  static thread_local std::vector<double> jac, M;
  const int nv = m->nv;
  jac.resize(6 * nv);
  M.resize(nv * nv);
  for (int sub = first; sub < last; sub++) {
    mj_forward(m, d);
    mj_forwardSkip(m, d, mjSTAGE_VEL, 1);

    const double* pos = d->site_xpos + 3 * st->site;
    const double* R = d->site_xmat + 9 * st->site;
    mj_jacSite(m, d, jac.data(), jac.data() + 3 * nv, st->site);
    mj_fullM(m, M.data(), d->qM);

    if (sub == 0) {
      double dl[6];
      for (int i = 0; i < 6; i++) {
        double a = action[i] < -1 ? -1 : (action[i] > 1 ? 1 : action[i]);
        dl[i] = a * (i < 3 ? st->pos_scale : st->ori_scale);
      }
      for (int i = 0; i < 3; i++) st->goal_pos[i] = pos[i] + dl[i];
      double ang = std::sqrt(dl[3] * dl[3] + dl[4] * dl[4] + dl[5] * dl[5]);
      if (dl[3] != 0 || dl[4] != 0 || dl[5] != 0) {
        // robosuite converts the rotation through single-precision quaternions; the same is done here
        double s = std::sin(ang / 2) / ang;
        float q[4] = {(float)std::cos(ang / 2), (float)(dl[3] * s), (float)(dl[4] * s), (float)(dl[5] * s)};
        float n = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        double f = std::sqrt(2.0 / n);
        for (float& v : q) v = (float)(v * f);
        float w = q[0], x = q[1], y = q[2], z = q[3];
        double D[9] = {1.0 - y * y - z * z, x * y - z * w, x * z + y * w, x * y + z * w, 1.0 - x * x - z * z,
                       y * z - x * w, x * z - y * w, y * z + x * w, 1.0 - x * x - y * y};
        for (int i = 0; i < 3; i++)
          for (int j = 0; j < 3; j++)
            st->goal_ori[3 * i + j] = D[3 * i] * R[j] + D[3 * i + 1] * R[3 + j] + D[3 * i + 2] * R[6 + j];
      }
    }

    double J[6 * NJ], v[6] = {0}, Mq[NJ * NJ], Mi[NJ * NJ];
    for (int r = 0; r < 6; r++) {
      for (int i = 0; i < nv; i++) v[r] += jac[r * nv + i] * d->qvel[i];
      for (int j = 0; j < NJ; j++) J[r * NJ + j] = jac[r * nv + st->arm_dof[j]];
    }
    for (int i = 0; i < NJ; i++)
      for (int j = 0; j < NJ; j++) Mq[i * NJ + j] = M[st->arm_dof[i] * nv + st->arm_dof[j]];
    if (!spd_inverse(Mq, Mi, NJ)) return 1;

    double err[6];
    for (int i = 0; i < 3; i++) err[i] = st->goal_pos[i] - pos[i];
    for (int i = 0; i < 3; i++) {  // 0.5 * sum over columns c of cross(R[:, c], goal[:, c])
      int a = (i + 1) % 3, b = (i + 2) % 3;
      double s = 0;
      for (int c = 0; c < 3; c++) s += R[3 * a + c] * st->goal_ori[3 * b + c] - R[3 * b + c] * st->goal_ori[3 * a + c];
      err[3 + i] = 0.5 * s;
    }
    double F[6];
    for (int i = 0; i < 6; i++) F[i] = err[i] * st->kp - v[i] * st->kd;

    double MiJt[NJ * 6], A[36], Ainv[36], P[9], Pi[9], O[9], Oi[9];
    for (int i = 0; i < NJ; i++)
      for (int r = 0; r < 6; r++) {
        double s = 0;
        for (int k = 0; k < NJ; k++) s += Mi[i * NJ + k] * J[r * NJ + k];
        MiJt[i * 6 + r] = s;
      }
    for (int r = 0; r < 6; r++)
      for (int c = 0; c < 6; c++) {
        double s = 0;
        for (int k = 0; k < NJ; k++) s += J[r * NJ + k] * MiJt[k * 6 + c];
        A[r * 6 + c] = s;
      }
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) {
        P[3 * i + j] = A[6 * i + j];
        O[3 * i + j] = A[6 * (3 + i) + 3 + j];
      }
    if (!spd_inverse(A, Ainv, 6) || !spd_inverse(P, Pi, 3) || !spd_inverse(O, Oi, 3)) return 1;
    double W[6];
    for (int i = 0; i < 3; i++) {
      W[i] = Pi[3 * i] * F[0] + Pi[3 * i + 1] * F[1] + Pi[3 * i + 2] * F[2];
      W[3 + i] = Oi[3 * i] * F[3] + Oi[3 * i + 1] * F[4] + Oi[3 * i + 2] * F[5];
    }

    // null space: tau_null = (I - J^T Lambda J M^-1) M (kp (q0 - q) - kd qdot)
    const double null_kd = 2 * std::sqrt(st->null_kp);
    double acc[NJ], pose[NJ], Ja[6], LJa[6];
    for (int j = 0; j < NJ; j++)
      acc[j] = st->null_kp * (st->q_init[j] - d->qpos[st->arm_qpos[j]]) - null_kd * d->qvel[st->arm_dof[j]];
    for (int i = 0; i < NJ; i++) {
      pose[i] = 0;
      for (int j = 0; j < NJ; j++) pose[i] += Mq[i * NJ + j] * acc[j];
    }
    for (int r = 0; r < 6; r++) {
      Ja[r] = 0;
      for (int k = 0; k < NJ; k++) Ja[r] += MiJt[k * 6 + r] * pose[k];
    }
    for (int r = 0; r < 6; r++) {
      LJa[r] = 0;
      for (int c = 0; c < 6; c++) LJa[r] += Ainv[r * 6 + c] * Ja[c];
    }
    for (int j = 0; j < NJ; j++) {
      double tau = d->qfrc_bias[st->arm_dof[j]] + pose[j];
      for (int r = 0; r < 6; r++) tau += J[r * NJ + j] * (W[r] - LJa[r]);
      const double* lim = m->actuator_ctrlrange + 2 * st->arm_act[j];
      d->ctrl[st->arm_act[j]] = tau < lim[0] ? lim[0] : (tau > lim[1] ? lim[1] : tau);
    }
    double sg = action[6] > 0 ? 1 : (action[6] < 0 ? -1 : 0);
    for (int g = 0; g < 2; g++) {
      double c = st->grip[g] + (g == 0 ? -1.0 : 1.0) * 0.01 * sg;
      st->grip[g] = c < -1 ? -1 : (c > 1 ? 1 : c);
      const double* lim = m->actuator_ctrlrange + 2 * st->grip_act[g];
      d->ctrl[st->grip_act[g]] = 0.5 * (lim[1] + lim[0]) + 0.5 * (lim[1] - lim[0]) * st->grip[g];
    }

    // mj_step with the position and velocity stages reused
    mj_forwardSkip(m, d, mjSTAGE_VEL, 1);
    mj_checkAcc(m, d);
    mj_Euler(m, d);
  }
  return 0;
}

int osc_state_size() { return (int)sizeof(OscState); }
}
