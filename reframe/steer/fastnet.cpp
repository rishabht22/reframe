// Single-thread CPU kernels: the learner's gradient step and the frozen policy's DDIM decoder.
//
// The learner is a hand-written copy of agent.py, the readable PyTorch reference. tests/steer/test_fastnet.py checks that both
// produce the same parameters from the same data and random numbers. For networks this small most of the PyTorch time is
// framework overhead, so this version is several times faster.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

typedef float V __attribute__((vector_size(64), aligned(4), may_alias));
constexpr int VL = 16;

constexpr int PW = 2 * VL;  // panel width

// Copies B[K,N] into column panels of width PW, each stored row after row, zero-padded on the right.
static void pack(int K, int N, const float* B, std::vector<float>& out) {
  const int np = (N + PW - 1) / PW;
  out.assign((size_t)np * K * PW, 0.f);
  for (int q = 0; q < np; q++) {
    const int w = std::min(PW, N - q * PW);
    float* o = out.data() + (size_t)q * K * PW;
    for (int p = 0; p < K; p++) std::memcpy(o + (size_t)p * PW, B + (size_t)p * N + q * PW, w * sizeof(float));
  }
}

template <int R>
static inline void kernel(int K, const float* A, long rs, long cs, const float* B, float* C, long ldc, int w, bool add) {
  V a[R][2];
  for (int r = 0; r < R; r++) a[r][0] = a[r][1] = V{};
  for (int p = 0; p < K; p++, B += PW) {
    const V b0 = *(const V*)B, b1 = *(const V*)(B + VL);
    for (int r = 0; r < R; r++) {
      const float x = A[r * rs + p * cs];
      a[r][0] += x * b0;
      a[r][1] += x * b1;
    }
  }
  for (int r = 0; r < R; r++) {
    float* c = C + r * ldc;
    const float* v = (const float*)a[r];
    if (add) for (int q = 0; q < w; q++) c[q] += v[q];
    else for (int q = 0; q < w; q++) c[q] = v[q];
  }
}

// C[M,N] (+)= A[M,K] B[K,N] with B packed. A has row stride rs and column stride cs. C is contiguous.
static void gemm_packed(int M, int N, int K, const float* A, long rs, long cs, const float* B, float* C, bool add) {
  for (int q = 0; q * PW < N; q++) {
    const float* b = B + (size_t)q * K * PW;
    const int w = std::min(PW, N - q * PW);
    int i = 0;
    for (; i + 8 <= M; i += 8) kernel<8>(K, A + i * rs, rs, cs, b, C + (long)i * N + q * PW, N, w, add);
    for (; i + 4 <= M; i += 4) kernel<4>(K, A + i * rs, rs, cs, b, C + (long)i * N + q * PW, N, w, add);
    for (; i < M; i++) kernel<1>(K, A + i * rs, rs, cs, b, C + (long)i * N + q * PW, N, w, add);
  }
}

static void gemm(int M, int N, int K, const float* A, long rs, long cs, const float* B, float* C, bool add) {
  static thread_local std::vector<float> packed;
  pack(K, N, B, packed);
  gemm_packed(M, N, K, A, rs, cs, packed.data(), C, add);
}

// Multilayer perceptron with ReLU, optionally with LayerNorm (no learned scale or offset) before each ReLU.
// Parameters are stored layer by layer: weights [in, out], then biases [out].
struct Net {
  int L = 0, d[8];
  bool ln = false;
  long size() const {
    long n = 0;
    for (int i = 0; i < L; i++) n += (long)(d[i] + 1) * d[i + 1];
    return n;
  }
};
struct Cache {
  std::vector<float> x[8], z[8], inv_sd[8], g, h, wt;  // layer inputs, values before ReLU, 1/std, gradients, scratch
};

static const float* forward(const Net& n, const float* p, int B, Cache& c) {  // the input must be in c.x[0]
  for (int l = 0; l < n.L; l++) {
    const int a = n.d[l], o = n.d[l + 1];
    const bool hid = l + 1 < n.L;
    std::vector<float>& zv = hid ? c.z[l] : c.x[l + 1];
    zv.resize((size_t)B * o);
    if (hid) c.x[l + 1].resize((size_t)B * o), c.inv_sd[l].resize(B);
    gemm(B, o, a, c.x[l].data(), a, 1, p, zv.data(), false);
    const float* b = p + (long)a * o;
    for (int i = 0; i < B; i++) {
      float* z = zv.data() + (size_t)i * o;
      for (int j = 0; j < o; j++) z[j] += b[j];
      if (!hid) continue;
      if (n.ln) {
        float m = 0, v = 0;
        for (int j = 0; j < o; j++) m += z[j];
        m /= o;
        for (int j = 0; j < o; j++) v += (z[j] - m) * (z[j] - m);
        const float s = 1.0f / std::sqrt(v / o + 1e-5f);
        c.inv_sd[l][i] = s;
        for (int j = 0; j < o; j++) z[j] = (z[j] - m) * s;
      }
      float* y = c.x[l + 1].data() + (size_t)i * o;
      for (int j = 0; j < o; j++) y[j] = z[j] > 0 ? z[j] : 0;
    }
    p = b + o;
  }
  return c.x[n.L].data();
}

// Back-propagates dLoss/dOutput held in c.g. Adds parameter gradients to gp unless it is null. Returns dLoss/dInput if asked.
static const float* backward(const Net& n, const float* p, int B, Cache& c, float* gp, bool want_input) {
  long off = n.size();
  for (int l = n.L - 1; l >= 0; l--) {
    const int a = n.d[l], o = n.d[l + 1];
    off -= (long)(a + 1) * o;
    if (l + 1 < n.L)
      for (int i = 0; i < B; i++) {
        const float* z = c.z[l].data() + (size_t)i * o;
        float* g = c.g.data() + (size_t)i * o;
        for (int j = 0; j < o; j++) g[j] = z[j] > 0 ? g[j] : 0;
        if (n.ln) {
          float m = 0, d = 0;
          for (int j = 0; j < o; j++) m += g[j], d += g[j] * z[j];
          m /= o;
          d /= o;
          const float s = c.inv_sd[l][i];
          for (int j = 0; j < o; j++) g[j] = s * (g[j] - m - d * z[j]);
        }
      }
    if (gp) {
      gemm(a, o, B, c.x[l].data(), 1, a, c.g.data(), gp + off, true);
      float* gb = gp + off + (long)a * o;
      for (int i = 0; i < B; i++)
        for (int j = 0; j < o; j++) gb[j] += c.g[(size_t)i * o + j];
    }
    if (l == 0 && !want_input) return nullptr;
    c.wt.resize((size_t)a * o);
    const float* W = p + off;
    for (int i = 0; i < a; i++)
      for (int j = 0; j < o; j++) c.wt[(size_t)j * a + i] = W[(size_t)i * o + j];
    c.h.resize((size_t)B * a);
    gemm(B, a, o, c.g.data(), o, 1, c.wt.data(), c.h.data(), false);
    std::swap(c.g, c.h);
  }
  return c.g.data();
}

// The 1e-30 keeps the root away from subnormal numbers. With -ffast-math their root is computed as NaN, and v of a
// parameter without gradient decays to that range after about 65 000 updates.
static void adam(float* p, const float* g, float* m, float* v, long n, double t, float lr) {
  const float c1 = (float)(lr / (1 - std::pow(0.9, t))), c2 = (float)(1 / std::sqrt(1 - std::pow(0.999, t)));
  for (long i = 0; i < n; i++) {
    m[i] = 0.9f * m[i] + 0.1f * g[i];
    v[i] = 0.999f * v[i] + 0.001f * g[i] * g[i];
    p[i] -= c1 * m[i] / (std::sqrt(v[i] + 1e-30f) * c2 + 1e-8f);
  }
}

static Net make(int in, int hidden, int layers, int out, bool ln) {
  Net n;
  n.L = layers + 1;
  n.ln = ln;
  n.d[0] = in;
  for (int i = 1; i <= layers; i++) n.d[i] = hidden;
  n.d[layers + 1] = out;
  return n;
}

// Fills c.x[0] with the concatenation [s, z].
static void join(Cache& c, const float* s, int ds, const float* z, int k, int B) {
  c.x[0].resize((size_t)B * (ds + k));
  for (int i = 0; i < B; i++) {
    float* x = c.x[0].data() + (size_t)i * (ds + k);
    std::memcpy(x, s + (size_t)i * ds, ds * sizeof(float));
    std::memcpy(x + ds, z + (size_t)i * k, k * sizeof(float));
  }
}

constexpr int PHASE_AT = 24;  // position of the phase one-hot in the state features

extern "C" {

struct Hyper {
  int ds, k, da, hidden, layers, batch, squash, aliased;
  int groups;  // number of temperatures: 1, or one per phase (the phase is the one-hot vector at s[PHASE_AT:])
  float lr, tau, bound, cost_target, alpha_lr, q_max;  // cost_target: KL target ("prior") or minus the target entropy ("squash")
};

// Learner parameters: one flat array per role, each followed by its two Adam moments. t counts updates.
struct Params {
  float *pi, *q, *qt, *qa;  // pi: 3 x size, q: 3 x (2 nets), qt: 2 nets, qa: 3 x (2 nets) or null
  double *log_alpha;        // [3][groups]: values, first moments, second moments
  long* t;                  // critic updates, actor updates
};

long net_size(int in, int hidden, int layers, int out) { return make(in, hidden, layers, out, false).size(); }

static thread_local Cache C1, C2, CP;

// Actor sample: z = mu + sd * xi (then bound * tanh for the squashed actor) and the per-sample cost.
static void sample(const Net& n, const float* p, const Hyper& h, const float* s, const float* xi, Cache& c, float* z, float* cost) {
  c.x[0].assign(s, s + (size_t)h.batch * h.ds);
  const float* out = forward(n, p, h.batch, c);
  const int k = h.k;
  for (int i = 0; i < h.batch; i++) {
    const float *mu = out + (size_t)i * 2 * k, *ls0 = mu + k, *x = xi + (size_t)i * k;
    float* zi = z + (size_t)i * k;
    float tot = 0;
    for (int j = 0; j < k; j++) {
      const float ls = std::min(2.f, std::max(-5.f, ls0[j])), u = mu[j] + std::exp(ls) * x[j];
      if (h.squash) {
        const float a = -2 * u, sp = std::max(a, 0.f) + std::log1p(std::exp(-std::fabs(a)));
        tot += -0.5f * x[j] * x[j] - ls - 0.91893853f - 2 * (0.69314718f - u - sp);
        zi[j] = h.bound * std::tanh(u);
      } else {
        tot += 0.5f * (mu[j] * mu[j] + std::exp(2 * ls) - 1 - 2 * ls);
        zi[j] = u;
      }
    }
    cost[i] = tot;
  }
}

// One gradient step. s, a, r, disc, s2: batch. z: noise used. zc, ac: decoded extra sample per state (aliased critic only).
// xi1, xi2: standard normal draws [batch, k]. stats: loss_q, mean Q, mean cost, alpha.
void learner_step(const Hyper* hp, Params* P, const float* s, const float* z, const float* a, const float* r, const float* disc,
                  const float* s2, const float* zc, const float* ac, const float* xi1, const float* xi2, int critic_only, float* stats) {
  const Hyper& h = *hp;
  const int B = h.batch;
  const Net np = make(h.ds, h.hidden, h.layers, 2 * h.k, false), nq = make(h.ds + h.k, h.hidden, h.layers, 1, true),
            na = make(h.ds + h.da, h.hidden, h.layers, 1, true);
  const long Np = np.size(), Nq = nq.size(), Na = na.size();
  static thread_local std::vector<float> z2, cost, y, g, lab, dz;
  z2.resize((size_t)B * h.k), cost.resize(B), y.resize(B), lab.resize(2 * B), dz.resize((size_t)B * h.k);
  const int G = h.groups;
  double mean_alpha = 0;
  for (int i = 0; i < G; i++) mean_alpha += std::exp(P->log_alpha[i]) / G;
  const double t = (double)(++P->t[0]);

  sample(np, P->pi, h, s2, xi1, CP, z2.data(), cost.data());
  for (int m = 0; m < 2; m++) {
    join(C1, s2, h.ds, z2.data(), h.k, B);
    const float* v = forward(nq, P->qt + m * Nq, B, C1);
    for (int i = 0; i < B; i++) y[i] = m ? std::min(y[i], v[i]) : v[i];
  }
  for (int i = 0; i < B; i++) y[i] = r[i] + disc[i] * std::min(h.q_max, std::max(0.f, y[i]));

  double loss = 0;
  for (int m = 0; m < 2; m++) {
    g.assign(Nq, 0.f);
    // regress net (n, p) at input (s, x) to the target, adding gradients to gp
    auto fit = [&](const Net& n, const float* p, const float* x, int dx, const float* target, float* gp) {
      join(C1, s, h.ds, x, dx, B);
      const float* v = forward(n, p, B, C1);
      C1.g.resize(B);
      for (int i = 0; i < B; i++) {
        const float e = v[i] - target[i];
        loss += e * e / B;
        C1.g[i] = 2 * e / B;
      }
      backward(n, p, B, C1, gp, false);
    };
    float* q = P->q + m * Nq;
    if (h.aliased) {
      float* qa = P->qa + m * Na;
      join(C2, s, h.ds, ac, h.da, B);
      std::memcpy(lab.data(), forward(na, qa, B, C2), B * sizeof(float));
      join(C2, s, h.ds, a, h.da, B);
      std::memcpy(lab.data() + B, forward(na, qa, B, C2), B * sizeof(float));
      fit(nq, q, zc, h.k, lab.data(), g.data());
      fit(nq, q, z, h.k, lab.data() + B, g.data());
      std::vector<float> ga(Na, 0.f);
      fit(na, qa, a, h.da, y.data(), ga.data());
      adam(qa, ga.data(), P->qa + 2 * Na + m * Na, P->qa + 4 * Na + m * Na, Na, t, h.lr);
    } else {
      fit(nq, q, z, h.k, y.data(), g.data());
    }
    adam(q, g.data(), P->q + 2 * Nq + m * Nq, P->q + 4 * Nq + m * Nq, Nq, t, h.lr);
  }
  for (long i = 0; i < 2 * Nq; i++) P->qt[i] += h.tau * (P->q[i] - P->qt[i]);

  if (critic_only) {
    double my = 0;
    for (int i = 0; i < B; i++) my += y[i];
    stats[0] = (float)loss, stats[1] = (float)(my / B), stats[2] = 0, stats[3] = (float)mean_alpha;
    return;
  }
  const double ta = (double)(++P->t[1]);

  // actor: minimise alpha * cost - min(Q1, Q2)
  sample(np, P->pi, h, s, xi2, CP, z2.data(), cost.data());
  join(C1, s, h.ds, z2.data(), h.k, B);
  C2.x[0] = C1.x[0];
  const float *v1 = forward(nq, P->q, B, C1), *v2 = forward(nq, P->q + Nq, B, C2);
  C1.g.resize(B), C2.g.resize(B);
  double mq = 0, mc = 0;
  for (int i = 0; i < B; i++) {
    const bool first = v1[i] <= v2[i];
    C1.g[i] = first ? -1.f / B : 0.f;
    C2.g[i] = first ? 0.f : -1.f / B;
    mq += std::min(v1[i], v2[i]);
    mc += cost[i];
  }
  const float *g1 = backward(nq, P->q, B, C1, nullptr, true), *g2 = backward(nq, P->q + Nq, B, C2, nullptr, true);
  const int k = h.k, w = h.ds + k;
  const float* out = CP.x[np.L].data();
  CP.g.resize((size_t)B * 2 * k);
  std::vector<double> gc(G, 0.), gn(G, 0.);  // summed cost and number of samples per temperature
  for (int i = 0; i < B; i++) {
    int u = 0;
    if (G > 1) u = (int)(std::max_element(s + (size_t)i * h.ds + PHASE_AT, s + (size_t)i * h.ds + PHASE_AT + G) - (s + (size_t)i * h.ds + PHASE_AT));
    gc[u] += cost[i], gn[u] += 1;
    const float alpha = (float)std::exp(P->log_alpha[u]);
    const float *mu = out + (size_t)i * 2 * k, *ls0 = mu + k, *x = xi2 + (size_t)i * k;
    float *gm = CP.g.data() + (size_t)i * 2 * k, *gl = gm + k;
    for (int j = 0; j < k; j++) {
      const float gz = g1[(size_t)i * w + h.ds + j] + g2[(size_t)i * w + h.ds + j];
      const bool in = ls0[j] >= -5.f && ls0[j] <= 2.f;
      const float ls = std::min(2.f, std::max(-5.f, ls0[j])), e = std::exp(ls) * x[j];
      if (h.squash) {
        const float th = std::tanh(mu[j] + e);
        const float gu = gz * h.bound * (1 - th * th) + alpha / B * 2 * th;
        gm[j] = gu;
        gl[j] = in ? gu * e - alpha / B : 0.f;
      } else {
        gm[j] = gz + alpha / B * mu[j];
        gl[j] = in ? gz * e + alpha / B * (std::exp(2 * ls) - 1) : 0.f;
      }
    }
  }
  g.assign(Np, 0.f);
  backward(np, P->pi, B, CP, g.data(), false);
  adam(P->pi, g.data(), P->pi + Np, P->pi + 2 * Np, Np, ta, h.lr);

  for (int u = 0; u < G; u++) {
    double &v = P->log_alpha[u], &m1 = P->log_alpha[G + u], &m2 = P->log_alpha[2 * G + u];
    const double ga = gn[u] ? -(gc[u] / gn[u] - h.cost_target) : 0.;
    m1 = 0.9 * m1 + 0.1 * ga;
    m2 = 0.999 * m2 + 0.001 * ga * ga;
    v -= h.alpha_lr * (m1 / (1 - std::pow(0.9, ta))) / (std::sqrt(m2 / (1 - std::pow(0.999, ta))) + 1e-8);
  }
  stats[0] = (float)loss, stats[1] = (float)(mq / B), stats[2] = (float)(mc / B), stats[3] = (float)mean_alpha;
}

// Least-squares fit of one LayerNorm MLP by AdamW on random mini-batches. X [n, in], y [n]. p: parameters and two Adam moments.
void mlp_fit(int in, int hidden, int layers, float* p, const float* X, const float* y, long n, int batch, long updates, float lr, float decay,
             unsigned long seed) {
  const Net N = make(in, hidden, layers, 1, true);
  const long np = N.size();
  std::mt19937_64 rng(seed);
  std::vector<float> g;
  std::vector<long> row(batch);
  C1.x[0].resize((size_t)batch * in);
  for (long t = 1; t <= updates; t++) {
    for (int i = 0; i < batch; i++) {
      row[i] = (long)(rng() % (unsigned long)n);
      std::memcpy(C1.x[0].data() + (size_t)i * in, X + (size_t)row[i] * in, in * sizeof(float));
    }
    const float* v = forward(N, p, batch, C1);
    C1.g.resize(batch);
    for (int i = 0; i < batch; i++) C1.g[i] = 2 * (v[i] - y[row[i]]) / batch;
    g.assign(np, 0.f);
    backward(N, p, batch, C1, g.data(), false);
    for (long i = 0; i < np; i++) p[i] *= 1 - lr * decay;
    adam(p, g.data(), p + np, p + 2 * np, np, (double)t, lr);
  }
}

void net_forward(int in, int hidden, int layers, int out, int ln, const float* p, const float* x, int B, float* y) {
  const Net n = make(in, hidden, layers, out, ln);
  C1.x[0].assign(x, x + (size_t)B * in);
  std::memcpy(y, forward(n, p, B, C1), (size_t)B * out * sizeof(float));
}

// ---------------------------------------------------------------------------------------------- frozen policy decoder

static void mish(float* x, long n) {  // x tanh(log(1 + e^x)) = x (e^2 + 2e) / (e^2 + 2e + 2)
  for (long i = 0; i < n; i++) {
    const float e = std::exp(std::min(x[i], 30.f)), q = e * e + 2 * e;
    x[i] *= q / (q + 2);
  }
}

struct Layer {
  int a, o;
  std::vector<float> W, b;
  void apply(int B, const float* x, float* y) const {
    gemm_packed(B, o, a, x, a, 1, W.data(), y, false);
    for (int i = 0; i < B; i++)
      for (int j = 0; j < o; j++) y[(size_t)i * o + j] += b[j];
  }
};

// Residual MLP noise predictor with one residual block and an optional two-layer observation encoder, run through DDIM (eta = 0).
struct Decoder {
  int D, ds, dt, dc, T;
  std::vector<Layer> enc, net;  // encoder: 0 or 2 layers; net: input, block 1, block 2, output
  std::vector<float> temb, al, alp, sq;
  float clip;
};

// p: weights [in, out] and biases of every layer in evaluation order. temb [T, dt]. al, alp, sq [T]: noise schedule.
void* decoder_new(int D, int ds, int dt, int H, int E, int c, int T, const float* p, const float* temb, const float* al,
                  const float* alp, const float* sq, float clip) {
  auto* d = new Decoder;
  d->D = D, d->ds = ds, d->dt = dt, d->dc = E ? c : ds, d->T = T, d->clip = clip;
  auto add = [&](std::vector<Layer>& v, int a, int o) {
    Layer l;
    l.a = a, l.o = o;
    pack(a, o, p, l.W);
    p += (long)a * o;
    l.b.assign(p, p + o);
    p += o;
    v.push_back(l);
  };
  if (E) add(d->enc, ds, E), add(d->enc, E, c);
  add(d->net, D + dt + d->dc, H), add(d->net, H, H), add(d->net, H, H), add(d->net, H, D);
  d->temb.assign(temb, temb + (long)T * dt), d->al.assign(al, al + T), d->alp.assign(alp, alp + T), d->sq.assign(sq, sq + T);
  return d;
}

void decoder_free(void* d) { delete (Decoder*)d; }

void ddim_decode(const void* dec, int B, const float* s, const float* noise, float* x) {
  const Decoder& d = *(const Decoder*)dec;
  static thread_local std::vector<float> cond, e1, in, h, u, v, eps;
  const int D = d.D, di = d.net[0].a, H = d.net[0].o;
  cond.assign(s, s + (size_t)B * d.ds);
  if (!d.enc.empty()) {
    e1.resize((size_t)B * d.enc[0].o), cond.resize((size_t)B * d.dc);
    d.enc[0].apply(B, s, e1.data());
    mish(e1.data(), (long)e1.size());
    d.enc[1].apply(B, e1.data(), cond.data());
  }
  in.resize((size_t)B * di), h.resize((size_t)B * H), u.resize((size_t)B * H), v.resize((size_t)B * H), eps.resize((size_t)B * D);
  std::memcpy(x, noise, (size_t)B * D * sizeof(float));
  for (int t = 0; t < d.T; t++) {
    for (int i = 0; i < B; i++) {
      float* q = in.data() + (size_t)i * di;
      std::memcpy(q, x + (size_t)i * D, D * sizeof(float));
      std::memcpy(q + D, d.temb.data() + (size_t)t * d.dt, d.dt * sizeof(float));
      std::memcpy(q + D + d.dt, cond.data() + (size_t)i * d.dc, d.dc * sizeof(float));
    }
    d.net[0].apply(B, in.data(), h.data());
    u = h;
    mish(u.data(), (long)u.size());
    d.net[1].apply(B, u.data(), v.data());
    mish(v.data(), (long)v.size());
    d.net[2].apply(B, v.data(), u.data());
    for (size_t i = 0; i < h.size(); i++) h[i] += u[i];
    d.net[3].apply(B, h.data(), eps.data());
    const float a = d.al[t], ap = d.alp[t], sq = d.sq[t], ra = 1 / std::sqrt(a), sa = std::sqrt(a), sp = std::sqrt(ap),
                sd = std::sqrt(std::max(1 - ap, 0.f));
    for (size_t i = 0; i < (size_t)B * D; i++) {
      const float x0 = std::min(d.clip, std::max(-d.clip, (x[i] - sq * eps[i]) * ra));
      x[i] = sp * x0 + sd * (x[i] - sa * x0) / sq;
    }
  }
}
}
