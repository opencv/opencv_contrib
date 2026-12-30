// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

/**
 * @file akaze_kernels.simd.hpp
 * @brief CPU-dispatched kernels of the A-KAZE nonlinear scale space and detector
 */

#include "opencv2/core/hal/intrin.hpp"
#include "nldiffusion_functions.h"
#include "akaze_kernels.h"

namespace cv
{
namespace xfeatures2d
{

CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

void akazeLevelStripe(const AKAZELevelJob& job, int r0, int r1, Mat& scratch, std::vector<int>& maxima);
float akazeGradientStripe(const Mat& img, const float* gauss5, Mat& modgs, int r0, int r1, Mat& scratch);
void akazeHistogramStripe(const Mat& modgs, float scale, int r0, int r1, int* hist, int nbins);
void akazeFindMaxima(const Mat& Ldet, int y, int border, float threshold, std::vector<int>& maxima);
void akazeDominantDirection(const float* res_x, const float* res_y, const float* ang, int n, float& best_x, float& best_y);
void akazeDescriptorMLDB(const Mat& Lt, const Mat& Lx, const Mat& Ly, float xf, float yf,
                         float co, float si, float scale, uchar* desc);
void akazeDescriptorMSURF(const Mat& Lx, const Mat& Ly, float xf, float yf, float ax, float ay,
                          float bx, float by, const float* m, float* desc);

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

#if (CV_SIMD || CV_SIMD_SCALABLE)
#define AKAZE_SIMD 1
#else
#define AKAZE_SIMD 0
#endif

namespace
{

/// Circular buffer of image rows, addressed by their row number in the image
struct RowRing
{
  float* data;
  size_t stride;
  int depth;
  float* row(int y) const { return data + (size_t)(y % depth) * stride; }
};

inline int reflect101(int p, int len)
{
  return (unsigned)p < (unsigned)len ? p : borderInterpolate(p, len, BORDER_REFLECT_101);
}

/// 5x5 Gaussian with BORDER_REPLICATE, one output row. tmp needs cols + 4 floats
inline void gaussRow(const Mat& src, int y, const float* k, float* tmp, float* dst)
{
  const int rows = src.rows, cols = src.cols;
  const float *s0 = src.ptr<float>(y);
  const float *sm1 = src.ptr<float>(std::max(y - 1, 0)), *sp1 = src.ptr<float>(std::min(y + 1, rows - 1));
  const float *sm2 = src.ptr<float>(std::max(y - 2, 0)), *sp2 = src.ptr<float>(std::min(y + 2, rows - 1));
  float *v = tmp + 2;
  int x = 0;
#if AKAZE_SIMD
  const int vl = VTraits<v_float32>::vlanes();
  const v_float32 k0 = vx_setall_f32(k[0]), k1 = vx_setall_f32(k[1]), k2 = vx_setall_f32(k[2]);
  for (; x <= cols - vl; x += vl) {
    v_float32 r = v_mul(vx_load(s0 + x), k0);
    r = v_muladd(v_add(vx_load(sp1 + x), vx_load(sm1 + x)), k1, r);
    v_store(v + x, v_muladd(v_add(vx_load(sp2 + x), vx_load(sm2 + x)), k2, r));
  }
#endif
  for (; x < cols; x++)
    v[x] = s0[x] * k[0] + (sp1[x] + sm1[x]) * k[1] + (sp2[x] + sm2[x]) * k[2];

  v[-1] = v[-2] = v[0];
  v[cols] = v[cols + 1] = v[cols - 1];
  x = 0;
#if AKAZE_SIMD
  for (; x <= cols - vl; x += vl) {
    v_float32 r = v_mul(vx_load(v + x), k0);
    r = v_muladd(v_add(vx_load(v + x - 1), vx_load(v + x + 1)), k1, r);
    v_store(dst + x, v_muladd(v_add(vx_load(v + x - 2), vx_load(v + x + 2)), k2, r));
  }
#endif
  for (; x < cols; x++)
    dst[x] = v[x] * k[0] + (v[x - 1] + v[x + 1]) * k[1] + (v[x - 2] + v[x + 2]) * k[2];
}

/**
 * Vertical passes of the 3x3 Scharr filters: vs = [3 10 3] smoothing (for the derivative along x),
 * vd = difference (for the derivative along y), with the BORDER_REFLECT_101 borders filled.
 * Both buffers must be writable at -1 and cols.
 */
inline void scharrVertical(const float* up, const float* c, const float* dn, int cols, float* vs, float* vd)
{
  int x = 0;
#if AKAZE_SIMD
  const int vl = VTraits<v_float32>::vlanes();
  const v_float32 k3 = vx_setall_f32(3.f), k10 = vx_setall_f32(10.f);
  for (; x <= cols - vl; x += vl) {
    v_float32 u = vx_load(up + x), d = vx_load(dn + x);
    v_store(vs + x, v_muladd(v_add(u, d), k3, v_mul(vx_load(c + x), k10)));
    v_store(vd + x, v_sub(d, u));
  }
#endif
  for (; x < cols; x++) {
    vs[x] = (up[x] + dn[x]) * 3.f + c[x] * 10.f;
    vd[x] = dn[x] - up[x];
  }
  const int l = reflect101(-1, cols), r = reflect101(cols, cols);
  vs[-1] = vs[l]; vs[cols] = vs[r];
  vd[-1] = vd[l]; vd[cols] = vd[r];
}

/// Conductivity g2 = 1 / (1 + |grad|^2 * k2inv) of one row of the smoothed image
inline void flowRowG2(const float* up, const float* c, const float* dn, int cols, float k2inv,
                      float* vs, float* vd, float* dst)
{
  scharrVertical(up, c, dn, cols, vs, vd);
  int x = 0;
#if AKAZE_SIMD
  const int vl = VTraits<v_float32>::vlanes();
  const v_float32 k3 = vx_setall_f32(3.f), k10 = vx_setall_f32(10.f), one = vx_setall_f32(1.f), vk = vx_setall_f32(k2inv);
  for (; x <= cols - vl; x += vl) {
    v_float32 gx = v_sub(vx_load(vs + x + 1), vx_load(vs + x - 1));
    v_float32 gy = v_muladd(v_add(vx_load(vd + x - 1), vx_load(vd + x + 1)), k3, v_mul(vx_load(vd + x), k10));
    v_float32 m = v_mul(v_muladd(gx, gx, v_mul(gy, gy)), vk);
    v_store(dst + x, v_div(one, v_add(one, m)));
  }
#endif
  for (; x < cols; x++) {
    float gx = vs[x + 1] - vs[x - 1], gy = (vd[x - 1] + vd[x + 1]) * 3.f + vd[x] * 10.f;
    dst[x] = 1.f / (1.f + (gx * gx + gy * gy) * k2inv);
  }
}

/// Scharr derivatives of one row
inline void scharrRow(const float* up, const float* c, const float* dn, int cols,
                      float* vs, float* vd, float* gx, float* gy)
{
  scharrVertical(up, c, dn, cols, vs, vd);
  for (int x = 0; x < cols; x++) {
    gx[x] = vs[x + 1] - vs[x - 1];
    gy[x] = (vd[x - 1] + vd[x + 1]) * 3.f + vd[x] * 10.f;
  }
}

/**
 * Conductivities between neighbouring pixels (sums, i.e. twice the mean), reused by all the FED steps:
 * h[x] between x and x + 1; v[x] between this row and the one above, lf_a (NULL for the top row)
 */
inline void edgeRows(const float* lf_a, const float* lf, int cols, float* h, float* v)
{
  int x = 0;
#if AKAZE_SIMD
  const int vl = VTraits<v_float32>::vlanes();
  for (; x <= cols - 1 - vl; x += vl) {
    v_float32 f = vx_load(lf + x);
    v_store(h + x, v_add(f, vx_load(lf + x + 1)));
    if (lf_a)
      v_store(v + x, v_add(f, vx_load(lf_a + x)));
  }
#endif
  for (; x < cols; x++) {
    if (x < cols - 1)
      h[x] = lf[x] + lf[x + 1];
    if (lf_a)
      v[x] = lf[x] + lf_a[x];
  }
}

/**
 * One FED step of one row: dst = Lt + step_size * div(Lflow * grad(Lt)), with the conductivities
 * of edgeRows(): h, va (to the row above) and vb (to the row below).
 * The row above (lt_a) is NULL for the top row, the row below (lt_b) for the bottom one.
 */
inline void fedRow(const float* lt_a, const float* lt_c, const float* lt_b,
                   const float* h, const float* va, const float* vb,
                   float* dst, int width, float step_size)
{
  const int last = width - 1;
  float r;

  if (!lt_a || !lt_b) {
    // top or bottom row: the corners are not updated
    const float *lt_n = lt_a ? lt_a : lt_b, *vn = lt_a ? va : vb;
    dst[0] = lt_c[0];
    for (int j = 1; j < last; j++) {
      r = h[j] * (lt_c[j + 1] - lt_c[j]) + h[j - 1] * (lt_c[j - 1] - lt_c[j]) + vn[j] * (lt_n[j] - lt_c[j]);
      dst[j] = lt_c[j] + r * step_size;
    }
    dst[last] = lt_c[last];
    return;
  }

  r = h[0] * (lt_c[1] - lt_c[0]) + vb[0] * (lt_b[0] - lt_c[0]) + va[0] * (lt_a[0] - lt_c[0]);
  dst[0] = lt_c[0] + r * step_size;

  int j = 1;
#if AKAZE_SIMD
  const int vl = VTraits<v_float32>::vlanes();
  if (last - 1 >= vl) {
    const v_float32 vstep = vx_setall_f32(step_size);
    auto step = [&](int x) {
      v_float32 t = vx_load(lt_c + x);
      v_float32 s = v_mul(vx_load(h + x), v_sub(vx_load(lt_c + x + 1), t));
      s = v_muladd(vx_load(h + x - 1), v_sub(vx_load(lt_c + x - 1), t), s);
      s = v_muladd(vx_load(vb + x), v_sub(vx_load(lt_b + x), t), s);
      s = v_muladd(vx_load(va + x), v_sub(vx_load(lt_a + x), t), s);
      v_store(dst + x, v_muladd(s, vstep, t));
    };
    // the first and last vectors overlap the others, so the rest of the row is aligned
    step(1);
    for (j = vl; j <= last - vl; j += vl)
      step(j);
    step(last - vl);
    j = last;
  }
#endif
  for (; j < last; j++) {
    r = h[j] * (lt_c[j + 1] - lt_c[j]) + h[j - 1] * (lt_c[j - 1] - lt_c[j]) +
        vb[j] * (lt_b[j] - lt_c[j]) + va[j] * (lt_a[j] - lt_c[j]);
    dst[j] = lt_c[j] + r * step_size;
  }

  r = h[last - 1] * (lt_c[last - 1] - lt_c[last]) + vb[last] * (lt_b[last] - lt_c[last]) +
      va[last] * (lt_a[last] - lt_c[last]);
  dst[last] = lt_c[last] + r * step_size;
}

/**
 * Vertical passes of the multiscale derivatives. Their kernels have only three non-zero taps, at
 * -scale, 0 and +scale: [-1 0 1] and [a b a]. vs = smoothing, vd = difference, borders included
 * (BORDER_REFLECT_101). Both buffers must be writable in [-scale, cols + scale).
 */
inline void derivVertical(const float* up, const float* c, const float* dn, int cols, int scale,
                          float a, float b, float* vs, float* vd)
{
  int x = 0;
#if AKAZE_SIMD
  const int vl = VTraits<v_float32>::vlanes();
  const v_float32 va = vx_setall_f32(a), vb = vx_setall_f32(b);
  for (; x <= cols - vl; x += vl) {
    v_float32 u = vx_load(up + x), d = vx_load(dn + x);
    v_store(vs + x, v_muladd(v_add(u, d), va, v_mul(vx_load(c + x), vb)));
    v_store(vd + x, v_sub(d, u));
  }
#endif
  for (; x < cols; x++) {
    vs[x] = a * (up[x] + dn[x]) + b * c[x];
    vd[x] = dn[x] - up[x];
  }
  for (int k = 1; k <= scale; k++) {
    const int l = reflect101(-k, cols), r = reflect101(cols - 1 + k, cols);
    vs[-k] = vs[l]; vs[cols - 1 + k] = vs[r];
    vd[-k] = vd[l]; vd[cols - 1 + k] = vd[r];
  }
}

/// First derivatives of one row, from the vertical passes
inline void derivRow(const float* vs, const float* vd, int cols, int scale, float a, float b, float* lx, float* ly)
{
  int x = 0;
#if AKAZE_SIMD
  const int vl = VTraits<v_float32>::vlanes();
  const v_float32 va = vx_setall_f32(a), vb = vx_setall_f32(b);
  for (; x <= cols - vl; x += vl) {
    v_store(lx + x, v_sub(vx_load(vs + x + scale), vx_load(vs + x - scale)));
    v_store(ly + x, v_muladd(v_add(vx_load(vd + x - scale), vx_load(vd + x + scale)), va, v_mul(vx_load(vd + x), vb)));
  }
#endif
  for (; x < cols; x++) {
    lx[x] = vs[x + scale] - vs[x - scale];
    ly[x] = a * (vd[x - scale] + vd[x + scale]) + b * vd[x];
  }
}

/// Hessian determinant of one row. xs, xd: vertical passes on Lx; yd: vertical difference on Ly
inline void detRow(const float* xs, const float* xd, const float* yd, int cols, int scale,
                   float a, float b, float sigma, float* dst)
{
  int x = 0;
#if AKAZE_SIMD
  const int vl = VTraits<v_float32>::vlanes();
  const v_float32 va = vx_setall_f32(a), vb = vx_setall_f32(b), vsigma = vx_setall_f32(sigma);
  for (; x <= cols - vl; x += vl) {
    v_float32 lxx = v_sub(vx_load(xs + x + scale), vx_load(xs + x - scale));
    v_float32 lxy = v_muladd(v_add(vx_load(xd + x - scale), vx_load(xd + x + scale)), va, v_mul(vx_load(xd + x), vb));
    v_float32 lyy = v_muladd(v_add(vx_load(yd + x - scale), vx_load(yd + x + scale)), va, v_mul(vx_load(yd + x), vb));
    v_store(dst + x, v_mul(v_sub(v_mul(lxx, lyy), v_mul(lxy, lxy)), vsigma));
  }
#endif
  for (; x < cols; x++) {
    float lxx = xs[x + scale] - xs[x - scale];
    float lxy = a * (xd[x - scale] + xd[x + scale]) + b * xd[x];
    float lyy = a * (yd[x - scale] + yd[x + scale]) + b * yd[x];
    dst[x] = (lxx * lyy - lxy * lxy) * sigma;
  }
}

} // namespace

/**
 * @brief Computes rows [r0, r1) of Lt, Lx, Ly and Ldet of one evolution level in a single pass
 * @details All the stages (smoothing, conductivity, every FED step, first derivatives and
 * determinant) advance together, each one a few rows behind the one it depends on, so
 * the intermediate images are never stored: only the last rows of each stage are kept, in
 * circular buffers that fit in the L2 cache. Stripes are independent: the rows that a
 * stripe needs beyond its limits are recomputed.
 * @param maxima output positions (y * cols + x) of the local maxima of Ldet above the threshold,
 * in raster order, except for the first and last rows of the stripe
 */
void akazeLevelStripe(const AKAZELevelJob& job, int r0, int r1, Mat& scratch, std::vector<int>& maxima)
{
  CV_INSTRUMENT_REGION();

  const int rows = job.Lt.rows, cols = job.Lt.cols, S = job.sigma_size;
  const int nsteps = (int)job.tsteps.size();
  const bool diffuse = nsteps > 0;

  const float w = 10.0f / 3.0f;
  const float a = 1.0f / (2.0f * S * (w + 2.0f)), b = w * a;
  const float sigma = (float)(S * S * S * S);
  const float k2inv = 1.0f / (job.kcontrast * job.kcontrast);

  // buffers: rings of the smoothed image, conductivity and FED steps; rows of Lx and Ly
  // out of [r0, r1); and work rows with room for the borders
  const int smooth_depth = std::max(2 * S + 1, 3), flow_depth = nsteps + 2;
  const int pad = (int)alignSize(S + 2, 16);
  const size_t stride = alignSize(cols + 2 * pad, 16) + 16;
  const int nrows = (diffuse ? smooth_depth + 2 + 2 * flow_depth + 3 * (nsteps - 1) : 0) + 4 * S + 5;
  if (scratch.total() < nrows * stride + 16)
    scratch.create(1, (int)(nrows * stride + 16), CV_32F);
  float *mem = alignPtr(scratch.ptr<float>(), 64) + pad;
  auto take = [&](int n) { float* p = mem; mem += n * stride; return p; };

  RowRing smooth = { 0, stride, smooth_depth }, flow = { 0, stride, 2 };
  RowRing flow_h = { 0, stride, flow_depth }, flow_v = { 0, stride, flow_depth };
  if (diffuse) {
    smooth.data = take(smooth_depth);
    flow.data = take(2);
    flow_h.data = take(flow_depth);
    flow_v.data = take(flow_depth);
  }
  AutoBuffer<RowRing, 16> step_out(std::max(nsteps, 1));
  for (int s = 0; s + 1 < nsteps; s++)
    step_out[s] = { take(3), stride, 3 };
  float *halo_x = take(2 * S), *halo_y = take(2 * S);
  float *w0 = take(1), *w1 = take(1), *w2 = take(1), *gx = take(1), *gy = take(1);

  auto smoothRow = [&](int y) -> const float* { return diffuse ? smooth.row(y) : job.Lt.ptr<float>(y); };
  // Lx, Ly rows of the stripe go to the output; the 2*S rows around it, to the halo buffers
  auto gradRow = [&](const Mat& L, float* halo, int y) -> float* {
    if (y >= r0 && y < r1)
      return const_cast<float*>(L.ptr<float>(y));
    return halo + (size_t)(y < r0 ? y - r0 + S : y - r1 + S) * stride;
  };

  // [next, end) rows still to be computed by each stage
  const int smooth_halo = std::max(2 * S, nsteps + 1);
  int smooth_next = std::max(0, r0 - smooth_halo);
  const int smooth_end = std::min(rows, r1 + smooth_halo);
  const int flow_begin = std::max(0, r0 - nsteps);
  int flow_next = flow_begin;
  const int flow_end = diffuse ? std::min(rows, r1 + nsteps) : flow_next;
  AutoBuffer<int, 16> step_next(std::max(nsteps, 1));
  for (int s = 0; s < nsteps; s++)
    step_next[s] = std::max(0, r0 - (nsteps - 1 - s));
  int grad_next = std::max(0, r0 - S);
  const int grad_end = std::min(rows, r1 + S);
  int det_next = r0;

  while (smooth_next < smooth_end) {
    if (diffuse)
      gaussRow(job.Lstart, smooth_next, job.gauss5, w0, smooth.row(smooth_next));
    smooth_next++;

    // conductivity
    for (; flow_next < flow_end && std::min(flow_next + 1, rows - 1) < smooth_next; flow_next++) {
      const float *up = smoothRow(reflect101(flow_next - 1, rows)), *c = smoothRow(flow_next);
      const float *dn = smoothRow(reflect101(flow_next + 1, rows));
      float *dst = flow.row(flow_next);
      if (job.diffusivity == KAZE::DIFF_PM_G2) {
        flowRowG2(up, c, dn, cols, k2inv, w0, w1, dst);
      }
      else {
        scharrRow(up, c, dn, cols, w0, w1, gx, gy);
        const Mat Gx(1, cols, CV_32F, gx), Gy(1, cols, CV_32F, gy);
        Mat D(1, cols, CV_32F, dst);
        switch (job.diffusivity) {
          case KAZE::DIFF_PM_G1: pm_g1(Gx, Gy, D, job.kcontrast); break;
          case KAZE::DIFF_WEICKERT: weickert_diffusivity(Gx, Gy, D, job.kcontrast); break;
          case KAZE::DIFF_CHARBONNIER: charbonnier_diffusivity(Gx, Gy, D, job.kcontrast); break;
          default: CV_Error_(Error::StsError, ("Diffusivity is not supported: %d", job.diffusivity));
        }
      }
      edgeRows(flow_next > flow_begin ? flow.row(flow_next - 1) : NULL, dst, cols,
               flow_h.row(flow_next), flow_v.row(flow_next));
    }

    // FED steps: each one runs one row behind the previous one
    for (int s = 0; s < nsteps; s++) {
      const int end = std::min(rows, r1 + (nsteps - 1 - s));
      const int avail = s == 0 ? flow_next : step_next[s - 1];
      auto src = [&](int y) -> const float* { return s == 0 ? job.Lstart.ptr<float>(y) : step_out[s - 1].row(y); };
      for (int &y = step_next[s]; y < end && std::min(y + 1, rows - 1) < avail; y++) {
        const bool top = y == 0, bottom = y == rows - 1;
        float *dst = s == nsteps - 1 ? const_cast<float*>(job.Lt.ptr<float>(y)) : step_out[s].row(y);
        fedRow(top ? NULL : src(y - 1), src(y), bottom ? NULL : src(y + 1),
               flow_h.row(y), flow_v.row(y), bottom ? NULL : flow_v.row(y + 1),
               dst, cols, job.tsteps[s] * 0.5f);
      }
    }

    // first derivatives
    for (; grad_next < grad_end && std::min(grad_next + S, rows - 1) < smooth_next; grad_next++) {
      derivVertical(smoothRow(reflect101(grad_next - S, rows)), smoothRow(grad_next),
                    smoothRow(reflect101(grad_next + S, rows)), cols, S, a, b, w0, w1);
      derivRow(w0, w1, cols, S, a, b, gradRow(job.Lx, halo_x, grad_next), gradRow(job.Ly, halo_y, grad_next));
    }

    // Hessian determinant
    for (; det_next < r1 && std::min(det_next + S, rows - 1) < grad_next; det_next++) {
      const int yu = reflect101(det_next - S, rows), yd = reflect101(det_next + S, rows);
      derivVertical(gradRow(job.Lx, halo_x, yu), gradRow(job.Lx, halo_x, det_next), gradRow(job.Lx, halo_x, yd),
                    cols, S, a, b, w0, w1);
      const float *up = gradRow(job.Ly, halo_y, yu), *dn = gradRow(job.Ly, halo_y, yd);
      int x = 0;
#if AKAZE_SIMD
      const int vl = VTraits<v_float32>::vlanes();
      for (; x <= cols - vl; x += vl)
        v_store(w2 + x, v_sub(vx_load(dn + x), vx_load(up + x)));
#endif
      for (; x < cols; x++)
        w2[x] = dn[x] - up[x];
      for (int k = 1; k <= S; k++) {
        w2[-k] = w2[reflect101(-k, cols)];
        w2[cols - 1 + k] = w2[reflect101(cols - 1 + k, cols)];
      }
      detRow(w0, w1, w2, cols, S, a, b, sigma, const_cast<float*>(job.Ldet.ptr<float>(det_next)));

      // the previous row now has its two neighbours
      const int ym = det_next - 1;
      if (ym > r0 && ym >= job.border && ym < rows - job.border)
        akazeFindMaxima(job.Ldet, ym, job.border, job.threshold, maxima);
    }
  }
  CV_DbgAssert(det_next == r1 && grad_next == grad_end && flow_next == flow_end);
}

/**
 * @brief Gradient magnitude of the smoothed image, for the contrast factor
 * @param modgs output, without the one-pixel border of img; rows [r0, r1) are computed
 * @return the maximum magnitude of the stripe
 */
float akazeGradientStripe(const Mat& img, const float* gauss5, Mat& modgs, int r0, int r1, Mat& scratch)
{
  CV_INSTRUMENT_REGION();

  const int cols = img.cols;
  const size_t stride = alignSize(cols + 32, 16) + 16;
  if (scratch.total() < 5 * stride + 16)
    scratch.create(1, (int)(5 * stride + 16), CV_32F);
  float *mem = alignPtr(scratch.ptr<float>(), 64) + 16;
  RowRing smooth = { mem, stride, 3 };
  float *vs = mem + 3 * stride, *vd = mem + 4 * stride;

  gaussRow(img, r0, gauss5, vs, smooth.row(r0));
  gaussRow(img, r0 + 1, gauss5, vs, smooth.row(r0 + 1));
  float hmax = 0.0f;
  for (int i = r0; i < r1; i++) {
    gaussRow(img, i + 2, gauss5, vs, smooth.row(i + 2));
    scharrVertical(smooth.row(i), smooth.row(i + 1), smooth.row(i + 2), cols, vs, vd);
    float *modg = modgs.ptr<float>(i);
    int x = 0;
#if AKAZE_SIMD
    const int vl = VTraits<v_float32>::vlanes();
    const v_float32 k3 = vx_setall_f32(3.f), k10 = vx_setall_f32(10.f);
    v_float32 vmax = vx_setzero_f32();
    for (; x <= modgs.cols - vl; x += vl) {
      v_float32 gx = v_sub(vx_load(vs + x + 2), vx_load(vs + x));
      v_float32 gy = v_muladd(v_add(vx_load(vd + x), vx_load(vd + x + 2)), k3, v_mul(vx_load(vd + x + 1), k10));
      v_float32 m = v_sqrt(v_muladd(gx, gx, v_mul(gy, gy)));
      v_store(modg + x, m);
      vmax = v_max(vmax, m);
    }
    hmax = std::max(hmax, v_reduce_max(vmax));
#endif
    for (; x < modgs.cols; x++) {
      float gx = vs[x + 2] - vs[x], gy = (vd[x] + vd[x + 2]) * 3.f + vd[x + 1] * 10.f;
      modg[x] = std::sqrt(gx * gx + gy * gy);
      hmax = std::max(hmax, modg[x]);
    }
  }
  return hmax;
}

/// Adds the histogram of (int)(modgs * scale), for rows [r0, r1), to hist
void akazeHistogramStripe(const Mat& modgs, float scale, int r0, int r1, int* hist, int nbins)
{
  CV_INSTRUMENT_REGION();

  // several tables, so consecutive equal bins do not wait for each other
  AutoBuffer<int, 1200> tables(4 * nbins);
  std::fill(tables.data(), tables.data() + 4 * nbins, 0);
  int *h[4] = { tables.data(), tables.data() + nbins, tables.data() + 2 * nbins, tables.data() + 3 * nbins };
  for (int y = r0; y < r1; y++) {
    const float *m = modgs.ptr<float>(y);
    int x = 0;
#if AKAZE_SIMD
    const int vl = VTraits<v_float32>::vlanes();
    const v_float32 vscale = vx_setall_f32(scale);
    int CV_DECL_ALIGNED(CV_SIMD_WIDTH) idx[VTraits<v_int32>::max_nlanes];
    for (; x <= modgs.cols - vl; x += vl) {
      v_store_aligned(idx, v_trunc(v_mul(vx_load(m + x), vscale)));
      for (int k = 0; k < vl; k++)
        h[k & 3][idx[k]]++;
    }
#endif
    for (; x < modgs.cols; x++)
      h[0][(int)(m[x] * scale)]++;
  }
  for (int k = 0; k < nbins; k++)
    hist[k] += h[0][k] + h[1][k] + h[2][k] + h[3][k];
}

/// Appends to maxima the positions of row y of Ldet above threshold and strictly greater than their 8 neighbours
void akazeFindMaxima(const Mat& Ldet, int y, int border, float threshold, std::vector<int>& maxima)
{
  const float *prev = Ldet.ptr<float>(y - 1), *curr = Ldet.ptr<float>(y), *next = Ldet.ptr<float>(y + 1);
  const int x1 = Ldet.cols - border, ofs = y * Ldet.cols;
  int x = border;
#if AKAZE_SIMD
  const int vl = VTraits<v_float32>::vlanes();
  const v_float32 vthr = vx_setall_f32(threshold);
  for (; x <= x1 - vl; x += vl) {
    v_float32 c = vx_load(curr + x);
    v_float32 m = v_gt(c, vthr);
    if (!v_check_any(m))
      continue;
    m = v_and(m, v_and(v_gt(c, vx_load(curr + x - 1)), v_gt(c, vx_load(curr + x + 1))));
    m = v_and(m, v_and(v_gt(c, vx_load(prev + x)), v_gt(c, vx_load(next + x))));
    if (!v_check_any(m))
      continue;
    m = v_and(m, v_and(v_gt(c, vx_load(prev + x - 1)), v_gt(c, vx_load(prev + x + 1))));
    m = v_and(m, v_and(v_gt(c, vx_load(next + x - 1)), v_gt(c, vx_load(next + x + 1))));
    for (int bits = v_signmask(m), k = 0; bits; bits >>= 1, k++)
      if (bits & 1)
        maxima.push_back(ofs + x + k);
  }
#endif
  for (; x < x1; x++) {
    const float v = curr[x];
    if (v > threshold && v > curr[x - 1] && v > curr[x + 1] &&
        v > prev[x - 1] && v > prev[x] && v > prev[x + 1] &&
        v > next[x - 1] && v > next[x] && v > next[x + 1])
      maxima.push_back(ofs + x);
  }
}

/**
 * @brief Orientation of a keypoint from its 109 weighted samples of Lx and Ly
 * @details The responses are added per slice of 2*pi/42; then all the windows of 7 slices are evaluated
 * @param ang angles of the samples in radians
 */
void akazeDominantDirection(const float* res_x, const float* res_y, const float* ang, int n, float& best_x, float& best_y)
{
  enum { slices = 42, win = 7 };
  const float quantum = (float)(2.0 * CV_PI / slices);
  float bx[slices + win] = { 0 }, by[slices + win] = { 0 };
  for (int i = 0; i < n; i++) {
    int b = (int)(ang[i] / quantum);
    if (b < 0 || b >= slices)
      b = 0;
    bx[b] += res_x[i];
    by[b] += res_y[i];
  }
  for (int i = 0; i < win; i++) {
    bx[slices + i] = bx[i];
    by[slices + i] = by[i];
  }
  float sx[slices], sy[slices], norm[slices];
  int s = 0;
#if AKAZE_SIMD
  const int vl = VTraits<v_float32>::vlanes();
  for (; s <= slices - vl; s += vl) {
    v_float32 x = vx_load(bx + s), y = vx_load(by + s);
    for (int k = 1; k < win; k++) {
      x = v_add(x, vx_load(bx + s + k));
      y = v_add(y, vx_load(by + s + k));
    }
    v_store(sx + s, x);
    v_store(sy + s, y);
    v_store(norm + s, v_muladd(x, x, v_mul(y, y)));
  }
#endif
  for (; s < slices; s++) {
    sx[s] = sy[s] = 0.f;
    for (int k = 0; k < win; k++) {
      sx[s] += bx[s + k];
      sy[s] += by[s + k];
    }
    norm[s] = sx[s] * sx[s] + sy[s] * sy[s];
  }
  int best = 0;
  for (s = 1; s < slices; s++)
    if (norm[s] > norm[best])
      best = s;
  best_x = sx[best];
  best_y = sy[best];
}

/**
 * @brief Full M-LDB descriptor (3 channels, pattern size 10) of a keypoint whose pattern is inside the image
 * @details The 2x2, 3x3 and 4x4 grids share the 21x21 rotated samples. The derivatives are added
 * before being rotated. xf, yf, scale: position and size of the keypoint in its level
 * @param desc 61 bytes, set to zero by the caller
 */
void akazeDescriptorMLDB(const Mat& Lt, const Mat& Lx, const Mat& Ly, float xf, float yf,
                         float co, float si, float scale, uchar* desc)
{
  enum { R = 10, N = 2 * R + 1, CH = 3 };
#if AKAZE_SIMD
  enum { W = N + VTraits<v_float32>::max_nlanes };
  const int vl = VTraits<v_float32>::vlanes();
#else
  enum { W = N };
#endif
  const float *data[CH] = { Lt.ptr<float>(), Lx.ptr<float>(), Ly.ptr<float>() };
  const int step = (int)Lt.step1();

  // offsets of the samples along a row of the pattern; the ones beyond N are not used
  float ofs_x[W], ofs_y[W];
  for (int l = 0; l < W; l++) {
    const int p = std::min(l, N - 1) - R;
    ofs_y[l] = p * co * scale;
    ofs_x[l] = -p * si * scale;
  }

  // sums over 5 (4x4 grid) and 7 (3x3 grid) rows of the pattern
  float sum5[4][CH][W], sum7[3][CH][W];
  memset(sum5, 0, sizeof(sum5));
  memset(sum7, 0, sizeof(sum7));
  for (int i = 0; i < N; i++) {
    const int k = i - R;
    const float y0 = k * si * scale, x0 = k * co * scale;
    float (*s5)[W] = i < 20 ? sum5[i / 5] : NULL, (*s7)[W] = sum7[i / 7];
#if AKAZE_SIMD
    const v_float32 vy0 = vx_setall_f32(y0), vx0 = vx_setall_f32(x0), vyf = vx_setall_f32(yf), vxf = vx_setall_f32(xf);
    const v_int32 vstep = vx_setall_s32(step);
    for (int l = 0; l < N; l += vl) {
      v_int32 y = v_round(v_add(vyf, v_add(vx_load(ofs_y + l), vy0)));
      v_int32 x = v_round(v_add(vxf, v_add(vx_load(ofs_x + l), vx0)));
      v_int32 idx = v_add(v_mul(y, vstep), x);
      for (int c = 0; c < CH; c++) {
        v_float32 v = v_lut(data[c], idx);
        if (s5)
          v_store(s5[c] + l, v_add(vx_load(s5[c] + l), v));
        v_store(s7[c] + l, v_add(vx_load(s7[c] + l), v));
      }
    }
#else
    for (int l = 0; l < N; l++) {
      const int idx = cvRound(yf + (ofs_y[l] + y0)) * step + cvRound(xf + (ofs_x[l] + x0));
      for (int c = 0; c < CH; c++) {
        const float v = data[c][idx];
        if (s5)
          s5[c][l] += v;
        s7[c][l] += v;
      }
    }
#endif
  }

  // mean value of each cell, one array per channel. The 2x2 cells are the sum of four 4x4 cells
  float cells[3][CH][16];
  for (int c = 0; c < CH; c++) {
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++) {
        const float *p = sum5[i][c] + 5 * j;
        cells[2][c][i * 4 + j] = p[0] + p[1] + p[2] + p[3] + p[4];
      }
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) {
        const float *p = sum7[i][c] + 7 * j;
        cells[1][c][i * 3 + j] = p[0] + p[1] + p[2] + p[3] + p[4] + p[5] + p[6];
      }
    for (int i = 0; i < 2; i++)
      for (int j = 0; j < 2; j++) {
        const float *p = cells[2][c] + i * 8 + j * 2;
        cells[0][c][i * 2 + j] = p[0] + p[1] + p[4] + p[5];
      }
  }

  // binary comparisons: bit = value[i] > value[j] for all i < j, in this order
  uint64 acc = 0;
  int nbits = 0, pos = 0;
  static const float inv_samples[3] = { 1.f / 100, 1.f / 49, 1.f / 25 };
  for (int g = 0; g < 3; g++) {
    const int count = (g + 2) * (g + 2);
    const float inv = inv_samples[g];
    float rot[CH][16];
    for (int i = 0; i < count; i++) {
      const float rx = cells[g][1][i], ry = cells[g][2][i];
      rot[0][i] = cells[g][0][i] * inv;
      rot[1][i] = (-rx * si + ry * co) * inv;
      rot[2][i] = (rx * co + ry * si) * inv;
    }
    for (int c = 0; c < CH; c++) {
      const float *v = rot[c];
      for (int i = 0; i + 1 < count; i++) {
        unsigned bits = 0;
        const int n = count - 1 - i;
#if CV_SIMD128
        const v_float32x4 vi = v_setall_f32(v[i]);
        float next[16] = { 0 };
        for (int j = 0; j < n; j++)
          next[j] = v[i + 1 + j];
        for (int j = 0; j < n; j += 4)
          bits |= (unsigned)v_signmask(v_gt(vi, v_load(next + j))) << j;
        bits &= (1u << n) - 1;
#else
        for (int j = 0; j < n; j++)
          bits |= (unsigned)(v[i] > v[i + 1 + j]) << j;
#endif
        acc |= (uint64)bits << nbits;
        nbits += n;
        while (nbits >= 8) {
          desc[pos++] = (uchar)acc;
          acc >>= 8;
          nbits -= 8;
        }
      }
    }
  }
  if (nbits > 0)
    desc[pos] = (uchar)acc;
}

/**
 * @brief M-SURF descriptor of a keypoint whose pattern is inside the image
 * @details The 4x4 subregions of 9x9 samples overlap: they share a lattice of 24x24 samples.
 * Sample (k, l) is at (xf + l * ax + k * bx, yf + l * ay + k * by); its derivatives are rotated to
 * (rx * m[0] + ry * m[1], rx * m[2] + ry * m[3])
 */
void akazeDescriptorMSURF(const Mat& Lx, const Mat& Ly, float xf, float yf, float ax, float ay,
                          float bx, float by, const float* m, float* desc)
{
  enum { N = 24, C = 9 };
#if AKAZE_SIMD
  enum { W = N + VTraits<v_float32>::max_nlanes };
  const int vl = VTraits<v_float32>::vlanes();
#else
  enum { W = N };
#endif
  const float *dx = Lx.ptr<float>(), *dy = Ly.ptr<float>();
  const int step = (int)Lx.step1();
  float gx[N][W], gy[N][W], ofs_x[W], ofs_y[W];
  for (int l = 0; l < W; l++) {
    const int p = std::min(l, N - 1) - 12;
    ofs_x[l] = p * ax;
    ofs_y[l] = p * ay;
  }
  for (int i = 0; i < N; i++) {
    const float x0 = (i - 12) * bx, y0 = (i - 12) * by;
    int l = 0;
#if AKAZE_SIMD
    const v_float32 vx0 = vx_setall_f32(x0), vy0 = vx_setall_f32(y0), vxf = vx_setall_f32(xf), vyf = vx_setall_f32(yf);
    const v_float32 m0 = vx_setall_f32(m[0]), m1 = vx_setall_f32(m[1]), m2 = vx_setall_f32(m[2]), m3 = vx_setall_f32(m[3]);
    const v_int32 vstep = vx_setall_s32(step);
    for (; l < N; l += vl) {
      v_float32 sx = v_add(vxf, v_add(vx_load(ofs_x + l), vx0)), sy = v_add(vyf, v_add(vx_load(ofs_y + l), vy0));
      v_int32 x1 = v_floor(sx), y1 = v_floor(sy);
      v_float32 fx = v_sub(sx, v_cvt_f32(x1)), fy = v_sub(sy, v_cvt_f32(y1));
      v_int32 idx = v_add(v_mul(y1, vstep), x1);
      v_float32 r[2];
      for (int c = 0; c < 2; c++) {
        const float *p = c == 0 ? dx : dy;
        v_float32 a = v_lut(p, idx), b = v_lut(p + 1, idx), d = v_lut(p + step, idx), e = v_lut(p + step + 1, idx);
        a = v_muladd(fx, v_sub(b, a), a);
        d = v_muladd(fx, v_sub(e, d), d);
        r[c] = v_muladd(fy, v_sub(d, a), a);
      }
      v_store(gx[i] + l, v_muladd(r[0], m0, v_mul(r[1], m1)));
      v_store(gy[i] + l, v_muladd(r[0], m2, v_mul(r[1], m3)));
    }
#endif
    for (; l < N; l++) {
      const float sx = xf + (ofs_x[l] + x0), sy = yf + (ofs_y[l] + y0);
      const int x1 = cvFloor(sx), y1 = cvFloor(sy);
      const float fx = sx - x1, fy = sy - y1;
      float r[2];
      for (int c = 0; c < 2; c++) {
        const float *p = (c == 0 ? dx : dy) + (size_t)y1 * step + x1;
        const float a = p[0] + fx * (p[1] - p[0]), d = p[step] + fx * (p[step + 1] - p[step]);
        r[c] = a + fy * (d - a);
      }
      gx[i][l] = r[0] * m[0] + r[1] * m[1];
      gy[i][l] = r[0] * m[2] + r[1] * m[3];
    }
  }

  // Gaussian weights of the samples of a subregion (sigma = 2.5 samples, centred at sample 5; it
  // depends neither on the scale nor on the angle) and of the subregions (sigma = 1.5)
  static const struct Weights
  {
    float sample[C][C], region[4][4];
    Weights()
    {
      for (int i = 0; i < C; i++)
        for (int j = 0; j < C; j++)
          sample[i][j] = std::exp(-((i - 5) * (i - 5) + (j - 5) * (j - 5)) / 12.5f);
      for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
          region[i][j] = std::exp(-((i - 1.5f) * (i - 1.5f) + (j - 1.5f) * (j - 1.5f)) / 4.5f);
    }
  } weights;

  float len = 0.f;
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++) {
      float s[4] = { 0 };
#if CV_SIMD128
      v_float32x4 sx = v_setzero_f32(), sy = sx, ax_ = sx, ay_ = sx;
#endif
      for (int k = 0; k < C; k++) {
        const float *w = weights.sample[k], *px = gx[5 * i + k] + 5 * j, *py = gy[5 * i + k] + 5 * j;
        int l = 0;
#if CV_SIMD128
        for (; l <= C - 4; l += 4) {
          const v_float32x4 vw = v_load(w + l), x = v_mul(vw, v_load(px + l)), y = v_mul(vw, v_load(py + l));
          sx = v_add(sx, x);
          sy = v_add(sy, y);
          ax_ = v_add(ax_, v_abs(x));
          ay_ = v_add(ay_, v_abs(y));
        }
#endif
        for (; l < C; l++) {
          const float x = w[l] * px[l], y = w[l] * py[l];
          s[0] += x;
          s[1] += y;
          s[2] += std::abs(x);
          s[3] += std::abs(y);
        }
      }
#if CV_SIMD128
      s[0] += v_reduce_sum(sx);
      s[1] += v_reduce_sum(sy);
      s[2] += v_reduce_sum(ax_);
      s[3] += v_reduce_sum(ay_);
#endif
      for (int c = 0; c < 4; c++) {
        const float v = s[c] * weights.region[i][j];
        *desc++ = v;
        len += v * v;
      }
    }

  // convert to unit vector
  desc -= 64;
  const float len_inv = 1.0f / std::sqrt(len);
  for (int i = 0; i < 64; i++)
    desc[i] *= len_inv;
}

#undef AKAZE_SIMD

#endif // CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY
CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace xfeatures2d
} // namespace cv
