// CPU preprocessing for the locally installed Epic monocular models.
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <climits>

int warp_row_avx2(const uint8_t* bgr, int width, int height, const float* affine,
                  int out_width, int row, int plane, float scale, float offset, float* nchw);

extern "C" __declspec(dllexport) void warp_rgb(const uint8_t* bgr, int width, int height,
        const float* affine, int out_width, int out_height, int detector, float* nchw)
{
    const int plane = out_width * out_height;
    const float scale = detector ? 1.f / 128.f : std::sqrt(2.f) / 255.f;
    const float offset = detector ? -127.f / 128.f : -std::sqrt(2.f) / 2.f;
    static const bool avx2 = IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) != 0;
    // The gather offsets in the AVX2 kernel are signed 32-bit byte offsets.
    const int64_t pixels = int64_t(width) * height;
    const bool vectorize = avx2 && pixels >= 2 && pixels <= INT_MAX / 3;
    #pragma omp parallel for num_threads(4) schedule(static) if (plane >= 65536)
    for (int row = 0; row < out_height; ++row) {
        const int first = vectorize
            ? warp_row_avx2(bgr, width, height, affine, out_width, row, plane, scale, offset, nchw)
            : 0;
        for (int col = first; col < out_width; ++col) {
            const float x = affine[0]*col + affine[1]*row + affine[2];
            const float y = affine[3]*col + affine[4]*row + affine[5];
            const int index = row*out_width + col;
            if (!(x >= 0 && x <= width-1 && y >= 0 && y <= height-1)) {
                nchw[index] = nchw[index+plane] = nchw[index+2*plane] = offset;
                continue;
            }
            const int left = int(x), top = int(y);
            const int right = left + (x > left), bottom = top + (y > top);
            const float lx = right - x, ty = bottom - y;
            const float tl = lx*ty, tr = (1-lx)*ty, bl = lx*(1-ty), br = (1-lx)*(1-ty);
            const auto* a = bgr + 3*(width*top + left);
            const auto* b = bgr + 3*(width*top + right);
            const auto* c = bgr + 3*(width*bottom + left);
            const auto* d = bgr + 3*(width*bottom + right);
            for (int channel = 0; channel < 3; ++channel) {
                const float pixel = std::floor(tl*a[channel] + tr*b[channel] + bl*c[channel] + br*d[channel]);
                nchw[(2-channel)*plane+index] = pixel*scale + offset;
            }
        }
    }
}

// Refine head translation by projecting the 265 fixed skull points. The neural
// orientation stays the published orientation, as it does in the UE node.
extern "C" __declspec(dllexport) int head_translation(const double* skull, const double* pixels,
        const double* net_rotation, int width, int height, double focal, double* translation)
{
    using namespace Eigen;
    constexpr int count = 265;
    using Points = Matrix<double, 3, count>;
    using Constraints = Matrix<double, 2*count, 6>;
    const Map<const Points> neutral(skull);
    Map<Vector3d> t(translation);
    Matrix3d rotation = Vector3d(1., -1., -1.).asDiagonal() *
        Map<const Matrix<double, 3, 3, RowMajor>>(net_rotation).transpose();
    Matrix<double, 2, count> uv;
    for (int i = 0; i < count; ++i) {
        const int joint = i == 0 ? 0 : i+3;
        uv(0,i) = (width*.5-pixels[2*joint])/focal;
        uv(1,i) = (pixels[2*joint+1]-height*.5)/focal;
    }
    if (t.z() >= 0 || !t.allFinite())
        t = Vector3d(-50*uv(0,0), -50*uv(0,1), -50);
    Constraints jacobian;
    Matrix<double, 2*count, 1> residual;
    for (int it = 0; it < 20; ++it) {
        const Points xyz = rotation*neutral;
        for (int i = 0; i < count; ++i) {
            const double x=xyz(0,i), y=xyz(1,i), z=xyz(2,i), u=uv(0,i), v=uv(1,i);
            jacobian.row(i) << 1, 0, -u+t.x()/t.z(), x, z+x*u, y*u;
            jacobian.row(count+i) << 0, 1, -v+t.y()/t.z(), -x, x*v, z+y*v;
            residual[i] = u*(z+t.z()) - x - t.x();
            residual[count+i] = v*(z+t.z()) - y - t.y();
        }
        const Matrix<double,6,1> delta = (jacobian.transpose()*jacobian).ldlt().solve(jacobian.transpose()*residual);
        if (!delta.allFinite()) return 0;
        Vector3d move = delta.head<3>();
        move.head<2>() += (move.z()/t.z())*t.head<2>();
        t += move;
        if (move.squaredNorm() < 1.e-8 && delta.tail<3>().squaredNorm() < 1.e-12) break;
        Matrix3d step;
        step << 1, delta[3], delta[4], -delta[3], 1, delta[5], -delta[4], -delta[5], 1;
        JacobiSVD<Matrix3d> svd(step*rotation, ComputeFullU|ComputeFullV);
        rotation = svd.matrixU()*svd.matrixV().transpose();
    }
    return t.allFinite() && t.z() < 0;
}
