#include "kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

template <typename T, int N>
using Out = nb::ndarray<nb::numpy, T, nb::ndim<N>, nb::c_contig, nb::device::cpu>;

template <typename Coord, typename Index>
void project_plate_impl(Input<Coord, 2> vertices, Input<Index, 2> faces,
                        std::array<uint8_t, 3> rgb, int64_t identify_id,
                        std::array<double, 12> transform, std::array<double, 2> center,
                        double scale, Out<double, 1> depth, Out<uint8_t, 2> top,
                        Out<uint8_t, 2> pick) {
    if (vertices.shape(1) != 3 || faces.shape(1) != 3)
        throw std::invalid_argument("vertices and faces must have shape [N, 3]");
    if (identify_id < 0 || identify_id > 0xFFFFFF)
        throw std::invalid_argument("identify_id must fit in 24 bits");
    if (!std::isfinite(scale) || !std::isfinite(center[0]) || !std::isfinite(center[1]))
        throw std::invalid_argument("center and scale must be finite");
    for (double v : transform)
        if (!std::isfinite(v)) throw std::invalid_argument("transform must be finite");
    if (top.shape(1) != 4 || pick.shape(1) != 4)
        throw std::invalid_argument("top and pick must have shape [N, 4]");
    if (depth.shape(0) != top.shape(0) || top.shape(0) != pick.shape(0))
        throw std::invalid_argument("depth, top and pick must share the same pixel count");
    const size_t pixels = depth.shape(0);
    size_t size = 0;
    while (size * size < pixels) ++size;
    if (size * size != pixels) throw std::invalid_argument("plate buffers must be square");
    if (depth.data() == nullptr || top.data() == nullptr || pick.data() == nullptr)
        throw std::invalid_argument("plate buffers must be writable");
    if (static_cast<const void *>(top.data()) == static_cast<const void *>(pick.data()) ||
        static_cast<const void *>(depth.data()) == static_cast<const void *>(top.data()) ||
        static_cast<const void *>(depth.data()) == static_cast<const void *>(pick.data()))
        throw std::invalid_argument("depth, top and pick must not alias");

    const size_t nv = vertices.shape(0), nf = faces.shape(0);
    if (!nv || !nf) return;
    for (size_t i = 0; i < nf; ++i) {
        for (int k = 0; k < 3; ++k) {
            const auto idx = faces.data()[i * 3 + k];
            if (idx < 0 || static_cast<size_t>(idx) >= nv)
                throw std::invalid_argument("face index is out of range");
        }
    }

    nb::gil_scoped_release release;
    std::vector<std::array<double, 3>> projected(nv);
    for (size_t i = 0; i < nv; ++i) {
        const double x = static_cast<double>(vertices.data()[i * 3 + 0]);
        const double y = static_cast<double>(vertices.data()[i * 3 + 1]);
        const double z = static_cast<double>(vertices.data()[i * 3 + 2]);
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
            throw std::invalid_argument("vertex coordinates must be finite");
        // Row-vector convention: p @ M[:9].reshape(3, 3) + M[9:].
        const double tx = x * transform[0] + y * transform[3] + z * transform[6] + transform[9];
        const double ty = x * transform[1] + y * transform[4] + z * transform[7] + transform[10];
        const double tz = x * transform[2] + y * transform[5] + z * transform[8] + transform[11];
        projected[i] = {(tx - center[0]) * scale + static_cast<double>(size) / 2.0,
                        (center[1] - ty) * scale + static_cast<double>(size) / 2.0, tz};
    }
    const auto id = static_cast<uint32_t>(identify_id);
    const uint8_t pick_rgba[4] = {static_cast<uint8_t>(id & 255),
                                  static_cast<uint8_t>((id >> 8) & 255),
                                  static_cast<uint8_t>((id >> 16) & 255), 255};
    const int isize = static_cast<int>(size);
    double *depth_data = depth.data();
    uint8_t *top_data = top.data();
    uint8_t *pick_data = pick.data();
    for (size_t f = 0; f < nf; ++f) {
        const auto &a = projected[static_cast<size_t>(faces.data()[f * 3 + 0])];
        const auto &b = projected[static_cast<size_t>(faces.data()[f * 3 + 1])];
        const auto &c = projected[static_cast<size_t>(faces.data()[f * 3 + 2])];
        const double denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        if (std::fabs(denom) <= 1e-12) continue;
        const double minx = std::min({a[0], b[0], c[0]});
        const double maxx = std::max({a[0], b[0], c[0]});
        const double miny = std::min({a[1], b[1], c[1]});
        const double maxy = std::max({a[1], b[1], c[1]});
        const double last = static_cast<double>(isize - 1);
        if (maxx < 0.5 || minx > last + 0.5 || maxy < 0.5 || miny > last + 0.5) continue;
        const int x0 = static_cast<int>(std::clamp(std::ceil(minx - 0.5), 0.0, last));
        const int x1 = static_cast<int>(std::clamp(std::floor(maxx - 0.5), 0.0, last));
        const int y0 = static_cast<int>(std::clamp(std::ceil(miny - 0.5), 0.0, last));
        const int y1 = static_cast<int>(std::clamp(std::floor(maxy - 0.5), 0.0, last));
        if (x1 < x0 || y1 < y0) continue;
        const double b1_c1 = b[1] - c[1];
        const double c0_b0 = c[0] - b[0];
        const double c1_a1 = c[1] - a[1];
        const double a0_c0 = a[0] - c[0];
        for (int y = y0; y <= y1; ++y) {
            const double py = y + 0.5 - c[1];
            for (int x = x0; x <= x1; ++x) {
                const double px = x + 0.5 - c[0];
                const double wa = (b1_c1 * px + c0_b0 * py) / denom;
                const double wb = (c1_a1 * px + a0_c0 * py) / denom;
                if (wa >= -1e-9 && wb >= -1e-9 && wa + wb <= 1.0 + 1e-9) {
                    const double z = wa * a[2] + wb * b[2] + (1.0 - wa - wb) * c[2];
                    const size_t idx = static_cast<size_t>(y) * size + static_cast<size_t>(x);
                    if (z >= depth_data[idx]) {
                        depth_data[idx] = z;
                        top_data[idx * 4 + 0] = rgb[0];
                        top_data[idx * 4 + 1] = rgb[1];
                        top_data[idx * 4 + 2] = rgb[2];
                        top_data[idx * 4 + 3] = 255;
                        pick_data[idx * 4 + 0] = pick_rgba[0];
                        pick_data[idx * 4 + 1] = pick_rgba[1];
                        pick_data[idx * 4 + 2] = pick_rgba[2];
                        pick_data[idx * 4 + 3] = pick_rgba[3];
                    }
                }
            }
        }
    }
}

} // namespace

void bind_plate_preview(nb::module_ &m) {
    m.def("project_plate", &project_plate_impl<float, uint32_t>, "vertices"_a.noconvert(),
          "faces"_a.noconvert(), "rgb"_a, "identify_id"_a, "transform"_a, "center"_a, "scale"_a,
          "depth"_a.noconvert(), "top"_a.noconvert(), "pick"_a.noconvert());
    m.def("project_plate", &project_plate_impl<double, int64_t>, "vertices"_a.noconvert(),
          "faces"_a.noconvert(), "rgb"_a, "identify_id"_a, "transform"_a, "center"_a, "scale"_a,
          "depth"_a.noconvert(), "top"_a.noconvert(), "pick"_a.noconvert());
}
