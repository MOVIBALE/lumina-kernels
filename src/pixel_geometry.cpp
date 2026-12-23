#include "kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr double kIntersectEps = 1e-4;
constexpr int kDx[4] = {1, 0, -1, 0};
constexpr int kDy[4] = {0, 1, 0, -1};

int checked_dim(size_t n) {
    if (n > static_cast<size_t>(std::numeric_limits<int>::max() / 2))
        throw std::invalid_argument("Mask dimension exceeds supported range");
    return static_cast<int>(n);
}

uint64_t pack_vertex(int x, int y) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(y)) << 32) |
           static_cast<uint32_t>(x);
}

int find_root(std::vector<int> &parent, int id) {
    while (parent[id] != id) {
        parent[id] = parent[parent[id]];
        id = parent[id];
    }
    return id;
}

void unite(std::vector<int> &parent, int a, int b) {
    a = find_root(parent, a);
    b = find_root(parent, b);
    if (a != b) parent[std::max(a, b)] = std::min(a, b);
}

double ring_area(const std::vector<std::array<double, 2>> &ring) {
    double area = 0;
    const size_t n = ring.size() >= 2 && ring.front() == ring.back() ? ring.size() - 1
                                                                    : ring.size();
    for (size_t i = 0; i < n; ++i) {
        const auto &a = ring[i];
        const auto &b = ring[(i + 1) % n];
        area += a[0] * b[1] - b[0] * a[1];
    }
    return area;
}

void simplify_ring(std::vector<std::array<int, 2>> &ring) {
    if (ring.size() >= 2 && ring.front() == ring.back()) ring.pop_back();
    if (ring.size() < 3) {
        if (!ring.empty()) ring.push_back(ring.front());
        return;
    }
    std::vector<std::array<int, 2>> kept;
    const size_t n = ring.size();
    kept.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const auto &prev = ring[(i + n - 1) % n];
        const auto &cur = ring[i];
        const auto &next = ring[(i + 1) % n];
        const int64_t v1x = cur[0] - prev[0], v1y = cur[1] - prev[1];
        const int64_t v2x = next[0] - cur[0], v2y = next[1] - cur[1];
        if (v1x * v2y == v1y * v2x && v1x * v2x + v1y * v2y > 0) continue;
        kept.push_back(cur);
    }
    if (kept.empty()) kept = ring;
    kept.push_back(kept.front());
    ring.swap(kept);
}

nb::tuple trace_mask(Input<bool, 2> mask, bool flip_y) {
    const int h = checked_dim(mask.shape(0));
    const int w = checked_dim(mask.shape(1));
    std::vector<std::array<double, 2>> xy;
    std::vector<int64_t> ring_offsets{0};
    std::vector<int64_t> polygon_offsets{0};
    {
        nb::gil_scoped_release release;
        if (h > 0 && w > 0) {
            const bool *data = mask.data();
            std::vector<int> labels(static_cast<size_t>(h) * w, -1);
            std::vector<int> parent;
            std::vector<int> max_row, max_col;
            auto label_at = [&](int y, int x) -> int & {
                return labels[static_cast<size_t>(y) * w + x];
            };
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    if (!data[static_cast<size_t>(y) * w + x]) continue;
                    int left = x > 0 ? label_at(y, x - 1) : -1;
                    int up = y > 0 ? label_at(y - 1, x) : -1;
                    if (left >= 0) left = find_root(parent, left);
                    if (up >= 0) up = find_root(parent, up);
                    int id;
                    if (left < 0 && up < 0) {
                        id = static_cast<int>(parent.size());
                        parent.push_back(id);
                        max_row.push_back(y);
                        max_col.push_back(x);
                    } else if (left < 0) {
                        id = up;
                    } else if (up < 0) {
                        id = left;
                    } else {
                        unite(parent, left, up);
                        id = find_root(parent, left);
                    }
                    label_at(y, x) = id;
                }
            }
            const int nlab = static_cast<int>(parent.size());
            std::vector<int> remap(nlab, -1);
            int ncomp = 0;
            for (int i = 0; i < nlab; ++i) {
                const int root = find_root(parent, i);
                if (remap[root] < 0) remap[root] = ncomp++;
                remap[i] = remap[root];
            }
            std::vector<int> comp_max_row(ncomp, -1), comp_max_col(ncomp, -1);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    int id = label_at(y, x);
                    if (id < 0) continue;
                    id = remap[id];
                    label_at(y, x) = id;
                    if (y > comp_max_row[id] ||
                        (y == comp_max_row[id] && x > comp_max_col[id])) {
                        comp_max_row[id] = y;
                        comp_max_col[id] = x;
                    }
                }
            }
            std::vector<int> order(ncomp);
            for (int i = 0; i < ncomp; ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                if (comp_max_row[a] != comp_max_row[b])
                    return comp_max_row[a] < comp_max_row[b];
                if (comp_max_col[a] != comp_max_col[b])
                    return comp_max_col[a] < comp_max_col[b];
                return a < b;
            });

            auto same = [&](int y, int x, int cid) {
                return y >= 0 && y < h && x >= 0 && x < w && label_at(y, x) == cid;
            };

            struct Edge {
                int x, y, dir;
            };
            std::vector<std::vector<Edge>> comp_edges(static_cast<size_t>(ncomp));
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const int cid = label_at(y, x);
                    if (cid < 0) continue;
                    auto &edges = comp_edges[static_cast<size_t>(cid)];
                    if (!same(y, x - 1, cid)) edges.push_back({x, y, 1});
                    if (!same(y + 1, x, cid)) edges.push_back({x, y + 1, 0});
                    if (!same(y, x + 1, cid)) edges.push_back({x + 1, y + 1, 3});
                    if (!same(y - 1, x, cid)) edges.push_back({x + 1, y, 2});
                }
            }

            for (int cid : order) {
                std::unordered_map<uint64_t, std::vector<int>> unused;
                for (const Edge &edge : comp_edges[static_cast<size_t>(cid)])
                    unused[pack_vertex(edge.x, edge.y)].push_back(edge.dir);
                std::vector<std::pair<int, int>> starts;
                starts.reserve(unused.size());
                for (const auto &entry : unused)
                    starts.emplace_back(static_cast<int>(entry.first & 0xffffffffu),
                                        static_cast<int>(entry.first >> 32));
                std::sort(starts.begin(), starts.end(), [](auto a, auto b) {
                    return a.second != b.second ? a.second < b.second : a.first < b.first;
                });

                std::vector<std::vector<std::array<double, 2>>> rings;
                for (auto [sx, sy] : starts) {
                    auto &start_dirs = unused[pack_vertex(sx, sy)];
                    while (!start_dirs.empty()) {
                        std::vector<std::array<int, 2>> ring{{sx, sy}};
                        int dir = start_dirs.front();
                        start_dirs.erase(start_dirs.begin());
                        int x = sx + kDx[dir], y = sy + kDy[dir];
                        size_t guard = 0;
                        const size_t limit =
                            (static_cast<size_t>(h) + 1) * (static_cast<size_t>(w) + 1) * 4 + 8;
                        while (x != sx || y != sy) {
                            ring.push_back({x, y});
                            auto it = unused.find(pack_vertex(x, y));
                            if (it == unused.end() || it->second.empty())
                                throw std::runtime_error("Open mask boundary ring");
                            int chosen = -1;
                            for (int turn : {(dir + 1) & 3, dir, (dir + 3) & 3, (dir + 2) & 3}) {
                                auto pos = std::find(it->second.begin(), it->second.end(), turn);
                                if (pos != it->second.end()) {
                                    chosen = turn;
                                    it->second.erase(pos);
                                    break;
                                }
                            }
                            if (chosen < 0) throw std::runtime_error("Broken mask boundary ring");
                            dir = chosen;
                            x += kDx[dir];
                            y += kDy[dir];
                            if (++guard > limit) throw std::runtime_error("Mask boundary walk overflow");
                        }
                        ring.push_back({sx, sy});
                        simplify_ring(ring);
                        std::vector<std::array<double, 2>> out;
                        out.reserve(ring.size());
                        for (auto p : ring)
                            out.push_back({static_cast<double>(p[0]), static_cast<double>(p[1])});
                        rings.push_back(std::move(out));
                    }
                }
                std::stable_sort(rings.begin(), rings.end(), [](const auto &a, const auto &b) {
                    const bool ahole = ring_area(a) > 0;
                    const bool bhole = ring_area(b) > 0;
                    return ahole < bhole;
                });
                for (auto &ring : rings) {
                    if (flip_y) {
                        for (auto &p : ring) p[1] = static_cast<double>(h) - p[1];
                    }
                    xy.insert(xy.end(), ring.begin(), ring.end());
                    ring_offsets.push_back(static_cast<int64_t>(xy.size()));
                }
                polygon_offsets.push_back(static_cast<int64_t>(ring_offsets.size() - 1));
            }
        }
    }
    const size_t nxy = xy.size();
    const size_t nrings = ring_offsets.size();
    const size_t npolys = polygon_offsets.size();
    return nb::make_tuple(output<double>(std::move(xy), {nxy, 2}),
                          output<int64_t>(std::move(ring_offsets), {nrings}),
                          output<int64_t>(std::move(polygon_offsets), {npolys}));
}

bool finite_xy(const double *xy, size_t n) {
    for (size_t i = 0; i < n * 2; ++i)
        if (!std::isfinite(xy[i])) return false;
    return true;
}

void require_offsets(const int64_t *offsets, size_t n, int64_t last, const char *name) {
    if (n < 1 || offsets[0] != 0 || offsets[n - 1] != last)
        throw std::invalid_argument(std::string(name) + " must start at 0 and end at the packed length");
    for (size_t i = 1; i < n; ++i)
        if (offsets[i] < offsets[i - 1])
            throw std::invalid_argument(std::string(name) + " must be monotonic");
}

bool is_clockwise(const std::vector<std::array<double, 2>> &pts) {
    const int n = static_cast<int>(pts.size());
    if (n < 2) return true;
    bool fallback = false;
    int v = 0;
    for (int i = 1; i < n - 1; ++i) {
        if (pts[i][1] < pts[v][1] || (pts[i][1] == pts[v][1] && pts[i][0] > pts[v][0])) {
            v = i;
            fallback = false;
        } else if (pts[i][1] == pts[v][1] && pts[i][0] == pts[v][0]) {
            fallback = true;
        }
    }
    int prev = v - 1;
    if (prev < 0) prev = n - 2;
    constexpr double eps = 1.0e-5;
    if (std::fabs(pts[prev][0] - pts[v][0]) < eps && std::fabs(pts[prev][1] - pts[v][1]) < eps)
        fallback = true;
    const double dx0 = pts[prev][0] - pts[v][0];
    const double dy0 = pts[prev][1] - pts[v][1];
    int next = v + 1;
    if (next >= n - 1) next = 0;
    if (std::fabs(pts[next][0] - pts[v][0]) < eps && std::fabs(pts[next][1] - pts[v][1]) < eps)
        fallback = true;
    const double dx1 = pts[next][0] - pts[v][0];
    const double dy1 = pts[next][1] - pts[v][1];
    const double cross = dx1 * dy0 - dx0 * dy1;
    if (!fallback) {
        if (cross > 0) return false;
        if (cross < 0) return true;
    }
    double sum = pts[0][0] * (pts[1][1] - pts[n - 1][1]);
    for (int i = 1; i < n - 1; ++i) sum += pts[i][0] * (pts[i + 1][1] - pts[i - 1][1]);
    sum += pts[n - 1][0] * (pts[0][1] - pts[n - 2][1]);
    return sum < 0;
}

void burn(std::vector<uint8_t> &mask, int h, int w, int y, int x) {
    if (y >= 0 && y < h && x >= 0 && x < w) mask[static_cast<size_t>(y) * w + x] = 1;
}

void line_all_touched(std::vector<uint8_t> &mask, int h, int w, const double *xs,
                      const double *ys, int n) {
    if (n < 2) return;
    for (int j = 1; j < n; ++j) {
        double dfX = xs[j - 1], dfY = ys[j - 1];
        double dfXEnd = xs[j], dfYEnd = ys[j];
        if ((dfY < 0.0 && dfYEnd < 0.0) || (dfY > h && dfYEnd > h) ||
            (dfX < 0.0 && dfXEnd < 0.0) || (dfX > w && dfXEnd > w))
            continue;
        const double imin = static_cast<double>(std::numeric_limits<int>::min());
        const double imax = static_cast<double>(std::numeric_limits<int>::max());
        if (!(dfX >= imin && dfX <= imax && dfY >= imin && dfY <= imax && dfXEnd >= imin &&
              dfXEnd <= imax && dfYEnd >= imin && dfYEnd <= imax))
            continue;
        if (dfX > dfXEnd) {
            std::swap(dfX, dfXEnd);
            std::swap(dfY, dfYEnd);
        }
        if (std::fabs(dfX - dfXEnd) < 0.01) {
            if (std::fabs(dfX - std::round(dfX)) < kIntersectEps &&
                std::fabs(dfXEnd - std::round(dfXEnd)) < kIntersectEps)
                continue;
            if (dfYEnd < dfY) std::swap(dfY, dfYEnd);
            const int iX = static_cast<int>(std::floor(dfXEnd));
            int iY = static_cast<int>(std::floor(dfY));
            int iYEnd = static_cast<int>(std::floor(dfYEnd - kIntersectEps));
            if (iX < 0 || iX >= w) continue;
            if (iY < 0) iY = 0;
            if (iYEnd >= h) iYEnd = h - 1;
            for (; iY <= iYEnd; ++iY) burn(mask, h, w, iY, iX);
            continue;
        }
        if (std::fabs(dfY - dfYEnd) < 0.01) {
            if (std::fabs(dfY - std::round(dfY)) < kIntersectEps &&
                std::fabs(dfYEnd - std::round(dfYEnd)) < kIntersectEps)
                continue;
            if (dfXEnd < dfX) std::swap(dfX, dfXEnd);
            int iX = static_cast<int>(std::floor(dfX));
            const int iY = static_cast<int>(std::floor(dfY));
            int iXEnd = static_cast<int>(std::floor(dfXEnd - kIntersectEps));
            if (iY < 0 || iY >= h) continue;
            if (iX < 0) iX = 0;
            if (iXEnd >= w) iXEnd = w - 1;
            for (; iX <= iXEnd; ++iX) burn(mask, h, w, iY, iX);
            continue;
        }
        const double dfSlope = (dfYEnd - dfY) / (dfXEnd - dfX);
        if (dfXEnd > w) {
            dfYEnd -= (dfXEnd - w) * dfSlope;
            dfXEnd = w;
        }
        if (dfX < 0.0) {
            dfY += (0.0 - dfX) * dfSlope;
            dfX = 0.0;
        }
        if (dfYEnd > dfY) {
            if (dfY < 0.0) {
                dfX += (0.0 - dfY) / dfSlope;
                dfY = 0.0;
            }
            if (dfYEnd >= h) {
                dfXEnd -= (dfYEnd - h) / dfSlope;
                if (dfXEnd > w) dfXEnd = w;
            }
        } else {
            if (dfY >= h) {
                dfX += (h - dfY) / dfSlope;
                dfY = h;
            }
            if (dfYEnd < 0.0) dfXEnd -= (dfYEnd - 0) / dfSlope;
        }
        while (dfX >= 0.0 && dfX < dfXEnd) {
            const int iX = static_cast<int>(std::floor(dfX));
            const int iY = static_cast<int>(std::floor(dfY));
            if (iY >= 0 && iY < h) burn(mask, h, w, iY, iX);
            double dfStepX = std::floor(dfX + 1.0) - dfX;
            double dfStepY = dfStepX * dfSlope;
            if (static_cast<int>(std::floor(dfY + dfStepY)) == iY) {
                dfX += dfStepX;
                dfY += dfStepY;
            } else if (dfSlope < 0) {
                dfStepY = iY - dfY;
                if (dfStepY > -0.000000001) dfStepY = -0.000000001;
                dfStepX = dfStepY / dfSlope;
                dfX += dfStepX;
                dfY += dfStepY;
            } else {
                dfStepY = (iY + 1) - dfY;
                if (dfStepY < 0.000000001) dfStepY = 0.000000001;
                dfStepX = dfStepY / dfSlope;
                dfX += dfStepX;
                dfY += dfStepY;
            }
        }
    }
}

void fill_polygon(std::vector<uint8_t> &mask, int h, int w, const std::vector<double> &xs,
                  const std::vector<double> &ys, const std::vector<int> &parts) {
    const int n = static_cast<int>(xs.size());
    if (!n || parts.empty()) return;
    double dminy = ys[0], dmaxy = ys[0];
    for (int i = 1; i < n; ++i) {
        dminy = std::min(dminy, ys[i]);
        dmaxy = std::max(dmaxy, ys[i]);
    }
    const int miny = static_cast<int>(std::max(0.0, dminy));
    const int maxy = static_cast<int>(std::min(dmaxy, static_cast<double>(h - 1)));
    const int maxx = w - 1;
    std::vector<int> hits;
    hits.reserve(static_cast<size_t>(n));
    for (int y = miny; y <= maxy; ++y) {
        const double dy = y + 0.5;
        hits.clear();
        int part = 0, partoffset = 0;
        for (int i = 0; i < n; ++i) {
            if (i == partoffset + parts[part]) {
                partoffset += parts[part];
                ++part;
            }
            int ind1, ind2;
            if (i == partoffset) {
                ind1 = partoffset + parts[part] - 1;
                ind2 = partoffset;
            } else {
                ind1 = i - 1;
                ind2 = i;
            }
            double dy1 = ys[ind1], dy2 = ys[ind2];
            if ((dy1 < dy && dy2 < dy) || (dy1 > dy && dy2 > dy)) continue;
            double dx1 = 0, dx2 = 0;
            if (dy1 < dy2) {
                dx1 = xs[ind1];
                dx2 = xs[ind2];
            } else if (dy1 > dy2) {
                std::swap(dy1, dy2);
                dx2 = xs[ind1];
                dx1 = xs[ind2];
            } else {
                if (xs[ind1] > xs[ind2]) {
                    const double hx1 = std::floor(xs[ind2] + 0.5);
                    const double hx2 = std::floor(xs[ind1] + 0.5);
                    if (hx1 > maxx || hx2 <= 0) continue;
                    const int x1 = static_cast<int>(std::max(hx1, 0.0));
                    const int x2 = static_cast<int>(std::min(hx2, static_cast<double>(w)));
                    for (int x = x1; x < x2; ++x) burn(mask, h, w, y, x);
                }
                continue;
            }
            if (dy < dy2 && dy >= dy1) {
                double intersect = (dy - dy1) * (dx2 - dx1) / (dy2 - dy1) + dx1;
                intersect = std::clamp(intersect, static_cast<double>(std::numeric_limits<int>::min()),
                                       static_cast<double>(std::numeric_limits<int>::max()));
                hits.push_back(static_cast<int>(std::floor(intersect + 0.5)));
            }
        }
        std::sort(hits.begin(), hits.end());
        for (size_t i = 0; i + 1 < hits.size(); i += 2) {
            if (hits[i] <= maxx && hits[i + 1] > 0) {
                const int x0 = std::max(hits[i], 0);
                const int x1 = std::min(hits[i + 1] - 1, maxx);
                for (int x = x0; x <= x1; ++x) burn(mask, h, w, y, x);
            }
        }
    }
}

nb::ndarray<nb::numpy, bool> rasterize_touched(Input<double, 2> xy, Input<int64_t, 1> ring_offsets,
                                               Input<int64_t, 1> polygon_offsets, int height,
                                               int width, double west, double north,
                                               double pixel_size) {
    if (xy.shape(1) != 2) throw std::invalid_argument("xy must have shape [P, 2]");
    if (height <= 0 || width <= 0) throw std::invalid_argument("height and width must be positive");
    if (!(pixel_size > 0) || !std::isfinite(pixel_size) || !std::isfinite(west) ||
        !std::isfinite(north))
        throw std::invalid_argument("west, north and pixel_size must be finite with pixel_size > 0");
    const int64_t points = static_cast<int64_t>(xy.shape(0));
    require_offsets(ring_offsets.data(), ring_offsets.shape(0), points, "ring_offsets");
    const int64_t rings = static_cast<int64_t>(ring_offsets.shape(0) - 1);
    require_offsets(polygon_offsets.data(), polygon_offsets.shape(0), rings, "polygon_offsets");
    if (!finite_xy(xy.data(), xy.shape(0)))
        throw std::invalid_argument("xy coordinates must be finite");

    std::vector<uint8_t> out(static_cast<size_t>(height) * width, 0);
    {
        nb::gil_scoped_release release;
        const double gt1 = pixel_size, gt5 = -pixel_size;
        const double inv0 = -west / gt1, inv1 = 1.0 / gt1;
        const double inv3 = -north / gt5, inv5 = 1.0 / gt5;
        const int64_t npoly = static_cast<int64_t>(polygon_offsets.shape(0) - 1);
        for (int64_t p = 0; p < npoly; ++p) {
            std::vector<double> xs, ys;
            std::vector<int> parts;
            for (int64_t r = polygon_offsets.data()[p]; r < polygon_offsets.data()[p + 1]; ++r) {
                const int64_t begin = ring_offsets.data()[r];
                const int64_t end = ring_offsets.data()[r + 1];
                if (end < begin) throw std::invalid_argument("ring_offsets must be monotonic");
                std::vector<std::array<double, 2>> ring;
                ring.reserve(static_cast<size_t>(end - begin + 1));
                for (int64_t i = begin; i < end; ++i)
                    ring.push_back({xy.data()[2 * i], xy.data()[2 * i + 1]});
                if (ring.size() >= 2 && ring.front() == ring.back()) ring.pop_back();
                if (ring.size() < 2) continue;
                ring.push_back(ring.front());
                if (!is_clockwise(ring)) std::reverse(ring.begin(), ring.end());
                std::vector<double> rxs, rys;
                rxs.reserve(ring.size());
                rys.reserve(ring.size());
                for (const auto &pt : ring) {
                    const double px = inv0 + pt[0] * inv1;
                    const double py = inv3 + pt[1] * inv5;
                    rxs.push_back(px);
                    rys.push_back(py);
                    xs.push_back(px);
                    ys.push_back(py);
                }
                parts.push_back(static_cast<int>(ring.size()));
                line_all_touched(out, height, width, rxs.data(), rys.data(),
                                 static_cast<int>(rxs.size()));
            }
            fill_polygon(out, height, width, xs, ys, parts);
        }
    }
    auto storage = std::make_unique<std::vector<uint8_t>>(std::move(out));
    auto *data = reinterpret_cast<bool *>(storage->data());
    nb::capsule owner(storage.get(), [](void *ptr) noexcept {
        delete static_cast<std::vector<uint8_t> *>(ptr);
    });
    storage.release();
    return nb::ndarray<nb::numpy, bool>(data, {static_cast<size_t>(height), static_cast<size_t>(width)},
                                        owner);
}

} // namespace

void bind_pixel_geometry(nb::module_ &m) {
    m.def("trace_mask", &trace_mask, "mask"_a.noconvert(), "flip_y"_a = false);
    m.def("rasterize_touched", &rasterize_touched, "xy"_a.noconvert(), "ring_offsets"_a.noconvert(),
          "polygon_offsets"_a.noconvert(), "height"_a, "width"_a, "west"_a, "north"_a,
          "pixel_size"_a);
}
