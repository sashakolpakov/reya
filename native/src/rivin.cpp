#include "reya/rivin.hpp"

#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <Eigen/Cholesky>
#include <Eigen/LU>

#include <boost/multiprecision/cpp_bin_float.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

namespace reya::rivin {
namespace {

constexpr double pi = 3.141592653589793238462643383279502884;

// Fixed implementation contract for the sole public intrinsic endpoint.
// These are deliberately not public runtime choices.
struct Options {
    int maximum_newton_steps = 450;
    int maximum_line_search_steps = 30;
    std::size_t maximum_flips_per_evaluation = 0;
    double gradient_tolerance = 1e-7;
    double delaunay_tolerance = 1e-9;
    double active_bound_tolerance = 1e-10;
    double maximum_newton_step = 2.0;
};

double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator*(double s, Vec3 a) { return {s * a.x, s * a.y, s * a.z}; }
Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}
double norm(Vec3 a) { return std::sqrt(dot(a, a)); }
Vec3 normalized(Vec3 a) {
    const double n = norm(a);
    if (!(n > 0.0) || !std::isfinite(n)) throw std::runtime_error("zero vector");
    return (1.0 / n) * a;
}

std::uint64_t edge_key(int a, int b) {
    const auto lo = static_cast<std::uint32_t>(std::min(a, b));
    const auto hi = static_cast<std::uint32_t>(std::max(a, b));
    return (static_cast<std::uint64_t>(lo) << 32U) | hi;
}

double log_add_exp(double a, double b) {
    if (a < b) std::swap(a, b);
    return a + std::log1p(std::exp(b - a));
}

double triangle_angle(double opposite, double side1, double side2);

struct Halfedge {
    int origin = -1;
    int twin = -1;
    int next = -1;
    int prev = -1;
    int face = -1;
    int edge = -1;
};

struct Edge {
    int halfedge = -1;
    double log_lambda = 0.0;
};
struct Face {
    int halfedge = -1;
};

std::size_t positive_part(long long value) {
    return value > 0 ? static_cast<std::size_t>(value) : 0;
}

std::size_t flipped_normal_coordinate(const std::array<std::size_t, 5>& n) {
    const long long nij=n[0], njk=n[1], nki=n[2], nil=n[3], nlj=n[4];
    const auto pp = [](long long value) { return std::max(0LL, value); };
    const auto np = [](long long value) { return std::min(0LL, value); };
    const long long Eilj=pp(nlj-nij-nil), Ejil=pp(nil-nlj-nij), Elji=pp(nij-nil-nlj);
    const long long Eijk=pp(njk-nki-nij), Ejki=pp(nki-nij-njk), Ekij=pp(nij-njk-nki);
    const long long two_Cilj=-(np(nlj-nij-nil)+Ejil+Elji);
    const long long two_Cjil=-(np(nil-nlj-nij)+Eilj+Elji);
    const long long two_Clji=-(np(nij-nil-nlj)+Eilj+Ejil);
    const long long two_Cijk=-(np(njk-nki-nij)+Ejki+Ekij);
    const long long two_Cjki=-(np(nki-nij-njk)+Eijk+Ekij);
    const long long two_Ckij=-(np(nij-njk-nki)+Eijk+Ejki);
    const long double doubled = two_Clji + two_Ckij +
        0.5L*std::llabs(two_Cjil-two_Cjki) + 0.5L*std::llabs(two_Cilj-two_Cijk) -
        Elji-Ekij+2*Eilj+2*Eijk+2*Ejil+2*Ejki-2*std::min(0LL,nij-1);
    return positive_part(static_cast<long long>(std::llround(doubled/2.0L)));
}

struct NormalTracking {
    bool active = false;
    std::vector<std::size_t> normal;
    std::vector<std::size_t> roundabout;
    std::vector<std::size_t> reference_degree;
    std::vector<std::array<int, 2>> reference_edges;
    std::vector<std::vector<int>> reference_outgoing_edges;
    std::vector<std::array<int, 3>> reference_faces;
    std::vector<std::array<int, 3>> reference_face_edges;
    std::vector<std::array<int, 2>> reference_edge_faces;
};

struct LinkNormalization {
    int split_vertices = 0;
    int added_copies = 0;
};

LinkNormalization separate_disconnected_vertex_links(Mesh& mesh) {
    const int original_vertices = static_cast<int>(mesh.vertices.size());
    std::vector<std::vector<int>> incident_faces(original_vertices);
    std::unordered_map<std::uint64_t, std::vector<int>> edge_faces;
    for (int fi = 0; fi < static_cast<int>(mesh.faces.size()); ++fi) {
        const auto& face = mesh.faces[fi];
        for (int j = 0; j < 3; ++j) {
            incident_faces[face[j]].push_back(fi);
            edge_faces[edge_key(face[j], face[(j + 1) % 3])].push_back(fi);
        }
    }

    LinkNormalization result;
    for (int v = 0; v < original_vertices; ++v) {
        auto faces = incident_faces[v];
        if (faces.size() < 2) continue;
        std::sort(faces.begin(), faces.end());
        std::unordered_map<int, int> local;
        for (int i = 0; i < static_cast<int>(faces.size()); ++i) local[faces[i]] = i;
        std::vector<int> parent(faces.size());
        std::iota(parent.begin(), parent.end(), 0);
        const auto find = [&](int x, auto&& self) -> int {
            if (parent[x] != x) parent[x] = self(parent[x], self);
            return parent[x];
        };
        const auto unite = [&](int a, int b) {
            const int ra = find(a, find), rb = find(b, find);
            if (ra != rb) parent[rb] = ra;
        };
        for (int fi : faces) {
            const auto& face = mesh.faces[fi];
            int corner = 0;
            while (corner < 3 && face[corner] != v) ++corner;
            if (corner == 3) continue;
            for (int offset : {-1, 1}) {
                const int w = face[(corner + offset + 3) % 3];
                const auto found = edge_faces.find(edge_key(v, w));
                if (found == edge_faces.end() || found->second.size() != 2) continue;
                const int other = found->second[0] == fi ? found->second[1] : found->second[0];
                const auto local_other = local.find(other);
                if (local_other != local.end()) unite(local[fi], local_other->second);
            }
        }
        std::map<int, std::vector<int>> components_by_root;
        for (int i = 0; i < static_cast<int>(faces.size()); ++i)
            components_by_root[find(i, find)].push_back(faces[i]);
        if (components_by_root.size() <= 1) continue;
        std::vector<std::vector<int>> components;
        for (auto& [root, component] : components_by_root) {
            (void)root;
            std::sort(component.begin(), component.end());
            components.push_back(std::move(component));
        }
        std::sort(components.begin(), components.end(), [](const auto& a, const auto& b) {
            return a.front() < b.front();
        });
        ++result.split_vertices;
        for (std::size_t component = 1; component < components.size(); ++component) {
            const int copy = static_cast<int>(mesh.vertices.size());
            mesh.vertices.push_back(mesh.vertices[v]);
            ++result.added_copies;
            for (int fi : components[component])
                for (int& index : mesh.faces[fi])
                    if (index == v) index = copy;
        }
    }
    return result;
}

struct BoundaryCapping {
    int loops = 0;
    int added_vertices = 0;
    int added_faces = 0;
};

BoundaryCapping cap_boundary_loops(Mesh& mesh) {
    struct DirectedEdge { int from = -1; int to = -1; };
    struct EdgeUse { int count = 0; DirectedEdge direction; };
    std::unordered_map<std::uint64_t, EdgeUse> uses;
    for (const auto& face : mesh.faces) {
        for (int corner = 0; corner < 3; ++corner) {
            const int from = face[corner];
            const int to = face[(corner + 1) % 3];
            auto& use = uses[edge_key(from, to)];
            if (use.count == 0) use.direction = {from, to};
            ++use.count;
            if (use.count > 2) throw std::runtime_error("non-manifold edge");
        }
    }

    std::unordered_map<int, int> next;
    std::unordered_map<int, int> incoming;
    for (const auto& [key, use] : uses) {
        (void)key;
        if (use.count != 1) continue;
        if (!next.emplace(use.direction.from, use.direction.to).second ||
            !incoming.emplace(use.direction.to, use.direction.from).second)
            throw std::runtime_error("boundary is not a disjoint union of simple loops");
    }

    BoundaryCapping result;
    std::unordered_set<int> visited;
    std::vector<std::array<int, 3>> caps;
    std::vector<int> starts;
    starts.reserve(next.size());
    for (const auto& [from, to] : next) { (void)to; starts.push_back(from); }
    std::sort(starts.begin(), starts.end());
    for (int start : starts) {
        if (visited.contains(start)) continue;
        std::vector<int> loop;
        int current = start;
        do {
            if (!visited.insert(current).second)
                throw std::runtime_error("boundary walk intersects another boundary loop");
            loop.push_back(current);
            const auto found = next.find(current);
            if (found == next.end()) throw std::runtime_error("boundary loop is open");
            current = found->second;
            if (loop.size() > next.size()) throw std::runtime_error("boundary loop did not close");
        } while (current != start);
        if (loop.size() < 3)
            throw std::runtime_error("boundary loop has fewer than three edges");

        Vec3 center{};
        for (int vertex : loop) center = center + mesh.vertices[vertex];
        center = (1.0 / static_cast<double>(loop.size())) * center;
        const int cap = static_cast<int>(mesh.vertices.size());
        mesh.vertices.push_back(center);
        ++result.loops;
        ++result.added_vertices;
        for (std::size_t i = 0; i < loop.size(); ++i) {
            // Reverse the existing boundary halfedge so the completed mesh is
            // consistently oriented. Cap faces repair topology only.
            caps.push_back({loop[(i + 1) % loop.size()], loop[i], cap});
            ++result.added_faces;
        }
    }
    mesh.faces.insert(mesh.faces.end(), caps.begin(), caps.end());
    return result;
}

long mesh_euler_characteristic(const Mesh& mesh) {
    std::unordered_set<std::uint64_t> edges;
    for (const auto& face : mesh.faces)
        for (int corner = 0; corner < 3; ++corner)
            edges.insert(edge_key(face[corner], face[(corner + 1) % 3]));
    return static_cast<long>(mesh.vertices.size()) - static_cast<long>(edges.size()) +
           static_cast<long>(mesh.faces.size());
}

struct HandleCompression {
    int handles = 0;
    int cut_edges = 0;
    int vertex_copies = 0;
    int cap_faces = 0;
};

// Cut one nonseparating tree--cotree generator.  Corner union--find is the
// robust way to duplicate the seam: corners are glued across every uncut edge
// and deliberately left separate across the cycle.  This works even when a
// vertex occurs several times in the local delta-complex orbit.
bool compress_one_handle(Mesh& mesh, std::vector<unsigned char>& measured_face,
                         HandleCompression& receipt) {
    struct EdgeUse { int face = -1; int corner = -1; };
    struct EdgeRecord {
        int a = -1, b = -1;
        std::vector<EdgeUse> uses;
        double length = 0.0;
        bool primal_tree = false;
        bool dual_tree = false;
    };
    std::vector<EdgeRecord> edges;
    std::unordered_map<std::uint64_t, int> edge_index;
    std::vector<std::vector<std::pair<int, int>>> adjacency(mesh.vertices.size());
    for (int fi = 0; fi < static_cast<int>(mesh.faces.size()); ++fi) {
        const auto& face = mesh.faces[fi];
        for (int corner = 0; corner < 3; ++corner) {
            const int from = face[corner], to = face[(corner + 1) % 3];
            const auto key = edge_key(from, to);
            auto found = edge_index.find(key);
            int index;
            if (found == edge_index.end()) {
                index = static_cast<int>(edges.size());
                edge_index[key] = index;
                const int a = std::min(from, to), b = std::max(from, to);
                edges.push_back({a, b, {}, norm(mesh.vertices[a] - mesh.vertices[b])});
                adjacency[a].push_back({b, index});
                adjacency[b].push_back({a, index});
            } else {
                index = found->second;
            }
            edges[index].uses.push_back({fi, corner});
        }
    }
    for (const auto& edge : edges)
        if (edge.uses.size() != 2) return false;

    const int n = static_cast<int>(mesh.vertices.size());
    std::vector<int> parent_vertex(n, -1), parent_edge(n, -1), depth(n, 0);
    std::deque<int> queue{0};
    parent_vertex[0] = 0;
    while (!queue.empty()) {
        const int vertex = queue.front(); queue.pop_front();
        for (const auto& [neighbor, edge] : adjacency[vertex]) {
            if (parent_vertex[neighbor] >= 0) continue;
            parent_vertex[neighbor] = vertex;
            parent_edge[neighbor] = edge;
            depth[neighbor] = depth[vertex] + 1;
            edges[edge].primal_tree = true;
            queue.push_back(neighbor);
        }
    }
    if (std::find(parent_vertex.begin(), parent_vertex.end(), -1) != parent_vertex.end())
        return false;

    std::vector<int> dual_parent(mesh.faces.size());
    std::iota(dual_parent.begin(), dual_parent.end(), 0);
    const auto dual_find = [&](int x, auto&& self) -> int {
        if (dual_parent[x] != x) dual_parent[x] = self(dual_parent[x], self);
        return dual_parent[x];
    };
    for (int e = 0; e < static_cast<int>(edges.size()); ++e) {
        if (edges[e].primal_tree) continue;
        const int a = dual_find(edges[e].uses[0].face, dual_find);
        const int b = dual_find(edges[e].uses[1].face, dual_find);
        if (a == b) continue;
        dual_parent[b] = a;
        edges[e].dual_tree = true;
    }

    struct Cycle { std::vector<int> edges; double length = 0.0; };
    std::vector<Cycle> candidates;
    for (int closing = 0; closing < static_cast<int>(edges.size()); ++closing) {
        if (edges[closing].primal_tree || edges[closing].dual_tree) continue;
        int a = edges[closing].a, b = edges[closing].b;
        std::vector<int> left, right;
        while (depth[a] > depth[b]) { left.push_back(parent_edge[a]); a = parent_vertex[a]; }
        while (depth[b] > depth[a]) { right.push_back(parent_edge[b]); b = parent_vertex[b]; }
        while (a != b) {
            left.push_back(parent_edge[a]); a = parent_vertex[a];
            right.push_back(parent_edge[b]); b = parent_vertex[b];
        }
        Cycle cycle;
        cycle.edges = left;
        cycle.edges.insert(cycle.edges.end(), right.rbegin(), right.rend());
        cycle.edges.push_back(closing);
        std::unordered_set<int> unique(cycle.edges.begin(), cycle.edges.end());
        if (cycle.edges.size() < 3 || unique.size() != cycle.edges.size()) continue;
        for (int edge : cycle.edges) cycle.length += edges[edge].length;
        candidates.push_back(std::move(cycle));
    }
    std::sort(candidates.begin(), candidates.end(), [](const Cycle& a, const Cycle& b) {
        if (a.length != b.length) return a.length < b.length;
        return a.edges < b.edges;
    });

    const long old_chi = mesh_euler_characteristic(mesh);
    for (const auto& cycle : candidates) {
        std::unordered_set<int> cut(cycle.edges.begin(), cycle.edges.end());
        const int corners = 3 * static_cast<int>(mesh.faces.size());
        std::vector<int> corner_parent(corners);
        std::iota(corner_parent.begin(), corner_parent.end(), 0);
        const auto corner_find = [&](int x, auto&& self) -> int {
            if (corner_parent[x] != x) corner_parent[x] = self(corner_parent[x], self);
            return corner_parent[x];
        };
        const auto corner_unite = [&](int a, int b) {
            const int ra = corner_find(a, corner_find), rb = corner_find(b, corner_find);
            if (ra != rb) corner_parent[rb] = ra;
        };
        for (int e = 0; e < static_cast<int>(edges.size()); ++e) {
            if (cut.contains(e)) continue;
            const auto one = edges[e].uses[0], two = edges[e].uses[1];
            for (int endpoint : {edges[e].a, edges[e].b}) {
                int c1 = -1, c2 = -1;
                for (int corner = 0; corner < 3; ++corner) {
                    if (mesh.faces[one.face][corner] == endpoint) c1 = 3 * one.face + corner;
                    if (mesh.faces[two.face][corner] == endpoint) c2 = 3 * two.face + corner;
                }
                if (c1 < 0 || c2 < 0) return false;
                corner_unite(c1, c2);
            }
        }

        Mesh trial;
        trial.vertices = mesh.vertices;
        std::unordered_map<int, int> root_index;
        std::vector<unsigned char> original_used(mesh.vertices.size(), 0);
        trial.faces.resize(mesh.faces.size());
        int copies = 0;
        for (int fi = 0; fi < static_cast<int>(mesh.faces.size()); ++fi) {
            for (int corner = 0; corner < 3; ++corner) {
                const int node = 3 * fi + corner;
                const int root = corner_find(node, corner_find);
                const int original = mesh.faces[fi][corner];
                auto found = root_index.find(root);
                int mapped;
                if (found != root_index.end()) {
                    mapped = found->second;
                } else if (!original_used[original]) {
                    original_used[original] = 1;
                    mapped = original;
                    root_index[root] = mapped;
                } else {
                    mapped = static_cast<int>(trial.vertices.size());
                    trial.vertices.push_back(mesh.vertices[original]);
                    root_index[root] = mapped;
                    ++copies;
                }
                trial.faces[fi][corner] = mapped;
            }
        }
        const std::size_t faces_before_cap = trial.faces.size();
        try {
            const BoundaryCapping cap = cap_boundary_loops(trial);
            if (cap.loops != 2 || mesh_euler_characteristic(trial) != old_chi + 2)
                continue;
            if (measured_face.size()!=faces_before_cap)
                throw std::runtime_error(
                    "handle compression lost its measured-face alignment");
            const std::vector<unsigned char> old_measured=measured_face;
            measured_face.assign(trial.faces.size(),0);
            std::copy(old_measured.begin(),old_measured.end(),
                      measured_face.begin());
            mesh = std::move(trial);
            ++receipt.handles;
            receipt.cut_edges += static_cast<int>(cycle.edges.size());
            receipt.vertex_copies += copies;
            receipt.cap_faces += cap.added_faces;
            return true;
        } catch (const std::runtime_error&) {
        }
    }
    return false;
}

HandleCompression compress_handles_to_sphere(
    Mesh& mesh, std::vector<unsigned char>& measured_face) {
    HandleCompression receipt;
    long chi = mesh_euler_characteristic(mesh);
    if (chi > 2 || (2 - chi) % 2 != 0) return receipt;
    const int handles = static_cast<int>((2 - chi) / 2);
    for (int handle = 0; handle < handles; ++handle)
        if (!compress_one_handle(mesh, measured_face, receipt)) break;
    return receipt;
}

class Triangulation {
  public:
    explicit Triangulation(const Mesh& mesh, bool require_sphere = true)
        : positions(mesh.vertices) {
        if (positions.size() < 4 || mesh.faces.size() < 4)
            throw std::runtime_error("mesh is too small");
        faces.resize(mesh.faces.size());
        halfedges.resize(3 * mesh.faces.size());
        std::unordered_map<std::uint64_t, int> first;
        for (std::size_t fi = 0; fi < mesh.faces.size(); ++fi) {
            const auto f = mesh.faces[fi];
            if (f[0] < 0 || f[1] < 0 || f[2] < 0 ||
                f[0] >= static_cast<int>(positions.size()) ||
                f[1] >= static_cast<int>(positions.size()) ||
                f[2] >= static_cast<int>(positions.size()) ||
                f[0] == f[1] || f[1] == f[2] || f[2] == f[0])
                throw std::runtime_error("invalid triangle index");
            const int base = 3 * static_cast<int>(fi);
            faces[fi].halfedge = base;
            for (int j = 0; j < 3; ++j) {
                auto& h = halfedges[base + j];
                h.origin = f[j];
                h.next = base + (j + 1) % 3;
                h.prev = base + (j + 2) % 3;
                h.face = static_cast<int>(fi);
            }
            for (int j = 0; j < 3; ++j) {
                const int h = base + j;
                const int a = halfedges[h].origin;
                const int b = halfedges[halfedges[h].next].origin;
                const auto key = edge_key(a, b);
                const auto found = first.find(key);
                if (found == first.end()) {
                    first[key] = h;
                } else {
                    const int other = found->second;
                    if (halfedges[other].twin >= 0)
                        throw std::runtime_error("non-manifold edge");
                    if (halfedges[other].origin == a)
                        throw std::runtime_error("inconsistent face orientation");
                    const int e = static_cast<int>(edges.size());
                    const double length = norm(positions[a] - positions[b]);
                    if (!(length > 0.0) || !std::isfinite(length))
                        throw std::runtime_error("non-positive input edge length");
                    edges.push_back({other, std::log(length)});
                    halfedges[h].twin = other;
                    halfedges[other].twin = h;
                    halfedges[h].edge = e;
                    halfedges[other].edge = e;
                    edge_lookup[key] = e;
                }
            }
        }
        for (const auto& h : halfedges)
            if (h.twin < 0) throw std::runtime_error("mesh has boundary");
        validate_connected();
        const long chi = euler_characteristic();
        if (require_sphere && chi != 2) throw std::runtime_error("mesh is not genus zero");
        reset_normal_tracking();
    }

    void reset_normal_tracking() {
        tracking = {};
        tracking.active = true;
        tracking.normal.assign(edges.size(), 0);
        tracking.roundabout.assign(halfedges.size(), 0);
        tracking.reference_degree.assign(positions.size(), 0);
        tracking.reference_edges.resize(edges.size());
        tracking.reference_outgoing_edges.resize(positions.size());
        tracking.reference_faces.resize(faces.size());
        tracking.reference_face_edges.resize(faces.size());
        tracking.reference_edge_faces.assign(edges.size(), {-1, -1});
        for (int edge = 0; edge < static_cast<int>(edges.size()); ++edge) {
            const int h = edges[edge].halfedge;
            tracking.reference_edges[edge] = {halfedges[h].origin, destination(h)};
        }
        for (int face = 0; face < static_cast<int>(faces.size()); ++face) {
            int h = faces[face].halfedge;
            for (int corner = 0; corner < 3; ++corner) {
                tracking.reference_faces[face][corner] = halfedges[h].origin;
                tracking.reference_face_edges[face][corner] = halfedges[h].edge;
                const int edge = halfedges[h].edge;
                const int orientation = h == edges[edge].halfedge ? 0 : 1;
                tracking.reference_edge_faces[edge][orientation] = face;
                h = halfedges[h].next;
            }
        }
        std::vector<int> first(positions.size(), -1);
        for (int h = 0; h < static_cast<int>(halfedges.size()); ++h)
            if (first[halfedges[h].origin] < 0 || h < first[halfedges[h].origin])
                first[halfedges[h].origin] = h;
        for (int vertex = 0; vertex < static_cast<int>(positions.size()); ++vertex) {
            int h = first[vertex];
            if (h < 0) continue;
            const int start = h;
            do {
                tracking.roundabout[h] = tracking.reference_outgoing_edges[vertex].size();
                tracking.reference_outgoing_edges[vertex].push_back(halfedges[h].edge);
                h = halfedges[halfedges[h].prev].twin;
                if (tracking.reference_outgoing_edges[vertex].size() > halfedges.size())
                    throw std::runtime_error("vertex orbit did not close while tracking normals");
            } while (h != start);
            tracking.reference_degree[vertex] = tracking.reference_outgoing_edges[vertex].size();
        }
    }

    int destination(int h) const { return halfedges[halfedges[h].next].origin; }
    bool face_finite(int f, int pole) const {
        int h = faces[f].halfedge;
        return halfedges[h].origin != pole && destination(h) != pole &&
               destination(halfedges[h].next) != pole;
    }
    bool edge_finite(int e, int pole) const {
        const int h = edges[e].halfedge;
        return halfedges[h].origin != pole && destination(h) != pole;
    }
    bool incident_on_degree_one_vertex(int e) const {
        const int h = edges[e].halfedge;
        const int t = halfedges[h].twin;
        // In a delta complex, parallel edges can bound a one-edge vertex
        // orbit. This halfedge identity is the combinatorial degree-one test;
        // counting endpoint labels is wrong once parallel edges exist.
        return halfedges[h].next == t || halfedges[t].next == h;
    }
    double current_log_length(int e, const std::vector<double>& u, int pole) const {
        const int h = edges[e].halfedge;
        const int a = halfedges[h].origin;
        const int b = destination(h);
        if (a == pole || b == pole) return std::numeric_limits<double>::infinity();
        return edges[e].log_lambda + 0.5 * (u[a] + u[b]);
    }
    double corner_arc(int h) const {
        // Arc at origin(h): opposite lambda length divided by incident lengths.
        const int opposite = halfedges[halfedges[h].next].edge;
        return std::exp(edges[opposite].log_lambda - edges[halfedges[h].edge].log_lambda -
                        edges[halfedges[h].prev].log_lambda);
    }
    double inverse_scale(int v, const std::vector<double>& u, int pole) const {
        (void)pole;
        return std::isfinite(u[v]) ? std::exp(-u[v]) : 0.0;
    }
    double essential_quantity(int e, const std::vector<double>& u, int pole) const {
        (void)pole;
        const int h = edges[e].halfedge;
        const int t = halfedges[h].twin;
        const int a = halfedges[h].origin;
        const int b = destination(h);
        const int c = destination(halfedges[h].next);
        const int d = destination(halfedges[t].next);
        std::array<double, 4> log_scale = {
            std::isfinite(u[a]) ? -u[a] : -std::numeric_limits<double>::infinity(),
            std::isfinite(u[b]) ? -u[b] : -std::numeric_limits<double>::infinity(),
            std::isfinite(u[c]) ? -u[c] : -std::numeric_limits<double>::infinity(),
            std::isfinite(u[d]) ? -u[d] : -std::numeric_limits<double>::infinity()};
        if (!std::isfinite(log_scale[0]) && !std::isfinite(log_scale[1]) &&
            !std::isfinite(log_scale[2]) && !std::isfinite(log_scale[3]))
            log_scale.fill(0.0);
        const double lab = edges[e].log_lambda;
        const double lbc = edges[halfedges[halfedges[h].next].edge].log_lambda;
        const double lca = edges[halfedges[halfedges[h].prev].edge].log_lambda;
        const double lad = edges[halfedges[halfedges[t].next].edge].log_lambda;
        const double ldb = edges[halfedges[halfedges[t].prev].edge].log_lambda;
        // Evaluate the signed Penner--Rivin predicate in the logarithmic
        // domain.  Its raw six exponentials can overflow on ordinary scan
        // meshes even though only their sign is geometrically meaningful.
        // Dividing by the sum of the positive and negative sides preserves
        // that sign and gives a dimensionless predicate in [-1,1].
        const std::array<double, 4> positive = {
            log_scale[0] + lbc - lab - lca,
            log_scale[0] + ldb - lab - lad,
            log_scale[1] + lca - lab - lbc,
            log_scale[1] + lad - lab - ldb};
        const std::array<double, 2> negative = {
            log_scale[2] + lab - lca - lbc,
            log_scale[3] + lab - lad - ldb};
        double maximum = -std::numeric_limits<double>::infinity();
        for (double value : positive) maximum = std::max(maximum, value);
        for (double value : negative) maximum = std::max(maximum, value);
        if (!std::isfinite(maximum)) return 0.0;
        double positive_sum = 0.0, negative_sum = 0.0;
        for (double value : positive)
            if (std::isfinite(value)) positive_sum += std::exp(value - maximum);
        for (double value : negative)
            if (std::isfinite(value)) negative_sum += std::exp(value - maximum);
        const double denominator = positive_sum + negative_sum;
        if (!(denominator > 0.0) || !std::isfinite(denominator))
            throw std::runtime_error("non-finite normalized Delaunay predicate");
        return (positive_sum - negative_sum) / denominator;
    }
    double euclidean_delaunay_violation(int e, const std::vector<double>& u) const {
        const int h = edges[e].halfedge;
        const int t = halfedges[h].twin;
        const double diagonal = std::exp(current_log_length(e, u, -1));
        const double hc1 = std::exp(current_log_length(halfedges[halfedges[h].next].edge, u, -1));
        const double hc2 = std::exp(current_log_length(halfedges[halfedges[h].prev].edge, u, -1));
        const double hd1 = std::exp(current_log_length(halfedges[halfedges[t].next].edge, u, -1));
        const double hd2 = std::exp(current_log_length(halfedges[halfedges[t].prev].edge, u, -1));
        return triangle_angle(diagonal, hc1, hc2) +
               triangle_angle(diagonal, hd1, hd2) - pi;
    }

    double euclidean_flipped_log_length(int e, const std::vector<double>& u) const {
        const int h = edges[e].halfedge;
        const int t = halfedges[h].twin;
        const double ab = std::exp(current_log_length(e, u, -1));
        const double bc = std::exp(current_log_length(halfedges[halfedges[h].next].edge, u, -1));
        const double ca = std::exp(current_log_length(halfedges[halfedges[h].prev].edge, u, -1));
        const double ad = std::exp(current_log_length(halfedges[halfedges[t].next].edge, u, -1));
        const double db = std::exp(current_log_length(halfedges[halfedges[t].prev].edge, u, -1));
        const double xc = (ca * ca + ab * ab - bc * bc) / (2.0 * ab);
        const double xd = (ad * ad + ab * ab - db * db) / (2.0 * ab);
        const double yc = std::sqrt(std::max(0.0, ca * ca - xc * xc));
        const double yd = std::sqrt(std::max(0.0, ad * ad - xd * xd));
        const double cd = std::hypot(xc - xd, yc + yd);
        if (!(cd > 0.0) || !std::isfinite(cd))
            throw std::runtime_error("invalid unfolded flip length");
        return std::log(cd);
    }

    bool flip(int e, std::optional<double> replacement_log = std::nullopt,
              bool allow_parallel = false) {
        // Flipping an edge incident on a combinatorial degree-one vertex
        // identifies a halfedge with the next halfedge of its twin face and
        // creates a collapsed/self-edge delta cell.  Geometry Central rejects
        // this case inside its primitive; keeping the guard only in the
        // Delaunay queue let the puncture-cleanup caller bypass the invariant.
        if (incident_on_degree_one_vertex(e)) return false;
        const int h = edges[e].halfedge;
        const int t = halfedges[h].twin;
        const int h1 = halfedges[h].next;
        const int h2 = halfedges[h].prev;
        const int h3 = halfedges[t].next;
        const int h4 = halfedges[t].prev;
        const int c = halfedges[h2].origin;
        const int d = halfedges[h4].origin;
        // Distinct parallel arcs are legitimate delta-complex cells in
        // Weeks's algorithm, but a diagonal whose two opposite corners are
        // the same vertex is a collapsed self-edge under every convention.
        // Reject that case unconditionally; only the existing-parallel-edge
        // lookup is relaxed on the Penner path.
        if (c == d) return false;
        if (!allow_parallel && edge_lookup.contains(edge_key(c, d))) return false;

        std::size_t tracked_new_normal = 0, tracked_r_c_d = 0, tracked_r_d_c = 0;
        if (tracking.active) {
            const std::array<std::size_t, 5> n = {
                tracking.normal[e], tracking.normal[halfedges[h1].edge],
                tracking.normal[halfedges[h2].edge],
                tracking.normal[halfedges[h3].edge],
                tracking.normal[halfedges[h4].edge]};
            tracked_new_normal = flipped_normal_coordinate(n);
            if (tracking.reference_degree[c] == 0 || tracking.reference_degree[d] == 0)
                throw std::runtime_error("normal-coordinate roundabout has zero degree");
            const std::size_t delta_ca = n[2] == 0 ? 1 : 0;
            const std::size_t delta_db = n[4] == 0 ? 1 : 0;
            const std::size_t e_cad = positive_part(
                static_cast<long long>(n[3]) - static_cast<long long>(n[2]) -
                static_cast<long long>(tracked_new_normal));
            const std::size_t e_dbc = positive_part(
                static_cast<long long>(n[1]) - static_cast<long long>(n[4]) -
                static_cast<long long>(tracked_new_normal));
            tracked_r_c_d = (tracking.roundabout[h2] + delta_ca + e_cad) %
                            tracking.reference_degree[c];
            tracked_r_d_c = (tracking.roundabout[h4] + delta_db + e_dbc) %
                            tracking.reference_degree[d];
        }

        FlipTransition transition;
        transition.edge_slot = e;
        transition.face_slots = {halfedges[h].face, halfedges[t].face};
        transition.old_diagonal = {halfedges[h].origin, halfedges[t].origin};
        transition.new_diagonal = {c, d};
        transition.old_faces = {
            face_vertices(halfedges[h].face), face_vertices(halfedges[t].face)};
        const auto face_chart_corners = [&](int face, const std::array<int, 3>& local_halfedge,
                                            const std::array<int, 3>& local_corner) {
            std::array<int, 3> result{};
            int current = faces[face].halfedge;
            for (int corner = 0; corner < 3; ++corner) {
                bool found = false;
                for (int item = 0; item < 3; ++item) {
                    if (current == local_halfedge[item]) {
                        result[corner] = local_corner[item];
                        found = true;
                        break;
                    }
                }
                if (!found) throw std::runtime_error("flip chart lost a face halfedge");
                current = halfedges[current].next;
            }
            return result;
        };
        transition.old_face_chart_corners = {
            face_chart_corners(halfedges[h].face, {h, h1, h2}, {0, 1, 2}),
            face_chart_corners(halfedges[t].face, {t, h3, h4}, {1, 0, 3})};
        transition.old_log_lambda = edges[e].log_lambda;
        transition.neighborhood_log_lambdas = {
            edges[e].log_lambda,
            edges[halfedges[h1].edge].log_lambda,
            edges[halfedges[h2].edge].log_lambda,
            edges[halfedges[h3].edge].log_lambda,
            edges[halfedges[h4].edge].log_lambda};
        transition.ptolemy = !replacement_log.has_value();

        const double new_log = log_add_exp(
            edges[halfedges[h2].edge].log_lambda + edges[halfedges[h4].edge].log_lambda,
            edges[halfedges[h3].edge].log_lambda + edges[halfedges[h1].edge].log_lambda) -
            edges[e].log_lambda;
        if (!allow_parallel) {
            edge_lookup.erase(edge_key(halfedges[h].origin, halfedges[t].origin));
            edge_lookup[edge_key(c, d)] = e;
        }
        edges[e].log_lambda = replacement_log.value_or(new_log);

        const int f0 = halfedges[h].face;
        const int f1 = halfedges[t].face;
        halfedges[h].origin = c;
        halfedges[t].origin = d;
        set_cycle(f0, h, h4, h1);
        set_cycle(f1, t, h2, h3);
        edges[e].halfedge = h;
        if (tracking.active) {
            tracking.normal[e] = tracked_new_normal;
            tracking.roundabout[h] = tracked_r_c_d;
            tracking.roundabout[t] = tracked_r_d_c;
        }
        transition.new_log_lambda = edges[e].log_lambda;
        transition.relation_residual = transition.ptolemy
            ? std::abs(transition.new_log_lambda - new_log)
            : 0.0;
        transition.new_faces = {face_vertices(f0), face_vertices(f1)};
        transition.new_face_chart_corners = {{{2, 3, 1}, {3, 2, 0}}};
        transition.locally_valid =
            std::isfinite(transition.old_log_lambda) &&
            std::isfinite(transition.new_log_lambda) &&
            transition.relation_residual <= 1e-12 && h != t && f0 != f1;
        if (record_transitions) transitions.push_back(transition);
        return true;
    }

    std::size_t make_delaunay(const std::vector<double>& u, int pole,
                              double tolerance, std::size_t maximum_flips) {
        if (maximum_flips == 0) maximum_flips = 1000 * std::max<std::size_t>(1, edges.size());
        std::deque<int> queue;
        std::vector<unsigned char> queued(edges.size(), 1);
        for (int e = 0; e < static_cast<int>(edges.size()); ++e) queue.push_back(e);
        std::size_t flips = 0;
        while (!queue.empty()) {
            const int e = queue.front();
            queue.pop_front();
            queued[e] = 0;
            if (pole < 0) {
                const double violation = euclidean_delaunay_violation(e, u);
                if (!std::isfinite(violation))
                    throw std::runtime_error("non-finite Euclidean Delaunay predicate");
                if (violation <= tolerance) continue;
                if (std::getenv("REYA_RIVIN_TRACE") && flips < 80) {
                    const int trace_h = edges[e].halfedge;
                    std::cerr << "flip " << flips << " edge "
                              << halfedges[trace_h].origin << '-' << destination(trace_h)
                              << " violation " << violation << '\n';
                }
                const double replacement = euclidean_flipped_log_length(e, u);
                if (!flip(e, replacement)) continue;
            } else {
            if (incident_on_degree_one_vertex(e)) continue;
            // The Penner flip identity makes the quantity after a Ptolemy flip
            // exactly the negative of the quantity before it.  Hence
            // old >= new is equivalent to old >= 0.  Evaluating the compact
            // six-term expression is both exact and substantially more stable
            // than subtracting two cancellation-prone expanded quantities.
            const double old_quantity = essential_quantity(e, u, pole);
            if (!std::isfinite(old_quantity))
                throw std::runtime_error("non-finite Delaunay predicate");
            if (old_quantity >= -tolerance) continue;
            // The predicate is defined for every edge slot, including delta-
            // complex configurations whose opposite corners coincide or
            // touch a degree-one orbit.  Such an edge has no legal diagonal
            // replacement.  It is a boundary face of the current Penner cell,
            // not a reason to manufacture a self-loop and not a solver error.
            if (!flip(e, std::nullopt, true)) continue;
            if (std::getenv("REYA_RIVIN_TRACE") && flips < 80) {
                const int trace_h = edges[e].halfedge;
                std::cerr << "partial flip " << flips << " edge "
                          << halfedges[trace_h].origin << '-' << destination(trace_h)
                          << " predicate " << old_quantity << '\n';
            }
            }
            if (++flips > maximum_flips)
                throw std::runtime_error("Delaunay flip limit exceeded");
            const int h = edges[e].halfedge;
            const std::array<int, 4> neighbors = {
                halfedges[halfedges[h].next].edge,
                halfedges[halfedges[h].prev].edge,
                halfedges[halfedges[halfedges[h].twin].next].edge,
                halfedges[halfedges[halfedges[h].twin].prev].edge};
            for (int n : neighbors)
                if (!queued[n]) { queue.push_back(n); queued[n] = 1; }
        }
        return flips;
    }

    std::size_t adjust_punctured_faces(const std::vector<double>& u,
                                       double essential_tolerance) {
        std::size_t flips = 0;
        const std::size_t limit = 4 * std::max<std::size_t>(1, edges.size());
        for (;;) {
            bool changed = false;
            for (const auto& face : faces) {
                int spoke = face.halfedge;
                for (int turn = 0; turn < 3; ++turn) {
                    const int central = halfedges[spoke].origin;
                    if (!std::isfinite(u[central])) {
                        const int opposite = halfedges[halfedges[spoke].next].edge;
                        const int oh = edges[opposite].halfedge;
                        const int a = halfedges[oh].origin, b = destination(oh);
                        const double quantity = essential_quantity(opposite, u, central);
                        if (std::getenv("REYA_RIVIN_TRACE") && positions.size() <= 32)
                            std::cerr << "punctured candidate central " << central
                                      << " opposite " << a << '-' << b
                                      << " quantity " << quantity << '\n';
                        // Proposition 6.6: after Weeks's algorithm, flip every
                        // nonessential edge opposite any undecorated cusp.
                        if (std::abs(quantity) <= essential_tolerance &&
                            flip(opposite, std::nullopt, true)) {
                            if (std::getenv("REYA_RIVIN_TRACE"))
                                std::cerr << "punctured-face flip " << flips << " central "
                                          << central << " opposite " << a << '-' << b << '\n';
                            if (++flips > limit)
                                throw std::runtime_error(
                                    "punctured-face adjustment exceeded flip limit");
                            changed = true;
                            break;
                        }
                    }
                    spoke = halfedges[spoke].next;
                }
                if (changed) break;
            }
            if (!changed) break;
        }
        return flips;
    }

    Mesh connectivity_with_positions(const std::vector<Vec3>& output) const {
        Mesh result;
        result.vertices = output;
        result.faces.reserve(faces.size());
        for (const auto& f : faces) {
            const int h = f.halfedge;
            result.faces.push_back({halfedges[h].origin, destination(h),
                                    destination(halfedges[h].next)});
        }
        return result;
    }

    std::array<int, 3> face_vertices(int face) const {
        const int h = faces[face].halfedge;
        return {halfedges[h].origin, destination(h),
                destination(halfedges[h].next)};
    }

    std::vector<Vec3> positions;
    std::vector<Halfedge> halfedges;
    std::vector<Edge> edges;
    std::vector<Face> faces;
    std::vector<FlipTransition> transitions;
    NormalTracking tracking;
    bool record_transitions = true;
    long euler_characteristic() const {
        return static_cast<long>(positions.size()) - static_cast<long>(edges.size()) +
               static_cast<long>(faces.size());
    }

  private:
    std::unordered_map<std::uint64_t, int> edge_lookup;

    void set_cycle(int face, int a, int b, int c) {
        halfedges[a].next = b; halfedges[b].next = c; halfedges[c].next = a;
        halfedges[a].prev = c; halfedges[b].prev = a; halfedges[c].prev = b;
        halfedges[a].face = halfedges[b].face = halfedges[c].face = face;
        faces[face].halfedge = a;
    }
    void validate_connected() const {
        std::vector<int> parent(positions.size());
        std::iota(parent.begin(), parent.end(), 0);
        const auto find = [&](int x, auto&& self) -> int {
            if (parent[x] != x) parent[x] = self(parent[x], self);
            return parent[x];
        };
        for (const auto& e : edges) {
            const int a = halfedges[e.halfedge].origin;
            const int b = destination(e.halfedge);
            const int ra = find(a, find), rb = find(b, find);
            if (ra != rb) parent[rb] = ra;
        }
        const int root = find(0, find);
        for (int v = 0; v < static_cast<int>(positions.size()); ++v)
            if (find(v, find) != root) throw std::runtime_error("mesh is disconnected");
    }
};

struct TopologicalPath {
    int reference_edge = -1;
    int start_vertex = -1;
    int end_vertex = -1;
    int terminal_halfedge = -1;
    // Exact delta-complex occurrence when the tracked reference edge is
    // already a final edge.  Endpoint labels are insufficient because valid
    // Penner cells may contain parallel edges with the same two vertices.
    int coincident_halfedge = -1;
    std::vector<int> crossed_halfedges;
    std::vector<std::size_t> crossed_indices;
};

std::pair<int, std::size_t> next_normal_crossing(
    const Triangulation& tri, int crossing_halfedge, std::size_t index) {
    int h = tri.halfedges[crossing_halfedge].twin;
    const std::size_t nkj = tri.tracking.normal[tri.halfedges[h].edge];
    const std::size_t njl = tri.tracking.normal[tri.halfedges[tri.halfedges[h].next].edge];
    const std::size_t nlk = tri.tracking.normal[tri.halfedges[tri.halfedges[h].prev].edge];
    const bool triangle_inequality =
        nkj <= njl + nlk && njl <= nlk + nkj && nlk <= nkj + njl;
    if (triangle_inequality) {
        const std::size_t ml = (njl + nlk - nkj) / 2;
        if (index <= njl - ml) return {tri.halfedges[h].next, index};
        const std::size_t mj = (njl + nkj - nlk) / 2;
        return {tri.halfedges[h].prev, index - mj + ml};
    }
    if (nkj > njl + nlk) {
        if (index <= njl) return {tri.halfedges[h].next, index};
        if (index <= nkj - nlk) return {h, 0};
        return {tri.halfedges[h].prev, index - (nkj - nlk)};
    }
    if (njl > nlk + nkj) return {tri.halfedges[h].next, index};
    return {tri.halfedges[h].prev, index + nlk - nkj};
}

TopologicalPath trace_reference_edge(const Triangulation& tri, int reference_edge) {
    if (!tri.tracking.active) throw std::runtime_error("normal tracking is inactive");
    TopologicalPath path;
    path.reference_edge = reference_edge;
    path.start_vertex = tri.tracking.reference_edges[reference_edge][0];
    path.end_vertex = tri.tracking.reference_edges[reference_edge][1];
    const int vertex = path.start_vertex;
    int first = -1;
    for (int h = 0; h < static_cast<int>(tri.halfedges.size()); ++h)
        if (tri.halfedges[h].origin == vertex && (first < 0 || h < first)) first = h;
    if (first < 0) throw std::runtime_error("reference edge starts at an isolated vertex");
    int h = first;
    do {
        const std::size_t degree = tri.tracking.reference_degree[vertex];
        const std::size_t start = tri.tracking.roundabout[h];
        const std::size_t n_next = tri.tracking.normal[
            tri.halfedges[tri.halfedges[h].next].edge];
        const std::size_t n_edge = tri.tracking.normal[tri.halfedges[h].edge];
        const std::size_t n_prev = tri.tracking.normal[
            tri.halfedges[tri.halfedges[h].prev].edge];
        const std::size_t emanating = positive_part(
            static_cast<long long>(n_next) - static_cast<long long>(n_edge) -
            static_cast<long long>(n_prev));
        const std::size_t starts_on_edge = n_edge == 0 ? 1 : 0;
        const std::size_t ends_on_edge = n_prev == 0 ? 1 : 0;
        const std::size_t width = emanating + starts_on_edge + ends_on_edge;
        for (std::size_t item = 0; item < width; ++item) {
            const int candidate = tri.tracking.reference_outgoing_edges[vertex][
                (start + item) % degree];
            if (candidate != reference_edge) continue;
            if (item + 1 == width && n_prev == 0) {
                path.coincident_halfedge=
                    tri.halfedges[tri.halfedges[h].prev].twin;
                if (tri.halfedges[path.coincident_halfedge].origin!=
                        path.start_vertex ||
                    tri.destination(path.coincident_halfedge)!=path.end_vertex)
                    throw std::runtime_error(
                        "roundabout returned a reversed coincident reference edge");
                return path;
            }
            if (item == 0 && n_edge == 0) {
                path.coincident_halfedge=h;
                if (tri.halfedges[path.coincident_halfedge].origin!=
                        path.start_vertex ||
                    tri.destination(path.coincident_halfedge)!=path.end_vertex)
                    throw std::runtime_error(
                        "roundabout returned an inconsistent coincident reference edge");
                return path;
            }
            int crossing = tri.halfedges[h].next;
            std::size_t crossing_index = n_edge + item + 1 - starts_on_edge;
            const std::size_t limit = 2 * tri.halfedges.size() + 1;
            while (crossing_index > 0) {
                path.crossed_halfedges.push_back(crossing);
                path.crossed_indices.push_back(crossing_index);
                std::tie(crossing, crossing_index) =
                    next_normal_crossing(tri, crossing, crossing_index);
                if (path.crossed_halfedges.size() > limit)
                    throw std::runtime_error("normal-coordinate trace did not terminate");
            }
            path.terminal_halfedge = crossing;
            path.end_vertex = tri.halfedges[tri.halfedges[crossing].prev].origin;
            return path;
        }
        h = tri.halfedges[tri.halfedges[h].prev].twin;
    } while (h != first);
    throw std::runtime_error("roundabouts did not identify a reference edge");
}

int validate_explicit_pole(const Mesh& measured_surface, int requested) {
    if (requested < 0)
        throw std::runtime_error("intrinsic endpoint requires an explicit pole");
    if (requested >= static_cast<int>(measured_surface.vertices.size()))
        throw std::runtime_error("pole index is out of range");
    return requested;
}

std::vector<double> construct_bounds(const Triangulation& start, int pole,
                                     const Options& options, std::size_t& flip_count) {
    Triangulation star = start;
    star.record_transitions = false;
    star.transitions.clear();
    std::vector<double> decoration(star.positions.size(),
                                   std::numeric_limits<double>::infinity());
    decoration[pole] = 0.0;
    flip_count = star.make_delaunay(decoration, pole, 0.0,
                                    options.maximum_flips_per_evaluation);
    flip_count += star.adjust_punctured_faces(
        decoration, std::max(1e-10, options.delaunay_tolerance));
    if (std::getenv("REYA_RIVIN_TRACE")) {
        int pole_degree = 0;
        for (const auto& edge : star.edges) {
            const int h = edge.halfedge;
            if (star.halfedges[h].origin == pole || star.destination(h) == pole)
                ++pole_degree;
        }
        std::cerr << "partial star pole degree " << pole_degree << " of "
                  << star.positions.size() - 1 << '\n';
    }
    std::vector<double> bounds(star.positions.size(), -std::numeric_limits<double>::infinity());
    for (int v = 0; v < static_cast<int>(star.positions.size()); ++v) {
        if (v == pole) continue;
        double smallest = std::numeric_limits<double>::infinity();
        double largest = -std::numeric_limits<double>::infinity();
        int connecting_edges = 0;
        for (const auto& edge : star.edges) {
            const int h = edge.halfedge;
            const int a = star.halfedges[h].origin;
            const int b = star.destination(h);
            if ((a == v && b == pole) || (a == pole && b == v)) {
                smallest = std::min(smallest, edge.log_lambda);
                largest = std::max(largest, edge.log_lambda);
                ++connecting_edges;
            }
        }
        if (connecting_edges == 0 || !std::isfinite(smallest))
            throw std::runtime_error(
                "adjusted partial Delaunay star lacks a pole-vertex edge");
        if (largest - smallest > 1e-7 && std::getenv("REYA_RIVIN_TRACE"))
            std::cerr << "parallel adjusted-star arcs at vertex " << v
                      << " have log-length range [" << smallest << ','
                      << largest << "]; enforcing their conjunction\n";
        // The peacock triangulation supplies the signed horocycle distance
        // delta(v,pole)=2 log(ell_v,pole).  Our optimization variable is the
        // Euclidean logarithmic scale in
        //     ell_ij(u)=exp((u_i+u_j)/2) ell_ij.
        // Hence each pole--v arc supplies u_v >= -2 log(ell).  Parallel arcs
        // represent distinct isotopy classes and need not have equal lambda
        // lengths once collapsed self-edge flips are correctly forbidden.
        // Their conjunction is the strongest bound, obtained from the
        // smallest log length.  This is also the
        // convention used in Gillespie--Springborn--Crane, Section 7.3 and
        // their reference implementation (lb[v] = -distance[v]).
        bounds[v] = -2.0 * smallest;
        if (std::getenv("REYA_RIVIN_TRACE") && star.positions.size() <= 32)
            std::cerr << "bound " << v << " to pole " << pole << " = "
                      << bounds[v] << " from " << connecting_edges << " edge(s)\n";
    }
    return bounds;
}

struct Differential {
    Eigen::VectorXd gradient;
    Eigen::SparseMatrix<double> hessian;
    double maximum_residual = 0.0;
    double squared_residual = 0.0;
    int active_bounds = 0;
};

double log_difference_exp(double larger, double smaller) {
    if (!(larger > smaller)) {
        // Input scan triangles can land on the inequality boundary by a few
        // ulps after normalization.  The former clamped cosine law treated
        // this as the limiting zero (or pi) angle.  Preserve that limit for
        // Newton initialization; the final local-chart constructor still
        // rejects a collapsed face explicitly.
        if (smaller - larger <= 64.0 * std::numeric_limits<double>::epsilon() *
                                      std::max(1.0, std::abs(smaller)))
            return -std::numeric_limits<double>::infinity();
        throw std::runtime_error("triangle left the open metric domain");
    }
    return larger + std::log(-std::expm1(smaller - larger));
}

struct StableTriangleAngle {
    double angle = 0.0;
    double sine = 0.0;
    double cosine = 1.0;
};

StableTriangleAngle triangle_angle_from_logs(
    double log_opposite, double log_side1, double log_side2) {
    // Half-angle formulas avoid the catastrophic subtraction in
    // (b^2+c^2-a^2)/(2bc).  Every sum and difference is evaluated in the log
    // domain, so this remains consistent from Newton's curvature all the way
    // through a skinny face's developed local chart.
    const double log_opposite_plus_side1 =
        log_add_exp(log_opposite, log_side1);
    const double log_opposite_plus_side2 =
        log_add_exp(log_opposite, log_side2);
    const double log_side_sum = log_add_exp(log_side1, log_side2);
    const double log_perimeter = log_add_exp(log_opposite_plus_side1, log_side2);
    const double log_four_side_product =
        std::log(4.0) + log_side1 + log_side2;
    const double log_sine_half = 0.5 * (
        log_difference_exp(log_opposite_plus_side1, log_side2) +
        log_difference_exp(log_opposite_plus_side2, log_side1) -
        log_four_side_product);
    const double log_cosine_half = 0.5 * (
        log_perimeter + log_difference_exp(log_side_sum, log_opposite) -
        log_four_side_product);
    const double gauge = std::max(log_sine_half, log_cosine_half);
    double sine_half = std::exp(log_sine_half - gauge);
    double cosine_half = std::exp(log_cosine_half - gauge);
    const double normalization = std::hypot(sine_half, cosine_half);
    sine_half /= normalization;
    cosine_half /= normalization;
    return {2.0 * std::atan2(sine_half, cosine_half),
            2.0 * sine_half * cosine_half,
            cosine_half * cosine_half - sine_half * sine_half};
}

double triangle_angle(double opposite, double side1, double side2) {
    // The preprocessing Euclidean Delaunay pass operates on input scans,
    // which may contain triangles at a one-ulp inequality boundary.  Its
    // diagnostic angle remains tolerant.  The Rivin differential and final
    // development below use triangle_angle_from_logs and the open domain.
    const double cosine = std::clamp(
        (side1 * side1 + side2 * side2 - opposite * opposite) /
            (2.0 * side1 * side2),
        -1.0, 1.0);
    return std::acos(cosine);
}

Differential differential(const Triangulation& tri, const std::vector<double>& u,
                          const std::vector<double>& lower, int pole,
                          double active_tolerance) {
    const int n = static_cast<int>(tri.positions.size());
    Eigen::VectorXd angle = Eigen::VectorXd::Zero(n);
    std::vector<int> degree_faces(n, 0), degree_edges(n, 0);
    std::vector<double> cotangent_sum(tri.edges.size(), 0.0);
    for (int fi = 0; fi < static_cast<int>(tri.faces.size()); ++fi) {
        if (!tri.face_finite(fi, pole)) continue;
        const int h0 = tri.faces[fi].halfedge;
        const int h1 = tri.halfedges[h0].next;
        const int h2 = tri.halfedges[h1].next;
        const std::array<int, 3> hs = {h0, h1, h2};
        std::array<double, 3> log_lengths{};
        for (int j = 0; j < 3; ++j)
            log_lengths[j] =
                tri.current_log_length(tri.halfedges[hs[j]].edge, u, pole);
        for (int j = 0; j < 3; ++j) {
            const int vertex = tri.halfedges[hs[j]].origin;
            const auto theta = triangle_angle_from_logs(
                log_lengths[(j + 1) % 3], log_lengths[j],
                log_lengths[(j + 2) % 3]);
            angle[vertex] += theta.angle;
            ++degree_faces[vertex];
            if (theta.sine > 0.0) {
                const double cotangent = theta.cosine / theta.sine;
                if (!std::isfinite(cotangent))
                    throw std::runtime_error("non-finite stable cotangent");
                cotangent_sum[tri.halfedges[hs[(j + 1) % 3]].edge] +=
                    cotangent;
            }
        }
    }
    for (int e = 0; e < static_cast<int>(tri.edges.size()); ++e) {
        if (!tri.edge_finite(e, pole)) continue;
        const int h = tri.edges[e].halfedge;
        ++degree_edges[tri.halfedges[h].origin];
        ++degree_edges[tri.destination(h)];
    }
    std::vector<int> variable(n, -1), vertex;
    for (int v = 0; v < n; ++v)
        if (v != pole) { variable[v] = static_cast<int>(vertex.size()); vertex.push_back(v); }
    Differential result;
    result.gradient.resize(vertex.size());
    for (int i = 0; i < static_cast<int>(vertex.size()); ++i) {
        const int v = vertex[i];
        result.gradient[i] = -angle[v] + pi * (degree_faces[v] - degree_edges[v] + 2);
    }
    std::vector<Eigen::Triplet<double>> triplets;
    for (int e = 0; e < static_cast<int>(tri.edges.size()); ++e) {
        if (!tri.edge_finite(e, pole)) continue;
        const int h = tri.edges[e].halfedge;
        const int a = variable[tri.halfedges[h].origin];
        const int b = variable[tri.destination(h)];
        // For the edge convention l_ij(u)=exp((u_i+u_j)/2)l_ij,
        // differentiating the angle-defect gradient gives one half of the
        // opposite-cotangent sum.  A finite-difference check used to expose a
        // factor-of-two error here; that error doubled every Newton step.
        double w = 0.5 * cotangent_sum[e];
        if (w < 0.0 && w > -1e-12) w = 0.0;
        triplets.emplace_back(a, a, w); triplets.emplace_back(b, b, w);
        triplets.emplace_back(a, b, -w); triplets.emplace_back(b, a, -w);
    }
    result.hessian.resize(vertex.size(), vertex.size());
    result.hessian.setFromTriplets(triplets.begin(), triplets.end());
    double maximum = 0.0;
    for (int i = 0; i < static_cast<int>(vertex.size()); ++i) {
        const int v = vertex[i];
        const bool active = u[v] <= lower[v] + active_tolerance && result.gradient[i] > 0.0;
        if (active) ++result.active_bounds;
        const double residual = active ? 0.0 : result.gradient[i];
        maximum = std::max(maximum, std::abs(residual));
        result.squared_residual += residual * residual;
    }
    result.maximum_residual = maximum;
    return result;
}

struct PlanarReconstruction {
    std::vector<Vec2> plane;
    std::vector<Vec3> sphere;
    // Vertex factors for the final piecewise-projective sphere map.  These
    // are solved from authoritative high-precision log chords before the
    // sphere rays are rounded to binary64; crowded vertices can have exactly
    // coincident serialized rays even though their projective factors remain
    // distinct and finite.
    std::vector<double> projective_scale;
    std::vector<int> worst_cycle_vertices;
    double maximum_elementary_holonomy = 0.0;
    double maximum_global_holonomy = 0.0;
    std::string gate_kind;
    int gate_face_a = -1;
    int gate_face_b = -1;
    int gate_vertex = -1;
    bool conditioning_region_valid = false;
    int conditioning_region_components = 0;
    int conditioning_barrier_edges = 0;
    int worst_cycle_faces = 0;
    int precise_non_tree_gates_checked = 0;
    int precise_repeated_occurrences_checked = 0;
    int precise_elementary_rings_checked = 0;
    double precise_minimum_signed_planar_area = 0.0;
    int precise_reversed_planar_faces = 0;
    int precise_collapsed_planar_faces = 0;
    bool precise_orientation_valid = false;
    bool projective_ray_conditioning_certified = false;
    bool projective_ray_conditioning_applied = false;
    int projective_ray_lobe_a = -1;
    int projective_ray_lobe_b = -1;
    int projective_ray_phase_vertex = -1;
    int projective_ray_bias_exponent = 0;
    int projective_ray_interior_blend_exponent = -1;
    int projective_ray_candidates_tested = 0;
    double projective_ray_conditioning_seconds = 0.0;
    Vec3 projective_ray_center{};
    std::array<Vec3, 3> projective_ray_rotation{
        Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};
    double minimum_projective_edge_ulp_separation = 0.0;
    double minimum_projective_face_sine = 0.0;
    double minimum_projective_radial_margin = 0.0;
    double maximum_projective_scale_disagreement = 0.0;
    double maximum_projective_edge_log_relation_residual = 0.0;
    double projective_rotation_orthogonality_residual = 0.0;
    double projective_rotation_determinant = 1.0;
    double maximum_projective_scale_cast_error = 0.0;
};

// The production atlas uses normalized binary64 local charts.  Precision is
// escalated only for the few ill-conditioned rings selected by the strict
// global seam certificate; running software quadruple-precision
// transcendental functions over every face is prohibitively slow on ordinary
// scan meshes.
using DevelopmentScalar = double;

struct DevelopmentComplex {
    DevelopmentScalar real = 0;
    DevelopmentScalar imaginary = 0;
};

DevelopmentComplex operator+(DevelopmentComplex a, DevelopmentComplex b) {
    return {a.real + b.real, a.imaginary + b.imaginary};
}

DevelopmentComplex operator-(DevelopmentComplex a, DevelopmentComplex b) {
    return {a.real - b.real, a.imaginary - b.imaginary};
}

DevelopmentComplex operator*(DevelopmentComplex a, DevelopmentComplex b) {
    return {a.real * b.real - a.imaginary * b.imaginary,
            a.real * b.imaginary + a.imaginary * b.real};
}

DevelopmentComplex operator*(DevelopmentComplex a, DevelopmentScalar b) {
    return {a.real * b, a.imaginary * b};
}

DevelopmentComplex operator/(DevelopmentComplex a, DevelopmentScalar b) {
    return {a.real / b, a.imaginary / b};
}

DevelopmentScalar development_norm_squared(DevelopmentComplex value) {
    return value.real * value.real + value.imaginary * value.imaginary;
}

DevelopmentScalar development_norm(DevelopmentComplex value) {
    return sqrt(development_norm_squared(value));
}

DevelopmentComplex operator/(DevelopmentComplex a, DevelopmentComplex b) {
    const DevelopmentScalar denominator = development_norm_squared(b);
    if (!(denominator > 0)) throw std::runtime_error("singular development similarity");
    return {(a.real * b.real + a.imaginary * b.imaginary) / denominator,
            (a.imaginary * b.real - a.real * b.imaginary) / denominator};
}

// Error-free transforms for the accumulated atlas.  A Twofold stores the
// unevaluated sum hi+lo.  TwoSum and an FMA-based TwoProd retain roughly 106
// significant bits for additions and products while every triangle chart and
// every transcendental operation remains ordinary binary64.  This is the
// inexpensive precision we need on long dual-tree paths.
struct Twofold {
    double hi = 0.0;
    double lo = 0.0;
    Twofold() = default;
    Twofold(double value) : hi(value) {}
    Twofold(double high, double low) : hi(high), lo(low) {}
};

Twofold normalized_twofold(double hi, double lo) {
    const double sum = hi + lo;
    return {sum, lo - (sum - hi)};
}

Twofold operator+(Twofold a, Twofold b) {
    const double sum = a.hi + b.hi;
    const double virtual_b = sum - a.hi;
    const double error = (a.hi - (sum - virtual_b)) +
                         (b.hi - virtual_b) + a.lo + b.lo;
    return normalized_twofold(sum, error);
}

Twofold operator-(Twofold a) { return {-a.hi, -a.lo}; }
Twofold operator-(Twofold a, Twofold b) { return a + (-b); }

Twofold operator*(Twofold a, Twofold b) {
    const double product = a.hi * b.hi;
    const double error = std::fma(a.hi, b.hi, -product) +
                         a.hi * b.lo + a.lo * b.hi + a.lo * b.lo;
    return normalized_twofold(product, error);
}

double twofold_value(Twofold value) { return value.hi + value.lo; }

Twofold operator/(Twofold a, Twofold b) {
    if (!(std::abs(b.hi) > 0.0))
        throw std::runtime_error("singular twofold division");
    const double first = a.hi / b.hi;
    const Twofold remainder = a - b * Twofold(first);
    const double second = twofold_value(remainder) / twofold_value(b);
    const Twofold refined = Twofold(first) + Twofold(second);
    const Twofold final_remainder = a - b * refined;
    return refined + Twofold(twofold_value(final_remainder) / twofold_value(b));
}

Twofold operator*(Twofold a, double b) { return a * Twofold(b); }
Twofold operator/(Twofold a, double b) { return a / Twofold(b); }
Twofold& operator/=(Twofold& a, double b) {
    a = a / b;
    return a;
}

struct AccurateComplex {
    Twofold real{};
    Twofold imaginary{};
    AccurateComplex() = default;
    AccurateComplex(double real_value, double imaginary_value)
        : real(real_value), imaginary(imaginary_value) {}
    AccurateComplex(DevelopmentComplex value)
        : real(value.real), imaginary(value.imaginary) {}
};

AccurateComplex operator+(AccurateComplex a, AccurateComplex b) {
    AccurateComplex result;
    result.real = a.real + b.real;
    result.imaginary = a.imaginary + b.imaginary;
    return result;
}

AccurateComplex operator-(AccurateComplex a, AccurateComplex b) {
    AccurateComplex result;
    result.real = a.real - b.real;
    result.imaginary = a.imaginary - b.imaginary;
    return result;
}

AccurateComplex operator*(AccurateComplex a, AccurateComplex b) {
    AccurateComplex result;
    result.real = a.real * b.real - a.imaginary * b.imaginary;
    result.imaginary = a.real * b.imaginary + a.imaginary * b.real;
    return result;
}

AccurateComplex operator*(AccurateComplex a, DevelopmentComplex b) {
    return a * AccurateComplex(b);
}

AccurateComplex operator*(AccurateComplex a, Twofold b) {
    AccurateComplex result;
    result.real = a.real * b;
    result.imaginary = a.imaginary * b;
    return result;
}

AccurateComplex operator/(AccurateComplex a, Twofold b) {
    AccurateComplex result;
    result.real = a.real / b;
    result.imaginary = a.imaginary / b;
    return result;
}

AccurateComplex operator/(AccurateComplex a, AccurateComplex b) {
    const Twofold denominator = b.real * b.real + b.imaginary * b.imaginary;
    AccurateComplex result;
    result.real = (a.real * b.real + a.imaginary * b.imaginary) / denominator;
    result.imaginary = (a.imaginary * b.real - a.real * b.imaginary) / denominator;
    return result;
}

double accurate_norm(AccurateComplex value) {
    return std::hypot(twofold_value(value.real), twofold_value(value.imaginary));
}

Twofold twofold_sqrt(Twofold value) {
    const double first = std::sqrt(twofold_value(value));
    if (!(first > 0.0)) return Twofold(first);
    return Twofold(first) + (value - Twofold(first) * Twofold(first)) /
                                Twofold(2.0 * first);
}

Twofold twofold_exp(Twofold value) {
    const double high_exp = std::exp(value.hi);
    // lo is a roundoff-sized correction after every compensated scale update.
    // exp(lo)=1+lo+O(lo^2); the omitted term is below binary106 precision.
    return Twofold(high_exp) * (Twofold(1.0) + value.lo);
}

AccurateComplex twofold_triangle_rotation(
    Twofold opposite, Twofold first_incident, Twofold second_incident) {
    const Twofold perimeter = opposite + first_incident + second_incident;
    const Twofold first_gap = -opposite + first_incident + second_incident;
    const Twofold second_gap = opposite - first_incident + second_incident;
    const Twofold third_gap = opposite + first_incident - second_incident;
    if (!(twofold_value(first_gap) > 0.0) ||
        !(twofold_value(second_gap) > 0.0) ||
        !(twofold_value(third_gap) > 0.0))
        throw std::runtime_error("compensated triangle left the open metric domain");
    const Twofold four_area = twofold_sqrt(
        perimeter * first_gap * second_gap * third_gap);
    const Twofold denominator =
        Twofold(2.0) * first_incident * second_incident;
    AccurateComplex result;
    result.real = (first_incident * first_incident +
                   second_incident * second_incident - opposite * opposite) /
                  denominator;
    result.imaginary = four_area / denominator;
    const Twofold length = twofold_sqrt(
        result.real * result.real + result.imaginary * result.imaginary);
    result.real = result.real / length;
    result.imaginary = result.imaginary / length;
    return result;
}

struct HomogeneousSimilarity {
    AccurateComplex linear{1, 0};
    AccurateComplex translation{0, 0};
    Twofold weight{1};
};

void normalize_similarity(HomogeneousSimilarity& similarity) {
    double scale = accurate_norm(similarity.linear);
    scale = std::max(scale, accurate_norm(similarity.translation));
    scale = std::max(scale, std::abs(twofold_value(similarity.weight)));
    if (!(scale > 0) || !std::isfinite(scale))
        throw std::runtime_error("non-finite homogeneous development similarity");
    similarity.linear = similarity.linear / scale;
    similarity.translation = similarity.translation / scale;
    similarity.weight /= scale;
}

struct HomogeneousDevelopmentPoint {
    Twofold x{};
    Twofold y{};
    Twofold weight{1};
};

DevelopmentScalar development_log_add_exp(
    DevelopmentScalar first, DevelopmentScalar second) {
    if (first < second) std::swap(first, second);
    return first + log1p(exp(second - first));
}

DevelopmentScalar development_log_difference_exp(
    DevelopmentScalar larger, DevelopmentScalar smaller) {
    if (!(larger > smaller))
        throw std::runtime_error("polished triangle left the open metric domain");
    return larger + log(-expm1(smaller - larger));
}

struct DevelopmentTriangleAngle {
    DevelopmentScalar angle = 0;
    DevelopmentScalar sine = 0;
    DevelopmentScalar cosine = 1;
};

DevelopmentTriangleAngle development_triangle_angle_from_logs(
    DevelopmentScalar log_opposite, DevelopmentScalar log_side1,
    DevelopmentScalar log_side2) {
    const DevelopmentScalar opposite_plus_side1 =
        development_log_add_exp(log_opposite, log_side1);
    const DevelopmentScalar opposite_plus_side2 =
        development_log_add_exp(log_opposite, log_side2);
    const DevelopmentScalar side_sum =
        development_log_add_exp(log_side1, log_side2);
    const DevelopmentScalar perimeter =
        development_log_add_exp(opposite_plus_side1, log_side2);
    const DevelopmentScalar log_four_side_product =
        log(DevelopmentScalar(4)) + log_side1 + log_side2;
    const DevelopmentScalar log_sine_half = (
        development_log_difference_exp(opposite_plus_side1, log_side2) +
        development_log_difference_exp(opposite_plus_side2, log_side1) -
        log_four_side_product) / 2;
    const DevelopmentScalar log_cosine_half = (
        perimeter + development_log_difference_exp(side_sum, log_opposite) -
        log_four_side_product) / 2;
    const DevelopmentScalar gauge = std::max(log_sine_half, log_cosine_half);
    DevelopmentScalar sine_half = exp(log_sine_half - gauge);
    DevelopmentScalar cosine_half = exp(log_cosine_half - gauge);
    const DevelopmentScalar normalization =
        sqrt(sine_half * sine_half + cosine_half * cosine_half);
    sine_half /= normalization;
    cosine_half /= normalization;
    return {2 * atan2(sine_half, cosine_half),
            2 * sine_half * cosine_half,
            cosine_half * cosine_half - sine_half * sine_half};
}

Twofold polished_log_length(
    const Triangulation& tri, int edge,
    const std::vector<Twofold>& scale, int pole) {
    const int halfedge = tri.edges[edge].halfedge;
    const int first = tri.halfedges[halfedge].origin;
    const int second = tri.destination(halfedge);
    if (first == pole || second == pole)
        return Twofold(std::numeric_limits<double>::infinity());
    return Twofold(tri.edges[edge].log_lambda) +
           (scale[first] + scale[second]) / 2;
}

struct PolishedMetric {
    std::vector<Twofold> scale;
    double pre_residual = 0.0;
    double post_residual = 0.0;
    int iterations = 0;
};

PolishedMetric polish_metric(
    const Triangulation& tri, const std::vector<double>& coarse_scale,
    const std::vector<double>& lower, int pole, const Options& options) {
    const int n = static_cast<int>(tri.positions.size());
    const Differential coarse = differential(
        tri, coarse_scale, lower, pole, options.active_bound_tolerance);
    std::vector<unsigned char> active(n, 0);
    std::vector<int> free_vertex;
    int coarse_index = 0;
    for (int vertex = 0; vertex < n; ++vertex) {
        if (vertex == pole) continue;
        active[vertex] = coarse_scale[vertex] <=
                             lower[vertex] + options.active_bound_tolerance &&
                         coarse.gradient[coarse_index] > 0.0;
        if (!active[vertex]) free_vertex.push_back(vertex);
        ++coarse_index;
    }
    std::vector<double> scale = coarse_scale;
    for (int vertex = 0; vertex < n; ++vertex) {
        if (vertex != pole && active[vertex]) scale[vertex] = lower[vertex];
    }
    std::vector<int> all_variable(n, -1), free_index(n, -1);
    int all_count = 0;
    for (int vertex = 0; vertex < n; ++vertex)
        if (vertex != pole) all_variable[vertex] = all_count++;
    for (int index = 0; index < static_cast<int>(free_vertex.size()); ++index)
        free_index[free_vertex[index]] = index;
    std::vector<Eigen::Triplet<double>> entries;
    for (int outer = 0; outer < coarse.hessian.outerSize(); ++outer) {
        for (Eigen::SparseMatrix<double>::InnerIterator item(coarse.hessian, outer);
             item; ++item) {
            const int row_vertex = item.row() < pole ? item.row() : item.row() + 1;
            const int column_vertex = item.col() < pole ? item.col() : item.col() + 1;
            const int row = free_index[row_vertex];
            const int column = free_index[column_vertex];
            if (row >= 0 && column >= 0)
                entries.emplace_back(row, column, item.value());
        }
    }
    Eigen::SparseMatrix<double> fixed_hessian(free_vertex.size(), free_vertex.size());
    fixed_hessian.setFromTriplets(entries.begin(), entries.end());
    for (int index = 0; index < fixed_hessian.rows(); ++index)
        fixed_hessian.coeffRef(index, index) += 1e-18;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
    solver.compute(fixed_hessian);
    if (solver.info() != Eigen::Success)
        throw std::runtime_error("fixed-cell Rivin polishing factorization failed");

    const auto fixed_residual = [&](const Differential& value) {
        double maximum = 0.0;
        for (int vertex : free_vertex)
            maximum = std::max(maximum,
                               std::abs(value.gradient[all_variable[vertex]]));
        return maximum;
    };
    Differential current = differential(
        tri, scale, lower, pole, options.active_bound_tolerance);
    PolishedMetric result;
    result.pre_residual = fixed_residual(coarse);
    double current_residual = result.pre_residual;
    for (int iteration = 0; iteration < 8 && current_residual > 5e-14;
         ++iteration) {
        Eigen::VectorXd rhs(free_vertex.size());
        for (int index = 0; index < static_cast<int>(free_vertex.size()); ++index)
            rhs[index] = -current.gradient[all_variable[free_vertex[index]]];
        const Eigen::VectorXd correction = solver.solve(rhs);
        if (solver.info() != Eigen::Success || !correction.allFinite())
            throw std::runtime_error("fixed-cell Rivin polishing solve failed");
        bool accepted = false;
        for (int line = 0; line < 12; ++line) {
            const double alpha = std::ldexp(1.0, -line);
            auto trial_scale = scale;
            bool bounds_valid = true;
            for (int index = 0; index < static_cast<int>(free_vertex.size()); ++index) {
                const int vertex = free_vertex[index];
                trial_scale[vertex] += alpha * correction[index];
                bounds_valid = bounds_valid && trial_scale[vertex] >= lower[vertex];
            }
            if (!bounds_valid) continue;
            try {
                Differential trial = differential(
                    tri, trial_scale, lower, pole,
                    options.active_bound_tolerance);
                const double trial_residual = fixed_residual(trial);
                if (trial_residual < current_residual) {
                    scale = std::move(trial_scale);
                    current = std::move(trial);
                    current_residual = trial_residual;
                    accepted = true;
                    break;
                }
            } catch (const std::runtime_error&) {
            }
        }
        if (!accepted) break;
        result.iterations = iteration + 1;
    }
    result.post_residual = current_residual;
    result.scale.resize(n);
    for (int vertex = 0; vertex < n; ++vertex)
        result.scale[vertex] = Twofold(scale[vertex]);
    return result;
}

PlanarReconstruction develop_planar_to_sphere(
    const Triangulation& tri, const std::vector<Twofold>& u,
    int pole, double& maximum_edge_error) {
    struct LocalFaceChart {
        bool finite = false;
        std::array<AccurateComplex, 3> corner{};
        std::array<int, 3> halfedge{-1, -1, -1};
    };

    const int n = static_cast<int>(tri.positions.size());
    std::vector<LocalFaceChart> local(tri.faces.size());
    int seed = -1;
    double best_seed_quality = -1.0;
    double minimum_log_length = std::numeric_limits<double>::infinity();
    double maximum_log_length = -std::numeric_limits<double>::infinity();

    // Each triangle gets its own dimensionless Euclidean chart.  Subtracting
    // the largest log length before exponentiation is a local similarity
    // gauge: it preserves the triangle exactly while avoiding both overflow
    // and the loss of a tiny edge beside a huge global chart coordinate.
    for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
        if (!tri.face_finite(face, pole)) continue;
        auto& chart = local[face];
        chart.finite = true;
        chart.halfedge[0] = tri.faces[face].halfedge;
        chart.halfedge[1] = tri.halfedges[chart.halfedge[0]].next;
        chart.halfedge[2] = tri.halfedges[chart.halfedge[1]].next;
        std::array<Twofold, 3> log_length{};
        for (int edge = 0; edge < 3; ++edge) {
            log_length[edge] = polished_log_length(
                tri, tri.halfedges[chart.halfedge[edge]].edge, u, pole);
            const double diagnostic_log = twofold_value(log_length[edge]);
            minimum_log_length = std::min(minimum_log_length, diagnostic_log);
            maximum_log_length = std::max(maximum_log_length, diagnostic_log);
        }
        const int gauge_index = static_cast<int>(std::max_element(
            log_length.begin(), log_length.end(),
            [](Twofold first, Twofold second) {
                return twofold_value(first) < twofold_value(second);
            }) - log_length.begin());
        const Twofold gauge = log_length[gauge_index];
        const Twofold l01 = twofold_exp(log_length[0] - gauge);
        const Twofold l12 = twofold_exp(log_length[1] - gauge);
        const Twofold l20 = twofold_exp(log_length[2] - gauge);
        if (!(twofold_value(l01) > 0) || !(twofold_value(l12) > 0) ||
            !(twofold_value(l20) > 0))
            throw std::runtime_error("non-positive local development length");
        const AccurateComplex angle_at_origin =
            twofold_triangle_rotation(l12, l01, l20);
        const Twofold x = l20 * angle_at_origin.real;
        const Twofold y = l20 * angle_at_origin.imaginary;
        if (!(twofold_value(y) > 0))
            throw std::runtime_error("collapsed stable local development triangle");
        chart.corner[0] = AccurateComplex{0, 0};
        chart.corner[1].real = l01;
        chart.corner[1].imaginary = Twofold(0);
        chart.corner[2].real = x;
        chart.corner[2].imaginary = y;
        const Twofold twice_area = l01 * y;
        const Twofold denominator =
            l01 * l01 + l12 * l12 + l20 * l20;
        const double quality = twofold_value(
            Twofold(2.0 * std::sqrt(3.0)) * twice_area / denominator);
        if (quality > best_seed_quality) {
            best_seed_quality = quality;
            seed = face;
        }
    }
    if (seed < 0) throw std::runtime_error("finite subcomplex has no triangle");

    const auto corner_index = [&](int face, int halfedge) {
        for (int corner = 0; corner < 3; ++corner)
            if (local[face].halfedge[corner] == halfedge) return corner;
        throw std::runtime_error("development transition lost its face halfedge");
    };
    const auto transition_to_current = [&](int current_face, int shared_halfedge) {
        const int adjacent_halfedge = tri.halfedges[shared_halfedge].twin;
        const int adjacent_face = tri.halfedges[adjacent_halfedge].face;
        const int current_corner = corner_index(current_face, shared_halfedge);
        const int adjacent_corner = corner_index(adjacent_face, adjacent_halfedge);
        const AccurateComplex current_origin =
            local[current_face].corner[current_corner];
        const AccurateComplex current_destination =
            local[current_face].corner[(current_corner + 1) % 3];
        // The twin is oppositely oriented: its origin is current_destination,
        // and its destination is current_origin.
        const AccurateComplex adjacent_origin =
            local[adjacent_face].corner[adjacent_corner];
        const AccurateComplex adjacent_destination =
            local[adjacent_face].corner[(adjacent_corner + 1) % 3];
        const AccurateComplex linear =
            (current_origin - current_destination) /
            (adjacent_destination - adjacent_origin);
        const AccurateComplex translation =
            current_destination - linear * adjacent_origin;
        return std::pair{linear, translation};
    };

    std::vector<HomogeneousSimilarity> similarity(tri.faces.size());
    std::vector<unsigned char> developed_face(tri.faces.size(), 0);
    std::vector<int> parent_face(tri.faces.size(), -1);
    std::vector<int> parent_edge(tri.faces.size(), -1);
    std::vector<int> dual_depth(tri.faces.size(), -1);
    std::deque<int> frontier{seed};
    developed_face[seed] = 1;
    dual_depth[seed] = 0;
    double maximum_holonomy = 0.0;
    int worst_face = -1, worst_adjacent = -1;
    std::string gate_kind;
    int gate_face_a = -1, gate_face_b = -1, gate_vertex = -1;
    double maximum_fundamental_holonomy = 0.0;
    int worst_cycle_face = -1, worst_cycle_adjacent = -1;
    int worst_cycle_closing_edge = -1;
    int finite_faces = 0;
    for (const auto& chart : local) if (chart.finite) ++finite_faces;

    while (!frontier.empty()) {
        const int face = frontier.front();
        frontier.pop_front();
        for (int side = 0; side < 3; ++side) {
            const int shared = local[face].halfedge[side];
            const int adjacent = tri.halfedges[tri.halfedges[shared].twin].face;
            if (!local[adjacent].finite) continue;
            const auto [exact_linear, exact_translation] =
                transition_to_current(face, shared);
            if (!developed_face[adjacent]) {
                similarity[adjacent].linear =
                    similarity[face].linear * exact_linear;
                similarity[adjacent].translation =
                    similarity[face].linear * exact_translation +
                    similarity[face].translation;
                similarity[adjacent].weight = similarity[face].weight;
                normalize_similarity(similarity[adjacent]);
                parent_face[adjacent] = face;
                parent_edge[adjacent] = tri.halfedges[shared].edge;
                dual_depth[adjacent] = dual_depth[face] + 1;
                developed_face[adjacent] = 1;
                frontier.push_back(adjacent);
                continue;
            }

            // Compare the propagated transition with the exact shared-edge
            // transition in the receiving face's dimensionless local chart.
            // This is the scale-invariant cycle-holonomy receipt.  Unlike a
            // global |p_i-p_j| subtraction it remains meaningful when the
            // stereographic chart spans fourteen or more decades.
            const Twofold weight_ratio =
                similarity[face].weight / similarity[adjacent].weight;
            const AccurateComplex propagated_linear =
                (similarity[adjacent].linear * weight_ratio) /
                similarity[face].linear;
            const AccurateComplex propagated_translation =
                (similarity[adjacent].translation * weight_ratio -
                 similarity[face].translation) /
                similarity[face].linear;
            const double linear_error =
                accurate_norm(propagated_linear - exact_linear) /
                std::max(1.0, accurate_norm(exact_linear));
            const double translation_error =
                accurate_norm(propagated_translation - exact_translation);
            const double error =
                std::max(linear_error, translation_error);
            const bool tree_edge = parent_face[adjacent] == face ||
                                   parent_face[face] == adjacent;
            if (error > maximum_holonomy) {
                maximum_holonomy = error;
                worst_face = face;
                worst_adjacent = adjacent;
                if (!tree_edge) {
                    gate_kind = "non_tree_transition";
                    gate_face_a = face;
                    gate_face_b = adjacent;
                    gate_vertex = -1;
                }
            }
            if (!tree_edge && face < adjacent &&
                error > maximum_fundamental_holonomy) {
                maximum_fundamental_holonomy = error;
                worst_cycle_face = face;
                worst_cycle_adjacent = adjacent;
                worst_cycle_closing_edge = tri.halfedges[shared].edge;
            }
        }
    }
    for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face)
        if (local[face].finite && !developed_face[face])
            throw std::runtime_error("finite-face dual graph is disconnected");

    // Recover the primal-edge barrier crossed by the worst fundamental dual
    // cycle: the non-tree closing edge plus both parent paths to their least
    // common ancestor.  Removing that barrier separates the finite disk into
    // the two regions whose curvature moments generate this holonomy.  We
    // retain the smaller region as the deterministic local-polish candidate.
    std::unordered_set<int> worst_cycle_barrier;
    if (worst_cycle_face >= 0 && worst_cycle_adjacent >= 0) {
        worst_cycle_barrier.insert(worst_cycle_closing_edge);
        int first = worst_cycle_face, second = worst_cycle_adjacent;
        while (dual_depth[first] > dual_depth[second]) {
            worst_cycle_barrier.insert(parent_edge[first]);
            first = parent_face[first];
        }
        while (dual_depth[second] > dual_depth[first]) {
            worst_cycle_barrier.insert(parent_edge[second]);
            second = parent_face[second];
        }
        while (first != second) {
            worst_cycle_barrier.insert(parent_edge[first]);
            worst_cycle_barrier.insert(parent_edge[second]);
            first = parent_face[first];
            second = parent_face[second];
        }
    }

    struct PrimalRegion {
        std::vector<int> vertex;
        int components = 0;
        bool valid = false;
    };
    const auto certified_primal_region = [&] (
        const std::unordered_set<int>& barrier, int closing_edge,
        int spoke_vertex, std::array<int, 2> spoke_faces) {
        PrimalRegion result;
        if (barrier.empty()) return result;
        for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
            if (!local[face].finite) continue;
            int crossings = 0;
            for (int side = 0; side < 3; ++side)
                crossings += barrier.contains(
                    tri.halfedges[local[face].halfedge[side]].edge);
            if (crossings != 0 && crossings != 2) return result;
        }
        std::vector<std::vector<std::pair<int, int>>> adjacency(n);
        for (int edge = 0; edge < static_cast<int>(tri.edges.size()); ++edge) {
            if (!tri.edge_finite(edge, pole)) continue;
            const int halfedge = tri.edges[edge].halfedge;
            const int first = tri.halfedges[halfedge].origin;
            const int second = tri.destination(halfedge);
            if (first == second) return result;
            const int parity = barrier.contains(edge) ? 1 : 0;
            adjacency[first].push_back({second, parity});
            adjacency[second].push_back({first, parity});
        }
        std::vector<int> side(n, -1);
        int graph_components = 0;
        for (int start = 0; start < n; ++start) {
            if (start == pole || side[start] >= 0) continue;
            ++graph_components;
            std::deque<int> queue{start};
            side[start] = 0;
            while (!queue.empty()) {
                const int vertex = queue.front();
                queue.pop_front();
                for (const auto [adjacent, parity] : adjacency[vertex]) {
                    const int expected = side[vertex] ^ parity;
                    if (side[adjacent] >= 0) {
                        if (side[adjacent] != expected) return result;
                        continue;
                    }
                    side[adjacent] = expected;
                    queue.push_back(adjacent);
                }
            }
        }
        if (graph_components != 1) return result;
        std::array<std::vector<int>, 2> members;
        for (int vertex = 0; vertex < n; ++vertex)
            if (vertex != pole && side[vertex] >= 0)
                members[side[vertex]].push_back(vertex);
        result.components = (!members[0].empty() ? 1 : 0) +
                            (!members[1].empty() ? 1 : 0);
        if (result.components != 2) return result;
        if (closing_edge >= 0) {
            if (!barrier.contains(closing_edge)) return result;
            const int halfedge = tri.edges[closing_edge].halfedge;
            const int first = tri.halfedges[halfedge].origin;
            const int second = tri.destination(halfedge);
            if (side[first] < 0 || side[second] < 0 || side[first] == side[second])
                return result;
        }
        for (int face : spoke_faces) {
            if (face < 0) continue;
            std::array<int, 2> opposite{-1, -1};
            int count = 0;
            for (int vertex : tri.face_vertices(face))
                if (vertex != spoke_vertex && count < 2)
                    opposite[count++] = vertex;
            if (count != 2 || side[opposite[0]] < 0 || side[opposite[1]] < 0 ||
                side[opposite[0]] == side[opposite[1]])
                return result;
        }
        std::array<bool, 2> touches_puncture{false, false};
        for (int edge = 0; edge < static_cast<int>(tri.edges.size()); ++edge) {
            if (tri.edge_finite(edge, pole)) continue;
            const int halfedge = tri.edges[edge].halfedge;
            const int first = tri.halfedges[halfedge].origin;
            const int second = tri.destination(halfedge);
            const int finite_vertex = first == pole ? second : first;
            if (finite_vertex != pole && side[finite_vertex] >= 0)
                touches_puncture[side[finite_vertex]] = true;
        }
        int selected_side = -1;
        if (touches_puncture[0] == touches_puncture[1]) return result;
        selected_side = touches_puncture[0] ? 1 : 0;
        result.vertex = std::move(members[selected_side]);
        result.valid = true;
        return result;
    };
    PrimalRegion selected_region = certified_primal_region(
        worst_cycle_barrier, worst_cycle_closing_edge, -1, {-1, -1});
    std::vector<int> worst_cycle_vertices = selected_region.vertex;
    bool conditioning_region_valid = selected_region.valid;
    int conditioning_region_components = selected_region.components;
    int conditioning_barrier_edges = static_cast<int>(worst_cycle_barrier.size());

    // The bounded faces form a disk.  Its elementary dual cycles are exactly
    // the face rings around finite interior vertices, and they generate every
    // closed dual path.  We record their products to localize curvature
    // defects.  The separate global non-tree/repeated-occurrence check below
    // remains mandatory: a small local defect may accumulate into a real
    // seam across a long atlas path.
    double maximum_elementary_holonomy = 0.0;
    int worst_holonomy_vertex = -1;
    std::vector<int> first_outgoing(n, -1);
    for (int halfedge = 0; halfedge < static_cast<int>(tri.halfedges.size()); ++halfedge) {
        const int vertex = tri.halfedges[halfedge].origin;
        if (first_outgoing[vertex] < 0) first_outgoing[vertex] = halfedge;
    }
    for (int vertex = 0; vertex < n; ++vertex) {
        if (vertex == pole || first_outgoing[vertex] < 0) continue;
        const int start = first_outgoing[vertex];
        int outgoing = start;
        bool interior = true;
        do {
            if (!local[tri.halfedges[outgoing].face].finite) interior = false;
            outgoing = tri.halfedges[tri.halfedges[outgoing].prev].twin;
        } while (outgoing != start);
        if (!interior) continue;

        HomogeneousSimilarity cycle;
        outgoing = start;
        do {
            const int face = tri.halfedges[outgoing].face;
            const int shared = tri.halfedges[outgoing].prev;
            const auto [linear, translation] = transition_to_current(face, shared);
            cycle.translation = cycle.linear * translation + cycle.translation;
            cycle.linear = cycle.linear * linear;
            normalize_similarity(cycle);
            outgoing = tri.halfedges[shared].twin;
        } while (outgoing != start);
        const AccurateComplex affine_linear = cycle.linear / cycle.weight;
        const AccurateComplex affine_translation = cycle.translation / cycle.weight;
        const double error = std::max(
            accurate_norm(affine_linear - AccurateComplex{1, 0}),
            accurate_norm(affine_translation));
        if (error > maximum_elementary_holonomy) {
            maximum_elementary_holonomy = error;
            worst_holonomy_vertex = vertex;
        }
    }

    std::vector<HomogeneousDevelopmentPoint> homogeneous(n);
    std::vector<unsigned char> placed(n, 0);
    std::vector<int> placed_face(n, -1);
    for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
        if (!local[face].finite) continue;
        for (int corner = 0; corner < 3; ++corner) {
            const int halfedge = local[face].halfedge[corner];
            const int vertex = tri.halfedges[halfedge].origin;
            const AccurateComplex numerator =
                similarity[face].linear * local[face].corner[corner] +
                similarity[face].translation;
            HomogeneousDevelopmentPoint occurrence{
                numerator.real, numerator.imaginary, similarity[face].weight};
            if (!placed[vertex]) {
                double point_scale = std::abs(twofold_value(occurrence.x));
                point_scale = std::max(
                    point_scale, std::abs(twofold_value(occurrence.y)));
                point_scale = std::max(
                    point_scale, std::abs(twofold_value(occurrence.weight)));
                if (!(point_scale > 0))
                    throw std::runtime_error("zero homogeneous development point");
                occurrence.x /= point_scale;
                occurrence.y /= point_scale;
                occurrence.weight /= point_scale;
                homogeneous[vertex] = occurrence;
                placed[vertex] = 1;
                placed_face[vertex] = face;
                continue;
            }
            AccurateComplex stored;
            stored.real = homogeneous[vertex].x / homogeneous[vertex].weight;
            stored.imaginary = homogeneous[vertex].y / homogeneous[vertex].weight;
            AccurateComplex current;
            current.real = occurrence.x / occurrence.weight;
            current.imaginary = occurrence.y / occurrence.weight;
            const double local_global_scale =
                accurate_norm(similarity[face].linear) /
                std::abs(twofold_value(similarity[face].weight));
            if (!(local_global_scale > 0))
                throw std::runtime_error("collapsed homogeneous face scale");
            const double error = accurate_norm(current - stored) /
                                 local_global_scale;
            if (error > maximum_holonomy) {
                maximum_holonomy = error;
                worst_face = placed_face[vertex];
                worst_adjacent = face;
                gate_kind = "repeated_vertex";
                gate_face_a = placed_face[vertex];
                gate_face_b = face;
                gate_vertex = vertex;
            }
        }
    }

    if (gate_kind == "repeated_vertex" && gate_face_a >= 0 &&
        gate_face_b >= 0 && gate_vertex >= 0) {
        const auto toggle_edge = [](std::unordered_set<int>& edges, int edge) {
            if (!edges.erase(edge)) edges.insert(edge);
        };
        std::unordered_set<int> tree_path;
        int first = gate_face_a, second = gate_face_b;
        while (dual_depth[first] > dual_depth[second]) {
            toggle_edge(tree_path, parent_edge[first]);
            first = parent_face[first];
        }
        while (dual_depth[second] > dual_depth[first]) {
            toggle_edge(tree_path, parent_edge[second]);
            second = parent_face[second];
        }
        while (first != second) {
            toggle_edge(tree_path, parent_edge[first]);
            toggle_edge(tree_path, parent_edge[second]);
            first = parent_face[first];
            second = parent_face[second];
        }

        std::vector<int> ring_face, ring_crossing_edge;
        const int start = first_outgoing[gate_vertex];
        int outgoing = start;
        do {
            ring_face.push_back(tri.halfedges[outgoing].face);
            const int crossing = tri.halfedges[outgoing].prev;
            ring_crossing_edge.push_back(tri.halfedges[crossing].edge);
            outgoing = tri.halfedges[crossing].twin;
        } while (outgoing != start);
        const auto first_position = std::find(
            ring_face.begin(), ring_face.end(), gate_face_a);
        const auto second_position = std::find(
            ring_face.begin(), ring_face.end(), gate_face_b);
        if (first_position != ring_face.end() &&
            second_position != ring_face.end()) {
            const int first_index = first_position - ring_face.begin();
            const int second_index = second_position - ring_face.begin();
            const auto close_with_arc = [&](int begin, int end) {
                std::unordered_set<int> barrier = tree_path;
                int index = begin;
                while (index != end) {
                    toggle_edge(barrier, ring_crossing_edge[index]);
                    index = (index + 1) % static_cast<int>(ring_face.size());
                }
                return barrier;
            };
            const auto first_barrier =
                close_with_arc(first_index, second_index);
            const auto second_barrier =
                close_with_arc(second_index, first_index);
            auto first_region = certified_primal_region(
                first_barrier, -1, gate_vertex, {gate_face_a, gate_face_b});
            auto second_region = certified_primal_region(
                second_barrier, -1, gate_vertex, {gate_face_a, gate_face_b});
            if (first_region.valid || second_region.valid) {
                const bool choose_second = !first_region.valid ||
                    (second_region.valid &&
                     second_region.vertex.size() < first_region.vertex.size());
                if (choose_second)
                    first_region = std::move(second_region);
                worst_cycle_vertices = std::move(first_region.vertex);
                conditioning_region_valid = first_region.valid;
                conditioning_region_components = first_region.components;
                conditioning_barrier_edges = static_cast<int>(
                    choose_second ? second_barrier.size() : first_barrier.size());
            }
        }
    }
    for (int vertex = 0; vertex < n; ++vertex)
        if (vertex != pole && !placed[vertex])
            throw std::runtime_error("finite subcomplex contains a vertex outside its disk");

    // Fix the remaining parabolic similarity gauge in homogeneous arithmetic.
    // We divide only after centering and scaling, so tiny developed edges are
    // never formed by subtracting two large global double coordinates.
    AccurateComplex center{};
    int finite_vertices = 0;
    for (int vertex = 0; vertex < n; ++vertex) if (vertex != pole) {
        center.real = center.real +
                      homogeneous[vertex].x / homogeneous[vertex].weight;
        center.imaginary = center.imaginary +
                           homogeneous[vertex].y / homogeneous[vertex].weight;
        ++finite_vertices;
    }
    center.real /= static_cast<double>(finite_vertices);
    center.imaginary /= static_cast<double>(finite_vertices);
    Twofold squared_radius{};
    for (int vertex = 0; vertex < n; ++vertex) if (vertex != pole) {
        const Twofold x =
            homogeneous[vertex].x / homogeneous[vertex].weight - center.real;
        const Twofold y =
            homogeneous[vertex].y / homogeneous[vertex].weight - center.imaginary;
        squared_radius = squared_radius + x * x + y * y;
    }
    const Twofold radius = twofold_sqrt(
        squared_radius / static_cast<double>(finite_vertices));
    if (!(twofold_value(radius) > 0) || !std::isfinite(twofold_value(radius)))
        throw std::runtime_error("collapsed homogeneous development gauge");

    PlanarReconstruction reconstruction;
    reconstruction.plane.resize(n);
    reconstruction.sphere.resize(n);
    reconstruction.worst_cycle_vertices = std::move(worst_cycle_vertices);
    std::sort(reconstruction.worst_cycle_vertices.begin(),
              reconstruction.worst_cycle_vertices.end());
    reconstruction.maximum_elementary_holonomy =
        maximum_elementary_holonomy;
    reconstruction.maximum_global_holonomy = maximum_holonomy;
    reconstruction.gate_kind = gate_kind;
    reconstruction.gate_face_a = gate_face_a;
    reconstruction.gate_face_b = gate_face_b;
    reconstruction.gate_vertex = gate_vertex;
    reconstruction.conditioning_region_valid = conditioning_region_valid;
    reconstruction.conditioning_region_components = conditioning_region_components;
    reconstruction.conditioning_barrier_edges = conditioning_barrier_edges;
    std::vector<unsigned char> selected_vertex(n, 0);
    for (int vertex : reconstruction.worst_cycle_vertices)
        selected_vertex[vertex] = 1;
    for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
        if (!local[face].finite) continue;
        bool incident = false;
        for (int corner = 0; corner < 3; ++corner)
            incident = incident || selected_vertex[
                tri.halfedges[local[face].halfedge[corner]].origin];
        if (incident) ++reconstruction.worst_cycle_faces;
    }
    for (int vertex = 0; vertex < n; ++vertex) {
        if (vertex == pole) {
            reconstruction.plane[vertex] = {
                std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::quiet_NaN()};
            reconstruction.sphere[vertex] = {0.0, 0.0, 1.0};
            continue;
        }
        Twofold x =
            homogeneous[vertex].x - center.real * homogeneous[vertex].weight;
        Twofold y =
            homogeneous[vertex].y - center.imaginary * homogeneous[vertex].weight;
        Twofold weight = radius * homogeneous[vertex].weight;
        double ray_scale = std::abs(twofold_value(x));
        ray_scale = std::max(ray_scale, std::abs(twofold_value(y)));
        ray_scale = std::max(ray_scale, std::abs(twofold_value(weight)));
        x /= ray_scale;
        y /= ray_scale;
        weight /= ray_scale;
        reconstruction.plane[vertex] = {
            twofold_value(x / weight),
            twofold_value(y / weight)};
        const Twofold radial_squared = x * x + y * y;
        const Twofold weight_squared = weight * weight;
        const Twofold denominator = radial_squared + weight_squared;
        reconstruction.sphere[vertex] = {
            twofold_value(Twofold(2) * x * weight / denominator),
            twofold_value(Twofold(2) * y * weight / denominator),
            twofold_value((radial_squared - weight_squared) / denominator)};
    }

    // Elementary rings diagnose the local metric; the atlas is accepted only
    // if the globally propagated non-tree/repeated-occurrence consistency is
    // also strict.  A locally flat collection of charts with an accumulated
    // seam is not a continuous developing map.
    maximum_edge_error = std::max(
        maximum_elementary_holonomy, maximum_holonomy);
    if (std::getenv("REYA_RIVIN_TRACE")) {
        std::cerr << "homogeneous development pole " << pole
                  << ": faces=" << finite_faces
                  << " log-length-range=[" << minimum_log_length << ','
                  << maximum_log_length << "] elementary-holonomy="
                  << maximum_elementary_holonomy
                  << " worst-vertex="
                  << worst_holonomy_vertex << " tree-drift="
                  << maximum_holonomy << " worst-dual="
                  << worst_face << '-' << worst_adjacent
                  << " gate=" << gate_kind << '(' << gate_face_a << ','
                  << gate_face_b << ";v" << gate_vertex << ')'
                  << " worst-fundamental=" << worst_cycle_face << '-'
                  << worst_cycle_adjacent << " fundamental-holonomy="
                  << maximum_fundamental_holonomy << " cycle-region="
                  << reconstruction.worst_cycle_faces << " faces/"
                  << reconstruction.worst_cycle_vertices.size() << " vertices"
                  << " region-valid=" << conditioning_region_valid
                  << " components=" << conditioning_region_components
                  << " barrier=" << conditioning_barrier_edges << '\n';
    }
    return reconstruction;
}

struct ConditionedRingDirection {
    std::vector<double> value;
    double maximum_selected_residual = 0.0;
    int selected_free_vertices = 0;
};

using RingPolishScalar = boost::multiprecision::cpp_bin_float_quad;

RingPolishScalar ring_polish_value(Twofold value) {
    return RingPolishScalar(value.hi) + RingPolishScalar(value.lo);
}

// Evaluate one curvature equation in genuine binary128 arithmetic.  This is
// deliberately restricted to the certificate-selected rings: the global
// Newton solve and atlas stay on the fast binary64/twofold path.  Locally
// gauged lengths and Heron's factors avoid both cancellation in the cosine
// law and a high-precision transcendental evaluation for every corner angle;
// only one atan2 is required after composing the complete ring holonomy.
RingPolishScalar precise_ring_residual(
    const Triangulation& tri, const std::vector<Twofold>& scale, int pole,
    const std::vector<std::pair<int, int>>& incident_corner,
    int degree_edges) {
    RingPolishScalar real = 1;
    RingPolishScalar imaginary = 0;
    for (const auto [face, wanted_corner] : incident_corner) {
        std::array<int, 3> halfedge{};
        halfedge[0] = tri.faces[face].halfedge;
        halfedge[1] = tri.halfedges[halfedge[0]].next;
        halfedge[2] = tri.halfedges[halfedge[1]].next;
        std::array<RingPolishScalar, 3> log_length{};
        for (int side = 0; side < 3; ++side)
            log_length[side] = ring_polish_value(polished_log_length(
                tri, tri.halfedges[halfedge[side]].edge, scale, pole));
        RingPolishScalar gauge = log_length[0];
        if (log_length[1] > gauge) gauge = log_length[1];
        if (log_length[2] > gauge) gauge = log_length[2];
        std::array<RingPolishScalar, 3> length{};
        for (int side = 0; side < 3; ++side)
            length[side] = exp(log_length[side] - gauge);
        const RingPolishScalar opposite = length[(wanted_corner + 1) % 3];
        const RingPolishScalar first_incident = length[wanted_corner];
        const RingPolishScalar second_incident =
            length[(wanted_corner + 2) % 3];
        const RingPolishScalar perimeter =
            opposite + first_incident + second_incident;
        const RingPolishScalar first_gap =
            -opposite + first_incident + second_incident;
        const RingPolishScalar second_gap =
            opposite - first_incident + second_incident;
        const RingPolishScalar third_gap =
            opposite + first_incident - second_incident;
        if (!(first_gap > 0) || !(second_gap > 0) || !(third_gap > 0))
            throw std::runtime_error(
                "high-precision ring left the open metric domain");
        const RingPolishScalar denominator =
            2 * first_incident * second_incident;
        RingPolishScalar corner_real =
            (first_incident * first_incident +
             second_incident * second_incident - opposite * opposite) /
            denominator;
        RingPolishScalar corner_imaginary =
            sqrt(perimeter * first_gap * second_gap * third_gap) /
            denominator;
        const RingPolishScalar corner_norm = sqrt(
            corner_real * corner_real + corner_imaginary * corner_imaginary);
        corner_real /= corner_norm;
        corner_imaginary /= corner_norm;
        const RingPolishScalar next_real =
            real * corner_real - imaginary * corner_imaginary;
        const RingPolishScalar next_imaginary =
            imaginary * corner_real + real * corner_imaginary;
        const RingPolishScalar accumulated_norm = sqrt(
            next_real * next_real + next_imaginary * next_imaginary);
        real = next_real / accumulated_norm;
        imaginary = next_imaginary / accumulated_norm;
    }
    const int target_multiple =
        static_cast<int>(incident_corner.size()) - degree_edges + 2;
    if (target_multiple % 2 != 0) {
        real = -real;
        imaginary = -imaginary;
    }
    if (!(real > 0))
        throw std::runtime_error(
            "high-precision ring residual left the principal holonomy branch");
    return -atan2(imaginary, real);
}

template <class Scalar>
struct PreciseComplex {
    Scalar real = 0;
    Scalar imaginary = 0;
};

template <class Scalar>
PreciseComplex<Scalar> operator+(PreciseComplex<Scalar> first,
                                 PreciseComplex<Scalar> second) {
    return {first.real + second.real, first.imaginary + second.imaginary};
}

template <class Scalar>
PreciseComplex<Scalar> operator-(PreciseComplex<Scalar> first,
                                 PreciseComplex<Scalar> second) {
    return {first.real - second.real, first.imaginary - second.imaginary};
}

template <class Scalar>
PreciseComplex<Scalar> operator*(PreciseComplex<Scalar> first,
                                 PreciseComplex<Scalar> second) {
    return {first.real * second.real - first.imaginary * second.imaginary,
            first.real * second.imaginary + first.imaginary * second.real};
}

template <class Scalar>
PreciseComplex<Scalar> operator*(PreciseComplex<Scalar> value, Scalar scale) {
    return {value.real * scale, value.imaginary * scale};
}

template <class Scalar>
PreciseComplex<Scalar> operator/(PreciseComplex<Scalar> value, Scalar scale) {
    return {value.real / scale, value.imaginary / scale};
}

template <class Scalar>
Scalar ring_polish_norm(PreciseComplex<Scalar> value) {
    return sqrt(value.real * value.real + value.imaginary * value.imaginary);
}

template <class Scalar>
PreciseComplex<Scalar> operator/(PreciseComplex<Scalar> first,
                                 PreciseComplex<Scalar> second) {
    const Scalar denominator =
        second.real * second.real + second.imaginary * second.imaginary;
    if (!(denominator > 0))
        throw std::runtime_error("singular high-precision development similarity");
    return {(first.real * second.real +
             first.imaginary * second.imaginary) / denominator,
            (first.imaginary * second.real -
             first.real * second.imaginary) / denominator};
}

template <class Scalar>
struct PreciseSimilarity {
    PreciseComplex<Scalar> linear{1, 0};
    PreciseComplex<Scalar> translation{0, 0};
    Scalar weight = 1;
};

template <class Scalar>
void normalize_ring_polish_similarity(PreciseSimilarity<Scalar>& similarity) {
    Scalar gauge = ring_polish_norm(similarity.linear);
    gauge = std::max(gauge, ring_polish_norm(similarity.translation));
    gauge = std::max(gauge, abs(similarity.weight));
    if (!(gauge > 0))
        throw std::runtime_error("zero high-precision development similarity");
    similarity.linear = similarity.linear / gauge;
    similarity.translation = similarity.translation / gauge;
    similarity.weight /= gauge;
}

template <class Scalar>
struct PreciseLocalChartStorage {
    bool ready = false;
    std::array<PreciseComplex<Scalar>, 3> corner{};
    std::array<int, 3> halfedge{-1, -1, -1};
};

using RingPolishComplex = PreciseComplex<RingPolishScalar>;
using RingPolishSimilarity = PreciseSimilarity<RingPolishScalar>;
using PreciseLocalChart = PreciseLocalChartStorage<RingPolishScalar>;

// The curvature polish needs only enough precision to retain a twofold scale
// update.  The global atlas has a separate requirement: long, skinny SHREC
// developments span hundreds of binary exponents, and transporting local
// closure through that range exhausts binary113 even when every ring is
// already flat.  Keep the fast ring arithmetic binary113, but give the one
// authoritative developing pass 512 mantissa bits.
using AtlasScalar = boost::multiprecision::number<
    boost::multiprecision::backends::cpp_bin_float<
        512, boost::multiprecision::backends::digit_base_2>,
    boost::multiprecision::et_off>;

AtlasScalar atlas_scale_value(Twofold value) {
    return AtlasScalar(value.hi) + AtlasScalar(value.lo);
}

const AtlasScalar& atlas_scale_value(const AtlasScalar& value) {
    return value;
}

template <class Target>
Target precise_scale_cast(Twofold value) {
    return Target(value.hi) + Target(value.lo);
}

template <class Target>
Target precise_scale_cast(const AtlasScalar& value) {
    return Target(value);
}

double approximate_scale_value(Twofold value) {
    return twofold_value(value);
}

double approximate_scale_value(const AtlasScalar& value) {
    return value.convert_to<double>();
}

AtlasScalar wide_ring_residual(
    const Triangulation& tri, const std::vector<AtlasScalar>& scale, int pole,
    const std::vector<std::pair<int, int>>& incident_corner,
    int degree_edges) {
    AtlasScalar real = 1;
    AtlasScalar imaginary = 0;
    const auto log_length = [&](int edge) {
        const int halfedge = tri.edges[edge].halfedge;
        const int first = tri.halfedges[halfedge].origin;
        const int second = tri.destination(halfedge);
        return AtlasScalar(tri.edges[edge].log_lambda) +
               (scale[first] + scale[second]) / 2;
    };
    for (const auto [face, wanted_corner] : incident_corner) {
        std::array<int, 3> halfedge{};
        halfedge[0] = tri.faces[face].halfedge;
        halfedge[1] = tri.halfedges[halfedge[0]].next;
        halfedge[2] = tri.halfedges[halfedge[1]].next;
        std::array<AtlasScalar, 3> side_log{};
        for (int side = 0; side < 3; ++side)
            side_log[side] =
                log_length(tri.halfedges[halfedge[side]].edge);
        AtlasScalar gauge = std::max(
            side_log[0], std::max(side_log[1], side_log[2]));
        std::array<AtlasScalar, 3> length{};
        for (int side = 0; side < 3; ++side)
            length[side] = exp(side_log[side] - gauge);
        const AtlasScalar opposite = length[(wanted_corner + 1) % 3];
        const AtlasScalar first_incident = length[wanted_corner];
        const AtlasScalar second_incident = length[(wanted_corner + 2) % 3];
        const AtlasScalar perimeter =
            opposite + first_incident + second_incident;
        const AtlasScalar first_gap =
            -opposite + first_incident + second_incident;
        const AtlasScalar second_gap =
            opposite - first_incident + second_incident;
        const AtlasScalar third_gap =
            opposite + first_incident - second_incident;
        if (!(first_gap > 0) || !(second_gap > 0) || !(third_gap > 0))
            throw std::runtime_error(
                "binary512 ring left the open metric domain");
        const AtlasScalar denominator =
            2 * first_incident * second_incident;
        AtlasScalar corner_real =
            (first_incident * first_incident +
             second_incident * second_incident - opposite * opposite) /
            denominator;
        AtlasScalar corner_imaginary = sqrt(
            perimeter * first_gap * second_gap * third_gap) / denominator;
        const AtlasScalar corner_norm = sqrt(
            corner_real * corner_real + corner_imaginary * corner_imaginary);
        corner_real /= corner_norm;
        corner_imaginary /= corner_norm;
        const AtlasScalar next_real =
            real * corner_real - imaginary * corner_imaginary;
        const AtlasScalar next_imaginary =
            imaginary * corner_real + real * corner_imaginary;
        const AtlasScalar accumulated_norm = sqrt(
            next_real * next_real + next_imaginary * next_imaginary);
        real = next_real / accumulated_norm;
        imaginary = next_imaginary / accumulated_norm;
    }
    const int target_multiple =
        static_cast<int>(incident_corner.size()) - degree_edges + 2;
    if (target_multiple % 2 != 0) {
        real = -real;
        imaginary = -imaginary;
    }
    if (!(real > 0))
        throw std::runtime_error(
            "binary512 ring left the principal holonomy branch");
    return -atan2(imaginary, real);
}

struct AtlasVec3 {
    AtlasScalar x = 0;
    AtlasScalar y = 0;
    AtlasScalar z = 0;
};

AtlasVec3 operator+(AtlasVec3 first, AtlasVec3 second) {
    return {first.x + second.x, first.y + second.y, first.z + second.z};
}

AtlasVec3 operator-(AtlasVec3 first, AtlasVec3 second) {
    return {first.x - second.x, first.y - second.y, first.z - second.z};
}

AtlasVec3 operator*(AtlasScalar scale, AtlasVec3 value) {
    return {scale * value.x, scale * value.y, scale * value.z};
}

AtlasScalar atlas_dot(AtlasVec3 first, AtlasVec3 second) {
    return first.x * second.x + first.y * second.y + first.z * second.z;
}

AtlasVec3 atlas_cross(AtlasVec3 first, AtlasVec3 second) {
    return {first.y * second.z - first.z * second.y,
            first.z * second.x - first.x * second.z,
            first.x * second.y - first.y * second.x};
}

AtlasScalar atlas_norm(AtlasVec3 value) {
    return sqrt(atlas_dot(value, value));
}

AtlasVec3 atlas_normalized(AtlasVec3 value) {
    const AtlasScalar length = atlas_norm(value);
    if (!(length > 0))
        throw std::runtime_error("zero binary512 projective ray");
    return AtlasScalar(1) / length * value;
}

Vec3 cast_atlas_ray(AtlasVec3 value) {
    return {value.x.convert_to<double>(), value.y.convert_to<double>(),
            value.z.convert_to<double>()};
}

std::string atlas_decimal(const AtlasScalar& value) {
    std::ostringstream output;
    output << std::setprecision(
        std::numeric_limits<AtlasScalar>::max_digits10) << value;
    return output.str();
}

struct AtlasBinaryRecord {
    std::array<std::uint8_t,69> byte{};
    AtlasScalar replay = 0;
    AtlasScalar remainder = 0;
};

AtlasBinaryRecord encode_atlas_binary512(AtlasScalar value) {
    AtlasBinaryRecord encoded;
    if (value==0) return encoded;
    encoded.byte[0]=value<0 ? 2 : 1;
    int exponent=0;
    AtlasScalar fraction=frexp(abs(value),&exponent);
    if (exponent<std::numeric_limits<std::int32_t>::min() ||
        exponent>std::numeric_limits<std::int32_t>::max())
        throw std::runtime_error(
            "binary512 carrier exponent is outside its fixed-width encoding");
    const std::int32_t signed_exponent=static_cast<std::int32_t>(exponent);
    std::uint32_t exponent_bits=0;
    std::memcpy(&exponent_bits,&signed_exponent,sizeof(exponent_bits));
    for (int byte=0;byte<4;++byte)
        encoded.byte[1+byte]=static_cast<std::uint8_t>(
            exponent_bits>>(24-8*byte));
    for (int item=0;item<64;++item) {
        fraction=ldexp(fraction,8);
        const AtlasScalar integral=floor(fraction);
        const unsigned component=integral.convert_to<unsigned>();
        if (component>255)
            throw std::runtime_error(
                "binary512 carrier significand encoding overflowed");
        encoded.byte[5+item]=static_cast<std::uint8_t>(component);
        fraction-=integral;
    }
    encoded.remainder=abs(ldexp(fraction,exponent-512));
    AtlasScalar replay_fraction=0;
    for (int item=63;item>=0;--item)
        replay_fraction=ldexp(
            replay_fraction+AtlasScalar(encoded.byte[5+item]),-8);
    encoded.replay=ldexp(replay_fraction,exponent);
    if (encoded.byte[0]==2) encoded.replay=-encoded.replay;
    return encoded;
}

void append_big_endian_int32(std::vector<std::uint8_t>& output,
                             std::int32_t value) {
    std::uint32_t bits=0;
    std::memcpy(&bits,&value,sizeof(bits));
    for (int byte=0;byte<4;++byte)
        output.push_back(static_cast<std::uint8_t>(bits>>(24-8*byte)));
}

void append_big_endian_double(std::vector<std::uint8_t>& output,double value) {
    if (!std::isfinite(value))
        throw std::runtime_error(
            "version-8 carrier expansion contains a non-finite double");
    std::uint64_t bits=0;
    std::memcpy(&bits,&value,sizeof(bits));
    for (int byte=0;byte<8;++byte)
        output.push_back(static_cast<std::uint8_t>(bits>>(56-8*byte)));
}

std::string base64_encode(const std::vector<std::uint8_t>& input) {
    static constexpr char alphabet[]=
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string output;
    output.reserve(4*((input.size()+2)/3));
    for (std::size_t offset=0;offset<input.size();offset+=3) {
        const std::uint32_t first=input[offset];
        const std::uint32_t second=
            offset+1<input.size() ? input[offset+1] : 0;
        const std::uint32_t third=
            offset+2<input.size() ? input[offset+2] : 0;
        const std::uint32_t word=(first<<16)|(second<<8)|third;
        output.push_back(alphabet[(word>>18)&63]);
        output.push_back(alphabet[(word>>12)&63]);
        output.push_back(offset+1<input.size() ? alphabet[(word>>6)&63] : '=');
        output.push_back(offset+2<input.size() ? alphabet[word&63] : '=');
    }
    return output;
}

std::string fnv1a64_hex(const std::vector<std::uint8_t>& input) {
    std::uint64_t hash=UINT64_C(14695981039346656037);
    for (std::uint8_t byte:input) {
        hash^=byte;
        hash*=UINT64_C(1099511628211);
    }
    std::ostringstream output;
    output << std::hex << std::setfill('0') << std::setw(16) << hash;
    return output.str();
}

// The mathematical target carrier uses one deterministic Lorentz gauge on
// every mesh.  The arithmetic mean of the unit vertex rays is a strict
// convex-combination interior point of a nondegenerate Rivin realization;
// sending it to the origin therefore makes radialization uniformly
// well-defined without making a binary64 cast part of the theorem.  A later
// compatibility view may choose a different display gauge, but common-
// refinement coefficients are always interpreted in this wide mean gauge.
struct WideProjectiveGauge {
    std::vector<AtlasVec3> ray;
    std::vector<AtlasScalar> scale;
    AtlasVec3 center{};
    AtlasScalar minimum_support = 0;
};

WideProjectiveGauge mean_projective_gauge(
    const Triangulation& tri, const std::vector<AtlasVec3>& input_ray,
    const std::vector<AtlasScalar>& input_scale) {
    const int n=static_cast<int>(input_ray.size());
    if (n<4 || input_scale.size()!=input_ray.size())
        throw std::runtime_error(
            "binary512 mean projective gauge has invalid input");
    AtlasVec3 mean{};
    for (const AtlasVec3& ray:input_ray) mean=mean+ray;
    mean=AtlasScalar(1)/n*mean;
    const AtlasScalar mean_squared=atlas_dot(mean,mean);
    if (!(mean_squared<1))
        throw std::runtime_error(
            "binary512 vertex mean left the open unit ball");
    const AtlasScalar denominator=1+sqrt(AtlasScalar(1)-mean_squared);
    WideProjectiveGauge result;
    result.center=-AtlasScalar(1)/denominator*mean;
    const AtlasScalar center_squared=atlas_dot(result.center,result.center);
    result.ray.resize(n);
    result.scale.resize(n);
    AtlasScalar scale_origin=0;
    for (int vertex=0;vertex<n;++vertex) {
        const AtlasScalar ray_center=
            atlas_dot(input_ray[vertex],result.center);
        const AtlasScalar radial=1-center_squared;
        const AtlasScalar axial=2*(1+ray_center);
        const AtlasVec3 spatial=
            radial*input_ray[vertex]+axial*result.center;
        AtlasScalar weight=1+center_squared+2*ray_center;
        if (!(weight>0))
            throw std::runtime_error(
                "binary512 mean projective gauge lost a positive ray weight");
        AtlasVec3 ray=AtlasScalar(1)/weight*spatial;
        const AtlasScalar ray_length=atlas_norm(ray);
        if (!(ray_length>0))
            throw std::runtime_error(
                "binary512 mean projective gauge produced a zero ray");
        result.ray[vertex]=AtlasScalar(1)/ray_length*ray;
        weight*=ray_length;
        result.scale[vertex]=input_scale[vertex]-log(weight);
        scale_origin+=result.scale[vertex];
    }
    scale_origin/=n;
    for (AtlasScalar& value:result.scale) value-=scale_origin;

    // Certify the actual wide boundary after the gauge, independently of any
    // rounded shadow.  The global sign is fixed by the total oriented support
    // and every face must then keep a strict positive half-space margin.
    std::vector<AtlasScalar> raw_support(tri.faces.size());
    AtlasScalar positive=0,negative=0;
    for (int face=0;face<static_cast<int>(tri.faces.size());++face) {
        const auto vertex=tri.face_vertices(face);
        const AtlasVec3 normal=atlas_cross(
            result.ray[vertex[1]]-result.ray[vertex[0]],
            result.ray[vertex[2]]-result.ray[vertex[0]]);
        const AtlasScalar length=atlas_norm(normal);
        if (!(length>0))
            throw std::runtime_error(
                "binary512 mean projective gauge collapsed a face");
        raw_support[face]=atlas_dot(normal,result.ray[vertex[0]])/length;
        if (raw_support[face]>=0) positive+=raw_support[face];
        else negative-=raw_support[face];
    }
    const AtlasScalar sign=positive>=negative?AtlasScalar(1):AtlasScalar(-1);
    result.minimum_support=std::numeric_limits<AtlasScalar>::infinity();
    for (const AtlasScalar& support:raw_support)
        result.minimum_support=std::min(result.minimum_support,sign*support);
    if (!(result.minimum_support>ldexp(AtlasScalar(1),-200)))
        throw std::runtime_error(
            "binary512 mean projective gauge lacks strict radial support");
    return result;
}

struct ProjectiveRayConditioning {
    std::vector<Vec3> sphere;
    std::vector<double> scale;
    bool applied = false;
    int lobe_a = -1;
    int lobe_b = -1;
    int phase_vertex = -1;
    int bias_exponent = 0;
    int interior_blend_exponent = -1;
    int candidates_tested = 0;
    double seconds = 0.0;
    Vec3 center{};
    std::array<Vec3, 3> rotation{
        Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};
    double minimum_edge_ulp_separation = 0.0;
    double minimum_face_sine = 0.0;
    double minimum_radial_margin = 0.0;
    double rotation_orthogonality_residual = 0.0;
    double rotation_determinant = 1.0;
    double maximum_scale_cast_error = 0.0;
};

struct ProjectiveCastMetrics {
    bool valid = false;
    double minimum_edge_ulp_separation =
        std::numeric_limits<double>::infinity();
    double minimum_face_sine = std::numeric_limits<double>::infinity();
    double minimum_radial_margin = std::numeric_limits<double>::infinity();
    std::vector<double> edge_ulp_separation;
    std::vector<double> face_sine;
    std::vector<double> face_margin;
};

double coordinate_ulp(double value) {
    const double upward = std::nextafter(
        value, std::numeric_limits<double>::infinity());
    const double downward = std::nextafter(
        value, -std::numeric_limits<double>::infinity());
    return std::max({std::abs(upward - value), std::abs(value - downward),
                     std::numeric_limits<double>::denorm_min()});
}

ProjectiveCastMetrics projective_cast_metrics(
    const Triangulation& tri, const std::vector<Vec3>& sphere) {
    ProjectiveCastMetrics result;
    result.edge_ulp_separation.resize(tri.edges.size());
    for (int edge = 0; edge < static_cast<int>(tri.edges.size()); ++edge) {
        const int halfedge = tri.edges[edge].halfedge;
        const int first = tri.halfedges[halfedge].origin;
        const int second = tri.destination(halfedge);
        const Vec3 a = sphere[first], b = sphere[second];
        if (!std::isfinite(a.x + a.y + a.z + b.x + b.y + b.z))
            return result;
        const double separation = std::max({
            std::abs(a.x - b.x) /
                std::max(coordinate_ulp(a.x), coordinate_ulp(b.x)),
            std::abs(a.y - b.y) /
                std::max(coordinate_ulp(a.y), coordinate_ulp(b.y)),
            std::abs(a.z - b.z) /
                std::max(coordinate_ulp(a.z), coordinate_ulp(b.z))});
        result.edge_ulp_separation[edge] = separation;
        result.minimum_edge_ulp_separation = std::min(
            result.minimum_edge_ulp_separation, separation);
    }
    result.face_sine.resize(tri.faces.size());
    result.face_margin.resize(tri.faces.size());
    double positive = 0.0, negative = 0.0;
    for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
        const auto vertex = tri.face_vertices(face);
        const Vec3 a = sphere[vertex[0]], b = sphere[vertex[1]],
                   c = sphere[vertex[2]];
        const Vec3 ab = b - a, ac = c - a;
        const double ab_length = norm(ab), ac_length = norm(ac);
        const Vec3 normal = cross(ab, ac);
        const double normal_length = norm(normal);
        if (!(ab_length > 0.0) || !(ac_length > 0.0) ||
            !(normal_length > 0.0) ||
            !std::isfinite(ab_length + ac_length + normal_length)) {
            result.face_sine[face] = 0.0;
            result.face_margin[face] = 0.0;
            result.minimum_face_sine = 0.0;
            continue;
        }
        const double sine = normal_length / (ab_length * ac_length);
        const double margin = dot(normal, a) / normal_length;
        result.face_sine[face] = sine;
        result.face_margin[face] = margin;
        result.minimum_face_sine = std::min(result.minimum_face_sine, sine);
        if (margin >= 0.0) positive += margin;
        else negative -= margin;
    }
    const double orientation = positive >= negative ? 1.0 : -1.0;
    for (double& margin : result.face_margin) {
        margin *= orientation;
        result.minimum_radial_margin = std::min(
            result.minimum_radial_margin, margin);
    }
    result.valid = result.minimum_edge_ulp_separation >= 64.0 &&
                   result.minimum_face_sine > 1e-10 &&
                   result.minimum_radial_margin > 1e-12;
    return result;
}

struct WideRayCandidate {
    bool valid = false;
    bool identity = false;
    bool mean = false;
    int first = -1;
    int second = -1;
    int phase_vertex = -1;
    int bias_exponent = 0;
    int interior_blend_exponent = -1;
    AtlasVec3 center{};
    std::array<AtlasVec3, 3> rotation{
        AtlasVec3{1, 0, 0}, AtlasVec3{0, 1, 0}, AtlasVec3{0, 0, 1}};
    std::vector<AtlasVec3> ray;
    std::vector<AtlasScalar> weight;
    ProjectiveCastMetrics metrics;
    double maximum_log_weight = 0.0;
    AtlasScalar rotation_orthogonality_residual = 0;
    AtlasScalar rotation_determinant = 1;
};

ProjectiveRayConditioning condition_projective_rays(
    const Triangulation& tri, const std::vector<AtlasVec3>& input_ray,
    const std::vector<AtlasScalar>& input_scale) {
    const auto conditioning_started = std::chrono::steady_clock::now();
    int descriptors_tested = 0;
    int screened_out = 0;
    int full_candidates_tested = 0;
    int support_quarantined_faces = 0;
    int maximum_support_prefix = 0;
    std::uint64_t filtered_descriptors = 0;
    std::uint64_t filtered_exact_faces = 0;
    int conditioning_bad_components = 0;
    int conditioning_continuation_components = 0;
    int conditioning_anchor_count = 0;
    int conditioning_pair_count = 0;
    const int n = static_cast<int>(input_ray.size());
    if (n < 4 || input_scale.size() != input_ray.size())
        throw std::runtime_error(
            "binary512 projective conditioning has invalid input");
    if (std::getenv("REYA_RIVIN_TRACE"))
        std::cerr << "binary512 ray conditioning begin vertices=" << n
                  << " edges=" << tri.edges.size()
                  << " faces=" << tri.faces.size() << '\n';
    std::vector<std::vector<int>> neighbor(n);
    for (int edge = 0; edge < static_cast<int>(tri.edges.size()); ++edge) {
        const int halfedge = tri.edges[edge].halfedge;
        const int first = tri.halfedges[halfedge].origin;
        const int second = tri.destination(halfedge);
        neighbor[first].push_back(second);
        neighbor[second].push_back(first);
    }
    for (auto& list : neighbor) {
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
    }

    AtlasVec3 vertex_mean{};
    for (AtlasVec3 ray : input_ray) vertex_mean = vertex_mean + ray;
    vertex_mean = AtlasScalar(1) / n * vertex_mean;
    struct FacePlane {
        AtlasVec3 normal{};
        AtlasScalar length = 0;
        int orientation = 1;
    };
    std::vector<FacePlane> plane(tri.faces.size());
    AtlasScalar positive = 0, negative = 0;
    for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
        const auto vertex = tri.face_vertices(face);
        plane[face].normal = atlas_cross(
            input_ray[vertex[1]] - input_ray[vertex[0]],
            input_ray[vertex[2]] - input_ray[vertex[0]]);
        plane[face].length = atlas_norm(plane[face].normal);
        if (!(plane[face].length > 0))
            throw std::runtime_error(
                "binary512 projective conditioning found a collapsed face");
        const AtlasScalar margin = atlas_dot(
            plane[face].normal, input_ray[vertex[0]] - vertex_mean) /
            plane[face].length;
        if (margin >= 0) positive += margin;
        else negative -= margin;
    }
    const int orientation = positive >= negative ? 1 : -1;
    const AtlasScalar interior_tolerance = ldexp(AtlasScalar(1), -200);
    const auto point_is_strictly_interior = [&](AtlasVec3 point) {
        for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
            const int vertex = tri.face_vertices(face)[0];
            const AtlasScalar margin = AtlasScalar(orientation) * atlas_dot(
                plane[face].normal, input_ray[vertex] - point) /
                plane[face].length;
            if (!(margin > interior_tolerance)) return false;
        }
        return true;
    };

    struct InteriorizedPoint {
        AtlasVec3 value{};
        int dyadic_exponent = -1;
        bool valid = false;
    };
    const auto interiorize_lobe_point = [&](AtlasVec3 point) {
        InteriorizedPoint result{point, -1, true};
        if (point_is_strictly_interior(point)) return result;
        AtlasScalar required_eta = 0;
        for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
            const int vertex = tri.face_vertices(face)[0];
            const AtlasScalar point_margin = AtlasScalar(orientation) *
                atlas_dot(plane[face].normal, input_ray[vertex] - point) /
                plane[face].length;
            if (point_margin > interior_tolerance) continue;
            const AtlasScalar mean_margin = AtlasScalar(orientation) *
                atlas_dot(plane[face].normal,
                          input_ray[vertex] - vertex_mean) /
                plane[face].length;
            if (!(mean_margin > interior_tolerance) ||
                !(mean_margin > point_margin))
                return InteriorizedPoint{};
            required_eta = std::max(
                required_eta,
                (interior_tolerance - point_margin) /
                    (mean_margin - point_margin));
        }
        if (!(required_eta < 1)) return InteriorizedPoint{};
        AtlasScalar eta = 1;
        int exponent = 0;
        while (exponent < 512 && eta / 2 > required_eta) {
            eta /= 2;
            ++exponent;
        }
        result.value =
            (1 - eta) * point + eta * vertex_mean;
        result.dyadic_exponent = exponent;
        if (!point_is_strictly_interior(result.value))
            return InteriorizedPoint{};
        return result;
    };

    const auto make_candidate = [&](AtlasVec3 inverse_origin, int first,
                                    int second, int bias_exponent,
                                    int interior_blend_exponent,
                                    bool mean_candidate,
                                    bool identity_candidate) {
        WideRayCandidate candidate;
        candidate.first = first;
        candidate.second = second;
        candidate.mean = mean_candidate;
        candidate.identity = identity_candidate;
        candidate.bias_exponent = bias_exponent;
        candidate.interior_blend_exponent = interior_blend_exponent;
        if (!point_is_strictly_interior(inverse_origin)) return candidate;
        const AtlasScalar inverse_norm_squared =
            atlas_dot(inverse_origin, inverse_origin);
        if (!(inverse_norm_squared < 1)) return candidate;
        if (!identity_candidate) {
            const AtlasScalar denominator =
                1 + sqrt(AtlasScalar(1) - inverse_norm_squared);
            candidate.center = -AtlasScalar(1) / denominator * inverse_origin;
        }
        const AtlasScalar center_squared =
            atlas_dot(candidate.center, candidate.center);
        candidate.ray.resize(n);
        candidate.weight.resize(n);
        for (int vertex = 0; vertex < n; ++vertex) {
            const AtlasScalar ray_center =
                atlas_dot(input_ray[vertex], candidate.center);
            const AtlasScalar radial = 1 - center_squared;
            const AtlasScalar axial = 2 * (1 + ray_center);
            const AtlasVec3 spatial =
                radial * input_ray[vertex] + axial * candidate.center;
            candidate.weight[vertex] =
                1 + center_squared + 2 * ray_center;
            if (!(candidate.weight[vertex] > 0)) return WideRayCandidate{};
            candidate.ray[vertex] =
                AtlasScalar(1) / candidate.weight[vertex] * spatial;
            const AtlasScalar ray_length = atlas_norm(candidate.ray[vertex]);
            if (!(ray_length > 0)) return WideRayCandidate{};
            candidate.ray[vertex] =
                AtlasScalar(1) / ray_length * candidate.ray[vertex];
            candidate.weight[vertex] *= ray_length;
        }
        if (first >= 0) {
            const AtlasVec3 z = atlas_normalized(candidate.ray[first]);
            AtlasScalar best_tangent_squared = -1;
            int phase = -1;
            AtlasVec3 tangent{};
            for (int adjacent : neighbor[first]) {
                const AtlasVec3 trial = candidate.ray[adjacent] -
                    atlas_dot(candidate.ray[adjacent], z) * z;
                const AtlasScalar trial_squared = atlas_dot(trial, trial);
                if (trial_squared > best_tangent_squared ||
                    (trial_squared == best_tangent_squared &&
                     (phase < 0 || adjacent < phase))) {
                    best_tangent_squared = trial_squared;
                    phase = adjacent;
                    tangent = trial;
                }
            }
            if (!(best_tangent_squared > 0) || phase < 0)
                return WideRayCandidate{};
            const AtlasVec3 x = atlas_normalized(tangent);
            const AtlasVec3 y = atlas_normalized(atlas_cross(z, x));
            candidate.rotation_orthogonality_residual = std::max({
                abs(atlas_dot(x, x) - 1), abs(atlas_dot(y, y) - 1),
                abs(atlas_dot(z, z) - 1), abs(atlas_dot(x, y)),
                abs(atlas_dot(y, z)), abs(atlas_dot(z, x))});
            candidate.rotation_determinant =
                atlas_dot(x, atlas_cross(y, z));
            if (candidate.rotation_orthogonality_residual >
                    ldexp(AtlasScalar(1), -400) ||
                !(candidate.rotation_determinant > 0))
                return WideRayCandidate{};
            candidate.rotation = {x, y, z};
            candidate.phase_vertex = phase;
            for (int vertex = 0; vertex < n; ++vertex) {
                const AtlasVec3 rotated{
                    atlas_dot(x, candidate.ray[vertex]),
                    atlas_dot(y, candidate.ray[vertex]),
                    atlas_dot(z, candidate.ray[vertex])};
                const AtlasScalar ray_length = atlas_norm(rotated);
                if (!(ray_length > 0)) return WideRayCandidate{};
                candidate.ray[vertex] =
                    AtlasScalar(1) / ray_length * rotated;
                candidate.weight[vertex] *= ray_length;
            }
        }
        std::vector<Vec3> cast;
        cast.reserve(candidate.ray.size());
        for (AtlasVec3 ray : candidate.ray) cast.push_back(cast_atlas_ray(ray));
        candidate.metrics = projective_cast_metrics(tri, cast);
        if (!candidate.metrics.valid) return candidate;
        for (const AtlasScalar& weight : candidate.weight)
            candidate.maximum_log_weight = std::max(
                candidate.maximum_log_weight,
                abs(log(weight)).convert_to<double>());
        candidate.valid = true;
        return candidate;
    };

    ++descriptors_tested;
    ++full_candidates_tested;
    const WideRayCandidate identity = make_candidate(
        AtlasVec3{}, -1, -1, 0, -1, false, true);
    WideRayCandidate winner;
    if (identity.valid) {
        winner = identity;
    } else {
        ++descriptors_tested;
        ++full_candidates_tested;
        const WideRayCandidate mean_candidate = make_candidate(
            vertex_mean, -1, -1, 0, -1, true, false);
        if (mean_candidate.valid) {
            winner = mean_candidate;
        } else {
            std::vector<Vec3> diagnostic_cast;
            diagnostic_cast.reserve(n);
            for (AtlasVec3 ray : input_ray)
                diagnostic_cast.push_back(cast_atlas_ray(ray));
            const ProjectiveCastMetrics diagnostic =
                projective_cast_metrics(tri, diagnostic_cast);
            std::vector<std::vector<int>> bad_adjacency(n);
            std::vector<unsigned char> marked(n, 0), bad_face(tri.faces.size(), 0);
            for (int edge = 0; edge < static_cast<int>(tri.edges.size()); ++edge) {
                if (diagnostic.edge_ulp_separation[edge] >= 64.0) continue;
                const int halfedge = tri.edges[edge].halfedge;
                const int first = tri.halfedges[halfedge].origin;
                const int second = tri.destination(halfedge);
                marked[first] = marked[second] = 1;
                bad_adjacency[first].push_back(second);
                bad_adjacency[second].push_back(first);
            }
            for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
                if (diagnostic.face_sine[face] > 1e-10 &&
                    diagnostic.face_margin[face] > 1e-10)
                    continue;
                bad_face[face] = 1;
                const auto vertex = tri.face_vertices(face);
                for (int corner = 0; corner < 3; ++corner) {
                    const int first = vertex[corner];
                    const int second = vertex[(corner + 1) % 3];
                    marked[first] = marked[second] = 1;
                    bad_adjacency[first].push_back(second);
                    bad_adjacency[second].push_back(first);
                }
            }
            struct Component {
                std::vector<int> vertex;
                int representative = -1;
                int bad_edges = 0;
                int bad_faces = 0;
                int worst_edge = -1;
                int worst_face = -1;
            };
            std::vector<Component> component;
            std::vector<int> component_of(n, -1);
            for (int seed = 0; seed < n; ++seed) {
                if (!marked[seed] || component_of[seed] >= 0) continue;
                const int index = static_cast<int>(component.size());
                component.push_back(Component{});
                std::deque<int> queue{seed};
                component_of[seed] = index;
                while (!queue.empty()) {
                    const int vertex = queue.front();
                    queue.pop_front();
                    component.back().vertex.push_back(vertex);
                    for (int adjacent : bad_adjacency[vertex])
                        if (component_of[adjacent] < 0) {
                            component_of[adjacent] = index;
                            queue.push_back(adjacent);
                        }
                }
                std::sort(component.back().vertex.begin(),
                          component.back().vertex.end());
                component.back().representative =
                    component.back().vertex.front();
            }
            for (int edge = 0; edge < static_cast<int>(tri.edges.size()); ++edge) {
                if (diagnostic.edge_ulp_separation[edge] >= 64.0) continue;
                const int halfedge = tri.edges[edge].halfedge;
                const int index = component_of[tri.halfedges[halfedge].origin];
                if (index >= 0) {
                    ++component[index].bad_edges;
                    const int previous=component[index].worst_edge;
                    if (previous<0 ||
                        std::tuple{diagnostic.edge_ulp_separation[edge],edge}<
                        std::tuple{diagnostic.edge_ulp_separation[previous],
                                   previous})
                        component[index].worst_edge=edge;
                }
            }
            for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
                if (!bad_face[face]) continue;
                const int index = component_of[tri.face_vertices(face)[0]];
                if (index >= 0) {
                    ++component[index].bad_faces;
                    const int previous=component[index].worst_face;
                    const auto score=[&](int item) {
                        return std::tuple{
                            std::min(diagnostic.face_sine[item]/1e-10,
                                     std::abs(diagnostic.face_margin[item])/
                                         1e-10),item};
                    };
                    if (previous<0 || score(face)<score(previous))
                        component[index].worst_face=face;
                }
            }
            std::sort(component.begin(), component.end(),
                [](const Component& first, const Component& second) {
                    return std::tuple{first.bad_edges, first.bad_faces,
                                      static_cast<int>(first.vertex.size()),
                                      -first.representative} >
                           std::tuple{second.bad_edges, second.bad_faces,
                                      static_cast<int>(second.vertex.size()),
                                      -second.representative};
                });
            conditioning_bad_components=static_cast<int>(component.size());
            std::vector<int> representative;
            std::vector<unsigned char> base_representative(n,0);
            std::vector<unsigned char> learned_representative(n,0);
            std::vector<int> representative_generation(n,-1);
            const auto add_representative = [&](int vertex) {
                if (std::find(representative.begin(),representative.end(),
                              vertex)==representative.end())
                    representative.push_back(vertex);
            };
            // Batch zero is exactly the original deterministic family: the
            // minimum vertex id of each top bad component.  Preserve it as a
            // strict subset.  Batch one adds the actual defect loci (both
            // endpoints of the worst cast edge, or the two lowest-id corners
            // of the worst face for a face-only component).  The later family
            // is therefore
            // a true extension, never a replacement of a previously tested
            // gauge.  The cap of sixteen here reserves at least eight of the
            // total twenty-four anchor slots for defects learned by full
            // candidate failures.
            for (int item=0;
                 item<static_cast<int>(component.size()) && item<8;++item) {
                add_representative(component[item].representative);
                base_representative[component[item].representative]=1;
            }
            // Preserve the old family exactly when fewer than two component
            // minima exist: promote endpoints of the globally worst cast
            // edges to base anchors before any extension vertices are added.
            std::vector<int> edge_order(tri.edges.size());
            std::iota(edge_order.begin(),edge_order.end(),0);
            std::sort(edge_order.begin(),edge_order.end(),
                      [&](int first,int second) {
                return std::tuple{
                           diagnostic.edge_ulp_separation[first],first}<
                       std::tuple{
                           diagnostic.edge_ulp_separation[second],second};
            });
            if (representative.size()<2)
                for (int edge:edge_order) {
                    const int halfedge=tri.edges[edge].halfedge;
                    add_representative(tri.halfedges[halfedge].origin);
                    add_representative(tri.destination(halfedge));
                    base_representative[tri.halfedges[halfedge].origin]=1;
                    base_representative[tri.destination(halfedge)]=1;
                    if (representative.size()>=2) break;
            }
            for (int item=0;
                 item<static_cast<int>(component.size()) && item<8;++item) {
                if (representative.size()>=16) break;
                if (component[item].worst_edge>=0) {
                    const int halfedge=
                        tri.edges[component[item].worst_edge].halfedge;
                    if (representative.size()<16)
                        add_representative(tri.halfedges[halfedge].origin);
                    if (representative.size()<16)
                        add_representative(tri.destination(halfedge));
                } else if (component[item].worst_face>=0) {
                    auto vertex=
                        tri.face_vertices(component[item].worst_face);
                    std::sort(vertex.begin(),vertex.end());
                    for (int corner=0;corner<2 &&
                                          representative.size()<16;++corner)
                        add_representative(vertex[corner]);
                }
            }
            if (representative.size() < 2)
                throw std::runtime_error(
                    "binary512 ray conditioner found fewer than two lobes");
            std::sort(representative.begin(), representative.end());
            conditioning_anchor_count=static_cast<int>(representative.size());
            for (int vertex:representative)
                representative_generation[vertex]=
                    base_representative[vertex]?0:1;
            if (std::getenv("REYA_RIVIN_TRACE"))
            {
                std::cerr << "binary512 ray conditioning diagnostic components="
                          << component.size() << " representatives="
                          << representative.size() << " min-ulp="
                          << diagnostic.minimum_edge_ulp_separation
                          << " min-sine=" << diagnostic.minimum_face_sine
                          << " min-support="
                          << diagnostic.minimum_radial_margin << " ids=";
                for (int vertex:representative)
                    std::cerr << vertex
                              << (base_representative[vertex]?'*':'+') << ',';
                std::cerr << '\n';
            }
            const auto better = [](const WideRayCandidate& first,
                                   const WideRayCandidate& second) {
                if (!second.valid) return first.valid;
                if (!first.valid) return false;
                const auto first_score = std::tuple{
                    first.metrics.minimum_edge_ulp_separation,
                    first.metrics.minimum_face_sine,
                    first.metrics.minimum_radial_margin,
                    -first.maximum_log_weight,
                    -std::abs(first.bias_exponent), -first.bias_exponent,
                    -first.first, -first.second};
                const auto second_score = std::tuple{
                    second.metrics.minimum_edge_ulp_separation,
                    second.metrics.minimum_face_sine,
                    second.metrics.minimum_radial_margin,
                    -second.maximum_log_weight,
                    -std::abs(second.bias_exponent), -second.bias_exponent,
                    -second.first, -second.second};
                return first_score > second_score;
            };
            const auto inverse_origin = [&](int first, int second,
                                            int bias_exponent) {
                if (bias_exponent == 0)
                    return AtlasScalar(0.5) *
                           (input_ray[first] + input_ray[second]);
                const int magnitude = std::abs(bias_exponent);
                const AtlasScalar small = ldexp(AtlasScalar(1), -magnitude);
                const AtlasScalar denominator = 1 + small;
                if (bias_exponent > 0)
                    return AtlasScalar(1) / denominator *
                           (input_ray[first] + small * input_ray[second]);
                return AtlasScalar(1) / denominator *
                       (small * input_ray[first] + input_ray[second]);
            };
            // A lobe point is a convex combination of two representative
            // rays, and every oriented face support is affine along that
            // segment.  Index the endpoint supports once.  If a face can
            // violate the interior tolerance, both endpoint supports must
            // lie in the corresponding threshold prefixes; all omitted
            // faces are already strict and remain strict when blended with
            // the strictly interior vertex mean.  The same computed normal
            // and length occur in every endpoint and direct support; dot
            // roundoff scales with the normal and cancels on division.  A
            // fixed 2^-400 absolute guard leaves over one hundred binary512
            // roundoff bits while remaining negligible beside 2^-200.  The
            // direct full check on every survivor/replay is the canary.
            const AtlasScalar support_guard=ldexp(AtlasScalar(1),-400);
            struct SupportBall {
                double center=0;
                double radius=0;
            };
            const auto support_ball = [](const AtlasScalar& value) {
                const double center=value.convert_to<double>();
                if (!std::isfinite(center))
                    return SupportBall{
                        center,std::numeric_limits<double>::infinity()};
                double radius=abs(value-AtlasScalar(center))
                                  .convert_to<double>();
                radius=std::nextafter(
                    radius,std::numeric_limits<double>::infinity());
                return SupportBall{center,radius};
            };
            const auto add_upward = [](double first,double second) {
                return std::nextafter(
                    first+second,std::numeric_limits<double>::infinity());
            };
            const auto multiply_upward = [](double first,double second) {
                return std::nextafter(
                    first*second,std::numeric_limits<double>::infinity());
            };
            const auto ball_product = [&](SupportBall first,
                                          SupportBall second) {
                const double center=first.center*second.center;
                double radius=multiply_upward(
                    std::abs(first.center),second.radius);
                radius=add_upward(
                    radius,multiply_upward(
                               std::abs(second.center),first.radius));
                radius=add_upward(
                    radius,multiply_upward(first.radius,second.radius));
                radius=add_upward(radius,coordinate_ulp(center));
                return SupportBall{center,radius};
            };
            const auto ball_sum = [&](SupportBall first,SupportBall second) {
                const double center=first.center+second.center;
                double radius=add_upward(first.radius,second.radius);
                radius=add_upward(radius,coordinate_ulp(center));
                return SupportBall{center,radius};
            };
            const auto ball_lower = [](SupportBall value) {
                return std::nextafter(
                    value.center-value.radius,
                    -std::numeric_limits<double>::infinity());
            };
            const auto ball_upper = [](SupportBall value) {
                return std::nextafter(
                    value.center+value.radius,
                    std::numeric_limits<double>::infinity());
            };
            const SupportBall guard_ball=support_ball(support_guard);
            const double guard_upper=ball_upper(guard_ball);
            const SupportBall tolerance_ball=support_ball(
                interior_tolerance);
            const double tolerance_upper=ball_upper(tolerance_ball);
            std::vector<AtlasScalar> mean_support(tri.faces.size());
            std::vector<SupportBall> mean_support_ball(
                tri.faces.size());
            std::vector<std::vector<AtlasScalar>> representative_support;
            std::vector<std::vector<SupportBall>>
                representative_support_ball;
            std::vector<std::vector<int>> support_order;
            std::vector<int> representative_slot(n,-1);
            bool support_index_valid=
                support_guard<interior_tolerance/1024;
            for (int face=0;face<static_cast<int>(tri.faces.size());++face) {
                const int anchor=tri.face_vertices(face)[0];
                mean_support[face]=AtlasScalar(orientation)*atlas_dot(
                    plane[face].normal,input_ray[anchor]-vertex_mean)/
                    plane[face].length;
                mean_support_ball[face]=support_ball(
                    mean_support[face]);
                if (!(mean_support[face]>interior_tolerance+support_guard))
                    support_index_valid=false;
            }
            const auto append_support_vertex = [&](int vertex) {
                if (representative_slot[vertex]>=0) return;
                const int slot=static_cast<int>(representative_support.size());
                representative_slot[vertex]=slot;
                representative_support.push_back(
                    std::vector<AtlasScalar>(tri.faces.size()));
                representative_support_ball.push_back(
                    std::vector<SupportBall>(tri.faces.size()));
                support_order.push_back(
                    std::vector<int>(tri.faces.size()));
                std::iota(support_order.back().begin(),
                          support_order.back().end(),0);
                for (int face=0;
                     face<static_cast<int>(tri.faces.size());++face) {
                    const int anchor=tri.face_vertices(face)[0];
                    representative_support[slot][face]=
                        AtlasScalar(orientation)*atlas_dot(
                            plane[face].normal,
                            input_ray[anchor]-
                                input_ray[vertex])/
                        plane[face].length;
                    representative_support_ball[slot][face]=
                        support_ball(
                            representative_support[slot][face]);
                    if (representative_support[slot][face]<-support_guard)
                        support_index_valid=false;
                }
                std::sort(support_order[slot].begin(),
                          support_order[slot].end(),
                          [&](int first,int second) {
                    if (representative_support[slot][first]!=
                        representative_support[slot][second])
                        return representative_support[slot][first]<
                               representative_support[slot][second];
                    return first<second;
                });
            };
            for (int vertex:representative) append_support_vertex(vertex);
            if (std::getenv("REYA_RIVIN_TRACE"))
                std::cerr << "binary512 ray conditioning support-index valid="
                          << support_index_valid << " guard="
                          << support_guard << '\n';
            if (!support_index_valid)
                support_quarantined_faces=
                    static_cast<int>(tri.faces.size());
            const auto support_prefix_size = [&](int slot,
                                                  AtlasScalar threshold) {
                const auto& order=support_order[slot];
                int low=0,high=static_cast<int>(order.size());
                while (low<high) {
                    const int middle=low+(high-low)/2;
                    if (representative_support[slot][order[middle]]<=threshold)
                        low=middle+1;
                    else high=middle;
                }
                return low;
            };
            std::vector<double> filtered_eta_upper(tri.faces.size());
            const auto interiorize_lobe_pair = [&](int first,int second,
                                                   int bias) {
                const AtlasVec3 point=inverse_origin(first,second,bias);
                if (!support_index_valid)
                    return interiorize_lobe_point(point);
                AtlasScalar first_weight=AtlasScalar(0.5);
                AtlasScalar second_weight=AtlasScalar(0.5);
                if (bias!=0) {
                    const AtlasScalar small=ldexp(
                        AtlasScalar(1),-std::abs(bias));
                    const AtlasScalar denominator=1+small;
                    if (bias>0) {
                        first_weight=1/denominator;
                        second_weight=small/denominator;
                    } else {
                        first_weight=small/denominator;
                        second_weight=1/denominator;
                    }
                }
                const int first_slot=representative_slot[first];
                const int second_slot=representative_slot[second];
                if (first_slot<0 || second_slot<0 ||
                    !(first_weight>0) || !(second_weight>0))
                    return interiorize_lobe_point(point);
                const AtlasScalar guarded_tolerance=
                    interior_tolerance+support_guard;
                const AtlasScalar first_threshold=
                    (guarded_tolerance+
                     second_weight*support_guard)/first_weight;
                const AtlasScalar second_threshold=
                    (guarded_tolerance+
                     first_weight*support_guard)/second_weight;
                const int first_count=support_prefix_size(
                    first_slot,first_threshold);
                const int second_count=support_prefix_size(
                    second_slot,second_threshold);
                const bool scan_first=first_count<=second_count;
                const int scan_slot=scan_first?first_slot:second_slot;
                const int other_slot=scan_first?second_slot:first_slot;
                const int scan_count=scan_first?first_count:second_count;
                maximum_support_prefix=std::max(
                    maximum_support_prefix,scan_count);
                // A crowded lobe can put thousands of remote faces into an
                // endpoint prefix.  In that case, scan every face in binary64
                // ball arithmetic and evaluate only faces whose rigorous eta
                // upper bound can cross the current exact dyadic blend.  A
                // larger ratio below that blend cannot change the selected
                // exponent.  Each cached support ball includes its exact
                // binary512-to-binary64 cast residual, and the point interval
                // is enlarged by support_guard to cover the cached-affine vs.
                // direct-dot evaluation order.  Hence a skipped face cannot
                // change the exact dyadic exponent.
                if (scan_count>512) {
                    ++filtered_descriptors;
                    const SupportBall first_weight_ball=
                        support_ball(first_weight);
                    const SupportBall second_weight_ball=
                        support_ball(second_weight);
                    int largest_face=-1;
                    double largest_upper=0;
                    for (int face=0;
                         face<static_cast<int>(tri.faces.size());++face) {
                        SupportBall point_ball=ball_sum(
                            ball_product(
                                first_weight_ball,
                                representative_support_ball[
                                    first_slot][face]),
                            ball_product(
                                second_weight_ball,
                                representative_support_ball[
                                    second_slot][face]));
                        point_ball.radius=add_upward(
                            point_ball.radius,guard_upper);
                        const double point_lower=ball_lower(point_ball);
                        const double numerator=std::nextafter(
                            tolerance_upper-point_lower,
                            std::numeric_limits<double>::infinity());
                        double upper=0;
                        if (numerator>0) {
                            const double denominator=std::nextafter(
                                ball_lower(mean_support_ball[face])-
                                    point_lower,
                                -std::numeric_limits<double>::infinity());
                            upper=denominator>0?
                                std::nextafter(
                                    numerator/denominator,
                                    std::numeric_limits<double>::infinity()):
                                std::numeric_limits<double>::infinity();
                        }
                        filtered_eta_upper[face]=upper;
                        if (largest_face<0 || upper>largest_upper) {
                            largest_face=face;
                            largest_upper=upper;
                        }
                    }
                    AtlasScalar required_eta=0;
                    bool found_violation=false;
                    const auto evaluate_face = [&](int face) {
                        ++filtered_exact_faces;
                        const int anchor=tri.face_vertices(face)[0];
                        const AtlasScalar point_margin=
                            AtlasScalar(orientation)*atlas_dot(
                                plane[face].normal,
                                input_ray[anchor]-point)/
                            plane[face].length;
                        if (point_margin>interior_tolerance) return true;
                        found_violation=true;
                        const AtlasScalar mean_margin=mean_support[face];
                        if (!(mean_margin>interior_tolerance) ||
                            !(mean_margin>point_margin))
                            return false;
                        required_eta=std::max(
                            required_eta,
                            (interior_tolerance-point_margin)/
                                (mean_margin-point_margin));
                        return true;
                    };
                    if (largest_face>=0 && largest_upper>0 &&
                        !evaluate_face(largest_face))
                        return InteriorizedPoint{};
                    const auto dyadic_threshold = [&] {
                        AtlasScalar eta=1;
                        int exponent=0;
                        while (exponent<512 && eta/2>required_eta) {
                            eta/=2;
                            ++exponent;
                        }
                        return std::ldexp(1.0,-exponent);
                    };
                    double exact_threshold=found_violation?
                        dyadic_threshold():0.0;
                    for (int face=0;
                         face<static_cast<int>(tri.faces.size());++face) {
                        if (face==largest_face ||
                            (found_violation?
                                filtered_eta_upper[face]<exact_threshold:
                                filtered_eta_upper[face]<=0.0))
                            continue;
                        if (!evaluate_face(face))
                            return InteriorizedPoint{};
                        if (found_violation)
                            exact_threshold=dyadic_threshold();
                    }
                    if (!found_violation)
                        return InteriorizedPoint{point,-1,true};
                    if (!(required_eta<1)) return InteriorizedPoint{};
                    AtlasScalar eta=1;
                    int exponent=0;
                    while (exponent<512 && eta/2>required_eta) {
                        eta/=2;
                        ++exponent;
                    }
                    return InteriorizedPoint{
                        (1-eta)*point+eta*vertex_mean,exponent,true};
                }
                const AtlasScalar other_threshold=
                    scan_first?second_threshold:first_threshold;
                AtlasScalar required_eta=0;
                bool found_violation=false;
                for (int index=0;index<scan_count;++index) {
                    const int face=support_order[scan_slot][index];
                    if (representative_support[other_slot][face]>
                        other_threshold)
                        continue;
                    const int anchor=tri.face_vertices(face)[0];
                    const AtlasScalar point_margin=
                        AtlasScalar(orientation)*atlas_dot(
                            plane[face].normal,input_ray[anchor]-point)/
                        plane[face].length;
                    if (point_margin>interior_tolerance) continue;
                    found_violation=true;
                    const AtlasScalar mean_margin=mean_support[face];
                    if (!(mean_margin>interior_tolerance) ||
                        !(mean_margin>point_margin))
                        return InteriorizedPoint{};
                    required_eta=std::max(
                        required_eta,
                        (interior_tolerance-point_margin)/
                            (mean_margin-point_margin));
                }
                if (!found_violation)
                    return InteriorizedPoint{point,-1,true};
                if (!(required_eta<1)) return InteriorizedPoint{};
                AtlasScalar eta=1;
                int exponent=0;
                while (exponent<512 && eta/2>required_eta) {
                    eta/=2;
                    ++exponent;
                }
                return InteriorizedPoint{
                    (1-eta)*point+eta*vertex_mean,exponent,true};
            };
            // Most dyadic descriptors in a crowded lobe family fail on the
            // same handful of cast edges/faces.  A sparse witness failure is
            // a necessary-condition failure of the unchanged full gate, so
            // it may safely reject a descriptor.  Any survivor is still run
            // through make_candidate; a full failure contributes its exact
            // deterministic argmin witnesses.  Consequently no valid gauge
            // is skipped and the first certified predicted-radius shell and
            // its existing tie-break remain unchanged.
            std::vector<int> witness_edge,witness_face;
            std::vector<int> learned_anchor_vertex;
            const auto add_witness = [](std::vector<int>& witness,int item) {
                if (item>=0 && std::find(witness.begin(),witness.end(),item)==
                                   witness.end())
                    witness.push_back(item);
            };
            if (!diagnostic.edge_ulp_separation.empty())
                add_witness(witness_edge,static_cast<int>(std::distance(
                    diagnostic.edge_ulp_separation.begin(),
                    std::min_element(diagnostic.edge_ulp_separation.begin(),
                                     diagnostic.edge_ulp_separation.end()))));
            if (!diagnostic.face_sine.empty())
                add_witness(witness_face,static_cast<int>(std::distance(
                    diagnostic.face_sine.begin(),
                    std::min_element(diagnostic.face_sine.begin(),
                                     diagnostic.face_sine.end()))));
            if (!diagnostic.face_margin.empty()) {
                int minimum_absolute=0;
                for (int face=1;
                     face<static_cast<int>(diagnostic.face_margin.size());
                     ++face)
                    if (std::tuple{std::abs(diagnostic.face_margin[face]),face}<
                        std::tuple{std::abs(
                            diagnostic.face_margin[minimum_absolute]),
                                   minimum_absolute})
                        minimum_absolute=face;
                add_witness(witness_face,minimum_absolute);
            }
            std::vector<Vec3> witness_cast(n);
            std::vector<int> witness_generation(n,-1);
            int current_generation=0;
            const auto witness_passes = [&](AtlasVec3 origin,int first) {
                ++current_generation;
                const AtlasScalar origin_squared=atlas_dot(origin,origin);
                if (!(origin_squared<1)) return false;
                const AtlasScalar denominator=
                    1+sqrt(AtlasScalar(1)-origin_squared);
                const AtlasVec3 center=-AtlasScalar(1)/denominator*origin;
                const AtlasScalar center_squared=atlas_dot(center,center);
                bool kernel_valid=true;
                const auto boosted = [&](int vertex) {
                    const AtlasScalar ray_center=
                        atlas_dot(input_ray[vertex],center);
                    AtlasScalar weight=
                        1+center_squared+2*ray_center;
                    if (!(weight>0)) {
                        kernel_valid=false;
                        return AtlasVec3{};
                    }
                    const AtlasScalar radial=1-center_squared;
                    const AtlasScalar axial=2*(1+ray_center);
                    const AtlasVec3 spatial=
                        radial*input_ray[vertex]+axial*center;
                    AtlasVec3 ray=AtlasScalar(1)/weight*spatial;
                    const AtlasScalar length=atlas_norm(ray);
                    if (!(length>0)) {
                        kernel_valid=false;
                        return AtlasVec3{};
                    }
                    return AtlasScalar(1)/length*ray;
                };
                AtlasVec3 z=boosted(first);
                if (!kernel_valid) return false;
                z=atlas_normalized(z);
                AtlasScalar best_tangent_squared=-1;
                int phase=-1;
                AtlasVec3 tangent{};
                for (int adjacent:neighbor[first]) {
                    const AtlasVec3 adjacent_ray=boosted(adjacent);
                    if (!kernel_valid) return false;
                    const AtlasVec3 trial=adjacent_ray-
                        atlas_dot(adjacent_ray,z)*z;
                    const AtlasScalar trial_squared=atlas_dot(trial,trial);
                    if (trial_squared>best_tangent_squared ||
                        (trial_squared==best_tangent_squared &&
                         (phase<0 || adjacent<phase))) {
                        best_tangent_squared=trial_squared;
                        phase=adjacent;
                        tangent=trial;
                    }
                }
                if (!(best_tangent_squared>0) || phase<0) return false;
                const AtlasVec3 x=atlas_normalized(tangent);
                const AtlasVec3 y=atlas_normalized(atlas_cross(z,x));
                const AtlasScalar orthogonality=std::max({
                    abs(atlas_dot(x,x)-1),abs(atlas_dot(y,y)-1),
                    abs(atlas_dot(z,z)-1),abs(atlas_dot(x,y)),
                    abs(atlas_dot(y,z)),abs(atlas_dot(z,x))});
                const AtlasScalar determinant=atlas_dot(x,atlas_cross(y,z));
                if (orthogonality>ldexp(AtlasScalar(1),-400) ||
                    !(determinant>0))
                    return false;
                const auto cast_vertex = [&](int vertex) {
                    if (witness_generation[vertex]==current_generation)
                        return witness_cast[vertex];
                    AtlasVec3 ray=boosted(vertex);
                    if (!kernel_valid) return Vec3{};
                    ray={atlas_dot(x,ray),atlas_dot(y,ray),atlas_dot(z,ray)};
                    const AtlasScalar length=atlas_norm(ray);
                    if (!(length>0)) {
                        kernel_valid=false;
                        return Vec3{};
                    }
                    witness_cast[vertex]=
                        cast_atlas_ray(AtlasScalar(1)/length*ray);
                    witness_generation[vertex]=current_generation;
                    return witness_cast[vertex];
                };
                for (int edge:witness_edge) {
                    const int halfedge=tri.edges[edge].halfedge;
                    const Vec3 a=cast_vertex(
                        tri.halfedges[halfedge].origin);
                    const Vec3 b=cast_vertex(tri.destination(halfedge));
                    if (!kernel_valid ||
                        !std::isfinite(a.x+a.y+a.z+b.x+b.y+b.z))
                        return false;
                    const double separation=std::max({
                        std::abs(a.x-b.x)/std::max(
                            coordinate_ulp(a.x),coordinate_ulp(b.x)),
                        std::abs(a.y-b.y)/std::max(
                            coordinate_ulp(a.y),coordinate_ulp(b.y)),
                        std::abs(a.z-b.z)/std::max(
                            coordinate_ulp(a.z),coordinate_ulp(b.z))});
                    if (!(separation>=64.0)) return false;
                }
                bool positive_support=true,negative_support=true;
                for (int face:witness_face) {
                    const auto vertex=tri.face_vertices(face);
                    const Vec3 a=cast_vertex(vertex[0]);
                    const Vec3 b=cast_vertex(vertex[1]);
                    const Vec3 c=cast_vertex(vertex[2]);
                    if (!kernel_valid ||
                        !std::isfinite(a.x+a.y+a.z+b.x+b.y+b.z+
                                       c.x+c.y+c.z))
                        return false;
                    const Vec3 ab=b-a,ac=c-a;
                    const double ab_length=norm(ab),ac_length=norm(ac);
                    const Vec3 normal=cross(ab,ac);
                    const double normal_length=norm(normal);
                    if (!(ab_length>0.0) || !(ac_length>0.0) ||
                        !(normal_length>0.0) ||
                        !std::isfinite(
                            ab_length+ac_length+normal_length))
                        return false;
                    const double sine=
                        normal_length/(ab_length*ac_length);
                    if (!(sine>1e-10)) return false;
                    const double margin=dot(normal,a)/normal_length;
                    positive_support=positive_support && margin>1e-12;
                    negative_support=negative_support && -margin>1e-12;
                }
                return positive_support || negative_support;
            };
            const auto learn_failure = [&](const WideRayCandidate& candidate) {
                bool learned=false;
                const auto learn=[&](std::vector<int>& witness,int item,
                                     const char* kind) {
                    const std::size_t before=witness.size();
                    add_witness(witness,item);
                    learned=learned || witness.size()!=before;
                    if (witness.size()!=before) {
                        if (kind[0]=='e') {
                            const int halfedge=tri.edges[item].halfedge;
                            learned_anchor_vertex.push_back(
                                tri.halfedges[halfedge].origin);
                            learned_anchor_vertex.push_back(
                                tri.destination(halfedge));
                        } else {
                            const auto vertex=tri.face_vertices(item);
                            learned_anchor_vertex.insert(
                                learned_anchor_vertex.end(),vertex.begin(),
                                vertex.end());
                        }
                    }
                    if (witness.size()!=before &&
                        std::getenv("REYA_RIVIN_TRACE")) {
                        std::cerr << "binary512 ray witness learned " << kind
                                  << '=' << item << " vertices=";
                        if (kind[0]=='e') {
                            const int halfedge=tri.edges[item].halfedge;
                            std::cerr << tri.halfedges[halfedge].origin << ','
                                      << tri.destination(halfedge);
                        } else {
                            auto vertex=tri.face_vertices(item);
                            std::sort(vertex.begin(),vertex.end());
                            std::cerr << vertex[0] << ',' << vertex[1] << ','
                                      << vertex[2];
                        }
                        std::cerr << " failed-pair=" << candidate.first << ','
                                  << candidate.second << " bias="
                                  << candidate.bias_exponent << '\n';
                    }
                };
                if (!candidate.metrics.edge_ulp_separation.empty()) {
                    const int edge=static_cast<int>(std::distance(
                        candidate.metrics.edge_ulp_separation.begin(),
                        std::min_element(
                            candidate.metrics.edge_ulp_separation.begin(),
                            candidate.metrics.edge_ulp_separation.end())));
                    if (candidate.metrics.edge_ulp_separation[edge]<64.0)
                        learn(witness_edge,edge,"edge");
                }
                if (!candidate.metrics.face_sine.empty()) {
                    const int face=static_cast<int>(std::distance(
                        candidate.metrics.face_sine.begin(),
                        std::min_element(candidate.metrics.face_sine.begin(),
                                         candidate.metrics.face_sine.end())));
                    if (!(candidate.metrics.face_sine[face]>1e-10))
                        learn(witness_face,face,"face");
                }
                if (!candidate.metrics.face_margin.empty()) {
                    const auto minimum=std::min_element(
                        candidate.metrics.face_margin.begin(),
                        candidate.metrics.face_margin.end());
                    const auto maximum=std::max_element(
                        candidate.metrics.face_margin.begin(),
                        candidate.metrics.face_margin.end());
                    if (!(*minimum>1e-12)) {
                        const int minimum_face=static_cast<int>(std::distance(
                            candidate.metrics.face_margin.begin(),minimum));
                        learn(witness_face,minimum_face,"face");
                        if (*minimum<-1e-12 && *maximum>1e-12)
                            learn(witness_face,static_cast<int>(std::distance(
                                candidate.metrics.face_margin.begin(),maximum)),
                                  "face");
                    }
                }
                if (!learned)
                    throw std::runtime_error(
                        "binary512 ray witness learner made no progress");
            };
            const auto evaluate_descriptor = [&](AtlasVec3 origin,int first,
                                                 int second,int bias,
                                                 int blend) {
                ++descriptors_tested;
                if (std::getenv("REYA_RIVIN_TRACE") &&
                    (descriptors_tested==3 || descriptors_tested%256==0))
                    std::cerr << "binary512 ray conditioning progress descriptors="
                              << descriptors_tested << " screened="
                              << screened_out << " full="
                              << full_candidates_tested << " witnesses="
                              << witness_edge.size() << '+'
                              << witness_face.size() << " prefix-max="
                              << maximum_support_prefix << " quarantine="
                              << support_quarantined_faces
                              << " filter=" << filtered_descriptors << '/'
                              << filtered_exact_faces << " elapsed="
                              << std::chrono::duration<double>(
                                     std::chrono::steady_clock::now()-
                                     conditioning_started).count() << '\n';
                if (!witness_passes(origin,first)) {
                    ++screened_out;
                    return WideRayCandidate{};
                }
                ++full_candidates_tested;
                WideRayCandidate candidate=make_candidate(
                    origin,first,second,bias,blend,false,false);
                if (!candidate.valid) learn_failure(candidate);
                return candidate;
            };
            AtlasScalar minimum_scale=input_scale.front();
            AtlasScalar maximum_scale=input_scale.front();
            for (const AtlasScalar& scale:input_scale) {
                if (scale<minimum_scale) minimum_scale=scale;
                if (scale>maximum_scale) maximum_scale=scale;
            }
            const double span_bits=
                ((maximum_scale-minimum_scale)/log(AtlasScalar(2)))
                    .convert_to<double>();
            int maximum_bias=
                static_cast<int>(std::ceil(std::max(0.0,span_bits)))+32;
            maximum_bias=std::clamp(maximum_bias,32,512);
            const AtlasScalar log_two=log(AtlasScalar(2));
            const auto pair_in_batch = [&](int first,int second,int batch) {
                return std::max(representative_generation[first],
                                representative_generation[second])==batch;
            };
            struct LobePair {
                int first=-1;
                int second=-1;
                int predicted_bias=0;
                std::vector<unsigned char> tested;
            };
            // Equal two-lobe gauges are tested first in each staged family.
            // If they fail, search deterministic integer dyadic shells around
            // each pair's predicted balance and stop at the first certified
            // predicted-radius shell, scoring that entire shell.  Batch zero
            // is byte-for-byte the old anchor-pair family; batch one contains
            // only pairs introduced by defect-local extension vertices.
            const auto search_batch = [&](int batch) {
                WideRayCandidate batch_winner;
                std::vector<std::array<int,2>> batch_pair;
                for (std::size_t first_item=0;
                     first_item<representative.size();++first_item)
                    for (std::size_t second_item=first_item+1;
                         second_item<representative.size();++second_item) {
                        const int first=std::min(
                            representative[first_item],
                            representative[second_item]);
                        const int second=std::max(
                            representative[first_item],
                            representative[second_item]);
                        if (!pair_in_batch(first,second,batch)) continue;
                        batch_pair.push_back({first,second});
                    }
                std::sort(batch_pair.begin(),batch_pair.end());
                batch_pair.erase(
                    std::unique(batch_pair.begin(),batch_pair.end()),
                    batch_pair.end());
                conditioning_pair_count+=
                    static_cast<int>(batch_pair.size());
                const int equal_pairs=static_cast<int>(batch_pair.size());
                for (const auto endpoints:batch_pair) {
                        const int first=endpoints[0];
                        const int second=endpoints[1];
                        const InteriorizedPoint interior=
                            interiorize_lobe_pair(first,second,0);
                        if (!interior.valid) continue;
                        WideRayCandidate candidate=evaluate_descriptor(
                            interior.value,first,second,0,
                            interior.dyadic_exponent);
                        if (better(candidate,batch_winner))
                            batch_winner=std::move(candidate);
                }
                if (batch_winner.valid) return batch_winner;
                std::vector<LobePair> pair;
                for (const auto endpoints:batch_pair) {
                        const int first=endpoints[0];
                        const int second=endpoints[1];
                        int predicted=static_cast<int>(std::llround(
                            ((input_scale[second]-input_scale[first])/log_two)
                                .convert_to<double>()));
                        predicted=std::clamp(
                            predicted,-maximum_bias,maximum_bias);
                        LobePair value;
                        value.first=first;
                        value.second=second;
                        value.predicted_bias=predicted;
                        value.tested.assign(2*maximum_bias+1,0);
                        value.tested[maximum_bias]=1;
                        pair.push_back(std::move(value));
                }
                if (std::getenv("REYA_RIVIN_TRACE"))
                    std::cerr << "binary512 ray conditioning batch=" << batch
                              << " pairs=" << pair.size()
                              << " equal=" << equal_pairs
                              << " span-bits=" << span_bits
                              << " maximum-bias=" << maximum_bias << '\n';
                for (int radius=0;
                     radius<=2*maximum_bias && !batch_winner.valid;++radius) {
                    WideRayCandidate shell_winner;
                    for (auto& item:pair) {
                        const std::array<int,2> trial={
                            item.predicted_bias-radius,
                            item.predicted_bias+radius};
                        for (int direction=0;
                             direction<(radius==0?1:2);++direction) {
                            const int bias=trial[direction];
                            if (bias< -maximum_bias || bias>maximum_bias)
                                continue;
                            const int slot=bias+maximum_bias;
                            if (item.tested[slot]) continue;
                            item.tested[slot]=1;
                            const InteriorizedPoint interior=
                                interiorize_lobe_pair(
                                    item.first,item.second,bias);
                            if (!interior.valid) continue;
                            WideRayCandidate candidate=evaluate_descriptor(
                                interior.value,item.first,item.second,bias,
                                interior.dyadic_exponent);
                            if (better(candidate,shell_winner))
                                shell_winner=std::move(candidate);
                        }
                    }
                    if (shell_winner.valid)
                        batch_winner=std::move(shell_winner);
                }
                return batch_winner;
            };
            winner=search_batch(0);
            if (!winner.valid) winner=search_batch(1);
            if (!winner.valid) {
                std::vector<int> learned_vertex=learned_anchor_vertex;
                std::sort(learned_vertex.begin(),learned_vertex.end());
                learned_vertex.erase(
                    std::unique(learned_vertex.begin(),learned_vertex.end()),
                    learned_vertex.end());
                std::vector<int> appended;
                for (int vertex:learned_vertex) {
                    if (representative_slot[vertex]>=0) continue;
                    if (representative.size()>=24) break;
                    representative.push_back(vertex);
                    learned_representative[vertex]=1;
                    representative_generation[vertex]=2;
                    append_support_vertex(vertex);
                    appended.push_back(vertex);
                }
                std::sort(representative.begin(),representative.end());
                conditioning_anchor_count=
                    static_cast<int>(representative.size());
                if (!support_index_valid)
                    support_quarantined_faces=
                        static_cast<int>(tri.faces.size());
                if (std::getenv("REYA_RIVIN_TRACE")) {
                    std::cerr << "binary512 ray conditioning learned-batch anchors=";
                    for (int vertex:appended) std::cerr << vertex << ',';
                    std::cerr << " total=" << representative.size() << '\n';
                }
                const std::size_t edge_snapshot=witness_edge.size();
                const std::size_t face_snapshot=witness_face.size();
                if (!appended.empty()) winner=search_batch(2);
                // One bounded continuation admits at most two canonical
                // anchors from each newly exposed witness component.  An
                // edge-bearing component contributes the endpoints of its
                // worst baseline-ULP edge; a face-only component contributes
                // its minimum- and maximum-scale vertices.  Generation three
                // then contains only pairs touching one of these new anchors.
                // No earlier pair is repeated, and later failures are reported
                // as exhaustion of this finite two-lobe family rather than
                // triggering unbounded anchor growth.
                if (!winner.valid &&
                    (witness_edge.size()>edge_snapshot ||
                     witness_face.size()>face_snapshot)) {
                    std::vector<std::vector<int>> learned_neighbor(n);
                    std::vector<unsigned char> learned_active(n,0);
                    const auto connect = [&](int first,int second) {
                        learned_active[first]=1;
                        learned_active[second]=1;
                        learned_neighbor[first].push_back(second);
                        learned_neighbor[second].push_back(first);
                    };
                    for (std::size_t item=edge_snapshot;
                         item<witness_edge.size();++item) {
                        const int halfedge=
                            tri.edges[witness_edge[item]].halfedge;
                        connect(tri.halfedges[halfedge].origin,
                                tri.destination(halfedge));
                    }
                    for (std::size_t item=face_snapshot;
                         item<witness_face.size();++item) {
                        const auto vertex=
                            tri.face_vertices(witness_face[item]);
                        connect(vertex[0],vertex[1]);
                        connect(vertex[0],vertex[2]);
                    }
                    struct LearnedComponent {
                        std::vector<int> vertex;
                        int worst_edge=-1;
                    };
                    std::vector<LearnedComponent> learned_component;
                    std::vector<int> component_index(n,-1);
                    for (int seed=0;seed<n;++seed) {
                        if (!learned_active[seed] ||
                            component_index[seed]>=0)
                            continue;
                        const int index=static_cast<int>(
                            learned_component.size());
                        learned_component.push_back({});
                        std::deque<int> queue{seed};
                        component_index[seed]=index;
                        while (!queue.empty()) {
                            const int vertex=queue.front();
                            queue.pop_front();
                            learned_component[index].vertex.push_back(vertex);
                            for (int adjacent:learned_neighbor[vertex])
                                if (component_index[adjacent]<0) {
                                    component_index[adjacent]=index;
                                    queue.push_back(adjacent);
                                }
                        }
                        std::sort(learned_component[index].vertex.begin(),
                                  learned_component[index].vertex.end());
                    }
                    conditioning_continuation_components=
                        static_cast<int>(learned_component.size());
                    for (std::size_t item=edge_snapshot;
                         item<witness_edge.size();++item) {
                        const int edge=witness_edge[item];
                        const int halfedge=tri.edges[edge].halfedge;
                        const int index=component_index[
                            tri.halfedges[halfedge].origin];
                        const int previous=
                            learned_component[index].worst_edge;
                        if (previous<0 ||
                            std::tuple{
                                diagnostic.edge_ulp_separation[edge],edge}<
                            std::tuple{
                                diagnostic.edge_ulp_separation[previous],
                                previous})
                            learned_component[index].worst_edge=edge;
                    }
                    std::vector<int> continuation_anchor;
                    for (const auto& component:learned_component) {
                        if (component.worst_edge>=0) {
                            const int halfedge=
                                tri.edges[component.worst_edge].halfedge;
                            continuation_anchor.push_back(
                                tri.halfedges[halfedge].origin);
                            continuation_anchor.push_back(
                                tri.destination(halfedge));
                            continue;
                        }
                        int minimum=component.vertex.front();
                        int maximum=component.vertex.front();
                        for (int vertex:component.vertex) {
                            if (input_scale[vertex]<input_scale[minimum] ||
                                (input_scale[vertex]==input_scale[minimum] &&
                                 vertex<minimum))
                                minimum=vertex;
                            if (input_scale[vertex]>input_scale[maximum] ||
                                (input_scale[vertex]==input_scale[maximum] &&
                                 vertex<maximum))
                                maximum=vertex;
                        }
                        continuation_anchor.push_back(minimum);
                        continuation_anchor.push_back(maximum);
                    }
                    std::sort(continuation_anchor.begin(),
                              continuation_anchor.end());
                    continuation_anchor.erase(
                        std::unique(continuation_anchor.begin(),
                                    continuation_anchor.end()),
                        continuation_anchor.end());
                    std::vector<int> continuation_appended;
                    for (int vertex:continuation_anchor) {
                        if (representative_slot[vertex]>=0) continue;
                        if (representative.size()>=24) break;
                        representative.push_back(vertex);
                        learned_representative[vertex]=1;
                        representative_generation[vertex]=3;
                        append_support_vertex(vertex);
                        continuation_appended.push_back(vertex);
                    }
                    std::sort(representative.begin(),representative.end());
                    conditioning_anchor_count=
                        static_cast<int>(representative.size());
                    if (!support_index_valid)
                        support_quarantined_faces=
                            static_cast<int>(tri.faces.size());
                    if (std::getenv("REYA_RIVIN_TRACE")) {
                        std::cerr << "binary512 ray conditioning continuation"
                                  << " components="
                                  << learned_component.size()
                                  << " anchors=";
                        for (int vertex:continuation_appended)
                            std::cerr << vertex << ',';
                        std::cerr << " total=" << representative.size()
                                  << '\n';
                    }
                    if (!continuation_appended.empty())
                        winner=search_batch(3);
                }
            }
        }
    }
    if (!winner.valid) {
        if (std::getenv("REYA_RIVIN_TRACE"))
            std::cerr << "binary512 ray conditioning exhausted descriptors="
                      << descriptors_tested << " screened=" << screened_out
                      << " full=" << full_candidates_tested
                      << " components=" << conditioning_bad_components << '+'
                      << conditioning_continuation_components
                      << " anchors=" << conditioning_anchor_count
                      << " pairs=" << conditioning_pair_count
                      << " prefix-max=" << maximum_support_prefix
                      << " filter=" << filtered_descriptors << '/'
                      << filtered_exact_faces << " seconds="
                      << std::chrono::duration<double>(
                             std::chrono::steady_clock::now()-
                             conditioning_started).count() << '\n';
        throw std::runtime_error(
            "bounded binary512 two-lobe gauge family exhausted without a "
            "safe binary64 cast");
    }
    // Recompute the selected candidate from its exact deterministic data;
    // candidate scoring never becomes the authoritative carrier.
    AtlasVec3 inverse_origin{};
    if (winner.mean) inverse_origin = vertex_mean;
    else if (!winner.identity) {
        if (winner.bias_exponent == 0)
            inverse_origin = AtlasScalar(0.5) *
                (input_ray[winner.first] + input_ray[winner.second]);
        else {
            const int magnitude = std::abs(winner.bias_exponent);
            const AtlasScalar small = ldexp(AtlasScalar(1), -magnitude);
            const AtlasScalar denominator = 1 + small;
            if (winner.bias_exponent > 0)
                inverse_origin = AtlasScalar(1) / denominator *
                    (input_ray[winner.first] + small * input_ray[winner.second]);
            else
                inverse_origin = AtlasScalar(1) / denominator *
                    (small * input_ray[winner.first] + input_ray[winner.second]);
        }
        const InteriorizedPoint interior =
            interiorize_lobe_point(inverse_origin);
        if (!interior.valid ||
            interior.dyadic_exponent != winner.interior_blend_exponent)
            throw std::runtime_error(
                "binary512 projective ray interior replay was not deterministic");
        inverse_origin = interior.value;
    }
    ++full_candidates_tested;
    winner = make_candidate(
        inverse_origin, winner.first, winner.second, winner.bias_exponent,
        winner.interior_blend_exponent, winner.mean,
        winner.identity);
    if (!winner.valid)
        throw std::runtime_error(
            "binary512 projective ray conditioning replay was not deterministic");

    ProjectiveRayConditioning result;
    result.applied = !winner.identity;
    result.lobe_a = winner.first;
    result.lobe_b = winner.second;
    result.phase_vertex = winner.phase_vertex;
    result.bias_exponent = winner.bias_exponent;
    result.interior_blend_exponent = winner.interior_blend_exponent;
    result.candidates_tested = descriptors_tested;
    result.center = cast_atlas_ray(winner.center);
    for (int row = 0; row < 3; ++row)
        result.rotation[row] = cast_atlas_ray(winner.rotation[row]);
    result.minimum_edge_ulp_separation =
        winner.metrics.minimum_edge_ulp_separation;
    result.minimum_face_sine = winner.metrics.minimum_face_sine;
    result.minimum_radial_margin = winner.metrics.minimum_radial_margin;
    result.rotation_orthogonality_residual =
        winner.rotation_orthogonality_residual.convert_to<double>();
    result.rotation_determinant =
        winner.rotation_determinant.convert_to<double>();
    result.sphere.reserve(n);
    for (AtlasVec3 ray : winner.ray)
        result.sphere.push_back(cast_atlas_ray(ray));
    std::vector<AtlasScalar> conditioned_scale(n);
    AtlasScalar scale_origin = 0;
    for (int vertex = 0; vertex < n; ++vertex) {
        conditioned_scale[vertex] =
            input_scale[vertex] - log(winner.weight[vertex]);
        scale_origin += conditioned_scale[vertex];
    }
    scale_origin /= n;
    result.scale.resize(n);
    for (int vertex = 0; vertex < n; ++vertex) {
        const AtlasScalar normalized_scale =
            conditioned_scale[vertex] - scale_origin;
        result.scale[vertex] = normalized_scale.convert_to<double>();
        if (!std::isfinite(result.scale[vertex]))
            throw std::runtime_error(
                "binary512 conditioned projective scale overflowed");
        result.maximum_scale_cast_error = std::max(
            result.maximum_scale_cast_error,
            abs(normalized_scale - AtlasScalar(result.scale[vertex]))
                .convert_to<double>());
    }
    result.seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - conditioning_started).count();
    if (std::getenv("REYA_RIVIN_TRACE"))
        std::cerr << "binary512 ray conditioning applied=" << result.applied
                  << " lobes=" << result.lobe_a << ',' << result.lobe_b
                  << " bias2=" << result.bias_exponent
                  << " interior-eta2=-"
                  << result.interior_blend_exponent
                  << " phase=" << result.phase_vertex
                  << " descriptors=" << result.candidates_tested
                  << " screened=" << screened_out
                  << " full=" << full_candidates_tested
                  << " prefix-max=" << maximum_support_prefix
                  << " support-quarantine=" << support_quarantined_faces
                  << " filter=" << filtered_descriptors << '/'
                  << filtered_exact_faces
                  << " min-ulp=" << result.minimum_edge_ulp_separation
                  << " min-sine=" << result.minimum_face_sine
                  << " min-support=" << result.minimum_radial_margin
                  << " rotation-error="
                  << result.rotation_orthogonality_residual
                  << " rotation-det=" << result.rotation_determinant
                  << " scale-cast-error="
                  << result.maximum_scale_cast_error
                  << " seconds=" << result.seconds << '\n';
    return result;
}

struct ProductionDualTree {
    int seed = -1;
    std::vector<int> parent;
    std::vector<int> parent_edge;
    std::vector<int> depth;
};

ProductionDualTree build_production_dual_tree(
    const Triangulation& tri, const std::vector<Twofold>& scale, int pole) {
    ProductionDualTree tree;
    double best_quality = -1.0;
    for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
        if (!tri.face_finite(face, pole)) continue;
        const int first = tri.faces[face].halfedge;
        const int second = tri.halfedges[first].next;
        const int third = tri.halfedges[second].next;
        const std::array<int, 3> halfedge{first, second, third};
        std::array<Twofold, 3> log_length{};
        for (int side = 0; side < 3; ++side)
            log_length[side] = polished_log_length(
                tri, tri.halfedges[halfedge[side]].edge, scale, pole);
        const Twofold gauge = *std::max_element(
            log_length.begin(), log_length.end(), [](Twofold a, Twofold b) {
                return twofold_value(a) < twofold_value(b);
            });
        const Twofold l01 = twofold_exp(log_length[0] - gauge);
        const Twofold l12 = twofold_exp(log_length[1] - gauge);
        const Twofold l20 = twofold_exp(log_length[2] - gauge);
        const AccurateComplex rotation =
            twofold_triangle_rotation(l12, l01, l20);
        const Twofold twice_area = l01 * l20 * rotation.imaginary;
        const Twofold denominator = l01 * l01 + l12 * l12 + l20 * l20;
        const double quality = twofold_value(
            Twofold(2.0 * std::sqrt(3.0)) * twice_area / denominator);
        if (quality > best_quality) {
            best_quality = quality;
            tree.seed = face;
        }
    }
    if (tree.seed < 0)
        throw std::runtime_error("high-precision replay has no dual-tree seed");
    tree.parent.assign(tri.faces.size(), -1);
    tree.parent_edge.assign(tri.faces.size(), -1);
    tree.depth.assign(tri.faces.size(), -1);
    std::deque<int> frontier{tree.seed};
    tree.depth[tree.seed] = 0;
    while (!frontier.empty()) {
        const int face = frontier.front();
        frontier.pop_front();
        int shared = tri.faces[face].halfedge;
        for (int side = 0; side < 3; ++side) {
            const int adjacent =
                tri.halfedges[tri.halfedges[shared].twin].face;
            if (tri.face_finite(adjacent, pole) && tree.depth[adjacent] < 0) {
                tree.parent[adjacent] = face;
                tree.parent_edge[adjacent] = tri.halfedges[shared].edge;
                tree.depth[adjacent] = tree.depth[face] + 1;
                frontier.push_back(adjacent);
            }
            shared = tri.halfedges[shared].next;
        }
    }
    return tree;
}

struct PreciseGateReplay {
    double error = 0.0;
    int seed = -1;
    int depth_a = -1;
    int depth_b = -1;
    int local_charts = 0;
    double seconds = 0.0;
};

PreciseGateReplay replay_development_gate_precisely(
    const Triangulation& tri, const std::vector<Twofold>& scale, int pole,
    const PlanarReconstruction& reconstruction) {
    const auto started = std::chrono::steady_clock::now();
    const ProductionDualTree tree =
        build_production_dual_tree(tri, scale, pole);
    const int face_a = reconstruction.gate_face_a;
    const int face_b = reconstruction.gate_face_b;
    if (face_a < 0 || face_b < 0 || tree.depth[face_a] < 0 ||
        tree.depth[face_b] < 0)
        throw std::runtime_error("high-precision gate has invalid faces");
    std::vector<PreciseLocalChart> local(tri.faces.size());
    int local_count = 0;
    const auto get_local = [&](int face) -> const PreciseLocalChart& {
        auto& chart = local[face];
        if (chart.ready) return chart;
        chart.ready = true;
        ++local_count;
        chart.halfedge[0] = tri.faces[face].halfedge;
        chart.halfedge[1] = tri.halfedges[chart.halfedge[0]].next;
        chart.halfedge[2] = tri.halfedges[chart.halfedge[1]].next;
        std::array<RingPolishScalar, 3> log_length{};
        for (int side = 0; side < 3; ++side)
            log_length[side] = ring_polish_value(polished_log_length(
                tri, tri.halfedges[chart.halfedge[side]].edge, scale, pole));
        RingPolishScalar gauge = log_length[0];
        gauge = std::max(gauge, log_length[1]);
        gauge = std::max(gauge, log_length[2]);
        const RingPolishScalar l01 = exp(log_length[0] - gauge);
        const RingPolishScalar l12 = exp(log_length[1] - gauge);
        const RingPolishScalar l20 = exp(log_length[2] - gauge);
        const RingPolishScalar perimeter = l12 + l01 + l20;
        const RingPolishScalar first_gap = -l12 + l01 + l20;
        const RingPolishScalar second_gap = l12 - l01 + l20;
        const RingPolishScalar third_gap = l12 + l01 - l20;
        if (!(first_gap > 0) || !(second_gap > 0) || !(third_gap > 0))
            throw std::runtime_error(
                "high-precision local chart left the open metric domain");
        const RingPolishScalar denominator = 2 * l01 * l20;
        RingPolishScalar cosine =
            (l01 * l01 + l20 * l20 - l12 * l12) / denominator;
        RingPolishScalar sine = sqrt(
            perimeter * first_gap * second_gap * third_gap) / denominator;
        const RingPolishScalar normalization =
            sqrt(cosine * cosine + sine * sine);
        cosine /= normalization;
        sine /= normalization;
        chart.corner[0] = {0, 0};
        chart.corner[1] = {l01, 0};
        chart.corner[2] = {l20 * cosine, l20 * sine};
        return chart;
    };
    const auto corner_index = [&](int face, int halfedge) {
        const auto& chart = get_local(face);
        for (int corner = 0; corner < 3; ++corner)
            if (chart.halfedge[corner] == halfedge) return corner;
        throw std::runtime_error("high-precision transition lost its halfedge");
    };
    const auto transition_to_current = [&](int current_face, int shared) {
        const int adjacent_halfedge = tri.halfedges[shared].twin;
        const int adjacent_face = tri.halfedges[adjacent_halfedge].face;
        const auto& current = get_local(current_face);
        const auto& adjacent = get_local(adjacent_face);
        const int current_corner = corner_index(current_face, shared);
        const int adjacent_corner = corner_index(adjacent_face, adjacent_halfedge);
        const RingPolishComplex current_origin =
            current.corner[current_corner];
        const RingPolishComplex current_destination =
            current.corner[(current_corner + 1) % 3];
        const RingPolishComplex adjacent_origin =
            adjacent.corner[adjacent_corner];
        const RingPolishComplex adjacent_destination =
            adjacent.corner[(adjacent_corner + 1) % 3];
        const RingPolishComplex linear =
            (current_origin - current_destination) /
            (adjacent_destination - adjacent_origin);
        const RingPolishComplex translation =
            current_destination - linear * adjacent_origin;
        return std::pair{linear, translation};
    };
    std::vector<std::optional<RingPolishSimilarity>> similarity(
        tri.faces.size());
    similarity[tree.seed] = RingPolishSimilarity{};
    const auto compute_similarity = [&](int target) {
        std::vector<int> chain;
        int face = target;
        while (!similarity[face].has_value()) {
            chain.push_back(face);
            face = tree.parent[face];
            if (face < 0)
                throw std::runtime_error("high-precision path missed its seed");
        }
        while (!chain.empty()) {
            const int child = chain.back();
            chain.pop_back();
            const int parent = tree.parent[child];
            int shared = tri.faces[parent].halfedge;
            bool found = false;
            for (int side = 0; side < 3; ++side) {
                const int adjacent =
                    tri.halfedges[tri.halfedges[shared].twin].face;
                if (adjacent == child &&
                    tri.halfedges[shared].edge == tree.parent_edge[child]) {
                    found = true;
                    break;
                }
                shared = tri.halfedges[shared].next;
            }
            if (!found)
                throw std::runtime_error("high-precision path lost parent edge");
            const auto [linear, translation] =
                transition_to_current(parent, shared);
            RingPolishSimilarity value;
            value.linear = similarity[parent]->linear * linear;
            value.translation = similarity[parent]->linear * translation +
                                similarity[parent]->translation;
            value.weight = similarity[parent]->weight;
            normalize_ring_polish_similarity(value);
            similarity[child] = value;
        }
        return *similarity[target];
    };
    const RingPolishSimilarity first_similarity = compute_similarity(face_a);
    const RingPolishSimilarity second_similarity = compute_similarity(face_b);
    RingPolishScalar error = 0;
    if (reconstruction.gate_kind == "non_tree_transition") {
        int shared = tri.faces[face_a].halfedge;
        bool found = false;
        for (int side = 0; side < 3; ++side) {
            if (tri.halfedges[tri.halfedges[shared].twin].face == face_b) {
                found = true;
                break;
            }
            shared = tri.halfedges[shared].next;
        }
        if (!found)
            throw std::runtime_error(
                "high-precision non-tree gate faces are not adjacent");
        const auto [exact_linear, exact_translation] =
            transition_to_current(face_a, shared);
        const RingPolishScalar weight_ratio =
            first_similarity.weight / second_similarity.weight;
        const RingPolishComplex propagated_linear =
            (second_similarity.linear * weight_ratio) /
            first_similarity.linear;
        const RingPolishComplex propagated_translation =
            (second_similarity.translation * weight_ratio -
             first_similarity.translation) / first_similarity.linear;
        const RingPolishScalar linear_error =
            ring_polish_norm(propagated_linear - exact_linear) /
            std::max(RingPolishScalar(1), ring_polish_norm(exact_linear));
        const RingPolishScalar translation_error =
            ring_polish_norm(propagated_translation - exact_translation);
        error = std::max(linear_error, translation_error);
    } else if (reconstruction.gate_kind == "repeated_vertex") {
        const int vertex = reconstruction.gate_vertex;
        const auto occurrence = [&](int face, RingPolishSimilarity value) {
            const auto& chart = get_local(face);
            for (int corner = 0; corner < 3; ++corner)
                if (tri.halfedges[chart.halfedge[corner]].origin == vertex)
                    return (value.linear * chart.corner[corner] +
                            value.translation) / value.weight;
            throw std::runtime_error(
                "high-precision repeated gate vertex is absent from face");
        };
        const RingPolishComplex first = occurrence(face_a, first_similarity);
        const RingPolishComplex second = occurrence(face_b, second_similarity);
        const RingPolishScalar local_scale =
            ring_polish_norm(second_similarity.linear) /
            abs(second_similarity.weight);
        error = ring_polish_norm(second - first) / local_scale;
    } else {
        throw std::runtime_error("unknown high-precision gate kind");
    }
    PreciseGateReplay result;
    result.error = error.convert_to<double>();
    result.seed = tree.seed;
    result.depth_a = tree.depth[face_a];
    result.depth_b = tree.depth[face_b];
    result.local_charts = local_count;
    result.seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    return result;
}

template <class Scale>
PlanarReconstruction develop_planar_to_sphere_precisely(
    const Triangulation& tri, const std::vector<Scale>& scale, int pole,
    double& maximum_edge_error, bool condition_projective_rays_now,
    WideProjectiveGauge* universal_gauge=nullptr) {
    using RingPolishScalar = AtlasScalar;
    using RingPolishComplex = PreciseComplex<AtlasScalar>;
    using RingPolishSimilarity = PreciseSimilarity<AtlasScalar>;
    using PreciseLocalChart = PreciseLocalChartStorage<AtlasScalar>;
    const auto started = std::chrono::steady_clock::now();
    const int n = static_cast<int>(tri.positions.size());
    std::vector<PreciseLocalChart> local(tri.faces.size());
    int seed = -1;
    RingPolishScalar best_quality = -1;
    double minimum_log_length = std::numeric_limits<double>::infinity();
    double maximum_log_length = -std::numeric_limits<double>::infinity();
    int finite_faces = 0;
    for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
        if (!tri.face_finite(face, pole)) continue;
        ++finite_faces;
        auto& chart = local[face];
        chart.ready = true;
        chart.halfedge[0] = tri.faces[face].halfedge;
        chart.halfedge[1] = tri.halfedges[chart.halfedge[0]].next;
        chart.halfedge[2] = tri.halfedges[chart.halfedge[1]].next;
        std::array<RingPolishScalar, 3> log_length{};
        for (int side = 0; side < 3; ++side) {
            const int edge = tri.halfedges[chart.halfedge[side]].edge;
            const int edge_halfedge = tri.edges[edge].halfedge;
            const int first = tri.halfedges[edge_halfedge].origin;
            const int second = tri.destination(edge_halfedge);
            log_length[side] = AtlasScalar(tri.edges[edge].log_lambda) +
                (atlas_scale_value(scale[first]) +
                 atlas_scale_value(scale[second])) / 2;
            const double diagnostic = log_length[side].convert_to<double>();
            minimum_log_length = std::min(minimum_log_length, diagnostic);
            maximum_log_length = std::max(maximum_log_length, diagnostic);
        }
        RingPolishScalar gauge = log_length[0];
        gauge = std::max(gauge, log_length[1]);
        gauge = std::max(gauge, log_length[2]);
        const RingPolishScalar l01 = exp(log_length[0] - gauge);
        const RingPolishScalar l12 = exp(log_length[1] - gauge);
        const RingPolishScalar l20 = exp(log_length[2] - gauge);
        const RingPolishScalar perimeter = l12 + l01 + l20;
        const RingPolishScalar first_gap = -l12 + l01 + l20;
        const RingPolishScalar second_gap = l12 - l01 + l20;
        const RingPolishScalar third_gap = l12 + l01 - l20;
        if (!(first_gap > 0) || !(second_gap > 0) || !(third_gap > 0))
            throw std::runtime_error(
                "binary113 local chart left the open metric domain");
        const RingPolishScalar denominator = 2 * l01 * l20;
        RingPolishScalar cosine =
            (l01 * l01 + l20 * l20 - l12 * l12) / denominator;
        RingPolishScalar sine = sqrt(
            perimeter * first_gap * second_gap * third_gap) / denominator;
        const RingPolishScalar normalization =
            sqrt(cosine * cosine + sine * sine);
        cosine /= normalization;
        sine /= normalization;
        chart.corner[0] = {0, 0};
        chart.corner[1] = {l01, 0};
        chart.corner[2] = {l20 * cosine, l20 * sine};
        const RingPolishScalar twice_area = l01 * l20 * sine;
        const RingPolishScalar quality =
            (2 * sqrt(RingPolishScalar(3))) * twice_area /
            (l01 * l01 + l12 * l12 + l20 * l20);
        if (quality > best_quality) {
            best_quality = quality;
            seed = face;
        }
    }
    if (seed < 0)
        throw std::runtime_error("binary113 finite subcomplex has no triangle");

    const auto corner_index = [&](int face, int halfedge) {
        for (int corner = 0; corner < 3; ++corner)
            if (local[face].halfedge[corner] == halfedge) return corner;
        throw std::runtime_error("binary113 transition lost its halfedge");
    };
    const auto transition_to_current = [&](int current_face, int shared) {
        const int adjacent_halfedge = tri.halfedges[shared].twin;
        const int adjacent_face = tri.halfedges[adjacent_halfedge].face;
        const int current_corner = corner_index(current_face, shared);
        const int adjacent_corner = corner_index(adjacent_face, adjacent_halfedge);
        const RingPolishComplex current_origin =
            local[current_face].corner[current_corner];
        const RingPolishComplex current_destination =
            local[current_face].corner[(current_corner + 1) % 3];
        const RingPolishComplex adjacent_origin =
            local[adjacent_face].corner[adjacent_corner];
        const RingPolishComplex adjacent_destination =
            local[adjacent_face].corner[(adjacent_corner + 1) % 3];
        const RingPolishComplex linear =
            (current_origin - current_destination) /
            (adjacent_destination - adjacent_origin);
        const RingPolishComplex translation =
            current_destination - linear * adjacent_origin;
        return std::pair{linear, translation};
    };

    std::vector<RingPolishSimilarity> similarity(tri.faces.size());
    std::vector<unsigned char> developed(tri.faces.size(), 0);
    std::vector<int> parent(tri.faces.size(), -1);
    std::vector<int> parent_edge(tri.faces.size(), -1);
    std::vector<int> depth(tri.faces.size(), -1);
    std::deque<int> frontier{seed};
    developed[seed] = 1;
    depth[seed] = 0;
    while (!frontier.empty()) {
        const int face = frontier.front();
        frontier.pop_front();
        for (int side = 0; side < 3; ++side) {
            const int shared = local[face].halfedge[side];
            const int adjacent =
                tri.halfedges[tri.halfedges[shared].twin].face;
            if (!local[adjacent].ready || developed[adjacent]) continue;
            const auto [linear, translation] =
                transition_to_current(face, shared);
            similarity[adjacent].linear = similarity[face].linear * linear;
            similarity[adjacent].translation =
                similarity[face].linear * translation +
                similarity[face].translation;
            similarity[adjacent].weight = similarity[face].weight;
            normalize_ring_polish_similarity(similarity[adjacent]);
            parent[adjacent] = face;
            parent_edge[adjacent] = tri.halfedges[shared].edge;
            depth[adjacent] = depth[face] + 1;
            developed[adjacent] = 1;
            frontier.push_back(adjacent);
        }
    }
    for (int face = 0; face < static_cast<int>(local.size()); ++face)
        if (local[face].ready && !developed[face])
            throw std::runtime_error(
                "binary113 finite-face dual graph is disconnected");

    RingPolishScalar maximum_global = 0;
    int non_tree_gates_checked = 0;
    int repeated_occurrences_checked = 0;
    std::string gate_kind;
    int gate_face_a = -1, gate_face_b = -1, gate_vertex = -1;
    for (int face = 0; face < static_cast<int>(local.size()); ++face) {
        if (!local[face].ready) continue;
        for (int side = 0; side < 3; ++side) {
            const int shared = local[face].halfedge[side];
            const int adjacent =
                tri.halfedges[tri.halfedges[shared].twin].face;
            if (!local[adjacent].ready || face >= adjacent) continue;
            const bool tree_edge = parent[adjacent] == face ||
                                   parent[face] == adjacent;
            if (tree_edge) continue;
            ++non_tree_gates_checked;
            const auto [exact_linear, exact_translation] =
                transition_to_current(face, shared);
            const RingPolishScalar weight_ratio =
                similarity[face].weight / similarity[adjacent].weight;
            const RingPolishComplex propagated_linear =
                (similarity[adjacent].linear * weight_ratio) /
                similarity[face].linear;
            const RingPolishComplex propagated_translation =
                (similarity[adjacent].translation * weight_ratio -
                 similarity[face].translation) / similarity[face].linear;
            const RingPolishScalar linear_error =
                ring_polish_norm(propagated_linear - exact_linear) /
                std::max(RingPolishScalar(1), ring_polish_norm(exact_linear));
            const RingPolishScalar translation_error =
                ring_polish_norm(propagated_translation - exact_translation);
            const int reverse_shared = tri.halfedges[shared].twin;
            const auto [reverse_exact_linear, reverse_exact_translation] =
                transition_to_current(adjacent, reverse_shared);
            const RingPolishScalar reverse_weight_ratio =
                similarity[adjacent].weight / similarity[face].weight;
            const RingPolishComplex reverse_propagated_linear =
                (similarity[face].linear * reverse_weight_ratio) /
                similarity[adjacent].linear;
            const RingPolishComplex reverse_propagated_translation =
                (similarity[face].translation * reverse_weight_ratio -
                 similarity[adjacent].translation) /
                similarity[adjacent].linear;
            const RingPolishScalar reverse_linear_error =
                ring_polish_norm(
                    reverse_propagated_linear - reverse_exact_linear) /
                std::max(RingPolishScalar(1),
                         ring_polish_norm(reverse_exact_linear));
            const RingPolishScalar reverse_translation_error =
                ring_polish_norm(
                    reverse_propagated_translation -
                    reverse_exact_translation);
            const RingPolishScalar error = std::max(
                std::max(linear_error, translation_error),
                std::max(reverse_linear_error, reverse_translation_error));
            if (error > maximum_global) {
                maximum_global = error;
                gate_kind = "non_tree_transition";
                gate_face_a = face;
                gate_face_b = adjacent;
                gate_vertex = -1;
            }
        }
    }

    struct PreciseHomogeneousPoint {
        RingPolishScalar x = 0;
        RingPolishScalar y = 0;
        RingPolishScalar weight = 1;
    };
    std::vector<PreciseHomogeneousPoint> homogeneous(n);
    std::vector<unsigned char> placed(n, 0);
    std::vector<int> placed_face(n, -1);
    std::vector<RingPolishScalar> placed_local_scale(n);
    for (int face = 0; face < static_cast<int>(local.size()); ++face) {
        if (!local[face].ready) continue;
        for (int corner = 0; corner < 3; ++corner) {
            const int vertex =
                tri.halfedges[local[face].halfedge[corner]].origin;
            const RingPolishComplex numerator =
                similarity[face].linear * local[face].corner[corner] +
                similarity[face].translation;
            PreciseHomogeneousPoint occurrence{
                numerator.real, numerator.imaginary, similarity[face].weight};
            if (!placed[vertex]) {
                RingPolishScalar point_scale = abs(occurrence.x);
                point_scale = std::max(point_scale, abs(occurrence.y));
                point_scale = std::max(point_scale, abs(occurrence.weight));
                if (!(point_scale > 0))
                    throw std::runtime_error(
                        "zero binary113 homogeneous development point");
                occurrence.x /= point_scale;
                occurrence.y /= point_scale;
                occurrence.weight /= point_scale;
                homogeneous[vertex] = occurrence;
                placed[vertex] = 1;
                placed_face[vertex] = face;
                placed_local_scale[vertex] =
                    ring_polish_norm(similarity[face].linear) /
                    abs(similarity[face].weight);
                continue;
            }
            ++repeated_occurrences_checked;
            const RingPolishComplex stored{
                homogeneous[vertex].x / homogeneous[vertex].weight,
                homogeneous[vertex].y / homogeneous[vertex].weight};
            const RingPolishComplex current{
                occurrence.x / occurrence.weight,
                occurrence.y / occurrence.weight};
            const RingPolishScalar current_local_scale =
                ring_polish_norm(similarity[face].linear) /
                abs(similarity[face].weight);
            const RingPolishScalar local_scale = std::min(
                placed_local_scale[vertex], current_local_scale);
            if (!(local_scale > 0))
                throw std::runtime_error(
                    "collapsed binary113 homogeneous face scale");
            const RingPolishScalar error =
                ring_polish_norm(current - stored) / local_scale;
            if (error > maximum_global) {
                maximum_global = error;
                gate_kind = "repeated_vertex";
                gate_face_a = placed_face[vertex];
                gate_face_b = face;
                gate_vertex = vertex;
            }
        }
    }
    for (int vertex = 0; vertex < n; ++vertex)
        if (vertex != pole && !placed[vertex])
            throw std::runtime_error(
                "binary113 finite subcomplex omitted a disk vertex");

    RingPolishScalar maximum_elementary = 0;
    int elementary_rings_checked = 0;
    std::vector<int> first_outgoing(n, -1);
    for (int halfedge = 0;
         halfedge < static_cast<int>(tri.halfedges.size()); ++halfedge) {
        const int vertex = tri.halfedges[halfedge].origin;
        if (first_outgoing[vertex] < 0) first_outgoing[vertex] = halfedge;
    }
    for (int vertex = 0; vertex < n; ++vertex) {
        if (vertex == pole || first_outgoing[vertex] < 0) continue;
        const int start = first_outgoing[vertex];
        int outgoing = start;
        bool interior = true;
        do {
            if (!local[tri.halfedges[outgoing].face].ready) interior = false;
            outgoing = tri.halfedges[tri.halfedges[outgoing].prev].twin;
        } while (outgoing != start);
        if (!interior) continue;
        ++elementary_rings_checked;
        RingPolishSimilarity cycle;
        outgoing = start;
        do {
            const int face = tri.halfedges[outgoing].face;
            const int shared = tri.halfedges[outgoing].prev;
            const auto [linear, translation] =
                transition_to_current(face, shared);
            cycle.translation = cycle.linear * translation + cycle.translation;
            cycle.linear = cycle.linear * linear;
            normalize_ring_polish_similarity(cycle);
            outgoing = tri.halfedges[shared].twin;
        } while (outgoing != start);
        const RingPolishComplex affine_linear = cycle.linear / cycle.weight;
        const RingPolishComplex affine_translation =
            cycle.translation / cycle.weight;
        const RingPolishScalar error = std::max(
            ring_polish_norm(affine_linear - RingPolishComplex{1, 0}),
            ring_polish_norm(affine_translation));
        maximum_elementary = std::max(maximum_elementary, error);
    }

    RingPolishComplex center{};
    int finite_vertices = 0;
    for (int vertex = 0; vertex < n; ++vertex) {
        if (vertex == pole) continue;
        center.real += homogeneous[vertex].x / homogeneous[vertex].weight;
        center.imaginary += homogeneous[vertex].y /
                            homogeneous[vertex].weight;
        ++finite_vertices;
    }
    center.real /= finite_vertices;
    center.imaginary /= finite_vertices;
    RingPolishScalar squared_radius = 0;
    for (int vertex = 0; vertex < n; ++vertex) {
        if (vertex == pole) continue;
        const RingPolishScalar x =
            homogeneous[vertex].x / homogeneous[vertex].weight - center.real;
        const RingPolishScalar y =
            homogeneous[vertex].y / homogeneous[vertex].weight -
            center.imaginary;
        squared_radius += x * x + y * y;
    }
    const RingPolishScalar radius =
        sqrt(squared_radius / finite_vertices);
    if (!(radius > 0))
        throw std::runtime_error("collapsed binary113 development gauge");

    PlanarReconstruction reconstruction;
    reconstruction.plane.resize(n);
    reconstruction.sphere.resize(n);
    reconstruction.maximum_elementary_holonomy =
        maximum_elementary.convert_to<double>();
    reconstruction.maximum_global_holonomy =
        maximum_global.convert_to<double>();
    reconstruction.gate_kind = gate_kind;
    reconstruction.gate_face_a = gate_face_a;
    reconstruction.gate_face_b = gate_face_b;
    reconstruction.gate_vertex = gate_vertex;
    reconstruction.precise_non_tree_gates_checked =
        non_tree_gates_checked;
    reconstruction.precise_repeated_occurrences_checked =
        repeated_occurrences_checked;
    reconstruction.precise_elementary_rings_checked =
        elementary_rings_checked;
    std::vector<RingPolishComplex> precise_plane(n);
    std::vector<AtlasVec3> precise_sphere(n);
    for (int vertex = 0; vertex < n; ++vertex) {
        if (vertex == pole) {
            reconstruction.plane[vertex] = {
                std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::quiet_NaN()};
            reconstruction.sphere[vertex] = {0, 0, 1};
            precise_sphere[vertex] = {0, 0, 1};
            continue;
        }
        RingPolishScalar x = homogeneous[vertex].x -
                             center.real * homogeneous[vertex].weight;
        RingPolishScalar y = homogeneous[vertex].y -
                             center.imaginary * homogeneous[vertex].weight;
        RingPolishScalar weight = radius * homogeneous[vertex].weight;
        RingPolishScalar ray_scale = abs(x);
        ray_scale = std::max(ray_scale, abs(y));
        ray_scale = std::max(ray_scale, abs(weight));
        x /= ray_scale;
        y /= ray_scale;
        weight /= ray_scale;
        precise_plane[vertex] = {x / weight, y / weight};
        reconstruction.plane[vertex] = {
            precise_plane[vertex].real.convert_to<double>(),
            precise_plane[vertex].imaginary.convert_to<double>()};
        const RingPolishScalar radial_squared = x * x + y * y;
        const RingPolishScalar weight_squared = weight * weight;
        const RingPolishScalar denominator =
            radial_squared + weight_squared;
        precise_sphere[vertex] = {
            2 * x * weight / denominator,
            2 * y * weight / denominator,
            (radial_squared - weight_squared) / denominator};
        reconstruction.sphere[vertex] =
            cast_atlas_ray(precise_sphere[vertex]);
    }

    // Recover the projective vertex factors in the same wide atlas that
    // produced the sphere.  For finite stereographic coordinates p_i,p_j,
    //
    //   log |R_i-R_j| = log 2 + log |p_i-p_j|
    //                      - 1/2 log(1+|p_i|^2)
    //                      - 1/2 log(1+|p_j|^2).
    //
    // At the puncture p=infinity, the first two terms reduce to log 2.
    // Solving the three edge equations of every face then gives the unique
    // factor s_i in |R_i-R_j|=lambda_ij exp((s_i+s_j)/2).  Doing this before
    // the binary64 ray cast avoids the exact zero chords seen at crowded
    // glasses-arm endpoints.
    const auto compute_log_stereographic_denominator = [&](int vertex) {
        const RingPolishScalar x = precise_plane[vertex].real;
        const RingPolishScalar y = precise_plane[vertex].imaginary;
        return log(RingPolishScalar(1) + x * x + y * y);
    };
    std::vector<RingPolishScalar> log_stereographic_denominator(n);
    for (int vertex = 0; vertex < n; ++vertex)
        if (vertex != pole)
            log_stereographic_denominator[vertex] =
                compute_log_stereographic_denominator(vertex);
    const auto log_sphere_chord = [&](int first, int second) {
        if (first == pole && second == pole)
            throw std::runtime_error(
                "binary512 projective scale encountered a pole self-edge");
        const RingPolishScalar log_two = log(RingPolishScalar(2));
        if (first == pole || second == pole) {
            const int finite = first == pole ? second : first;
            return log_two -
                   log_stereographic_denominator[finite] / 2;
        }
        const RingPolishScalar dx = precise_plane[first].real -
                                    precise_plane[second].real;
        const RingPolishScalar dy = precise_plane[first].imaginary -
                                    precise_plane[second].imaginary;
        const RingPolishScalar distance_squared = dx * dx + dy * dy;
        if (!(distance_squared > 0))
            throw std::runtime_error(
                "binary512 projective scale found a collapsed developed edge");
        return log_two + log(distance_squared) / 2 -
               log_stereographic_denominator[first] / 2 -
               log_stereographic_denominator[second] / 2;
    };
    std::vector<RingPolishScalar> edge_projective_factor(tri.edges.size());
    for (int edge = 0; edge < static_cast<int>(tri.edges.size()); ++edge) {
        const int halfedge = tri.edges[edge].halfedge;
        edge_projective_factor[edge] = log_sphere_chord(
            tri.halfedges[halfedge].origin, tri.destination(halfedge)) -
            RingPolishScalar(tri.edges[edge].log_lambda);
    }
    std::vector<RingPolishScalar> projective_sum(n, RingPolishScalar(0));
    std::vector<int> projective_count(n, 0);
    const auto face_projective_values = [&](int face) {
        std::array<int, 3> halfedge{};
        halfedge[0] = tri.faces[face].halfedge;
        halfedge[1] = tri.halfedges[halfedge[0]].next;
        halfedge[2] = tri.halfedges[halfedge[1]].next;
        std::array<RingPolishScalar, 3> edge_factor{};
        for (int side = 0; side < 3; ++side)
            edge_factor[side] = edge_projective_factor[
                tri.halfedges[halfedge[side]].edge];
        return std::array<RingPolishScalar, 3>{
            edge_factor[0] + edge_factor[2] - edge_factor[1],
            edge_factor[1] + edge_factor[0] - edge_factor[2],
            edge_factor[2] + edge_factor[1] - edge_factor[0]};
    };
    for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
        const auto value = face_projective_values(face);
        int halfedge = tri.faces[face].halfedge;
        for (int corner = 0; corner < 3; ++corner) {
            const int vertex = tri.halfedges[halfedge].origin;
            projective_sum[vertex] += value[corner];
            ++projective_count[vertex];
            halfedge = tri.halfedges[halfedge].next;
        }
    }
    RingPolishScalar maximum_projective_disagreement = 0;
    double minimum_projective_scale =
        std::numeric_limits<double>::infinity();
    double maximum_projective_scale =
        -std::numeric_limits<double>::infinity();
    for (int vertex = 0; vertex < n; ++vertex) {
        if (projective_count[vertex] == 0)
            throw std::runtime_error(
                "binary512 projective scale omitted vertex " +
                std::to_string(vertex));
        projective_sum[vertex] /= projective_count[vertex];
        const double diagnostic_scale =
            projective_sum[vertex].convert_to<double>();
        if (!std::isfinite(diagnostic_scale))
            throw std::runtime_error(
                "binary512 projective scale overflowed at vertex " +
                std::to_string(vertex));
        minimum_projective_scale = std::min(
            minimum_projective_scale, diagnostic_scale);
        maximum_projective_scale = std::max(
            maximum_projective_scale, diagnostic_scale);
    }
    for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
        const auto value = face_projective_values(face);
        int halfedge = tri.faces[face].halfedge;
        for (int corner = 0; corner < 3; ++corner) {
            const int vertex = tri.halfedges[halfedge].origin;
            maximum_projective_disagreement = std::max(
                maximum_projective_disagreement,
                abs(value[corner] - projective_sum[vertex]));
            halfedge = tri.halfedges[halfedge].next;
        }
    }
    RingPolishScalar maximum_projective_edge_residual = 0;
    for (int edge = 0; edge < static_cast<int>(tri.edges.size()); ++edge) {
        const int halfedge = tri.edges[edge].halfedge;
        const int first = tri.halfedges[halfedge].origin;
        const int second = tri.destination(halfedge);
        maximum_projective_edge_residual = std::max(
            maximum_projective_edge_residual,
            abs(edge_projective_factor[edge] -
                (projective_sum[first] + projective_sum[second]) / 2));
    }
    reconstruction.maximum_projective_scale_disagreement =
        maximum_projective_disagreement.convert_to<double>();
    reconstruction.maximum_projective_edge_log_relation_residual =
        maximum_projective_edge_residual.convert_to<double>();
    std::vector<RingPolishScalar> normalized_area;
    RingPolishScalar positive_area = 0;
    RingPolishScalar negative_area = 0;
    for (int face = 0; face < static_cast<int>(local.size()); ++face) {
        if (!local[face].ready) continue;
        const auto vertices = tri.face_vertices(face);
        const RingPolishScalar abx =
            precise_plane[vertices[1]].real - precise_plane[vertices[0]].real;
        const RingPolishScalar aby = precise_plane[vertices[1]].imaginary -
                                     precise_plane[vertices[0]].imaginary;
        const RingPolishScalar acx =
            precise_plane[vertices[2]].real - precise_plane[vertices[0]].real;
        const RingPolishScalar acy = precise_plane[vertices[2]].imaginary -
                                     precise_plane[vertices[0]].imaginary;
        const RingPolishScalar determinant = abx * acy - aby * acx;
        const RingPolishScalar denominator = sqrt(
            (abx * abx + aby * aby) * (acx * acx + acy * acy));
        const RingPolishScalar value = determinant / denominator;
        normalized_area.push_back(value);
        if (value >= 0) positive_area += value;
        else negative_area -= value;
    }
    const RingPolishScalar orientation_sign =
        positive_area >= negative_area ? RingPolishScalar(1) :
                                         RingPolishScalar(-1);
    RingPolishScalar minimum_area =
        std::numeric_limits<RingPolishScalar>::infinity();
    for (const RingPolishScalar& raw : normalized_area) {
        const RingPolishScalar value = orientation_sign * raw;
        minimum_area = std::min(minimum_area, value);
        if (value < RingPolishScalar(-1e-12))
            ++reconstruction.precise_reversed_planar_faces;
        else if (value <= RingPolishScalar(1e-12))
            ++reconstruction.precise_collapsed_planar_faces;
    }
    reconstruction.precise_minimum_signed_planar_area =
        normalized_area.empty() ? 0.0 : minimum_area.convert_to<double>();
    reconstruction.precise_orientation_valid =
        minimum_area > RingPolishScalar(1e-12);
    maximum_edge_error = std::max(
        reconstruction.maximum_elementary_holonomy,
        reconstruction.maximum_global_holonomy);
    if (std::getenv("REYA_RIVIN_TRACE"))
        std::cerr << "binary512 authoritative development pole " << pole
                  << ": faces=" << finite_faces << " log-length-range=["
                  << minimum_log_length << ',' << maximum_log_length
                  << "] elementary="
                  << reconstruction.maximum_elementary_holonomy
                  << " global=" << reconstruction.maximum_global_holonomy
                  << " gate=" << reconstruction.gate_kind << '('
                  << reconstruction.gate_face_a << ','
                  << reconstruction.gate_face_b << ";v"
                  << reconstruction.gate_vertex << ") min-area="
                  << reconstruction.precise_minimum_signed_planar_area
                  << " gates=" << elementary_rings_checked << "+"
                  << non_tree_gates_checked << "+"
                  << repeated_occurrences_checked
                  << " projective-scale-range=[" << minimum_projective_scale
                  << ',' << maximum_projective_scale << "] disagreement="
                  << maximum_projective_disagreement
                  << " edge-log-residual="
                  << maximum_projective_edge_residual
                  << " seconds="
                  << std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - started).count()
                  << '\n';

    // Projective ray conditioning is an exact change of Mobius gauge; it
    // cannot repair a globally inconsistent or orientation-invalid atlas.
    // In crowded cases the first binary113 metric can have a tiny local
    // curvature residual whose error is nevertheless amplified into a large
    // global seam.  Return that strict development receipt to the outer
    // binary512 curvature loop before searching any cast gauge.  The first
    // reconstruction that passes all atlas/carrier gates is the only one
    // conditioned, so an invalid intermediate atlas cannot trigger an
    // exhaustive (and mathematically futile) lobe search.
    const bool atlas_ready_for_conditioning =
        maximum_edge_error <= 1e-9 &&
        reconstruction.precise_orientation_valid &&
        maximum_projective_disagreement <= RingPolishScalar(1e-9) &&
        maximum_projective_edge_residual <= RingPolishScalar(1e-9);
    if (!condition_projective_rays_now) {
        if (std::getenv("REYA_RIVIN_TRACE"))
            std::cerr << "binary512 ray conditioning deferred seam="
                      << maximum_edge_error << " orientation="
                      << reconstruction.precise_orientation_valid
                      << " projective-disagreement="
                      << maximum_projective_disagreement
                      << " edge-log-residual="
                      << maximum_projective_edge_residual << '\n';
        return reconstruction;
    }
    if (!atlas_ready_for_conditioning)
        throw std::runtime_error(
            "binary512 projective ray conditioning was requested before "
            "the atlas passed its strict development gates");

    if (universal_gauge)
        *universal_gauge=mean_projective_gauge(
            tri,precise_sphere,projective_sum);

    const ProjectiveRayConditioning ray_conditioning =
        condition_projective_rays(tri, precise_sphere, projective_sum);
    reconstruction.sphere = ray_conditioning.sphere;
    reconstruction.projective_scale = ray_conditioning.scale;
    reconstruction.projective_ray_conditioning_certified = true;
    reconstruction.projective_ray_conditioning_applied =
        ray_conditioning.applied;
    reconstruction.projective_ray_lobe_a = ray_conditioning.lobe_a;
    reconstruction.projective_ray_lobe_b = ray_conditioning.lobe_b;
    reconstruction.projective_ray_phase_vertex =
        ray_conditioning.phase_vertex;
    reconstruction.projective_ray_bias_exponent =
        ray_conditioning.bias_exponent;
    reconstruction.projective_ray_interior_blend_exponent =
        ray_conditioning.interior_blend_exponent;
    reconstruction.projective_ray_candidates_tested =
        ray_conditioning.candidates_tested;
    reconstruction.projective_ray_conditioning_seconds =
        ray_conditioning.seconds;
    reconstruction.projective_ray_center = ray_conditioning.center;
    reconstruction.projective_ray_rotation = ray_conditioning.rotation;
    reconstruction.minimum_projective_edge_ulp_separation =
        ray_conditioning.minimum_edge_ulp_separation;
    reconstruction.minimum_projective_face_sine =
        ray_conditioning.minimum_face_sine;
    reconstruction.minimum_projective_radial_margin =
        ray_conditioning.minimum_radial_margin;
    reconstruction.projective_rotation_orthogonality_residual =
        ray_conditioning.rotation_orthogonality_residual;
    reconstruction.projective_rotation_determinant =
        ray_conditioning.rotation_determinant;
    reconstruction.maximum_projective_scale_cast_error =
        ray_conditioning.maximum_scale_cast_error;
    return reconstruction;
}

template <class Scale, class ToDouble, class Residual>
ConditionedRingDirection conditioned_ring_direction_impl(
    const Triangulation& tri, const std::vector<Scale>& scale,
    const std::vector<double>& lower, int pole,
    const std::vector<int>& selected_vertices, const Options& options) {
    const int n = static_cast<int>(tri.positions.size());
    std::vector<double> approximate_scale(n);
    for (int vertex = 0; vertex < n; ++vertex)
        approximate_scale[vertex] = ToDouble{}(scale[vertex]);
    const Differential metric = differential(
        tri, approximate_scale, lower, pole, options.active_bound_tolerance);
    std::vector<int> all_variable(n, -1), free_index(n, -1), free_vertex;
    std::vector<unsigned char> active(n, 0), selected(n, 0);
    for (int vertex : selected_vertices)
        if (vertex >= 0 && vertex < n) selected[vertex] = 1;
    std::vector<unsigned char> expanded = selected;
    for (int edge = 0; edge < static_cast<int>(tri.edges.size()); ++edge) {
        if (!tri.edge_finite(edge, pole)) continue;
        const int halfedge = tri.edges[edge].halfedge;
        const int first = tri.halfedges[halfedge].origin;
        const int second = tri.destination(halfedge);
        if (selected[first] || selected[second]) {
            expanded[first] = 1;
            expanded[second] = 1;
        }
    }
    std::vector<int> conditioned_vertices;
    for (int vertex = 0; vertex < n; ++vertex)
        if (expanded[vertex]) conditioned_vertices.push_back(vertex);
    int all_count = 0;
    for (int vertex = 0; vertex < n; ++vertex) {
        if (vertex == pole) continue;
        all_variable[vertex] = all_count;
        active[vertex] = approximate_scale[vertex] <=
                             lower[vertex] + options.active_bound_tolerance &&
                         metric.gradient[all_count] > 0.0;
        if (!active[vertex]) {
            free_index[vertex] = static_cast<int>(free_vertex.size());
            free_vertex.push_back(vertex);
        }
        ++all_count;
    }

    std::vector<std::vector<std::pair<int, int>>> incident_corner(n);
    std::vector<int> degree_edges(n, 0);
    for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
        if (!tri.face_finite(face, pole)) continue;
        int halfedge = tri.faces[face].halfedge;
        for (int corner = 0; corner < 3; ++corner) {
            incident_corner[tri.halfedges[halfedge].origin].push_back({face, corner});
            halfedge = tri.halfedges[halfedge].next;
        }
    }
    for (int edge = 0; edge < static_cast<int>(tri.edges.size()); ++edge) {
        if (!tri.edge_finite(edge, pole)) continue;
        const int halfedge = tri.edges[edge].halfedge;
        ++degree_edges[tri.halfedges[halfedge].origin];
        ++degree_edges[tri.destination(halfedge)];
    }

    std::vector<double> selected_gradient(n, 0.0);
    ConditionedRingDirection result;
    result.value.assign(n, 0.0);
    for (int vertex : conditioned_vertices) {
        if (vertex < 0 || vertex >= n || vertex == pole || active[vertex]) continue;
        selected_gradient[vertex] = Residual{}(
            tri, scale, pole, incident_corner[vertex],
            degree_edges[vertex]);
        result.maximum_selected_residual = std::max(
            result.maximum_selected_residual,
            std::abs(selected_gradient[vertex]));
        ++result.selected_free_vertices;
    }
    if (result.selected_free_vertices == 0) return result;

    std::vector<Eigen::Triplet<double>> entries;
    for (int outer = 0; outer < metric.hessian.outerSize(); ++outer) {
        for (Eigen::SparseMatrix<double>::InnerIterator item(metric.hessian, outer);
             item; ++item) {
            const int row_vertex = item.row() < pole ? item.row() : item.row() + 1;
            const int column_vertex = item.col() < pole ? item.col() : item.col() + 1;
            const int row = free_index[row_vertex];
            const int column = free_index[column_vertex];
            if (row >= 0 && column >= 0)
                entries.emplace_back(row, column, item.value());
        }
    }
    Eigen::SparseMatrix<double> hessian(free_vertex.size(), free_vertex.size());
    hessian.setFromTriplets(entries.begin(), entries.end());
    for (int index = 0; index < hessian.rows(); ++index)
        hessian.coeffRef(index, index) += 1e-18;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
    solver.compute(hessian);
    if (solver.info() != Eigen::Success)
        throw std::runtime_error("conditioned ring Hessian factorization failed");
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(free_vertex.size());
    for (int vertex : conditioned_vertices) {
        const int index = vertex >= 0 && vertex < n ? free_index[vertex] : -1;
        if (index >= 0) rhs[index] = -selected_gradient[vertex];
    }
    Eigen::VectorXd correction = solver.solve(rhs);
    if (solver.info() != Eigen::Success || !correction.allFinite())
        throw std::runtime_error("conditioned ring correction solve failed");
    // One deterministic iterative-refinement step removes the sparse solve's
    // own binary64 residual without rebuilding or refactoring the Hessian.
    correction += solver.solve(rhs - hessian * correction);
    if (solver.info() != Eigen::Success || !correction.allFinite())
        throw std::runtime_error("conditioned ring iterative refinement failed");
    for (int index = 0; index < static_cast<int>(free_vertex.size()); ++index)
        result.value[free_vertex[index]] = correction[index];
    return result;
}

struct TwofoldToDouble {
    double operator()(Twofold value) const { return twofold_value(value); }
};

struct TwofoldRingResidual {
    double operator()(
        const Triangulation& tri, const std::vector<Twofold>& scale, int pole,
        const std::vector<std::pair<int, int>>& incident_corner,
        int degree_edges) const {
        return precise_ring_residual(
            tri, scale, pole, incident_corner, degree_edges)
            .convert_to<double>();
    }
};

ConditionedRingDirection conditioned_ring_direction(
    const Triangulation& tri, const std::vector<Twofold>& scale,
    const std::vector<double>& lower, int pole,
    const std::vector<int>& selected_vertices, const Options& options) {
    return conditioned_ring_direction_impl<
        Twofold, TwofoldToDouble, TwofoldRingResidual>(
        tri, scale, lower, pole, selected_vertices, options);
}

struct AtlasToDouble {
    double operator()(const AtlasScalar& value) const {
        return value.convert_to<double>();
    }
};

struct AtlasRingResidual {
    double operator()(
        const Triangulation& tri, const std::vector<AtlasScalar>& scale,
        int pole,
        const std::vector<std::pair<int, int>>& incident_corner,
        int degree_edges) const {
        return wide_ring_residual(
            tri, scale, pole, incident_corner, degree_edges)
            .convert_to<double>();
    }
};

ConditionedRingDirection wide_conditioned_ring_direction(
    const Triangulation& tri, const std::vector<AtlasScalar>& scale,
    const std::vector<double>& lower, int pole,
    const std::vector<int>& selected_vertices, const Options& options) {
    return conditioned_ring_direction_impl<
        AtlasScalar, AtlasToDouble, AtlasRingResidual>(
        tri, scale, lower, pole, selected_vertices, options);
}

Vec3 mobius_translate(Vec3 p, Vec3 c) {
    // Algebraically equivalent boundary action written without p+c.  The
    // latter catastrophically cancels when a concentrated charge puts c near
    // the antipode of a sample.  Extended intermediates and final
    // renormalization keep the action on the unit sphere.
    const long double px = p.x, py = p.y, pz = p.z;
    const long double cx = c.x, cy = c.y, cz = c.z;
    const long double pc = px * cx + py * cy + pz * cz;
    const long double c2 = cx * cx + cy * cy + cz * cz;
    const long double denominator = 1.0L + 2.0L * pc + c2;
    if (!(denominator > 0.0L)) throw std::runtime_error("singular Mobius translation");
    const long double radial = 1.0L - c2;
    const long double axial = 2.0L * (1.0L + pc);
    Vec3 result{static_cast<double>((radial * px + axial * cx) / denominator),
                static_cast<double>((radial * py + axial * cy) / denominator),
                static_cast<double>((radial * pz + axial * cz) / denominator)};
    return normalized(result);
}

Vec3 mobius_translate_compensated(Vec3 p, Vec3 center,
                                  Vec3 correction) {
    // One canonical translation is the authoritative centering map.  Retain
    // its binary113-to-binary64 split with Twofold arithmetic so the strict
    // quadrature estimator does not inherit the rounding floor of a long
    // sequence of individually normalized binary64 translations.
    const Twofold cx=Twofold(center.x)+Twofold(correction.x);
    const Twofold cy=Twofold(center.y)+Twofold(correction.y);
    const Twofold cz=Twofold(center.z)+Twofold(correction.z);
    const Twofold px(p.x),py(p.y),pz(p.z);
    const Twofold pc=px*cx+py*cy+pz*cz;
    const Twofold c2=cx*cx+cy*cy+cz*cz;
    const Twofold radial=Twofold(1)-c2;
    if (!(twofold_value(radial)>0.0))
        throw std::runtime_error(
            "compensated Mobius center is outside the open unit ball");
    const Twofold axial=Twofold(2)*(Twofold(1)+pc);
    const Vec3 result{
        twofold_value(radial*px+axial*cx),
        twofold_value(radial*py+axial*cy),
        twofold_value(radial*pz+axial*cz)};
    // The omitted denominator is a common positive projective scale and
    // disappears under radial normalization.  Avoiding its near-antipodal
    // cancellation is essential when the canonical center is close to the
    // boundary of the ball.
    return normalized(result);
}

// Centering can drive the inverse origin within about 1e-22 of the boundary
// on the crowded SHREC glasses.  A binary113 matrix product then loses the
// guard bits needed to certify the residual rotation even though the map is
// perfectly regular.  Reuse the already-available binary512 scalar for this
// tiny (at most a few dozen 4x4 products) factorization; the quadrature hot
// path remains the compensated one-translation binary64 kernel below.
using ChargeScalar=AtlasScalar;
using ChargeVector=std::array<ChargeScalar,4>;
using ChargeMatrix=std::array<std::array<ChargeScalar,4>,4>;

ChargeMatrix charge_identity_matrix() {
    ChargeMatrix result{};
    for (int coordinate=0;coordinate<4;++coordinate)
        result[coordinate][coordinate]=1;
    return result;
}

std::array<ChargeScalar,3> charge_center(Vec3 high,Vec3 low,
                                         ChargeScalar sign=1) {
    return {sign*(ChargeScalar(high.x)+ChargeScalar(low.x)),
            sign*(ChargeScalar(high.y)+ChargeScalar(low.y)),
            sign*(ChargeScalar(high.z)+ChargeScalar(low.z))};
}

ChargeMatrix charge_boost_matrix(const std::array<ChargeScalar,3>& center) {
    ChargeMatrix result{};
    const ChargeScalar squared=center[0]*center[0]+center[1]*center[1]+
                               center[2]*center[2];
    for (int row=0;row<3;++row)
        for (int column=0;column<3;++column)
            result[row][column]=(row==column ? ChargeScalar(1)-squared : 0)+
                                2*center[row]*center[column];
    for (int coordinate=0;coordinate<3;++coordinate) {
        result[coordinate][3]=2*center[coordinate];
        result[3][coordinate]=2*center[coordinate];
    }
    result[3][3]=1+squared;
    return result;
}

ChargeMatrix charge_matrix_product(const ChargeMatrix& first,
                                   const ChargeMatrix& second) {
    ChargeMatrix result{};
    for (int row=0;row<4;++row)
        for (int column=0;column<4;++column)
            for (int inner=0;inner<4;++inner)
                result[row][column]+=first[row][inner]*second[inner][column];
    return result;
}

ChargeVector charge_matrix_vector(const ChargeMatrix& matrix,
                                  const ChargeVector& vector) {
    ChargeVector result{};
    for (int row=0;row<4;++row)
        for (int column=0;column<4;++column)
            result[row]+=matrix[row][column]*vector[column];
    return result;
}

void normalize_charge_matrix(ChargeMatrix& matrix) {
    ChargeScalar maximum=0;
    for (const auto& row : matrix)
        for (const ChargeScalar& value : row)
            maximum=std::max(maximum,abs(value));
    if (!(maximum>0))
        throw std::runtime_error("singular binary113 Mobius composition");
    for (auto& row : matrix)
        for (ChargeScalar& value : row) value/=maximum;
}

void normalize_charge_vector(ChargeVector& vector) {
    ChargeScalar maximum=0;
    for (const ChargeScalar& value : vector)
        maximum=std::max(maximum,abs(value));
    if (!(maximum>0))
        throw std::runtime_error("singular binary113 Mobius point");
    for (ChargeScalar& value : vector) value/=maximum;
}

std::array<ChargeScalar,3> charge_boundary_point(
    const ChargeMatrix& matrix,Vec3 point) {
    std::array<ChargeScalar,3> input{
        ChargeScalar(point.x),ChargeScalar(point.y),ChargeScalar(point.z)};
    const ChargeScalar input_length=sqrt(
        input[0]*input[0]+input[1]*input[1]+input[2]*input[2]);
    if (!(input_length>0))
        throw std::runtime_error("zero binary113 Mobius input ray");
    for (ChargeScalar& value : input) value/=input_length;
    ChargeVector result=charge_matrix_vector(
        matrix,{input[0],input[1],input[2],ChargeScalar(1)});
    if (!(result[3]>0))
        throw std::runtime_error(
            "binary113 Mobius composition left the positive light cone");
    std::array<ChargeScalar,3> spatial{
        result[0]/result[3],result[1]/result[3],result[2]/result[3]};
    const ChargeScalar length=sqrt(spatial[0]*spatial[0]+spatial[1]*spatial[1]+
                                   spatial[2]*spatial[2]);
    if (!(length>0))
        throw std::runtime_error("binary113 Mobius boundary point vanished");
    for (ChargeScalar& value : spatial) value/=length;
    return spatial;
}

struct CanonicalChargeTranslation {
    std::array<ChargeScalar,3> precise_center{};
    Vec3 center{};
    Vec3 correction{};
    std::array<Vec3,3> discarded_rotation{
        Vec3{1,0,0},Vec3{0,1,0},Vec3{0,0,1}};
    double center_correction_magnitude=0.0;
    double center_cast_error=0.0;
    double inverse_origin_ball_margin=1.0;
    int estimated_conditioning_bits=0;
    double origin_residual=0.0;
    double decomposition_residual=0.0;
    double rotation_orthogonality_error=0.0;
    double rotation_determinant=1.0;
    double replay_error=0.0;
};

CanonicalChargeTranslation canonical_charge_translation(
    const std::vector<Vec3>& center,
    const std::vector<Vec3>& correction,
    const std::vector<Vec3>& replay_point) {
    CanonicalChargeTranslation result;
    if (center.empty()) return result;
    if (!correction.empty() && correction.size()!=center.size())
        throw std::runtime_error(
            "Mobius center and correction counts disagree");
    const auto low=[&](std::size_t index) {
        return correction.empty() ? Vec3{} : correction[index];
    };

    ChargeMatrix composition=charge_identity_matrix();
    for (std::size_t index=0;index<center.size();++index) {
        composition=charge_matrix_product(
            charge_boost_matrix(charge_center(center[index],low(index))),
            composition);
        normalize_charge_matrix(composition);
    }

    // If F=T_cn o ... o T_c1, apply its inverse to the ball origin in the
    // reverse order.  L(-c) is the projective inverse of L(c).
    ChargeVector inverse_origin{0,0,0,1};
    for (std::size_t reverse=center.size();reverse>0;--reverse) {
        inverse_origin=charge_matrix_vector(
            charge_boost_matrix(
                charge_center(center[reverse-1],low(reverse-1),-1)),
            inverse_origin);
        normalize_charge_vector(inverse_origin);
    }
    if (!(inverse_origin[3]>0))
        throw std::runtime_error(
            "binary113 inverse Mobius composition left the ball chart");
    std::array<ChargeScalar,3> m{
        inverse_origin[0]/inverse_origin[3],
        inverse_origin[1]/inverse_origin[3],
        inverse_origin[2]/inverse_origin[3]};
    const ChargeScalar m_squared=m[0]*m[0]+m[1]*m[1]+m[2]*m[2];
    const ChargeScalar ball_margin=1-m_squared;
    const ChargeScalar origin_gate=ldexp(ChargeScalar(1),-90);
    if (!(ball_margin>0))
        throw std::runtime_error(
            "canonical Mobius inverse origin left the open unit ball");
    result.inverse_origin_ball_margin=ball_margin.convert_to<double>();
    result.estimated_conditioning_bits=std::max(
        0,static_cast<int>(std::ceil(
              -log(ball_margin).convert_to<double>()/std::log(2.0))));
    constexpr int required_available_bits=90+32;
    if (512-result.estimated_conditioning_bits<required_available_bits)
        throw std::runtime_error(
            "canonical Mobius inverse origin exhausted its binary512 "
            "conditioning guard bits");
    const ChargeScalar denominator=1+sqrt(ball_margin);
    std::array<ChargeScalar,3> canonical{
        -m[0]/denominator,-m[1]/denominator,-m[2]/denominator};
    result.precise_center=canonical;

    const auto split_coordinate=[&](const ChargeScalar& value,double& high,
                                     double& low) {
        high=value.convert_to<double>();
        low=(value-ChargeScalar(high)).convert_to<double>();
        result.center_correction_magnitude=std::max(
            result.center_correction_magnitude,std::abs(low));
        result.center_cast_error=std::max(
            result.center_cast_error,
            abs(value-ChargeScalar(high)-ChargeScalar(low)).convert_to<double>());
    };
    split_coordinate(canonical[0],result.center.x,result.correction.x);
    split_coordinate(canonical[1],result.center.y,result.correction.y);
    split_coordinate(canonical[2],result.center.z,result.correction.z);

    const ChargeMatrix translation=charge_boost_matrix(canonical);
    ChargeVector moved_origin=charge_matrix_vector(
        translation,{m[0],m[1],m[2],ChargeScalar(1)});
    const ChargeScalar moved_origin_norm=sqrt(
        moved_origin[0]*moved_origin[0]+moved_origin[1]*moved_origin[1]+
        moved_origin[2]*moved_origin[2])/abs(moved_origin[3]);
    result.origin_residual=moved_origin_norm.convert_to<double>();
    if (!(moved_origin_norm<=origin_gate))
        throw std::runtime_error(
            "canonical Mobius translation did not send its inverse origin to zero");

    ChargeMatrix rotation=charge_matrix_product(
        composition,charge_boost_matrix(
            {-canonical[0],-canonical[1],-canonical[2]}));
    if (!(rotation[3][3]>0))
        throw std::runtime_error(
            "binary113 Mobius rotation factor has non-positive gauge");
    const ChargeScalar rotation_gauge=rotation[3][3];
    for (auto& row : rotation)
        for (ChargeScalar& value : row) value/=rotation_gauge;
    ChargeScalar decomposition_residual=0;
    for (int coordinate=0;coordinate<3;++coordinate)
        decomposition_residual=std::max({
            decomposition_residual,abs(rotation[coordinate][3]),
            abs(rotation[3][coordinate])});
    result.decomposition_residual=decomposition_residual.convert_to<double>();
    const ChargeScalar decomposition_gate=ldexp(ChargeScalar(1),-85);
    if (!(decomposition_residual<=decomposition_gate))
        throw std::runtime_error(
            "binary113 Mobius factorization retained a translation component");

    ChargeScalar orthogonality_squared=0;
    for (int row=0;row<3;++row)
        for (int column=0;column<3;++column) {
            ChargeScalar value=0;
            for (int inner=0;inner<3;++inner)
                value+=rotation[inner][row]*rotation[inner][column];
            if (row==column) value-=1;
            orthogonality_squared+=value*value;
        }
    const ChargeScalar orthogonality=sqrt(orthogonality_squared);
    const ChargeScalar determinant=
        rotation[0][0]*(rotation[1][1]*rotation[2][2]-
                        rotation[1][2]*rotation[2][1])-
        rotation[0][1]*(rotation[1][0]*rotation[2][2]-
                        rotation[1][2]*rotation[2][0])+
        rotation[0][2]*(rotation[1][0]*rotation[2][1]-
                        rotation[1][1]*rotation[2][0]);
    result.rotation_orthogonality_error=orthogonality.convert_to<double>();
    result.rotation_determinant=determinant.convert_to<double>();
    const ChargeScalar rotation_gate=ldexp(ChargeScalar(1),-80);
    if (!(orthogonality<=rotation_gate) ||
        !(abs(determinant-1)<=rotation_gate))
        throw std::runtime_error(
            "binary113 Mobius factorization did not leave an SO(3) rotation");
    for (int row=0;row<3;++row)
        result.discarded_rotation[row]={
            rotation[row][0].convert_to<double>(),
            rotation[row][1].convert_to<double>(),
            rotation[row][2].convert_to<double>()};

    ChargeScalar replay_error=0;
    std::vector<Vec3> replay=replay_point;
    replay.insert(replay.end(),{
        Vec3{1,0,0},Vec3{-1,0,0},Vec3{0,1,0},Vec3{0,-1,0},
        Vec3{0,0,1},Vec3{0,0,-1}});
    for (const Vec3 point : replay) {
        const auto direct=charge_boundary_point(composition,point);
        const auto translated=charge_boundary_point(translation,point);
        std::array<ChargeScalar,3> rotated{};
        for (int row=0;row<3;++row)
            for (int column=0;column<3;++column)
                rotated[row]+=rotation[row][column]*translated[column];
        const ChargeScalar error=sqrt(
            (direct[0]-rotated[0])*(direct[0]-rotated[0])+
            (direct[1]-rotated[1])*(direct[1]-rotated[1])+
            (direct[2]-rotated[2])*(direct[2]-rotated[2]));
        replay_error=std::max(replay_error,error);
    }
    result.replay_error=replay_error.convert_to<double>();
    if (!(replay_error<=ldexp(ChargeScalar(1),-75)))
        throw std::runtime_error(
            "binary113 canonical Mobius factorization failed replay");
    return result;
}

struct ChargeRayInput {
    std::array<Vec4,3> value{};
    std::array<Vec4,3> correction{};
    std::array<Vec4,3> radius{};
    std::array<double,3> coefficient{};
};

double vec4_component(const Vec4& value,int coordinate) {
    if (coordinate==0) return value.x;
    if (coordinate==1) return value.y;
    if (coordinate==2) return value.z;
    return value.w;
}

// A binary64 value with an absolute forward-error radius.  Radius arithmetic
// is nonnegative and is inflated once at the end for its own fixed operation
// count.  The value path is one ordinary/FMA pass; unlike Twofold it never
// evaluates an error-free transform for a point that the binary64 certificate
// already accepts.
struct RadiusDouble {
    double value = 0.0;
    double radius = 0.0;
};

double outward_up(double value) {
    return std::isfinite(value)
        ? std::nextafter(value,std::numeric_limits<double>::infinity())
        : value;
}

RadiusDouble exact_double(double value) { return {value,0.0}; }

RadiusDouble bounded_charge_scalar(const ChargeScalar& exact) {
    const double value=exact.convert_to<double>();
    const ChargeScalar exact_error=abs(exact-ChargeScalar(value));
    double radius=exact_error.convert_to<double>();
    if (exact_error>0) radius=outward_up(radius);
    return {value,radius};
}

constexpr double binary64_unit=0x1p-53;

double certified_nonnegative_radius(double radius,int operation_count) {
    if (!(radius>=0.0) || !std::isfinite(radius) || operation_count<0)
        return std::numeric_limits<double>::infinity();
    const double count=static_cast<double>(operation_count);
    const double gamma=(count*binary64_unit)/(
        1.0-count*binary64_unit);
    return outward_up(
        radius*(1.0+gamma)+
        count*std::numeric_limits<double>::denorm_min());
}

RadiusDouble bounded_add(RadiusDouble first,RadiusDouble second) {
    const double value=first.value+second.value;
    return {value,first.radius+second.radius+
                  binary64_unit*(std::abs(first.value)+
                                 std::abs(second.value))};
}

RadiusDouble bounded_negate(RadiusDouble value) {
    return {-value.value,value.radius};
}

RadiusDouble bounded_subtract(RadiusDouble first,RadiusDouble second) {
    return bounded_add(first,bounded_negate(second));
}

RadiusDouble bounded_multiply(RadiusDouble first,RadiusDouble second) {
    const double value=first.value*second.value;
    return {value,std::abs(first.value)*second.radius+
                  std::abs(second.value)*first.radius+
                  first.radius*second.radius+
                  binary64_unit*std::abs(value)};
}

RadiusDouble bounded_fma(RadiusDouble first,RadiusDouble second,
                         RadiusDouble addend) {
    const double value=std::fma(first.value,second.value,addend.value);
    return {value,std::abs(first.value)*second.radius+
                  std::abs(second.value)*first.radius+
                  first.radius*second.radius+addend.radius+
                  binary64_unit*std::abs(value)};
}

RadiusDouble charge_input_component(const ChargeRayInput& input,
                                    int basis,int coordinate) {
    RadiusDouble result=bounded_add(
        exact_double(vec4_component(input.value[basis],coordinate)),
        exact_double(vec4_component(input.correction[basis],coordinate)));
    result.radius+=std::abs(
        vec4_component(input.radius[basis],coordinate));
    return result;
}

Twofold charge_input_component_twofold(const ChargeRayInput& input,
                                       int basis,int coordinate) {
    return Twofold(vec4_component(input.value[basis],coordinate),
                   vec4_component(input.correction[basis],coordinate));
}

template <class Scalar>
Scalar charge_input_component_precise(const ChargeRayInput& input,
                                      int basis,int coordinate) {
    return Scalar(vec4_component(input.value[basis],coordinate))+
           Scalar(vec4_component(input.correction[basis],coordinate));
}

struct PreparedChargeCenter {
    bool identity = true;
    std::array<ChargeScalar,3> exact_center{};
    std::array<ChargeScalar,3> exact_direction{};
    ChargeScalar exact_q = 1;
    std::array<RadiusDouble,3> direction64{};
    RadiusDouble q64=exact_double(1.0);
    std::array<Twofold,3> direction106{};
    Twofold q106{1.0};
};

PreparedChargeCenter prepare_charge_center(
    const std::array<ChargeScalar,3>& exact_center) {
    PreparedChargeCenter result;
    result.exact_center=exact_center;
    const ChargeScalar squared=
        exact_center[0]*exact_center[0]+exact_center[1]*exact_center[1]+
        exact_center[2]*exact_center[2];
    if (squared==0) return result;
    if (!(squared>0) || !(squared<1))
        throw std::runtime_error(
            "prepared charge center left the open unit ball");
    result.identity=false;
    const ChargeScalar radius=sqrt(squared);
    result.exact_q=(ChargeScalar(1)-radius)/(ChargeScalar(1)+radius);
    if (!(result.exact_q>0))
        throw std::runtime_error(
            "prepared charge center lost the open-ball margin");
    result.q64=bounded_charge_scalar(result.exact_q);
    const double q_high=result.exact_q.convert_to<double>();
    const double q_low=(result.exact_q-ChargeScalar(q_high)).convert_to<double>();
    result.q106={q_high,q_low};
    for (int coordinate=0;coordinate<3;++coordinate) {
        result.exact_direction[coordinate]=exact_center[coordinate]/radius;
        result.direction64[coordinate]=bounded_charge_scalar(
            result.exact_direction[coordinate]);
        const double high=result.exact_direction[coordinate].convert_to<double>();
        const double low=(result.exact_direction[coordinate]-
                          ChargeScalar(high)).convert_to<double>();
        result.direction106[coordinate]={high,low};
    }
    return result;
}

struct Binary64ChargePoint {
    Vec3 point{};
    double condition=std::numeric_limits<double>::infinity();
    double error_bound=std::numeric_limits<double>::infinity();
    bool certified=false;
};

Binary64ChargePoint binary64_charge_point(
    const ChargeRayInput& input,const PreparedChargeCenter& center) {
    std::array<RadiusDouble,4> ray{};
    std::array<double,3> ray_absolute{};
    for (int coordinate=0;coordinate<4;++coordinate) {
        RadiusDouble accumulated=exact_double(0.0);
        for (int basis=0;basis<3;++basis) {
            const RadiusDouble component=
                charge_input_component(input,basis,coordinate);
            accumulated=bounded_fma(
                exact_double(input.coefficient[basis]),
                component,accumulated);
            if (coordinate<3)
                ray_absolute[coordinate]+=
                    std::abs(input.coefficient[basis])*
                    (std::abs(component.value)+component.radius);
        }
        accumulated.radius=certified_nonnegative_radius(
            accumulated.radius,32);
        ray[coordinate]=accumulated;
    }
    if (!(ray[3].value>ray[3].radius)) return {};
    const double ray_norm=std::sqrt(std::fma(
        ray[0].value,ray[0].value,std::fma(
            ray[1].value,ray[1].value,ray[2].value*ray[2].value)));
    const double ray_radius=certified_nonnegative_radius(
        std::hypot(ray[0].radius,
                   std::hypot(ray[1].radius,ray[2].radius)),16);
    const double ray_norm_rounding=8.0*binary64_unit*ray_norm;
    const double ray_norm_lower=ray_norm-ray_radius-ray_norm_rounding;
    if (!(ray_norm_lower>0.0)) return {};
    std::array<RadiusDouble,3> point{};
    const double point_radius=certified_nonnegative_radius(
        2.0*(ray_radius+ray_norm_rounding)/ray_norm_lower+
        8.0*binary64_unit,32);
    for (int coordinate=0;coordinate<3;++coordinate)
        point[coordinate]={ray[coordinate].value/ray_norm,point_radius};
    const double absolute_ray_norm=std::hypot(
        ray_absolute[0],std::hypot(ray_absolute[1],ray_absolute[2]));
    double condition=std::max(1.0,absolute_ray_norm/ray_norm);
    std::array<RadiusDouble,3> result=point;
    if (!center.identity) {
        std::array<RadiusDouble,3> h{};
        RadiusDouble delta=exact_double(0.0);
        for (int coordinate=0;coordinate<3;++coordinate) {
            h[coordinate]=bounded_add(point[coordinate],
                                      center.direction64[coordinate]);
            delta=bounded_fma(
                exact_double(0.5),
                bounded_multiply(h[coordinate],h[coordinate]),delta);
        }
        const RadiusDouble q_squared=bounded_multiply(center.q64,center.q64);
        const RadiusDouble axial=bounded_subtract(
            bounded_multiply(bounded_add(exact_double(1.0),q_squared),delta),
            bounded_multiply(exact_double(2.0),q_squared));
        std::array<RadiusDouble,3> numerator{};
        for (int coordinate=0;coordinate<3;++coordinate) {
            const RadiusDouble tangent=bounded_subtract(
                h[coordinate],bounded_multiply(
                    delta,center.direction64[coordinate]));
            numerator[coordinate]=bounded_fma(
                bounded_multiply(exact_double(2.0),center.q64),tangent,
                bounded_multiply(axial,center.direction64[coordinate]));
            numerator[coordinate].radius=certified_nonnegative_radius(
                numerator[coordinate].radius,160);
        }
        const double numerator_norm=std::sqrt(std::fma(
            numerator[0].value,numerator[0].value,std::fma(
                numerator[1].value,numerator[1].value,
                numerator[2].value*numerator[2].value)));
        const double numerator_radius=certified_nonnegative_radius(
            std::hypot(numerator[0].radius,
                       std::hypot(numerator[1].radius,
                                  numerator[2].radius)),16);
        const double numerator_norm_rounding=
            8.0*binary64_unit*numerator_norm;
        const double numerator_norm_lower=
            numerator_norm-numerator_radius-numerator_norm_rounding;
        if (!(numerator_norm_lower>0.0)) return {};
        const double normalized_radius=certified_nonnegative_radius(
            2.0*(numerator_radius+numerator_norm_rounding)/
                numerator_norm_lower+8.0*binary64_unit,32);
        for (int coordinate=0;coordinate<3;++coordinate)
            result[coordinate]={
                numerator[coordinate].value/numerator_norm,
                normalized_radius};
        const double q=std::abs(center.q64.value);
        const double delta_value=std::abs(delta.value);
        const double h_norm=std::sqrt(std::max(0.0,2.0*delta_value));
        const double absolute_sum=
            2.0*q*(h_norm+delta_value)+
            (1.0+q*q)*delta_value+2.0*q*q;
        condition*=std::max(1.0,absolute_sum/numerator_norm);
    }
    Binary64ChargePoint output;
    output.point={result[0].value,result[1].value,result[2].value};
    // At most 256 ordinary nonnegative operations contribute to all radius
    // expressions above.  Inflate once for their own rounding, then widen the
    // final scalar receipt by one representable step.
    constexpr double radius_gamma=
        (256.0*binary64_unit)/(1.0-256.0*binary64_unit);
    output.error_bound=outward_up(
        std::hypot(result[0].radius,
                   std::hypot(result[1].radius,result[2].radius))*
            (1.0+radius_gamma)+
        256.0*std::numeric_limits<double>::denorm_min());
    output.condition=condition;
    output.certified=std::isfinite(
        output.point.x+output.point.y+output.point.z+condition+
        output.error_bound);
    return output;
}

struct CompensatedChargePoint {
    Vec3 point{};
    double condition=1.0;
    double carrier_error=0.0;
};

CompensatedChargePoint compensated_charge_point(
    const ChargeRayInput& input,const PreparedChargeCenter& center) {
    std::array<Twofold,4> ray{};
    std::array<double,4> ray_radius{};
    std::array<double,3> ray_absolute{};
    for (int basis=0;basis<3;++basis) {
        const Twofold coefficient(input.coefficient[basis]);
        for (int coordinate=0;coordinate<4;++coordinate) {
            const Twofold component=charge_input_component_twofold(
                input,basis,coordinate);
            ray[coordinate]=ray[coordinate]+coefficient*component;
            const double component_radius=std::abs(
                vec4_component(input.radius[basis],coordinate));
            ray_radius[coordinate]+=
                std::abs(input.coefficient[basis])*component_radius;
            if (coordinate<3)
                ray_absolute[coordinate]+=
                    std::abs(input.coefficient[basis])*
                    (std::abs(twofold_value(component))+component_radius);
        }
    }
    for (double& radius:ray_radius)
        radius=certified_nonnegative_radius(radius,16);
    if (!(twofold_value(ray[3])>ray_radius[3]))
        throw std::runtime_error(
            "compensated charge ray left the positive homogeneous cell");
    const Twofold ray_norm=twofold_sqrt(
        ray[0]*ray[0]+ray[1]*ray[1]+ray[2]*ray[2]);
    if (!(twofold_value(ray_norm)>0.0))
        throw std::runtime_error("compensated charge ray vanished");
    const std::array<Twofold,3> point{
        ray[0]/ray_norm,ray[1]/ray_norm,ray[2]/ray_norm};
    const double ray_norm_value=twofold_value(ray_norm);
    const double carrier_spatial_radius=certified_nonnegative_radius(
        std::hypot(ray_radius[0],std::hypot(
            ray_radius[1],ray_radius[2])),16);
    const double carrier_norm_lower=
        ray_norm_value-carrier_spatial_radius;
    if (!(carrier_norm_lower>0.0))
        return {{},std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity()};
    const double radial_carrier_error=outward_up(
        2.0*carrier_spatial_radius/carrier_norm_lower);
    const double ray_condition=std::hypot(
        ray_absolute[0],std::hypot(ray_absolute[1],ray_absolute[2]))/
        ray_norm_value;
    if (center.identity)
        return {{twofold_value(point[0]),twofold_value(point[1]),
                 twofold_value(point[2])},ray_condition,
                radial_carrier_error};
    const Twofold q=center.q106;
    const auto& direction=center.direction106;
    std::array<Twofold,3> h{};
    Twofold delta{};
    for (int coordinate=0;coordinate<3;++coordinate) {
        h[coordinate]=point[coordinate]+direction[coordinate];
        delta=delta+h[coordinate]*h[coordinate]/Twofold(2);
    }
    const Twofold q_squared=q*q;
    const Twofold axial=(Twofold(1)+q_squared)*delta-
                         Twofold(2)*q_squared;
    std::array<Twofold,3> numerator{};
    std::array<double,3> numerator_absolute{};
    for (int coordinate=0;coordinate<3;++coordinate) {
        const Twofold tangent=h[coordinate]-delta*direction[coordinate];
        numerator[coordinate]=Twofold(2)*q*tangent+
                              axial*direction[coordinate];
        numerator_absolute[coordinate]=
            2.0*std::abs(twofold_value(q))*
                (std::abs(twofold_value(h[coordinate]))+
                 std::abs(twofold_value(delta*direction[coordinate])))+
            std::abs(twofold_value(
                (Twofold(1)+q_squared)*delta*direction[coordinate]))+
            2.0*std::abs(twofold_value(
                q_squared*direction[coordinate]));
    }
    const Twofold numerator_norm=twofold_sqrt(
        numerator[0]*numerator[0]+numerator[1]*numerator[1]+
        numerator[2]*numerator[2]);
    const double numerator_norm_value=twofold_value(numerator_norm);
    if (!(numerator_norm_value>0.0))
        return {{},std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity()};
    const double q_value=std::abs(twofold_value(q));
    if (!(q_value>0.0) || !std::isfinite(q_value))
        return {{},std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity()};
    const double delta_value=std::abs(twofold_value(delta));
    const double h_norm=std::sqrt(std::max(0.0,2.0*delta_value));
    const double stable_absolute_sum=
        2.0*q_value*(h_norm+delta_value)+
        (1.0+q_value*q_value)*delta_value+2.0*q_value*q_value;
    // q and the center direction are prepared once from the authoritative
    // center, so their construction error is not amplified afresh at every
    // sample.  Only actual numerator cancellation belongs in the pointwise
    // condition number.
    const double numerator_condition=std::max(
        1.0,stable_absolute_sum/numerator_norm_value);
    CompensatedChargePoint result;
    result.condition=ray_condition*numerator_condition;
    // The carrier interval perturbs the pre-Mobius unit direction by at most
    // radial_carrier_error.  Four times the stable numerator condition is a
    // conservative Lipschitz envelope for the factored h/q action and its
    // final normalization; it is charged explicitly against every tier.
    result.carrier_error=outward_up(
        4.0*radial_carrier_error*numerator_condition);
    result.point=normalized({
        twofold_value(numerator[0]/numerator_norm),
        twofold_value(numerator[1]/numerator_norm),
        twofold_value(numerator[2]/numerator_norm)});
    return result;
}

template <class Scalar>
double precise_charge_condition(
    const ChargeRayInput& input,
    const PreparedChargeCenter& prepared_center) {
    std::array<Scalar,4> ray{};
    std::array<Scalar,3> ray_absolute{};
    for (int basis=0;basis<3;++basis) {
        const Scalar coefficient=Scalar(input.coefficient[basis]);
        for (int coordinate=0;coordinate<4;++coordinate) {
            const Scalar component=charge_input_component_precise<Scalar>(
                input,basis,coordinate);
            ray[coordinate]+=coefficient*component;
            if (coordinate<3)
                ray_absolute[coordinate]+=
                    abs(coefficient)*(
                        abs(component)+Scalar(std::abs(
                            vec4_component(input.radius[basis],coordinate))));
        }
    }
    if (!(ray[3]>0))
        throw std::runtime_error(
            "precise charge condition left the positive homogeneous cell");
    const Scalar ray_norm=sqrt(
        ray[0]*ray[0]+ray[1]*ray[1]+ray[2]*ray[2]);
    if (!(ray_norm>0))
        throw std::runtime_error("precise charge condition ray vanished");
    const Scalar ray_condition=sqrt(
        ray_absolute[0]*ray_absolute[0]+ray_absolute[1]*ray_absolute[1]+
        ray_absolute[2]*ray_absolute[2])/ray_norm;
    Scalar total_condition=ray_condition;
    if (!prepared_center.identity) {
        const Scalar q=Scalar(prepared_center.exact_q);
        if (!(q>0))
            throw std::runtime_error(
                "precise charge condition lost the open-ball margin");
        const std::array<Scalar,3> direction{
            Scalar(prepared_center.exact_direction[0]),
            Scalar(prepared_center.exact_direction[1]),
            Scalar(prepared_center.exact_direction[2])};
        std::array<Scalar,3> point{
            ray[0]/ray_norm,ray[1]/ray_norm,ray[2]/ray_norm};
        std::array<Scalar,3> h{};
        Scalar delta=0;
        for (int coordinate=0;coordinate<3;++coordinate) {
            h[coordinate]=point[coordinate]+direction[coordinate];
            delta+=h[coordinate]*h[coordinate]/2;
        }
        const Scalar q_squared=q*q;
        const Scalar axial=(1+q_squared)*delta-2*q_squared;
        std::array<Scalar,3> numerator{};
        for (int coordinate=0;coordinate<3;++coordinate)
            numerator[coordinate]=
                2*q*(h[coordinate]-delta*direction[coordinate])+
                axial*direction[coordinate];
        const Scalar numerator_norm=sqrt(
            numerator[0]*numerator[0]+numerator[1]*numerator[1]+
            numerator[2]*numerator[2]);
        if (!(numerator_norm>0))
            throw std::runtime_error(
                "precise charge condition numerator vanished");
        const Scalar h_norm=sqrt(2*abs(delta));
        const Scalar stable_absolute_sum=
            2*abs(q)*(h_norm+abs(delta))+
            (1+q_squared)*abs(delta)+2*q_squared;
        const Scalar center_condition=std::max(
            Scalar(1),stable_absolute_sum/numerator_norm);
        total_condition*=center_condition;
    }
    const Scalar maximum=Scalar(std::numeric_limits<double>::max());
    if (!(total_condition<maximum))
        return std::numeric_limits<double>::max();
    const double result=total_condition.template convert_to<double>();
    return std::isfinite(result) ? result :
        std::numeric_limits<double>::max();
}

template <class Scalar>
Vec3 precise_charge_point(
    const ChargeRayInput& input,
    const PreparedChargeCenter& prepared_center) {
    std::array<Scalar,4> ray{};
    for (int basis=0;basis<3;++basis) {
        const Scalar coefficient=Scalar(input.coefficient[basis]);
        for (int coordinate=0;coordinate<4;++coordinate)
            ray[coordinate]+=
                coefficient*charge_input_component_precise<Scalar>(
                    input,basis,coordinate);
    }
    if (!(ray[3]>0))
        throw std::runtime_error(
            "precise charge ray left the positive homogeneous cell");
    const Scalar ray_norm=sqrt(
        ray[0]*ray[0]+ray[1]*ray[1]+ray[2]*ray[2]);
    if (!(ray_norm>0))
        throw std::runtime_error("precise charge ray vanished");
    std::array<Scalar,3> point{
        ray[0]/ray_norm,ray[1]/ray_norm,ray[2]/ray_norm};
    if (prepared_center.identity)
        return normalized({point[0].template convert_to<double>(),
                           point[1].template convert_to<double>(),
                           point[2].template convert_to<double>()});
    const Scalar q=Scalar(prepared_center.exact_q);
    const std::array<Scalar,3> direction{
        Scalar(prepared_center.exact_direction[0]),
        Scalar(prepared_center.exact_direction[1]),
        Scalar(prepared_center.exact_direction[2])};
    std::array<Scalar,3> h{};
    Scalar delta=0;
    for (int coordinate=0;coordinate<3;++coordinate) {
        h[coordinate]=point[coordinate]+direction[coordinate];
        delta+=h[coordinate]*h[coordinate]/2;
    }
    const Scalar q_squared=q*q;
    const Scalar axial=(1+q_squared)*delta-2*q_squared;
    std::array<Scalar,3> numerator{};
    for (int coordinate=0;coordinate<3;++coordinate)
        numerator[coordinate]=
            2*q*(h[coordinate]-delta*direction[coordinate])+
            axial*direction[coordinate];
    const Scalar numerator_norm=sqrt(
        numerator[0]*numerator[0]+numerator[1]*numerator[1]+
        numerator[2]*numerator[2]);
    if (!(numerator_norm>0))
        throw std::runtime_error("precise canonical Mobius numerator vanished");
    return normalized({
        (numerator[0]/numerator_norm).template convert_to<double>(),
        (numerator[1]/numerator_norm).template convert_to<double>(),
        (numerator[2]/numerator_norm).template convert_to<double>()});
}

struct FilteredChargePoint {
    Vec3 point{};
    double condition=1.0;
    double error_bound=0.0;
    int precision_bits=53;
};

FilteredChargePoint filtered_charge_point(
    const ChargeRayInput& input,const PreparedChargeCenter& center,
    double error_budget) {
    const Binary64ChargePoint ordinary=binary64_charge_point(input,center);
    if (ordinary.certified && ordinary.error_bound<=error_budget)
        return {ordinary.point,ordinary.condition,
                ordinary.error_bound,53};
    const CompensatedChargePoint fast=
        compensated_charge_point(input,center);
    const bool fast_available=std::isfinite(fast.condition) &&
                              std::isfinite(fast.carrier_error);
    const double condition=fast_available ? fast.condition :
        precise_charge_condition<ChargeScalar>(input,center);
    double carrier_error=fast_available ? fast.carrier_error : 0.0;
    if (!fast_available) {
        for (int basis=0;basis<3;++basis)
            for (int coordinate=0;coordinate<4;++coordinate)
                if (vec4_component(input.radius[basis],coordinate)>0.0)
                    carrier_error=std::numeric_limits<double>::infinity();
    }
    const double twofold_unit=std::ldexp(1.0,-106);
    const double binary113_unit=std::ldexp(1.0,-113);
    const double cast_floor=16.0*std::ldexp(1.0,-53);
    const double twofold_bound=
        carrier_error+cast_floor+1024.0*twofold_unit*condition;
    if (fast_available && twofold_bound<=error_budget)
        return {fast.point,fast.condition,twofold_bound,106};
    const double binary113_bound=
        carrier_error+cast_floor+1024.0*binary113_unit*condition;
    if (binary113_bound<=error_budget)
        return {precise_charge_point<RingPolishScalar>(input,center),
                condition,binary113_bound,113};
    return {precise_charge_point<ChargeScalar>(input,center),
            condition,carrier_error+cast_floor,512};
}

Vec4 mobius_boost_homogeneous(Vec4 ray, Vec3 center) {
    // The ball automorphism is projective: on a homogeneous ball point
    // (x,w), its Lorentz representative is
    //
    //   x'=(1-|c|^2)x+2(w+x.c)c,
    //   w'=(1+|c|^2)w+2x.c.
    //
    // Applying this linear map before radial projection is essential for a
    // chordal projective face.  Normalizing x first is undefined whenever the
    // origin lies on that face (the regular tetrahedron is the minimal
    // regression).
    const long double cx=center.x,cy=center.y,cz=center.z;
    const long double x=ray.x,y=ray.y,z=ray.z,w=ray.w;
    const long double c2=cx*cx+cy*cy+cz*cz;
    if (!(c2<1.0L) || !std::isfinite(static_cast<double>(c2)))
        throw std::runtime_error(
            "homogeneous Mobius center is outside the open unit ball");
    const long double xc=x*cx+y*cy+z*cz;
    const long double radial=1.0L-c2;
    const long double axial=2.0L*(w+xc);
    Vec4 result{
        static_cast<double>(radial*x+axial*cx),
        static_cast<double>(radial*y+axial*cy),
        static_cast<double>(radial*z+axial*cz),
        static_cast<double>((1.0L+c2)*w+2.0L*xc)};
    if (!(result.w>0.0) ||
        !std::isfinite(result.x+result.y+result.z+result.w))
        throw std::runtime_error(
            "homogeneous Mobius boost left the positive ball cone");
    return result;
}

void convexify_projective_radialization(
    Mesh& mesh, std::vector<RefinementTriangle>& refinement,
    FactorizedMap& map, Certificate& certificate) {
    if (mesh.vertices.size()<4 || mesh.faces.empty() || refinement.empty())
        throw std::runtime_error(
            "projective radialization needs a closed full-dimensional mesh");
    Vec3 mean{};
    for (Vec3 vertex : mesh.vertices) mean=mean+vertex;
    mean=(1.0/static_cast<double>(mesh.vertices.size()))*mean;
    const double mean_squared=dot(mean,mean);
    if (!(mean_squared<1.0) || !std::isfinite(mean_squared))
        throw std::runtime_error(
            "spherical vertex mean is not inside the open unit ball");
    const double denominator=1.0+std::sqrt(std::max(0.0,1.0-mean_squared));
    const Vec3 center=(-1.0/denominator)*mean;
    map.homogeneous_convexification_applied=true;
    map.homogeneous_convexification_center=center;

    // The arithmetic mean has a strictly positive coefficient at every
    // vertex.  Sending it to the ball origin therefore puts the origin in the
    // strict interior of the transformed convex polyhedron.  Bake this one
    // projective boost into every common-refinement ray.  Later hyperbolic
    // barycenter moves remain ordinary boundary post-compositions.
    for (RefinementTriangle& triangle : refinement)
        for (Vec4& target : triangle.target_homogeneous)
            target=mobius_boost_homogeneous(target,center);
    for (Vec3& vertex : mesh.vertices)
        vertex=mobius_translate(vertex,center);

    std::vector<double> signed_margin;
    signed_margin.reserve(mesh.faces.size());
    double positive=0.0,negative=0.0;
    for (const auto& face : mesh.faces) {
        const Vec3 a=mesh.vertices[face[0]];
        const Vec3 b=mesh.vertices[face[1]];
        const Vec3 c=mesh.vertices[face[2]];
        const Vec3 normal=cross(b-a,c-a);
        const double length=norm(normal);
        if (!(length>std::numeric_limits<double>::min()) ||
            !std::isfinite(length))
            throw std::runtime_error(
                "convexified projective target has a collapsed face plane");
        const double margin=dot(normal,a)/length;
        signed_margin.push_back(margin);
        if (margin>=0.0) positive+=margin;
        else negative-=margin;
    }
    const double orientation=positive>=negative ? 1.0 : -1.0;
    certificate.minimum_projective_radialization_margin=
        std::numeric_limits<double>::infinity();
    for (double margin : signed_margin)
        certificate.minimum_projective_radialization_margin=std::min(
            certificate.minimum_projective_radialization_margin,
            orientation*margin);
    certificate.projective_radialization_certified=
        certificate.minimum_projective_radialization_margin>1e-12;
    if (!certificate.projective_radialization_certified)
        throw std::runtime_error(
            "convexifying homogeneous boost did not put the origin strictly "
            "inside every oriented face plane");
}

double center_continuous_refinement_charge(
    Mesh& mesh, const std::vector<RefinementTriangle>& refinement,
    const std::vector<double>& input_face_mass, Certificate& certificate,
    FactorizedMap& map) {
    const auto started=std::chrono::steady_clock::now();
    constexpr double quadrature_tolerance=2.5e-11;
    constexpr double centroid_tolerance=5e-11;
    constexpr int maximum_depth=7;
    int leaf_build_number=0;
    struct PreparedCell {
        std::array<Vec4,3> target{};
        std::array<Vec4,3> target_correction{};
        std::array<Vec4,3> target_radius{};
        double mass=0.0;
        std::size_t refinement_index=0;
    };
    struct Node {
        int cell=-1;
        std::array<std::array<double,3>,3> beta{};
        double mass=0.0;
        int depth=0;
    };
    struct Atom { Vec3 point{}; double weight=0.0; };
    struct Moments {
        double mass=0.0;
        Eigen::Vector3d first=Eigen::Vector3d::Zero();
        Eigen::Matrix3d second=Eigen::Matrix3d::Zero();
    };
    struct CompensatedMoments {
        Twofold mass{};
        std::array<Twofold,3> first{};
        std::array<std::array<Twofold,3>,3> second{};
    };
    const auto add_compensated_sample=[](
        CompensatedMoments& moment,double weight,Vec3 point) {
        const Twofold w(weight);
        const std::array<Twofold,3> p{
            Twofold(point.x),Twofold(point.y),Twofold(point.z)};
        moment.mass=moment.mass+w;
        for (int row=0;row<3;++row) {
            moment.first[row]=moment.first[row]+w*p[row];
            for (int column=0;column<3;++column)
                moment.second[row][column]=
                    moment.second[row][column]+w*p[row]*p[column];
        }
    };
    const auto add_moments=[](Moments& destination,const Moments& source) {
        destination.mass+=source.mass;
        destination.first+=source.first;
        destination.second+=source.second;
    };
    const auto determinant3=[](const std::array<std::array<double,3>,3>& value) {
        return value[0][0]*(value[1][1]*value[2][2]-value[1][2]*value[2][1])-
               value[0][1]*(value[1][0]*value[2][2]-value[1][2]*value[2][0])+
               value[0][2]*(value[1][0]*value[2][1]-value[1][1]*value[2][0]);
    };
    if (input_face_mass.empty() || refinement.empty())
        throw std::runtime_error("continuous common-refinement charge is empty");
    Twofold compensated_input_mass{};
    for (double mass : input_face_mass)
        compensated_input_mass=compensated_input_mass+Twofold(mass);
    certificate.continuous_charge_input_mass=
        twofold_value(compensated_input_mass);
    certificate.continuous_charge_zero_mass_faces=static_cast<int>(std::count_if(
        input_face_mass.begin(),input_face_mass.end(),
        [](double mass) { return mass==0.0; }));
    if (!(certificate.continuous_charge_input_mass>0.0))
        throw std::runtime_error("continuous input charge has zero physical mass");
    std::vector<PreparedCell> cell;
    std::vector<Node> root;
    cell.reserve(refinement.size());
    root.reserve(refinement.size());
    for (std::size_t refinement_index=0;
         refinement_index<refinement.size();++refinement_index) {
        const RefinementTriangle& triangle=refinement[refinement_index];
        if (triangle.input_face<0 ||
            triangle.input_face>=static_cast<int>(input_face_mass.size()))
            throw std::runtime_error(
                "common-refinement charge has an invalid input-face index");
        const double face_mass=input_face_mass[triangle.input_face];
        if (!(face_mass>0.0)) continue;
        std::array<std::array<double,3>,3> source{};
        PreparedCell prepared;
        prepared.refinement_index=refinement_index;
        for (int corner=0; corner<3; ++corner) {
            const auto& homogeneous=triangle.source_homogeneous[corner];
            const double sigma=homogeneous[0]+homogeneous[1]+homogeneous[2];
            if (!(sigma>0.0) || !std::isfinite(sigma))
                throw std::runtime_error(
                    "continuous charge has a non-positive source denominator");
            for (int coordinate=0; coordinate<3; ++coordinate)
                source[corner][coordinate]=homogeneous[coordinate]/sigma;
            prepared.target[corner]=triangle.target_shadow_high[corner];
            prepared.target_correction[corner]=
                triangle.target_shadow_correction[corner];
            prepared.target_radius[corner]=
                triangle.target_shadow_residual[corner];
            const double w_lower=
                prepared.target[corner].w+
                prepared.target_correction[corner].w-
                std::abs(prepared.target_radius[corner].w);
            double component_sum=0.0;
            for (int coordinate=0;coordinate<4;++coordinate)
                component_sum+=
                    std::abs(vec4_component(prepared.target[corner],coordinate))+
                    std::abs(vec4_component(
                        prepared.target_correction[corner],coordinate))+
                    std::abs(vec4_component(
                        prepared.target_radius[corner],coordinate));
            if (!(w_lower>0.0) || !std::isfinite(component_sum))
                throw std::runtime_error(
                    "continuous charge has an invalid universal target shadow");
        }
        prepared.mass=face_mass*std::abs(determinant3(source));
        if (!(prepared.mass>0.0) || !std::isfinite(prepared.mass))
            throw std::runtime_error(
                "continuous charge has a non-positive refinement-cell mass");
        const int index=static_cast<int>(cell.size());
        cell.push_back(prepared);
        Node node;
        node.cell=index;
        node.mass=prepared.mass;
        for (int corner=0; corner<3; ++corner)
            node.beta[corner][corner]=1.0;
        root.push_back(node);
    }
    if (root.empty())
        throw std::runtime_error("continuous charge has no measured refinement cells");
    std::vector<Vec3>& centers=map.mobius_translation_centers;
    std::vector<Vec3>& center_correction=
        map.mobius_translation_center_corrections;
    centers.clear();
    center_correction.clear();
    const std::vector<Vec3> precenter_vertex=mesh.vertices;
    int accepted_move_count=0;
    int collapse_stage_count=0;
    double action_error_budget=1e-7/1024.0;
    std::optional<std::array<ChargeScalar,3>> exact_canonical_center;
    PreparedChargeCenter prepared_canonical_center=
        prepare_charge_center({});
    const auto apply_charge_input=[&](const ChargeRayInput& input) {
        if (!centers.empty() &&
            (centers.size()!=1 || center_correction.size()!=1 ||
             !exact_canonical_center.has_value()))
            throw std::runtime_error(
                "continuous charge did not retain one canonical Mobius center");
        const FilteredChargePoint filtered=filtered_charge_point(
            input,prepared_canonical_center,action_error_budget);
        certificate.continuous_charge_maximum_action_condition=std::max(
            certificate.continuous_charge_maximum_action_condition,
            filtered.condition);
        certificate.continuous_charge_maximum_action_error_bound=std::max(
            certificate.continuous_charge_maximum_action_error_bound,
            filtered.error_bound);
        if (filtered.precision_bits==53) {
            ++certificate.continuous_charge_binary64_points;
            if (prepared_canonical_center.identity)
                ++certificate.continuous_charge_binary64_identity_points;
        } else if (filtered.precision_bits==106)
            ++certificate.continuous_charge_binary106_points;
        else if (filtered.precision_bits==113)
            ++certificate.continuous_charge_binary113_fallback_points;
        else if (filtered.precision_bits==512)
            ++certificate.continuous_charge_binary512_fallback_points;
        return filtered.point;
    };
    const auto collapse_centers=[&]() {
        if (centers.empty()) return;
        // A singleton whose move count is already recorded is the canonical
        // representative produced by the preceding stage.  Re-factoring it
        // would yield an identity rotation and overwrite the nontrivial
        // provenance of the last actual sequence collapse.
        if (centers.size()==1 &&
            map.mobius_original_translation_moves==accepted_move_count)
            return;
        const CanonicalChargeTranslation canonical=
            canonical_charge_translation(
                centers,center_correction,precenter_vertex);
        centers.assign(1,canonical.center);
        center_correction.assign(1,canonical.correction);
        exact_canonical_center=canonical.precise_center;
        prepared_canonical_center=prepare_charge_center(
            canonical.precise_center);
        ++collapse_stage_count;
        map.mobius_original_translation_moves=accepted_move_count;
        map.mobius_translation_collapse_applied=accepted_move_count>1;
        map.mobius_discarded_rotation=canonical.discarded_rotation;
        for (int coordinate=0;coordinate<3;++coordinate) {
            std::ostringstream exact;
            exact << std::setprecision(
                std::numeric_limits<ChargeScalar>::max_digits10)
                  << canonical.precise_center[coordinate];
            map.mobius_translation_center_binary512[coordinate]=exact.str();
        }
        certificate.continuous_charge_original_translation_moves=
            accepted_move_count;
        certificate.continuous_charge_translation_collapse_applied=
            map.mobius_translation_collapse_applied;
        certificate.continuous_charge_translation_center_correction_magnitude=
            canonical.center_correction_magnitude;
        certificate.continuous_charge_translation_center_cast_error=
            canonical.center_cast_error;
        certificate.continuous_charge_translation_inverse_origin_ball_margin=
            canonical.inverse_origin_ball_margin;
        certificate.continuous_charge_translation_composition_precision_bits=512;
        certificate.continuous_charge_translation_estimated_conditioning_bits=
            canonical.estimated_conditioning_bits;
        certificate.continuous_charge_translation_available_precision_bits=
            512-canonical.estimated_conditioning_bits;
        certificate.continuous_charge_translation_collapse_stages=
            collapse_stage_count;
        certificate.continuous_charge_translation_origin_residual=
            canonical.origin_residual;
        certificate.continuous_charge_decomposition_residual=
            canonical.decomposition_residual;
        certificate.continuous_charge_decomposition_rotation_orthogonality_error=
            canonical.rotation_orthogonality_error;
        certificate.continuous_charge_decomposition_rotation_determinant=
            canonical.rotation_determinant;
        certificate.continuous_charge_decomposition_replay_error=
            canonical.replay_error;

        const ChargeMatrix precise_translation=
            charge_boost_matrix(canonical.precise_center);
        const std::array<ChargeScalar,3> serialized_center{
            ChargeScalar(canonical.center.x)+ChargeScalar(canonical.correction.x),
            ChargeScalar(canonical.center.y)+ChargeScalar(canonical.correction.y),
            ChargeScalar(canonical.center.z)+ChargeScalar(canonical.correction.z)};
        const ChargeMatrix serialized_translation=
            charge_boost_matrix(serialized_center);
        double serialization_error=0.0,arithmetic_error=0.0,
               high_only_error=0.0;
        const auto audit_action=[&](Vec3 point) {
            const auto exact=charge_boundary_point(precise_translation,point);
            const auto serialized=
                charge_boundary_point(serialized_translation,point);
            ChargeRayInput input;
            input.value[0]={point.x,point.y,point.z,1.0};
            input.coefficient[0]=1.0;
            const Vec3 compensated=compensated_charge_point(
                input,prepared_canonical_center).point;
            const auto difference=[&](Vec3 approximate) {
                return sqrt(
                    (exact[0]-ChargeScalar(approximate.x))*
                        (exact[0]-ChargeScalar(approximate.x))+
                    (exact[1]-ChargeScalar(approximate.y))*
                        (exact[1]-ChargeScalar(approximate.y))+
                    (exact[2]-ChargeScalar(approximate.z))*
                        (exact[2]-ChargeScalar(approximate.z)))
                    .convert_to<double>();
            };
            serialization_error=std::max(
                serialization_error,sqrt(
                    (exact[0]-serialized[0])*(exact[0]-serialized[0])+
                    (exact[1]-serialized[1])*(exact[1]-serialized[1])+
                    (exact[2]-serialized[2])*(exact[2]-serialized[2]))
                    .convert_to<double>());
            arithmetic_error=std::max(
                arithmetic_error,difference(compensated));
            try {
                const Vec3 high_only=mobius_translate(point,canonical.center);
                high_only_error=std::max(
                    high_only_error,difference(high_only));
            } catch (const std::runtime_error&) {
                // The rounded high part can put an antipodal sample on the
                // zero denominator even though high+low is certified.  This
                // is exactly why the low part is mandatory; retain it as a
                // diagnostic failure rather than rejecting the precise map.
                high_only_error=2.0;
            }
        };
        for (const Vec3 point : precenter_vertex) audit_action(point);
        for (const RefinementTriangle& triangle : refinement)
            for (const Vec4& ray : triangle.target_homogeneous) {
                if (!(ray.w>0.0) ||
                    !std::isfinite(ray.x+ray.y+ray.z+ray.w))
                    throw std::runtime_error(
                        "canonical Mobius audit found an invalid target ray");
                audit_action(normalized({ray.x,ray.y,ray.z}));
            }
        for (const Vec3 axis : {Vec3{1,0,0},Vec3{-1,0,0},
                                Vec3{0,1,0},Vec3{0,-1,0},
                                Vec3{0,0,1},Vec3{0,0,-1}})
            audit_action(axis);
        certificate.continuous_charge_translation_action_cast_error=
            serialization_error;
        certificate.continuous_charge_translation_center_serialization_action_error=
            serialization_error;
        certificate.continuous_charge_translation_evaluator_arithmetic_error=
            arithmetic_error;
        certificate.continuous_charge_translation_hi_only_action_defect=
            high_only_error;
        certificate.continuous_charge_translation_hi_only_action_usable=
            high_only_error<=1e-13;
        if (!(serialization_error<=1e-13))
            throw std::runtime_error(
                "canonical Mobius center serialization exceeded its action budget");
        mesh.vertices=precenter_vertex;
        for (Vec3& vertex : mesh.vertices) {
            ChargeRayInput input;
            input.value[0]={vertex.x,vertex.y,vertex.z,1.0};
            input.coefficient[0]=1.0;
            vertex=precise_charge_point<ChargeScalar>(
                input,prepared_canonical_center);
        }
        if (std::getenv("REYA_RIVIN_TRACE"))
            std::cerr << "density canonical translation moves="
                      << accepted_move_count
                      << " center-correction="
                      << canonical.center_correction_magnitude
                      << " cast-error=" << canonical.center_cast_error
                      << " serialization-action-error=" << serialization_error
                      << " twofold-action-error=" << arithmetic_error
                      << " hi-only-defect=" << high_only_error
                      << " decomposition=" << canonical.decomposition_residual
                      << " replay=" << canonical.replay_error << '\n';
    };
    const auto mapped_point=[&](const Node& node,
                                const std::array<double,3>& local_beta) {
        std::array<double,3> beta{};
        for (int local=0; local<3; ++local)
            for (int basis=0; basis<3; ++basis)
                beta[basis]+=local_beta[local]*node.beta[local][basis];
        ChargeRayInput input;
        input.value=cell[node.cell].target;
        input.correction=cell[node.cell].target_correction;
        input.radius=cell[node.cell].target_radius;
        input.coefficient=beta;
        return apply_charge_input(input);
    };
    constexpr std::array<std::array<double,3>,7> dunavant_point={{
        {{1.0/3.0,1.0/3.0,1.0/3.0}},
        {{0.059715871789770,0.470142064105115,0.470142064105115}},
        {{0.470142064105115,0.059715871789770,0.470142064105115}},
        {{0.470142064105115,0.470142064105115,0.059715871789770}},
        {{0.797426985353087,0.101286507323456,0.101286507323456}},
        {{0.101286507323456,0.797426985353087,0.101286507323456}},
        {{0.101286507323456,0.101286507323456,0.797426985353087}}
    }};
    constexpr std::array<double,7> dunavant_weight={{
        0.225,
        0.132394152788506,0.132394152788506,0.132394152788506,
        0.125939180544827,0.125939180544827,0.125939180544827
    }};
    Twofold quadrature_mass_sum{};
    for (const Node& node : root)
        quadrature_mass_sum=quadrature_mass_sum+Twofold(node.mass);
    long double rule_weight_sum=0.0L;
    for (double weight : dunavant_weight)
        rule_weight_sum+=static_cast<long double>(weight);
    const double rule_weight_upper=std::nextafter(
        static_cast<double>(rule_weight_sum),
        std::numeric_limits<double>::infinity());
    double quadrature_mass_upper=
        twofold_value(quadrature_mass_sum)*rule_weight_upper;
    quadrature_mass_upper=std::nextafter(
        quadrature_mass_upper,std::numeric_limits<double>::infinity());
    certificate.continuous_charge_quadrature_mass_upper_bound=
        quadrature_mass_upper;
    const auto integrate_rule=[&](const Node& node,std::vector<Atom>* atom) {
        Moments result;
        for (int sample=0; sample<7; ++sample) {
            const Vec3 point=mapped_point(node,dunavant_point[sample]);
            const double weight=node.mass*dunavant_weight[sample];
            const Eigen::Vector3d p(point.x,point.y,point.z);
            result.mass+=weight;
            result.first+=weight*p;
            result.second+=weight*(p*p.transpose());
            if (atom) atom->push_back({point,weight});
        }
        return result;
    };
    const auto children=[](const Node& node) {
        const auto midpoint=[](const std::array<double,3>& first,
                               const std::array<double,3>& second) {
            return std::array<double,3>{
                (first[0]+second[0])/2,(first[1]+second[1])/2,
                (first[2]+second[2])/2};
        };
        const auto m01=midpoint(node.beta[0],node.beta[1]);
        const auto m12=midpoint(node.beta[1],node.beta[2]);
        const auto m20=midpoint(node.beta[2],node.beta[0]);
        std::array<Node,4> result;
        for (Node& child : result) {
            child.cell=node.cell;
            child.mass=node.mass/4.0;
            child.depth=node.depth+1;
        }
        result[0].beta={node.beta[0],m01,m20};
        result[1].beta={m01,node.beta[1],m12};
        result[2].beta={m20,m12,node.beta[2]};
        result[3].beta={m01,m12,m20};
        return result;
    };
    const auto child_audit=[&](const Node& node) {
        Moments result;
        for (const Node& child : children(node))
            add_moments(result,integrate_rule(child,nullptr));
        return result;
    };
    const auto direct_audit_rule=[&](const Node& node,
                                     CompensatedMoments& result) {
        // Deliberately independent of PreparedCell::target/mass and of
        // mapped_point()/integrate_rule().  Rebuild the paired homogeneous
        // gauge and physical subcell mass from the serialized refinement
        // columns so the final D28 pass detects preparation, determinant, and
        // target-gauge defects in the primary kernel.  The universal target
        // shadow is already the paired T_j/sigma_j carrier, so beta (not the
        // old lambda=beta/sigma) is its interpolation coordinate.
        const RefinementTriangle& triangle=
            refinement[cell[node.cell].refinement_index];
        if (triangle.input_face<0 ||
            triangle.input_face>=static_cast<int>(input_face_mass.size()))
            throw std::runtime_error(
                "direct charge audit has an invalid input-face index");
        std::array<double,3> sigma{};
        std::array<std::array<double,3>,3> source{};
        for (int corner=0;corner<3;++corner) {
            sigma[corner]=triangle.source_homogeneous[corner][0]+
                          triangle.source_homogeneous[corner][1]+
                          triangle.source_homogeneous[corner][2];
            if (!(sigma[corner]>0.0) || !std::isfinite(sigma[corner]))
                throw std::runtime_error(
                    "direct charge audit found a non-positive source gauge");
            for (int coordinate=0;coordinate<3;++coordinate)
                source[corner][coordinate]=
                    triangle.source_homogeneous[corner][coordinate]/
                    sigma[corner];
        }
        const double subcell_fraction=std::abs(determinant3(node.beta));
        const double direct_mass=
            input_face_mass[triangle.input_face]*
            std::abs(determinant3(source))*subcell_fraction;
        if (!(direct_mass>0.0) || !std::isfinite(direct_mass))
            throw std::runtime_error(
                "direct charge audit found a non-positive physical subcell mass");
        for (int sample=0;sample<7;++sample) {
            std::array<double,3> beta{};
            for (int local=0;local<3;++local)
                for (int basis=0;basis<3;++basis)
                    beta[basis]+=
                        dunavant_point[sample][local]*node.beta[local][basis];
            ChargeRayInput input;
            input.value=triangle.target_shadow_high;
            input.correction=triangle.target_shadow_correction;
            input.radius=triangle.target_shadow_residual;
            input.coefficient=beta;
            // Keep the D28 cell interpolation, physical mass, and accumulation
            // independent, but use the same certified boundary action as the
            // primary rule and public map.  The action filter itself accounts
            // for every binary113/binary512 escalation in the certificate.
            const Vec3 point=apply_charge_input(input);
            const double weight=direct_mass*dunavant_weight[sample];
            add_compensated_sample(result,weight,point);
        }
    };
    struct EstimatedNode {
        Node node{};
        double first_error=0.0;
        double second_error=0.0;
        bool active=true;
    };
    struct QueueEntry { double score=0.0; std::size_t index=0; };
    struct QueueLess {
        bool operator()(const QueueEntry& first,const QueueEntry& second) const {
            if (first.score!=second.score) return first.score<second.score;
            return first.index>second.index;
        }
    };
    const auto build_leaves=[&](double relative_tolerance,bool fail_closed) {
        const int build_number=++leaf_build_number;
        const auto build_started=std::chrono::steady_clock::now();
        const int refined_before=certificate.continuous_charge_refined_cells;
        std::vector<EstimatedNode> estimate;
        std::priority_queue<QueueEntry,std::vector<QueueEntry>,QueueLess> queue;
        double summed_first_error=0.0,summed_second_error=0.0;
        const auto add_estimate=[&](const Node& node) {
            const Moments primary=integrate_rule(node,nullptr);
            const Moments audit=child_audit(node);
            EstimatedNode value;
            value.node=node;
            value.first_error=(primary.first-audit.first).norm();
            value.second_error=(primary.second-audit.second).norm();
            const std::size_t index=estimate.size();
            estimate.push_back(value);
            summed_first_error+=value.first_error;
            summed_second_error+=value.second_error;
            queue.push({value.first_error+value.second_error,index});
        };
        for (const Node& node : root) add_estimate(node);
        const double global_error_budget=
            relative_tolerance*certificate.continuous_charge_input_mass;
        const auto first_error_upper=[&]() {
            return summed_first_error+
                   2.0*certificate.continuous_charge_maximum_action_error_bound*
                       quadrature_mass_upper;
        };
        const auto second_error_upper=[&]() {
            const double radius=
                certificate.continuous_charge_maximum_action_error_bound;
            return summed_second_error+(4.0*radius+2.0*radius*radius)*
                       quadrature_mass_upper;
        };
        if (std::getenv("REYA_RIVIN_TRACE"))
            std::cerr << "density partition " << build_number
                      << " begin roots=" << root.size()
                      << " tolerance=" << relative_tolerance
                      << " budget=" << global_error_budget
                      << " first-error=" << summed_first_error
                      << " second-error=" << summed_second_error << '\n';
        double frozen_first_error=0.0,frozen_second_error=0.0;
        while (first_error_upper()>global_error_budget ||
               second_error_upper()>global_error_budget) {
            while (!queue.empty() && !estimate[queue.top().index].active)
                queue.pop();
            if (queue.empty()) {
                if (!fail_closed) {
                    if (std::getenv("REYA_RIVIN_TRACE"))
                        std::cerr << "density partition " << build_number
                                  << " exhausted its noncertifying depth "
                                     "budget; advancing\n";
                    break;
                }
                std::ostringstream message;
                message << std::setprecision(17)
                        << "continuous charge global quadrature budget exhausted; "
                        << "summed first error " << summed_first_error
                        << "; summed second error " << summed_second_error
                        << "; first upper bound " << first_error_upper()
                        << "; second upper bound " << second_error_upper()
                        << "; frozen first error " << frozen_first_error
                        << "; frozen second error " << frozen_second_error
                        << "; budget " << global_error_budget;
                throw std::runtime_error(message.str());
            }
            const std::size_t index=queue.top().index;
            queue.pop();
            EstimatedNode& selected=estimate[index];
            if (selected.node.depth>=maximum_depth) {
                // This leaf is no longer refinable, but its error may already
                // fit within the global budget once other contributors are
                // refined.  Freeze it and continue; fail only if every queued
                // contributor is frozen while the aggregate budget is still
                // exceeded.
                frozen_first_error+=selected.first_error;
                frozen_second_error+=selected.second_error;
                continue;
            }
            selected.active=false;
            summed_first_error-=selected.first_error;
            summed_second_error-=selected.second_error;
            ++certificate.continuous_charge_refined_cells;
            if (std::getenv("REYA_RIVIN_TRACE") &&
                (certificate.continuous_charge_refined_cells-refined_before)%
                        10000==0)
                std::cerr << "density partition " << build_number
                          << " refined="
                          << certificate.continuous_charge_refined_cells-
                                 refined_before
                          << " nodes=" << estimate.size()
                          << " queue=" << queue.size()
                          << " first-error=" << summed_first_error
                          << " second-error=" << summed_second_error << '\n';
            for (const Node& child : children(selected.node))
                add_estimate(child);
        }
        std::vector<Node> leaf;
        leaf.reserve(estimate.size());
        for (const EstimatedNode& value : estimate)
            if (value.active) {
                leaf.push_back(value.node);
                certificate.continuous_charge_maximum_depth=std::max(
                    certificate.continuous_charge_maximum_depth,
                    value.node.depth);
            }
        if (std::getenv("REYA_RIVIN_TRACE"))
            std::cerr << "density partition " << build_number
                      << " end leaves=" << leaf.size()
                      << " refined="
                      << certificate.continuous_charge_refined_cells-
                             refined_before
                      << " depth="
                      << certificate.continuous_charge_maximum_depth
                      << " first-error=" << summed_first_error
                      << " second-error=" << summed_second_error
                      << " first-upper=" << first_error_upper()
                      << " second-upper=" << second_error_upper()
                      << " frozen-first=" << frozen_first_error
                      << " frozen-second=" << frozen_second_error
                      << " seconds="
                      << std::chrono::duration<double>(
                             std::chrono::steady_clock::now()-build_started)
                             .count() << '\n';
        return leaf;
    };

    const auto moments_from_atoms=[](const std::vector<Atom>& atom) {
        Moments result;
        for (const Atom& sample : atom) {
            const Eigen::Vector3d p(
                sample.point.x,sample.point.y,sample.point.z);
            result.mass+=sample.weight;
            result.first+=sample.weight*p;
            result.second+=sample.weight*(p*p.transpose());
        }
        return result;
    };
    const auto center_atoms=[&](std::vector<Atom>& atom,
                                double target_tolerance,
                                bool fail_closed) {
        const auto centering_started=std::chrono::steady_clock::now();
        if (std::getenv("REYA_RIVIN_TRACE"))
            std::cerr << "density atom centering begin atoms=" << atom.size()
                      << " accepted-centers=" << centers.size() << '\n';
        for (int iteration=0; iteration<60; ++iteration) {
            const Moments moment=moments_from_atoms(atom);
            const Eigen::Vector3d mean=moment.first/moment.mass;
            if (std::getenv("REYA_RIVIN_CENTER_TRACE"))
                std::cerr << "centering " << iteration << " residual "
                          << mean.norm() << '\n';
            if (mean.norm()<=target_tolerance) {
                if (std::getenv("REYA_RIVIN_TRACE"))
                    std::cerr << "density atom centering end iterations="
                              << iteration << " residual=" << mean.norm()
                              << " accepted-centers=" << centers.size()
                              << " seconds="
                              << std::chrono::duration<double>(
                                     std::chrono::steady_clock::now()-
                                     centering_started).count() << '\n';
                return true;
            }
            const Eigen::Matrix3d jacobian=2.0*(
                Eigen::Matrix3d::Identity()-moment.second/moment.mass);
            Eigen::Vector3d step=jacobian.ldlt().solve(-mean);
            double alpha=1.0;
            if (step.allFinite())
                while (alpha*step.norm()>=0.95) alpha*=0.5;
            bool accepted=false;
            for (int line=0; step.allFinite() && line<30;
                 ++line,alpha*=0.5) {
                const Vec3 move{alpha*step[0],alpha*step[1],alpha*step[2]};
                Eigen::Vector3d trial=Eigen::Vector3d::Zero();
                for (const Atom& sample : atom) {
                    const Vec3 point=mobius_translate(sample.point,move);
                    trial+=sample.weight*Eigen::Vector3d(
                        point.x,point.y,point.z);
                }
                trial/=moment.mass;
                if (trial.norm()>=mean.norm()) continue;
                for (Atom& sample : atom)
                    sample.point=mobius_translate(sample.point,move);
                centers.push_back(move);
                center_correction.push_back({});
                ++accepted_move_count;
                accepted=true;
                break;
            }
            if (!accepted) {
                alpha=std::min(0.25,0.25/std::max(1.0,mean.norm()));
                for (int line=0; line<50; ++line,alpha*=0.5) {
                    const Vec3 move{-alpha*mean[0],-alpha*mean[1],
                                    -alpha*mean[2]};
                    Eigen::Vector3d trial=Eigen::Vector3d::Zero();
                    for (const Atom& sample : atom) {
                        const Vec3 point=mobius_translate(sample.point,move);
                        trial+=sample.weight*Eigen::Vector3d(
                            point.x,point.y,point.z);
                    }
                    trial/=moment.mass;
                    if (trial.norm()>=mean.norm()) continue;
                    for (Atom& sample : atom)
                        sample.point=mobius_translate(sample.point,move);
                    centers.push_back(move);
                    center_correction.push_back({});
                    ++accepted_move_count;
                    accepted=true;
                    break;
                }
            }
            if (!accepted && mean.norm()<=target_tolerance) return true;
            if (!accepted && fail_closed)
                throw std::runtime_error(
                    "continuous centroid line search stalled at residual "+
                    std::to_string(mean.norm()));
            if (!accepted) {
                if (std::getenv("REYA_RIVIN_TRACE"))
                    std::cerr << "noncertifying density centering stalled at "
                              << mean.norm() << "; advancing stage\n";
                return false;
            }
        }
        if (fail_closed)
            throw std::runtime_error(
                "continuous centroid maximum iterations reached");
        if (std::getenv("REYA_RIVIN_TRACE"))
            std::cerr << "noncertifying density centering reached 60 "
                         "iterations; advancing stage\n";
        return false;
    };

    // The puncture chart can represent a balanced charge in an extremely
    // concentrated Mobius gauge.  Requiring a 1e-7 quadrature partition in
    // that arbitrary gauge before taking even one centering step can refine
    // millions of irrelevant pole-adjacent leaves.  Use the positive root
    // D7 rule only as a noncertifying initializer, then continue through
    // increasingly accurate globally budgeted partitions.  Every accepted
    // move is followed by a rebuild from the original homogeneous cells;
    // only the final 2.5e-11 pass and independent D28 audit certify the map.
    std::vector<Node> leaf;
    const auto centering_stage=[&](double tolerance,const char* label,
                                   bool roots_only) {
        const auto stage_started=std::chrono::steady_clock::now();
        action_error_budget=(roots_only ? 1e-3 : tolerance)/1024.0;
        for (int rebuild=0;rebuild<12;++rebuild) {
            leaf=roots_only ? root : build_leaves(tolerance,false);
            std::vector<Atom> atom;
            atom.reserve(7*leaf.size());
            for (const Node& node : leaf) integrate_rule(node,&atom);
            const int moves_before=accepted_move_count;
            const double stage_centroid_tolerance=roots_only
                ? 1e-3
                : std::max(centroid_tolerance,tolerance);
            const bool centered=
                center_atoms(atom,stage_centroid_tolerance,false);
            collapse_centers();
            if (!centered) return;
            if (std::getenv("REYA_RIVIN_TRACE"))
                std::cerr << "density continuation " << label
                          << " rebuild=" << rebuild
                          << " leaves=" << leaf.size()
                          << " points=" << atom.size()
                          << " new-moves="
                          << accepted_move_count-moves_before << '\n';
            if (accepted_move_count==moves_before) {
                if (std::getenv("REYA_RIVIN_TRACE"))
                    std::cerr << "density continuation " << label
                              << " end seconds="
                              << std::chrono::duration<double>(
                                     std::chrono::steady_clock::now()-
                                     stage_started).count() << '\n';
                return;
            }
        }
        // These stages are initializers only.  Exhausting their deterministic
        // rebuild budget cannot reject a map; the strict partition and
        // independent D28 audit below remain the sole acceptance gate.
        if (std::getenv("REYA_RIVIN_TRACE"))
            std::cerr << "density continuation " << label
                      << " exhausted 12 noncertifying rebuilds; advancing\n";
    };
    centering_stage(0.0,"root-D7",true);
    centering_stage(1e-3,"1e-3",false);
    centering_stage(1e-5,"1e-5",false);
    centering_stage(1e-7,"1e-7",false);

    action_error_budget=quadrature_tolerance/1024.0;
    certificate.continuous_charge_maximum_action_condition=1.0;
    certificate.continuous_charge_maximum_action_error_bound=0.0;
    for (int rebuild=0; rebuild<12; ++rebuild) {
        if (std::getenv("REYA_RIVIN_TRACE"))
            std::cerr << "density strict rebuild=" << rebuild
                      << " accepted-centers=" << centers.size() << '\n';
        leaf=build_leaves(quadrature_tolerance,true);
        std::vector<Atom> atom;
        atom.reserve(7*leaf.size());
        for (const Node& node : leaf) integrate_rule(node,&atom);
        const int moves_before=accepted_move_count;
        center_atoms(atom,centroid_tolerance,true);
        collapse_centers();
        // A newly accepted Mobius move changes every quadrature integrand.
        // Rebuild the globally budgeted leaves from the original cells in the
        // new gauge instead of reviving the obsolete per-leaf relative test.
        if (accepted_move_count!=moves_before) continue;
        CompensatedMoments primary,audit;
        for (const Atom& sample : atom)
            add_compensated_sample(
                primary,sample.weight,sample.point);
        for (const Node& node : leaf)
            for (const Node& child : children(node))
                direct_audit_rule(child,audit);
        const auto wide=[](Twofold value) {
            return ChargeScalar(value.hi)+ChargeScalar(value.lo);
        };
        const ChargeScalar primary_mass=wide(primary.mass);
        const ChargeScalar audit_mass=wide(audit.mass);
        if (!(primary_mass>0) || !(audit_mass>0))
            throw std::runtime_error(
                "continuous charge compensated moment mass vanished");
        ChargeScalar primary_centroid_squared=0;
        ChargeScalar audit_centroid_squared=0;
        ChargeScalar first_discrepancy_squared=0;
        ChargeScalar second_discrepancy_squared=0;
        for (int row=0;row<3;++row) {
            const ChargeScalar primary_first=wide(primary.first[row])/primary_mass;
            const ChargeScalar audit_first=wide(audit.first[row])/audit_mass;
            primary_centroid_squared+=primary_first*primary_first;
            audit_centroid_squared+=audit_first*audit_first;
            const ChargeScalar first_difference=primary_first-audit_first;
            first_discrepancy_squared+=first_difference*first_difference;
            for (int column=0;column<3;++column) {
                const ChargeScalar second_difference=
                    wide(primary.second[row][column])/primary_mass-
                    wide(audit.second[row][column])/audit_mass;
                second_discrepancy_squared+=
                    second_difference*second_difference;
            }
        }
        const double action_radius=
            certificate.continuous_charge_maximum_action_error_bound;
        certificate.continuous_charge_primary_centroid_residual=
            sqrt(primary_centroid_squared).convert_to<double>()+action_radius;
        certificate.continuous_charge_centroid_residual=
            sqrt(audit_centroid_squared).convert_to<double>()+action_radius;
        certificate.continuous_charge_quadrature_mass=
            audit_mass.convert_to<double>();
        certificate.continuous_charge_relative_mass_defect=
            (abs(audit_mass-ChargeScalar(
                     certificate.continuous_charge_input_mass))/
             ChargeScalar(certificate.continuous_charge_input_mass))
                .convert_to<double>();
        certificate.continuous_charge_raw_first_moment_discrepancy=
            sqrt(first_discrepancy_squared).convert_to<double>();
        certificate.continuous_charge_raw_second_moment_discrepancy=
            sqrt(second_discrepancy_squared).convert_to<double>();
        certificate.continuous_charge_first_action_error_allowance=
            2.0*action_radius;
        certificate.continuous_charge_second_action_error_allowance=
            4.0*action_radius+2.0*action_radius*action_radius;
        certificate.continuous_charge_first_moment_discrepancy=
            certificate.continuous_charge_raw_first_moment_discrepancy+
            certificate.continuous_charge_first_action_error_allowance;
        certificate.continuous_charge_second_moment_discrepancy=
            certificate.continuous_charge_raw_second_moment_discrepancy+
            certificate.continuous_charge_second_action_error_allowance;
        certificate.continuous_charge_primary_points=atom.size();
        certificate.continuous_charge_audit_points=28*leaf.size();
        certificate.continuous_charge_certified=
            certificate.continuous_charge_primary_centroid_residual<=1e-10 &&
            certificate.continuous_charge_centroid_residual<=1e-10 &&
            certificate.continuous_charge_relative_mass_defect<=std::max(
                1e-10,certificate.maximum_common_refinement_coverage_error) &&
            certificate.continuous_charge_first_moment_discrepancy<=
                quadrature_tolerance &&
            certificate.continuous_charge_second_moment_discrepancy<=
                quadrature_tolerance;
        if (certificate.continuous_charge_certified) break;
        std::ostringstream message;
        message << std::setprecision(17)
                << "continuous charge independent audit failed after a "
                   "globally budgeted unchanged-gauge pass; primary centroid "
                << certificate.continuous_charge_primary_centroid_residual
                << "; audit centroid "
                << certificate.continuous_charge_centroid_residual
                << "; first discrepancy "
                << certificate.continuous_charge_first_moment_discrepancy
                << "; second discrepancy "
                << certificate.continuous_charge_second_moment_discrepancy
                << "; relative mass defect "
                << certificate.continuous_charge_relative_mass_defect;
        throw std::runtime_error(message.str());
    }
    if (!certificate.continuous_charge_certified)
        throw std::runtime_error(
            "continuous charge centering changed gauge too many times");
    certificate.continuous_charge_wall_seconds=
        std::chrono::duration<double>(
            std::chrono::steady_clock::now()-started).count();
    return certificate.continuous_charge_centroid_residual;
}

double orient2d(Vec2 a, Vec2 b, Vec2 c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

bool proper_segment_intersection(Vec2 a, Vec2 b, Vec2 c, Vec2 d) {
    const double ab_c = orient2d(a, b, c);
    const double ab_d = orient2d(a, b, d);
    const double cd_a = orient2d(c, d, a);
    const double cd_b = orient2d(c, d, b);
    return ((ab_c > 0.0 && ab_d < 0.0) || (ab_c < 0.0 && ab_d > 0.0)) &&
           ((cd_a > 0.0 && cd_b < 0.0) || (cd_a < 0.0 && cd_b > 0.0));
}

void certify_factorized_map(const Triangulation& tri,
                            const std::vector<Vec2>& plane, int pole,
                            Certificate& certificate) {
    double positive = 0.0, negative = 0.0;
    std::vector<double> normalized_areas;
    std::vector<std::array<int, 2>> boundary;
    for (int fi = 0; fi < static_cast<int>(tri.faces.size()); ++fi) {
        const auto vertices = tri.face_vertices(fi);
        int pole_corner = -1;
        for (int corner = 0; corner < 3; ++corner)
            if (vertices[corner] == pole) pole_corner = corner;
        if (pole_corner >= 0) {
            boundary.push_back({vertices[(pole_corner + 1) % 3],
                                vertices[(pole_corner + 2) % 3]});
            continue;
        }
        const Vec2 a = plane[vertices[0]], b = plane[vertices[1]], c = plane[vertices[2]];
        const double determinant = orient2d(a, b, c);
        const double ab2 = (b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y);
        const double ac2 = (c.x - a.x) * (c.x - a.x) + (c.y - a.y) * (c.y - a.y);
        const double denominator = std::sqrt(ab2 * ac2);
        const double normalized_area = denominator > 0.0 ? determinant / denominator : 0.0;
        normalized_areas.push_back(normalized_area);
        if (normalized_area >= 0.0) positive += normalized_area;
        else negative -= normalized_area;
    }
    const double sign = positive >= negative ? 1.0 : -1.0;
    certificate.minimum_signed_planar_area = std::numeric_limits<double>::infinity();
    for (double value : normalized_areas) {
        certificate.minimum_signed_planar_area =
            std::min(certificate.minimum_signed_planar_area, sign * value);
        const double oriented = sign * value;
        if (oriented < -1e-12) ++certificate.reversed_planar_faces;
        else if (oriented <= 1e-12) ++certificate.collapsed_planar_faces;
    }
    if (normalized_areas.empty()) certificate.minimum_signed_planar_area = 0.0;
    certificate.orientation_valid =
        certificate.minimum_signed_planar_area > 1e-12;

    certificate.planar_boundary_edges = static_cast<int>(boundary.size());
    std::unordered_map<int, std::vector<int>> adjacency;
    bool boundary_simple = boundary.size() >= 3;
    for (const auto& edge : boundary) {
        if (edge[0] == edge[1]) boundary_simple = false;
        adjacency[edge[0]].push_back(edge[1]);
        adjacency[edge[1]].push_back(edge[0]);
    }
    for (const auto& [vertex, neighbors] : adjacency) {
        (void)vertex;
        if (neighbors.size() != 2) boundary_simple = false;
    }
    if (boundary_simple) {
        std::unordered_set<int> reached;
        int current = boundary.front()[0], previous = -1;
        for (;;) {
            if (!reached.insert(current).second) break;
            const auto& neighbors = adjacency[current];
            const int next = neighbors[0] == previous ? neighbors[1] : neighbors[0];
            previous = current;
            current = next;
        }
        boundary_simple = current == boundary.front()[0] && reached.size() == adjacency.size();
    }
    for (std::size_t i = 0; i < boundary.size() && boundary_simple; ++i) {
        for (std::size_t j = i + 1; j < boundary.size(); ++j) {
            const auto a = boundary[i], b = boundary[j];
            if (a[0] == b[0] || a[0] == b[1] || a[1] == b[0] || a[1] == b[1])
                continue;
            if (proper_segment_intersection(
                    plane[a[0]], plane[a[1]], plane[b[0]], plane[b[1]])) {
                boundary_simple = false;
                break;
            }
        }
    }
    certificate.planar_boundary_simple = boundary_simple;

    certificate.certified_flip_transitions = 0;
    certificate.invalid_flip_transitions = 0;
    for (const auto& transition : tri.transitions) {
        certificate.maximum_flip_relation_residual = std::max(
            certificate.maximum_flip_relation_residual,
            transition.relation_residual);
        if (transition.locally_valid) ++certificate.certified_flip_transitions;
        else ++certificate.invalid_flip_transitions;
    }
    certificate.factorized_map_available =
        certificate.invalid_flip_transitions == 0 &&
        certificate.certified_flip_transitions == tri.transitions.size();
    // A straight segment between final vertex coordinates is not the image of
    // an input edge after intrinsic flips.  The injectivity theorem applies to
    // the composition of positive Ptolemy/projective flip factors, not to that
    // straight-chord surrogate.  The final theorem-level flag is therefore
    // assigned after the optimizer and spherical-coordinate certificates are
    // both available.  These planar values remain explicit diagnostics.
}

void certify_chord_surrogate(const Mesh& mesh, Certificate& certificate) {
    double positive = 0.0, negative = 0.0;
    std::vector<double> areas;
    areas.reserve(mesh.faces.size());
    for (const auto& f : mesh.faces) {
        if (f[0] == f[1] || f[1] == f[2] || f[2] == f[0])
            ++certificate.degenerate_delta_faces;
        const Vec3 a = mesh.vertices[f[0]], b = mesh.vertices[f[1]], c = mesh.vertices[f[2]];
        const double determinant = dot(a, cross(b, c));
        const double denominator = 1.0 + dot(a, b) + dot(b, c) + dot(c, a);
        const double area = 2.0 * std::atan2(determinant, denominator);
        areas.push_back(area);
        if (area >= 0.0) positive += area; else negative -= area;
    }
    const double sign = positive >= negative ? 1.0 : -1.0;
    certificate.minimum_signed_spherical_area = std::numeric_limits<double>::infinity();
    certificate.signed_spherical_area = 0.0;
    for (double area : areas) {
        const double oriented = sign * area;
        certificate.minimum_signed_spherical_area =
            std::min(certificate.minimum_signed_spherical_area, oriented);
        certificate.signed_spherical_area += oriented;
    }
    certificate.absolute_sphere_area_error =
        std::abs(certificate.signed_spherical_area - 4.0 * pi);
    certificate.chord_surrogate_orientation_valid =
        certificate.minimum_signed_spherical_area >= -1e-10 &&
        certificate.absolute_sphere_area_error <= 1e-6;

    certificate.minimum_convexity_margin = std::numeric_limits<double>::infinity();
    certificate.chord_surrogate_convexity_valid = true;
    for (const auto& f : mesh.faces) {
        if (f[0] == f[1] || f[1] == f[2] || f[2] == f[0]) continue;
        Vec3 a = mesh.vertices[f[0]], b = mesh.vertices[f[1]], c = mesh.vertices[f[2]];
        Vec3 normal = cross(b - a, c - a);
        const double normal_length = norm(normal);
        if (!(normal_length > std::numeric_limits<double>::min()) ||
            !std::isfinite(normal_length)) {
            certificate.minimum_convexity_margin = 0.0;
            certificate.chord_surrogate_convexity_valid = false;
            continue;
        }
        if (dot(normal, a) < 0.0) normal = -1.0 * normal;
        normal = normalized(normal);
        const double plane = dot(normal, a);
        certificate.minimum_convexity_margin =
            std::min(certificate.minimum_convexity_margin, plane);
    }
    certificate.chord_surrogate_convexity_valid =
        certificate.chord_surrogate_convexity_valid &&
        certificate.minimum_convexity_margin > 0.0;
}

using HomogeneousBarycentric = std::array<long double, 3>;

struct HVec3 {
    long double x = 0.0L, y = 0.0L, z = 0.0L;
};
HVec3 operator+(HVec3 a, HVec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
HVec3 operator-(HVec3 a, HVec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
HVec3 operator*(long double s, HVec3 a) { return {s * a.x, s * a.y, s * a.z}; }
long double hdot(HVec3 a, HVec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
HVec3 hcross(HVec3 a, HVec3 b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
long double hnorm(HVec3 value) { return std::sqrt(hdot(value, value)); }

struct RefinementCell {
    int input_face = -1;
    int current_face = -1;
    std::array<HomogeneousBarycentric, 3> source{};
    std::array<HomogeneousBarycentric, 3> current{};
    bool active = true;
};

using HVector3 = Eigen::Matrix<long double, 3, 1>;
using HMatrix3 = Eigen::Matrix<long double, 3, 3>;
HVector3 eigen(HVec3 value) { return {value.x, value.y, value.z}; }

long double determinant(HVec3 a, HVec3 b, HVec3 c) {
    return hdot(a, hcross(b, c));
}

HomogeneousBarycentric homogeneous_coordinates(
    const std::array<HVec3, 3>& basis, HVec3 point) {
    HMatrix3 matrix;
    HVector3 column_scale;
    for (int column = 0; column < 3; ++column) {
        column_scale[column] = eigen(basis[column]).norm();
        if (!(column_scale[column] > 0.0) || !std::isfinite(column_scale[column]))
            throw std::runtime_error("singular projective common-refinement chart");
        matrix.col(column) = eigen(basis[column]) / column_scale[column];
    }
    HVector3 coefficient = matrix.fullPivLu().solve(eigen(point));
    coefficient.array() /= column_scale.array();
    HVector3 reconstruction = HVector3::Zero();
    for (int column = 0; column < 3; ++column)
        reconstruction += coefficient[column] * eigen(basis[column]);
    if (!coefficient.allFinite() ||
        (reconstruction - eigen(point)).norm() >
            1e-12L * std::max(1.0L, eigen(point).norm()))
        throw std::runtime_error("singular projective common-refinement chart");
    return {coefficient[0], coefficient[1], coefficient[2]};
}

struct GeometricCrossing {
    int halfedge = -1;
    std::size_t strand_index = 0;
    std::array<long double, 2> current_edge_homogeneous{};
    std::array<long double, 2> reference_edge_homogeneous{};
    long double target_log_scale = 0.0L;
    // Companion values are retained before the compatibility long-double
    // cast.  The common-refinement carrier consumes these values so the
    // light-cone rho factor is never reconstructed from a narrowed scalar.
    std::array<AtlasScalar,2> current_edge_homogeneous_atlas{};
    std::array<AtlasScalar,2> reference_edge_homogeneous_atlas{};
    AtlasScalar target_log_scale_atlas = 0;
    bool atlas_companion = false;
};

struct GeometricPath : TopologicalPath {
    std::vector<GeometricCrossing> crossing_geometry;
};

long double projective_intersection_time(HVec3 a1, HVec3 a2,
                                         HVec3 b1, HVec3 b2) {
    const long double c1=std::abs(determinant(a2,b2,b1));
    const long double c2=std::abs(determinant(a1,b1,b2));
    if (!(c1+c2>0.0L)) throw std::runtime_error("singular projective line intersection");
    return c1/(c1+c2);
}

GeometricPath straighten_reference_edge_optimized_strip_diagnostic(
    const Triangulation& tri, int reference_edge,
    const std::vector<Vec3>& sphere,
    const std::vector<Twofold>& conformal_scale) {
    (void)sphere;
    GeometricPath result;
    static_cast<TopologicalPath&>(result)=trace_reference_edge(tri,reference_edge);
    if (result.crossed_halfedges.empty()) return result;
    // Develop the exact normal-coordinate strip in one local binary113
    // chart.  A global vertex embedding is neither needed nor valid at the
    // ideal pole.  Penner lambda triples are projective data and need not
    // themselves obey Euclidean triangle inequalities; the developed metric
    // therefore uses log(lambda_ij)+(u_i+u_j)/2.  One path-wide logarithmic
    // gauge keeps every optimized length finite without changing an
    // intersection.
    using Scalar = RingPolishScalar;
    struct Point2 { Scalar x = 0, y = 0; };
    struct Triangle2 { Point2 base{}, source{}, destination{}; };
    const auto optimized_log_length = [&](int edge) {
        const int h = tri.edges[edge].halfedge;
        return Scalar(tri.edges[edge].log_lambda) +
            (ring_polish_value(conformal_scale[tri.halfedges[h].origin]) +
             ring_polish_value(conformal_scale[tri.destination(h)])) / 2;
    };
    Scalar log_gauge = -std::numeric_limits<double>::infinity();
    const auto include_face = [&](int face) {
        int h = tri.faces[face].halfedge;
        for (int corner = 0; corner < 3; ++corner) {
            log_gauge = std::max(
                log_gauge, optimized_log_length(tri.halfedges[h].edge));
            h = tri.halfedges[h].next;
        }
    };
    for (int h : result.crossed_halfedges) include_face(tri.halfedges[h].face);
    include_face(tri.halfedges[
        tri.halfedges[result.crossed_halfedges.back()].twin].face);
    const auto length = [&](int edge) {
        return exp(optimized_log_length(edge) - log_gauge);
    };
    const auto cross2 = [](Point2 first, Point2 second) {
        return first.x * second.y - first.y * second.x;
    };
    const auto subtract = [](Point2 first, Point2 second) {
        return Point2{first.x - second.x, first.y - second.y};
    };
    const auto first_triangle = [&](int h) {
        const Scalar d = length(tri.halfedges[h].edge);
        const Scalar u = length(tri.halfedges[tri.halfedges[h].prev].edge);
        const Scalar v = length(tri.halfedges[tri.halfedges[h].next].edge);
        const Scalar p = d + u + v;
        const Scalar x = -d + u + v;
        const Scalar y = d - u + v;
        const Scalar z = d + u - v;
        if (!(d > 0 && x > 0 && y > 0 && z > 0))
            throw std::runtime_error(
                "binary113 local strip left the open base-lambda domain");
        const Scalar along = (u*u + d*d - v*v) / (2*d);
        const Scalar height = sqrt(p*x*y*z) / (2*d);
        return Triangle2{{along,height},{0,0},{d,0}};
    };
    const auto next_triangle = [&](int h, int previous_h,
                                   Triangle2 previous) {
        const int twin = tri.halfedges[previous_h].twin;
        const Scalar r_source =
            length(tri.halfedges[tri.halfedges[twin].next].edge);
        const Scalar r_destination =
            length(tri.halfedges[tri.halfedges[twin].prev].edge);
        const Point2 delta = subtract(previous.destination, previous.source);
        const Scalar d = sqrt(delta.x*delta.x + delta.y*delta.y);
        if (!(d > 0))
            throw std::runtime_error("collapsed binary113 local strip edge");
        const Scalar p = d + r_source + r_destination;
        const Scalar x = -d + r_source + r_destination;
        const Scalar y = d - r_source + r_destination;
        const Scalar z = d + r_source - r_destination;
        if (!(x > 0 && y > 0 && z > 0))
            throw std::runtime_error(
                "binary113 local strip left the open base-lambda domain");
        const Scalar along =
            (r_source*r_source + d*d - r_destination*r_destination) / (2*d);
        const Scalar height = sqrt(p*x*y*z) / (2*d);
        const Scalar ux = delta.x/d, uy = delta.y/d;
        const Scalar base_side = cross2(
            subtract(previous.destination, previous.source),
            subtract(previous.base, previous.source));
        const Scalar sign = base_side >= 0 ? Scalar(-1) : Scalar(1);
        const Point2 added{
            previous.source.x + along*ux - sign*height*uy,
            previous.source.y + along*uy + sign*height*ux};
        if (tri.halfedges[twin].next == h)
            return Triangle2{previous.destination, previous.source, added};
        if (tri.halfedges[twin].prev == h)
            return Triangle2{previous.source, added, previous.destination};
        throw std::runtime_error(
            "binary113 normal trace has inconsistent strip connectivity");
    };
    // Return the coefficient of the first endpoint on the first line.
    const auto intersection_first_weight = [&](Point2 a, Point2 b,
                                               Point2 c, Point2 d) {
        const Point2 ab = subtract(a,b), cd = subtract(c,d);
        const Scalar denominator = cross2(ab,cd);
        if (denominator == 0)
            throw std::runtime_error("parallel binary113 refinement lines");
        return ((d.x-b.x)*cd.y-(d.y-b.y)*cd.x)/denominator;
    };
    // The local optimized metric gives affine coefficient alpha.  The common
    // refinement stores the base-Penner coefficient b, because
    // target_homogeneous later applies the single projective factor
    // alpha_i proportional to b_i*exp(-s_i).  Thus for optimized first weight
    // f, the stored base second weight is
    //   sigmoid(log((1-f)/f) + u_second - u_first).
    const auto base_second_weight = [&](Scalar f, int first, int second) {
        if (f <= 0) return Scalar(1);
        if (f >= 1) return Scalar(0);
        const Scalar log_odds = log(1-f)-log(f) +
            ring_polish_value(conformal_scale[second]) -
            ring_polish_value(conformal_scale[first]);
        if (log_odds >= 0)
            return Scalar(1)/(1+exp(-log_odds));
        const Scalar odds = exp(log_odds);
        return odds/(1+odds);
    };
    std::vector<std::array<Point2,2>> crossed_edges;
    int previous_h = result.crossed_halfedges.front();
    Triangle2 triangle = first_triangle(previous_h);
    const Point2 start = triangle.base;
    crossed_edges.push_back({triangle.source,triangle.destination});
    for (std::size_t item=1; item<result.crossed_halfedges.size(); ++item) {
        const int h = result.crossed_halfedges[item];
        triangle = next_triangle(h,previous_h,triangle);
        crossed_edges.push_back({triangle.source,triangle.destination});
        previous_h = h;
    }
    const int almost_last = result.crossed_halfedges.back();
    const int terminal_face = tri.halfedges[
        tri.halfedges[almost_last].twin].face;
    if (result.terminal_halfedge < 0 ||
        tri.halfedges[result.terminal_halfedge].face != terminal_face ||
        result.end_vertex !=
            tri.tracking.reference_edges[reference_edge][1])
        throw std::runtime_error(
            "normal trace lost its terminal reference-edge occurrence");
    const int terminal_development_halfedge =
        tri.halfedges[tri.halfedges[almost_last].twin].next;
    triangle = next_triangle(
        terminal_development_halfedge,almost_last,triangle);
    const int terminal_base_vertex = tri.halfedges[
        tri.halfedges[terminal_development_halfedge].prev].origin;
    const int terminal_source_vertex =
        tri.halfedges[terminal_development_halfedge].origin;
    const int terminal_destination_vertex =
        tri.destination(terminal_development_halfedge);
    Point2 end;
    int terminal_matches = 0;
    if (terminal_base_vertex == result.end_vertex) {
        end = triangle.base;
        ++terminal_matches;
    }
    if (terminal_source_vertex == result.end_vertex) {
        end = triangle.source;
        ++terminal_matches;
    }
    if (terminal_destination_vertex == result.end_vertex) {
        end = triangle.destination;
        ++terminal_matches;
    }
    if (terminal_matches != 1)
        throw std::runtime_error(
            "terminal reference vertex is ambiguous in its developed face");
    Scalar previous_path_weight = -1;
    const Scalar tolerance("1e-25");
    for (std::size_t item=0; item<crossed_edges.size(); ++item) {
        const Scalar edge_first = intersection_first_weight(
            crossed_edges[item][0],crossed_edges[item][1],start,end);
        const Scalar path_first = intersection_first_weight(
            start,end,crossed_edges[item][0],crossed_edges[item][1]);
        if (edge_first < -tolerance || edge_first > 1+tolerance ||
            path_first < -tolerance || path_first > 1+tolerance) {
            std::ostringstream message;
            message << std::setprecision(36)
                    << "binary113 local straightening left its triangle strip"
                    << "; reference_edge " << reference_edge
                    << "; item " << item << '/' << crossed_edges.size()
                    << "; crossing_halfedge "
                    << result.crossed_halfedges[item]
                    << "; crossing_index " << result.crossed_indices[item]
                    << "; terminal_halfedge " << result.terminal_halfedge
                    << "; start_vertex " << result.start_vertex
                    << "; end_vertex " << result.end_vertex
                    << "; edge_first " << edge_first
                    << "; path_first " << path_first;
            throw std::runtime_error(message.str());
        }
        if (!(edge_first > 0 && edge_first < 1 &&
              path_first > 0 && path_first < 1))
            throw std::runtime_error(
                "positive normal-coordinate crossing is not strictly interior");
        const int h = result.crossed_halfedges[item];
        const Scalar edge_second = base_second_weight(
            edge_first,tri.halfedges[h].origin,tri.destination(h));
        const Scalar path_second = base_second_weight(
            path_first,result.start_vertex,result.end_vertex);
        if (!(edge_second > 0 && edge_second < 1 &&
              path_second > 0 && path_second < 1))
            throw std::runtime_error(
                "scaled normal-coordinate crossing is not strictly interior");
        if (item > 0 && !(path_second > previous_path_weight))
            throw std::runtime_error(
                "binary113 reference-edge parameter is not strictly increasing");
        previous_path_weight = path_second;
        const long double edge_second_output =
            edge_second.convert_to<long double>();
        const long double edge_first_output =
            (1-edge_second).convert_to<long double>();
        const long double path_second_output =
            path_second.convert_to<long double>();
        if (!(edge_first_output > 0 && edge_second_output > 0 &&
              path_second_output > 0 && path_second_output < 1))
            throw std::runtime_error(
                "normal-coordinate crossing underflowed during serialization");
        result.crossing_geometry.push_back({
            h,result.crossed_indices[item],
            {edge_first_output,edge_second_output},
            {1.0L-path_second_output,path_second_output}});
    }
    return result;
}

GeometricPath straighten_reference_edge_hyperbolically(
    const Triangulation& tri, int reference_edge,
    const std::vector<Vec3>& sphere,
    const std::vector<double>& target_scale) {
    GeometricPath result;
    static_cast<TopologicalPath&>(result) =
        trace_reference_edge(tri,reference_edge);
    if (result.crossed_halfedges.empty()) return result;
    using Scalar = RingPolishScalar;
    struct ProjectivePoint {
        Scalar x = 0, y = 0, z = 0;
    };
    const auto ray = [&](int vertex) {
        const Vec3 point = sphere.at(vertex);
        if (!std::isfinite(point.x+point.y+point.z) ||
            !std::isfinite(target_scale.at(vertex)))
            throw std::runtime_error("invalid factorized-map projective ray");
        return ProjectivePoint{Scalar(point.x),Scalar(point.y),Scalar(point.z)};
    };
    const auto determinant113 = [](ProjectivePoint a, ProjectivePoint b,
                                   ProjectivePoint c) {
        return a.x*(b.y*c.z-b.z*c.y) -
               a.y*(b.x*c.z-b.z*c.x) +
               a.z*(b.x*c.y-b.y*c.x);
    };
    // Signed coefficient of a1 in the intersection of span(a1,a2) and
    // span(b1,b2).  Retaining the sign is essential: absolute determinants
    // would make an intersection outside a segment look admissible.
    const auto intersection_first_weight = [&](ProjectivePoint a1,
                                               ProjectivePoint a2,
                                               ProjectivePoint b1,
                                               ProjectivePoint b2) {
        const Scalar d1 = determinant113(a1,b1,b2);
        const Scalar d2 = determinant113(a2,b1,b2);
        const Scalar denominator = d2-d1;
        if (denominator == 0)
            throw std::runtime_error("parallel factorized-map projective lines");
        return d2/denominator;
    };
    // target_homogeneous uses gamma_i=b_i*exp(-s_i).  Hence an intersection
    // coefficient gamma in the raw unit-sphere rays is converted back to the
    // stored base-Penner coefficient by b_i proportional to
    // gamma_i*exp(s_i).
    const auto base_second_weight = [&](Scalar first_weight,
                                        int first_vertex,
                                        int second_vertex) {
        if (!(first_weight > 0 && first_weight < 1))
            throw std::runtime_error(
                "factorized-map projective crossing is not strictly interior");
        const Scalar log_odds = log(1-first_weight)-log(first_weight) +
            Scalar(target_scale[second_vertex])-Scalar(target_scale[first_vertex]);
        if (log_odds >= 0)
            return Scalar(1)/(1+exp(-log_odds));
        const Scalar odds = exp(log_odds);
        return odds/(1+odds);
    };
    const ProjectivePoint start_ray = ray(result.start_vertex);
    const ProjectivePoint end_ray = ray(result.end_vertex);
    Scalar previous_path_second = -1;
    for (std::size_t item=0; item<result.crossed_halfedges.size(); ++item) {
        const int h = result.crossed_halfedges[item];
        const int edge_first_vertex = tri.halfedges[h].origin;
        const int edge_second_vertex = tri.destination(h);
        const ProjectivePoint edge_first_ray = ray(edge_first_vertex);
        const ProjectivePoint edge_second_ray = ray(edge_second_vertex);
        const Scalar edge_first = intersection_first_weight(
            edge_first_ray,edge_second_ray,start_ray,end_ray);
        const Scalar path_first = intersection_first_weight(
            start_ray,end_ray,edge_first_ray,edge_second_ray);
        if (!(edge_first > 0 && edge_first < 1 &&
              path_first > 0 && path_first < 1)) {
            std::ostringstream message;
            message << std::setprecision(36)
                    << "factorized-map projective line disagrees with normal trace"
                    << "; reference_edge " << reference_edge
                    << "; item " << item << '/'
                    << result.crossed_halfedges.size()
                    << "; crossing_halfedge " << h
                    << "; crossing_index " << result.crossed_indices[item]
                    << "; edge_first " << edge_first
                    << "; path_first " << path_first;
            throw std::runtime_error(message.str());
        }
        const Scalar edge_second = base_second_weight(
            edge_first,edge_first_vertex,edge_second_vertex);
        const Scalar path_second = base_second_weight(
            path_first,result.start_vertex,result.end_vertex);
        if (item > 0 && !(path_second > previous_path_second))
            throw std::runtime_error(
                "factorized-map reference-edge parameter is not strictly increasing");
        previous_path_second = path_second;
        const long double edge_first_output =
            (1-edge_second).convert_to<long double>();
        const long double edge_second_output =
            edge_second.convert_to<long double>();
        const long double path_second_output =
            path_second.convert_to<long double>();
        if (!(edge_first_output > 0 && edge_second_output > 0 &&
              path_second_output > 0 && path_second_output < 1))
            throw std::runtime_error(
                "factorized-map crossing underflowed during serialization");
        result.crossing_geometry.push_back({
            h,result.crossed_indices[item],
            {edge_first_output,edge_second_output},
            {1.0L-path_second_output,path_second_output}});
    }
    return result;
}

GeometricPath straighten_reference_edge_penner(
    const Triangulation& tri, int reference_edge) {
    GeometricPath result;
    static_cast<TopologicalPath&>(result) =
        trace_reference_edge(tri,reference_edge);
    if (result.crossed_halfedges.empty()) return result;
    using Scalar = RingPolishScalar;
    struct DecoratedPoint { Scalar x = 0, y = 0; };
    struct IdealTriangle {
        DecoratedPoint base{}, source{}, destination{};
    };
    const auto det2 = [](DecoratedPoint first, DecoratedPoint second) {
        return first.x*second.y-first.y*second.x;
    };
    const auto negate = [](DecoratedPoint value) {
        return DecoratedPoint{-value.x,-value.y};
    };
    const auto canonical_triangle = [&](IdealTriangle triangle) {
        if (det2(triangle.source,triangle.destination) < 0)
            triangle.destination = negate(triangle.destination);
        const Scalar destination_base =
            det2(triangle.destination,triangle.base);
        const Scalar base_source = det2(triangle.base,triangle.source);
        if (destination_base < 0 && base_source < 0)
            triangle.base = negate(triangle.base);
        if (!(det2(triangle.source,triangle.destination) > 0 &&
              det2(triangle.destination,triangle.base) > 0 &&
              det2(triangle.base,triangle.source) > 0))
            throw std::runtime_error(
                "Penner ideal strip lost its positive face configuration");
        return triangle;
    };
    Scalar log_gauge = -std::numeric_limits<double>::infinity();
    const auto include_face = [&](int face) {
        int h = tri.faces[face].halfedge;
        for (int corner=0; corner<3; ++corner) {
            log_gauge = std::max(
                log_gauge,Scalar(tri.edges[tri.halfedges[h].edge].log_lambda));
            h = tri.halfedges[h].next;
        }
    };
    for (int h : result.crossed_halfedges)
        include_face(tri.halfedges[h].face);
    include_face(tri.halfedges[
        tri.halfedges[result.crossed_halfedges.back()].twin].face);
    const auto length = [&](int edge) {
        return exp(Scalar(tri.edges[edge].log_lambda)-log_gauge);
    };
    const auto first_triangle = [&](int h) {
        const Scalar diagonal = length(tri.halfedges[h].edge);
        const Scalar base_source =
            length(tri.halfedges[tri.halfedges[h].prev].edge);
        const Scalar destination_base =
            length(tri.halfedges[tri.halfedges[h].next].edge);
        if (!(diagonal > 0 && base_source > 0 && destination_base > 0))
            throw std::runtime_error("non-positive Penner strip lambda length");
        const Scalar root = sqrt(diagonal);
        return canonical_triangle(IdealTriangle{
            {{-destination_base/root},{-base_source/root}},
            {{root},{0}},{{0},{root}}});
    };
    const auto next_triangle = [&](int h, int previous_h,
                                   IdealTriangle previous) {
        const int twin = tri.halfedges[previous_h].twin;
        const Scalar diagonal = length(tri.halfedges[previous_h].edge);
        const Scalar source_added =
            length(tri.halfedges[tri.halfedges[twin].next].edge);
        const Scalar added_destination =
            length(tri.halfedges[tri.halfedges[twin].prev].edge);
        DecoratedPoint added{
            (added_destination/diagonal)*previous.source.x -
                (source_added/diagonal)*previous.destination.x,
            (added_destination/diagonal)*previous.source.y -
                (source_added/diagonal)*previous.destination.y};
        if (tri.halfedges[twin].next == h)
            return canonical_triangle(IdealTriangle{
                previous.destination,previous.source,added});
        if (tri.halfedges[twin].prev == h)
            return canonical_triangle(IdealTriangle{
                previous.source,added,previous.destination});
        throw std::runtime_error(
            "Penner normal trace has inconsistent strip connectivity");
    };
    struct KleinRay { Scalar x = 0, y = 0, z = 0; };
    const auto lift = [](DecoratedPoint q) {
        return KleinRay{2*q.x*q.y,q.x*q.x-q.y*q.y,
                        q.x*q.x+q.y*q.y};
    };
    const auto determinant113 = [](KleinRay a, KleinRay b, KleinRay c) {
        return a.x*(b.y*c.z-b.z*c.y) -
               a.y*(b.x*c.z-b.z*c.x) +
               a.z*(b.x*c.y-b.y*c.x);
    };
    const auto intersection_first_weight = [&](KleinRay a1, KleinRay a2,
                                               KleinRay b1, KleinRay b2) {
        const Scalar d1 = determinant113(a1,b1,b2);
        const Scalar d2 = determinant113(a2,b1,b2);
        const Scalar denominator = d2-d1;
        if (denominator == 0)
            throw std::runtime_error("parallel Penner ideal geodesics");
        return d2/denominator;
    };

    std::vector<std::array<DecoratedPoint,2>> crossed_edge;
    int previous_h = result.crossed_halfedges.front();
    IdealTriangle triangle = first_triangle(previous_h);
    const DecoratedPoint start = triangle.base;
    crossed_edge.push_back({triangle.source,triangle.destination});
    for (std::size_t item=1; item<result.crossed_halfedges.size(); ++item) {
        const int h = result.crossed_halfedges[item];
        triangle = next_triangle(h,previous_h,triangle);
        crossed_edge.push_back({triangle.source,triangle.destination});
        previous_h = h;
    }
    const int almost_last = result.crossed_halfedges.back();
    const int terminal_face = tri.halfedges[
        tri.halfedges[almost_last].twin].face;
    if (result.terminal_halfedge < 0 ||
        tri.halfedges[result.terminal_halfedge].face != terminal_face ||
        result.end_vertex != tri.tracking.reference_edges[reference_edge][1])
        throw std::runtime_error(
            "Penner normal trace lost its terminal reference-edge occurrence");
    const int terminal_development_halfedge =
        tri.halfedges[tri.halfedges[almost_last].twin].next;
    triangle = next_triangle(
        terminal_development_halfedge,almost_last,triangle);
    const int terminal_base_vertex = tri.halfedges[
        tri.halfedges[terminal_development_halfedge].prev].origin;
    const int terminal_source_vertex =
        tri.halfedges[terminal_development_halfedge].origin;
    const int terminal_destination_vertex =
        tri.destination(terminal_development_halfedge);
    DecoratedPoint end;
    int terminal_matches = 0;
    if (terminal_base_vertex == result.end_vertex) {
        end = triangle.base;
        ++terminal_matches;
    }
    if (terminal_source_vertex == result.end_vertex) {
        end = triangle.source;
        ++terminal_matches;
    }
    if (terminal_destination_vertex == result.end_vertex) {
        end = triangle.destination;
        ++terminal_matches;
    }
    if (terminal_matches != 1)
        throw std::runtime_error(
            "Penner terminal reference vertex is ambiguous in its face");

    const KleinRay start_ray = lift(start), end_ray = lift(end);
    Scalar previous_path_second = -1;
    for (std::size_t item=0; item<crossed_edge.size(); ++item) {
        const KleinRay edge_first_ray = lift(crossed_edge[item][0]);
        const KleinRay edge_second_ray = lift(crossed_edge[item][1]);
        const Scalar edge_first = intersection_first_weight(
            edge_first_ray,edge_second_ray,start_ray,end_ray);
        const Scalar path_first = intersection_first_weight(
            start_ray,end_ray,edge_first_ray,edge_second_ray);
        if (!(edge_first > 0 && edge_first < 1 &&
              path_first > 0 && path_first < 1)) {
            std::ostringstream message;
            message << std::setprecision(36)
                    << "Penner ideal geodesic disagrees with normal trace"
                    << "; reference_edge " << reference_edge
                    << "; item " << item << '/' << crossed_edge.size()
                    << "; crossing_halfedge "
                    << result.crossed_halfedges[item]
                    << "; crossing_index " << result.crossed_indices[item]
                    << "; edge_first " << edge_first
                    << "; path_first " << path_first;
            throw std::runtime_error(message.str());
        }
        const Scalar edge_second = 1-edge_first;
        const Scalar path_second = 1-path_first;
        if (item > 0 && !(path_second > previous_path_second))
            throw std::runtime_error(
                "Penner reference-edge parameter is not strictly increasing");
        previous_path_second = path_second;
        const long double edge_first_output =
            edge_first.convert_to<long double>();
        const long double edge_second_output =
            edge_second.convert_to<long double>();
        const long double path_second_output =
            path_second.convert_to<long double>();
        if (!(edge_first_output > 0 && edge_second_output > 0 &&
              path_second_output > 0 && path_second_output < 1))
            throw std::runtime_error(
                "Penner crossing underflowed during serialization");
        result.crossing_geometry.push_back({
            result.crossed_halfedges[item],result.crossed_indices[item],
            {edge_first_output,edge_second_output},
            {1.0L-path_second_output,path_second_output}});
    }
    return result;
}

template <class Scale>
GeometricPath straighten_reference_edge_light_cone(
    const Triangulation& tri, int reference_edge,
    const std::vector<Scale>& conformal_scale) {
    GeometricPath result;
    static_cast<TopologicalPath&>(result) =
        trace_reference_edge(tri,reference_edge);
    if (result.crossed_halfedges.empty()) return result;
    using Scalar = std::conditional_t<
        std::is_same_v<Scale, AtlasScalar>, AtlasScalar, RingPolishScalar>;
    struct LightPoint { Scalar x = 0, y = 0, z = 0; };
    struct LightTriangle { LightPoint base{}, source{}, destination{}; };
    const auto add = [](LightPoint first, LightPoint second) {
        return LightPoint{first.x+second.x,first.y+second.y,
                          first.z+second.z};
    };
    const auto multiply = [](Scalar scale, LightPoint value) {
        return LightPoint{scale*value.x,scale*value.y,scale*value.z};
    };
    const auto euclidean_norm = [](LightPoint value) {
        return sqrt(value.x*value.x+value.y*value.y+value.z*value.z);
    };
    const auto determinant113 = [](LightPoint a, LightPoint b, LightPoint c) {
        return a.x*(b.y*c.z-b.z*c.y) -
               a.y*(b.x*c.z-b.z*c.x) +
               a.z*(b.x*c.y-b.y*c.x);
    };
    const auto optimized_log_length = [&](int edge) {
        const int h=tri.edges[edge].halfedge;
        return Scalar(tri.edges[edge].log_lambda) +
            (precise_scale_cast<Scalar>(
                 conformal_scale[tri.halfedges[h].origin]) +
             precise_scale_cast<Scalar>(
                 conformal_scale[tri.destination(h)]))/2;
    };
    Scalar log_gauge = -std::numeric_limits<double>::infinity();
    const auto include_face = [&](int face) {
        int h=tri.faces[face].halfedge;
        for (int corner=0; corner<3; ++corner) {
            log_gauge=std::max(
                log_gauge,optimized_log_length(tri.halfedges[h].edge));
            h=tri.halfedges[h].next;
        }
    };
    for (int h : result.crossed_halfedges)
        include_face(tri.halfedges[h].face);
    include_face(tri.halfedges[
        tri.halfedges[result.crossed_halfedges.back()].twin].face);
    const auto length = [&](int edge) {
        return exp(optimized_log_length(edge)-log_gauge);
    };
    const Scalar sqrt_three=sqrt(Scalar(3));
    const auto first_triangle = [&](int h) {
        const Scalar base_source=
            length(tri.halfedges[tri.halfedges[h].prev].edge);
        const Scalar destination_base=
            length(tri.halfedges[tri.halfedges[h].next].edge);
        const Scalar source_destination=length(tri.halfedges[h].edge);
        const Scalar w_base=base_source*destination_base/
            (sqrt_three*source_destination);
        const Scalar w_source=base_source*source_destination/
            (sqrt_three*destination_base);
        const Scalar w_destination=destination_base*source_destination/
            (sqrt_three*base_source);
        return LightTriangle{
            {w_base,0,w_base},
            {-w_source/2,w_source*sqrt_three/2,w_source},
            {-w_destination/2,-w_destination*sqrt_three/2,w_destination}};
    };
    const auto next_triangle = [&](int h, int previous_h,
                                   LightTriangle previous) {
        const int twin=tri.halfedges[previous_h].twin;
        const Scalar base_source=
            length(tri.halfedges[tri.halfedges[previous_h].prev].edge);
        const Scalar destination_base=
            length(tri.halfedges[tri.halfedges[previous_h].next].edge);
        const Scalar source_destination=length(tri.halfedges[previous_h].edge);
        const Scalar source_added=
            length(tri.halfedges[tri.halfedges[twin].next].edge);
        const Scalar added_destination=
            length(tri.halfedges[tri.halfedges[twin].prev].edge);
        const Scalar base_added=(base_source*added_destination+
                                 destination_base*source_added)/
                                source_destination;
        // Official light-cone layout (Gillespie--Springborn--Crane,
        // Supplement F.7).  v1=destination, v2=base, v3=source;
        // the coefficients solve sum a_i v_i=0 with the prescribed Lorentz
        // chord lengths.
        const Scalar a1=-base_source*source_added/source_destination;
        const Scalar a2=added_destination*source_added/base_added;
        const Scalar a3=-added_destination*destination_base/
                         source_destination;
        const Scalar a4=base_source*destination_base/base_added;
        const LightPoint numerator=add(
            add(multiply(a1,previous.destination),
                multiply(a2,previous.base)),
            multiply(a3,previous.source));
        const LightPoint added=multiply(-Scalar(1)/a4,numerator);
        if (tri.halfedges[twin].next==h)
            return LightTriangle{previous.destination,previous.source,added};
        if (tri.halfedges[twin].prev==h)
            return LightTriangle{previous.source,added,previous.destination};
        throw std::runtime_error(
            "light-cone normal trace has inconsistent strip connectivity");
    };
    // Signed homogeneous endpoint weights.  The convex light-cone strip
    // guarantees that every topologically traced crossing lies strictly
    // inside both projective segments.  Returning {d2,-d1} directly avoids
    // forming `1-f`, which would erase a valid pole-near complement.
    const auto intersection_weights = [&](LightPoint a1, LightPoint a2,
                                          LightPoint b1, LightPoint b2) {
        const Scalar d1=determinant113(a1,b1,b2);
        const Scalar d2=determinant113(a2,b1,b2);
        std::array<Scalar,2> weight{d2,-d1};
        if (weight[0]<0 && weight[1]<0) {
            weight[0]=-weight[0];
            weight[1]=-weight[1];
        }
        if (!(weight[0]>0 && weight[1]>0))
            throw std::runtime_error("parallel light-cone projective lines");
        return weight;
    };

    std::vector<std::array<LightPoint,2>> crossed_edge;
    int previous_h=result.crossed_halfedges.front();
    LightTriangle triangle=first_triangle(previous_h);
    const LightPoint start=triangle.base;
    crossed_edge.push_back({triangle.source,triangle.destination});
    for (std::size_t item=1; item<result.crossed_halfedges.size(); ++item) {
        const int h=result.crossed_halfedges[item];
        triangle=next_triangle(h,previous_h,triangle);
        crossed_edge.push_back({triangle.source,triangle.destination});
        previous_h=h;
    }
    const int almost_last=result.crossed_halfedges.back();
    const int terminal_face=tri.halfedges[
        tri.halfedges[almost_last].twin].face;
    if (result.terminal_halfedge<0 ||
        tri.halfedges[result.terminal_halfedge].face!=terminal_face ||
        result.end_vertex!=tri.tracking.reference_edges[reference_edge][1])
        throw std::runtime_error(
            "light-cone trace lost its terminal reference-edge occurrence");
    const int terminal_development_halfedge=
        tri.halfedges[tri.halfedges[almost_last].twin].next;
    triangle=next_triangle(
        terminal_development_halfedge,almost_last,triangle);
    const int terminal_base_vertex=tri.halfedges[
        tri.halfedges[terminal_development_halfedge].prev].origin;
    const int terminal_source_vertex=
        tri.halfedges[terminal_development_halfedge].origin;
    const int terminal_destination_vertex=
        tri.destination(terminal_development_halfedge);
    LightPoint end;
    int terminal_matches=0;
    if (terminal_base_vertex==result.end_vertex) {
        end=triangle.base;
        ++terminal_matches;
    }
    if (terminal_source_vertex==result.end_vertex) {
        end=triangle.source;
        ++terminal_matches;
    }
    if (terminal_destination_vertex==result.end_vertex) {
        end=triangle.destination;
        ++terminal_matches;
    }
    if (terminal_matches!=1)
        throw std::runtime_error(
            "light-cone terminal reference vertex is ambiguous in its face");
    // The strip is the final scaled light-cone surface q_tilde.  The traced
    // reference edge belongs to the pre-scaling surface q, so only its two
    // lifted endpoint occurrences are moved back by exp(-u).
    const Scalar negative_start_scale=
        -precise_scale_cast<Scalar>(
            conformal_scale[result.start_vertex]);
    const Scalar negative_end_scale=
        -precise_scale_cast<Scalar>(
            conformal_scale[result.end_vertex]);
    const Scalar endpoint_gauge=std::max(
        negative_start_scale,negative_end_scale);
    const LightPoint scaled_start=multiply(
        exp(negative_start_scale-endpoint_gauge),start);
    const LightPoint scaled_end=multiply(
        exp(negative_end_scale-endpoint_gauge),end);
    std::array<Scalar,2> previous_path{};
    bool have_previous_path=false;
    for (std::size_t item=0; item<crossed_edge.size(); ++item) {
        const LightPoint edge_first_point=crossed_edge[item][0];
        const LightPoint edge_second_point=crossed_edge[item][1];
        const auto edge_weight=intersection_weights(
            edge_first_point,edge_second_point,scaled_start,scaled_end);
        const auto path_weight=intersection_weights(
            scaled_start,scaled_end,edge_first_point,edge_second_point);
        const Scalar edge_sum=edge_weight[0]+edge_weight[1];
        const Scalar path_sum=path_weight[0]+path_weight[1];
        const Scalar edge_first=edge_weight[0]/edge_sum;
        const Scalar edge_second=edge_weight[1]/edge_sum;
        const Scalar path_first=path_weight[0]/path_sum;
        const Scalar path_second=path_weight[1]/path_sum;
        const LightPoint intersection_edge=add(
            multiply(edge_first,edge_first_point),
            multiply(edge_second,edge_second_point));
        const LightPoint intersection_path=add(
            multiply(path_first,scaled_start),
            multiply(path_second,scaled_end));
        const Scalar projective_scale=euclidean_norm(intersection_path)/
                                      euclidean_norm(intersection_edge);
        // The intersection above is expressed in the optimized light-cone
        // representatives q_hat_i=exp(u_i) q_i.  The factorized target map
        // consumes coefficients of the base Penner representatives q_i.
        // Moreover, endpoint stabilization multiplied both reference rays by
        // C=exp(-endpoint_gauge), so projective_scale is C*rho.  Undo that
        // common endpoint-only gauge and change basis from q_hat to q:
        //
        //   B_i = rho * alpha_i * exp(u_i).
        //
        // These unnormalized B_i are deliberately retained.  Their common
        // scale is what makes the crossing ray agree with the unit-scale
        // reference-edge coefficients used by the common refinement.
        const int h=result.crossed_halfedges[item];
        const Scalar edge_first_scale=precise_scale_cast<Scalar>(
            conformal_scale[tri.halfedges[h].origin]);
        const Scalar edge_second_scale=precise_scale_cast<Scalar>(
            conformal_scale[tri.destination(h)]);
        const Scalar log_rho=log(projective_scale)+endpoint_gauge;
        const Scalar log_edge_first_homogeneous=
            log_rho+log(edge_first)+edge_first_scale;
        const Scalar log_edge_second_homogeneous=
            log_rho+log(edge_second)+edge_second_scale;
        const Scalar base_log_gauge=std::max(
            log_edge_first_homogeneous,log_edge_second_homogeneous);
        const Scalar edge_homogeneous_sum=exp(
            log_edge_first_homogeneous-base_log_gauge)+exp(
            log_edge_second_homogeneous-base_log_gauge);
        const Scalar target_log_scale=
            base_log_gauge+log(edge_homogeneous_sum);
        const Scalar edge_first_homogeneous=exp(
            log_edge_first_homogeneous-target_log_scale);
        const Scalar edge_second_homogeneous=exp(
            log_edge_second_homogeneous-target_log_scale);
        if (have_previous_path &&
            !(previous_path[1]*path_weight[0] <
              path_weight[1]*previous_path[0]))
            throw std::runtime_error(
                "light-cone reference-edge parameter is not strictly increasing");
        previous_path=path_weight;
        have_previous_path=true;
        const long double edge_first_output=
            edge_first_homogeneous.template convert_to<long double>();
        const long double edge_second_output=
            edge_second_homogeneous.template convert_to<long double>();
        const long double path_first_output=
            path_first.template convert_to<long double>();
        const long double path_second_output=
            path_second.template convert_to<long double>();
        const long double target_log_scale_output=
            target_log_scale.template convert_to<long double>();
        if (!(edge_first_output>0 && edge_second_output>0 &&
              path_first_output>0 && path_second_output>0 &&
              std::isfinite(target_log_scale_output)))
            throw std::runtime_error(
                "light-cone crossing underflowed during serialization");
        GeometricCrossing crossing{
            result.crossed_halfedges[item],result.crossed_indices[item],
            {edge_first_output,edge_second_output},
            {path_first_output,path_second_output},target_log_scale_output};
        crossing.current_edge_homogeneous_atlas={
            AtlasScalar(edge_first_homogeneous),
            AtlasScalar(edge_second_homogeneous)};
        crossing.reference_edge_homogeneous_atlas={
            AtlasScalar(path_first),AtlasScalar(path_second)};
        crossing.target_log_scale_atlas=AtlasScalar(target_log_scale);
        crossing.atlas_companion=true;
        result.crossing_geometry.push_back(std::move(crossing));
    }
    return result;
}

GeometricPath straighten_reference_edge_euclidean(
    const Triangulation& tri, int reference_edge) {
    GeometricPath result;
    static_cast<TopologicalPath&>(result) = trace_reference_edge(tri, reference_edge);
    if (result.crossed_halfedges.empty()) return result;
    const auto length = [&](int edge) {
        return std::exp(tri.edges[edge].log_lambda);
    };
    struct Triangle2 { Vec2 base{}, source{}, destination{}; };
    const auto first_triangle = [&](int h) {
        const double d = length(tri.halfedges[h].edge);
        const double u = length(tri.halfedges[tri.halfedges[h].prev].edge);
        const double v = length(tri.halfedges[tri.halfedges[h].next].edge);
        const double along = (u*u + d*d - v*v) / (2.0*d);
        const double height = std::sqrt(std::max(0.0, u*u - along*along));
        return Triangle2{{along, height}, {0.0, 0.0}, {d, 0.0}};
    };
    const auto next_triangle = [&](int h, int previous_h, Triangle2 previous) {
        const int twin = tri.halfedges[previous_h].twin;
        const double r_source = length(tri.halfedges[tri.halfedges[twin].next].edge);
        const double r_destination = length(tri.halfedges[tri.halfedges[twin].prev].edge);
        const double dx = previous.destination.x - previous.source.x;
        const double dy = previous.destination.y - previous.source.y;
        const double d = std::hypot(dx, dy);
        if (!(d > 0.0)) throw std::runtime_error("collapsed Euclidean strip edge");
        const double along =
            (r_source*r_source + d*d - r_destination*r_destination) / (2.0*d);
        const double height = std::sqrt(std::max(
            0.0, r_source*r_source - along*along));
        const double ux = dx/d, uy = dy/d;
        const double base_side = orient2d(previous.source, previous.destination,
                                          previous.base);
        const double sign = base_side >= 0.0 ? -1.0 : 1.0;
        const Vec2 added{previous.source.x + along*ux - sign*height*uy,
                         previous.source.y + along*uy + sign*height*ux};
        if (tri.halfedges[twin].next == h)
            return Triangle2{previous.destination, previous.source, added};
        if (tri.halfedges[twin].prev == h)
            return Triangle2{previous.source, added, previous.destination};
        throw std::runtime_error("Euclidean normal trace has inconsistent strip connectivity");
    };
    const auto intersection_time = [](Vec2 a, Vec2 b, Vec2 c, Vec2 d) {
        const double abx = a.x-b.x, aby = a.y-b.y;
        const double cdx = c.x-d.x, cdy = c.y-d.y;
        const double denominator = abx*cdy-aby*cdx;
        if (!(std::abs(denominator) > 1e-20))
            throw std::runtime_error("parallel Euclidean refinement lines");
        return ((d.x-b.x)*cdy-(d.y-b.y)*cdx)/denominator;
    };
    std::vector<std::array<Vec2,2>> crossed_edges;
    int previous_h = result.crossed_halfedges.front();
    Triangle2 triangle = first_triangle(previous_h);
    const Vec2 start = triangle.base;
    crossed_edges.push_back({triangle.source, triangle.destination});
    for (std::size_t item = 1; item < result.crossed_halfedges.size(); ++item) {
        const int h = result.crossed_halfedges[item];
        triangle = next_triangle(h, previous_h, triangle);
        crossed_edges.push_back({triangle.source, triangle.destination});
        previous_h = h;
    }
    const int almost_last = result.crossed_halfedges.back();
    const int last = tri.halfedges[tri.halfedges[almost_last].twin].next;
    triangle = next_triangle(last, almost_last, triangle);
    const Vec2 end = triangle.destination;
    for (std::size_t item = 0; item < crossed_edges.size(); ++item) {
        const double t_edge = intersection_time(
            crossed_edges[item][0], crossed_edges[item][1], start, end);
        const double t_path = intersection_time(
            start, end, crossed_edges[item][0], crossed_edges[item][1]);
        if (t_edge < -1e-9 || t_edge > 1.0+1e-9 ||
            t_path < -1e-9 || t_path > 1.0+1e-9)
            throw std::runtime_error("Euclidean straightening left its triangle strip");
        result.crossing_geometry.push_back({
            result.crossed_halfedges[item], result.crossed_indices[item],
            {t_edge, 1.0-t_edge}, {t_path, 1.0-t_path}});
    }
    return result;
}

std::vector<double> empirical_projective_scales(const Triangulation& tri,
                                                const std::vector<Vec3>& sphere) {
    std::vector<double> sum(sphere.size(), 0.0);
    std::vector<int> count(sphere.size(), 0);
    for (int face = 0; face < static_cast<int>(tri.faces.size()); ++face) {
        const int h0 = tri.faces[face].halfedge;
        const int h1 = tri.halfedges[h0].next;
        const int h2 = tri.halfedges[h1].next;
        const std::array<int, 3> v = {tri.halfedges[h0].origin,
                                      tri.halfedges[h1].origin,
                                      tri.halfedges[h2].origin};
        const std::array<double, 3> source_log = {
            tri.edges[tri.halfedges[h0].edge].log_lambda,
            tri.edges[tri.halfedges[h1].edge].log_lambda,
            tri.edges[tri.halfedges[h2].edge].log_lambda};
        const std::array<double, 3> target = {
            norm(sphere[v[0]] - sphere[v[1]]),
            norm(sphere[v[1]] - sphere[v[2]]),
            norm(sphere[v[2]] - sphere[v[0]])};
        for (int corner = 0; corner < 3; ++corner) {
            const int next = (corner + 1) % 3, previous = (corner + 2) % 3;
            if (!(target[corner] > 0.0) || !(target[previous] > 0.0) ||
                !(target[next] > 0.0)) continue;
            // Work entirely in logarithms.  Valid Penner lambda lengths can
            // lie far outside the floating-point range after many Ptolemy
            // flips; exponentiating them here needlessly erased otherwise
            // finite projective vertex scales.
            const double incident_next = std::log(target[corner]) - source_log[corner];
            const double incident_previous =
                std::log(target[previous]) - source_log[previous];
            const double opposite = std::log(target[next]) - source_log[next];
            const double value = incident_next + incident_previous - opposite;
            if (std::isfinite(value)) { sum[v[corner]] += value; ++count[v[corner]]; }
        }
    }
    for (std::size_t vertex = 0; vertex < sum.size(); ++vertex) {
        if (count[vertex] == 0)
            throw std::runtime_error(
                "could not recover a projective scale for vertex " +
                std::to_string(vertex));
        sum[vertex] /= count[vertex];
    }
    return sum;
}

struct ArrangementVertex {
    HomogeneousBarycentric final_barycentric{};
    // Projective scale inherited from the light-cone intersection.  Geometry
    // uses the normalized coordinates above; each target cell applies one
    // common logarithmic gauge before interpolation.
    long double target_log_scale = 0.0L;
    std::array<AtlasScalar,3> final_barycentric_atlas{};
    AtlasScalar target_log_scale_atlas = 0;
    bool atlas_companion = false;
    int common_vertex = -1;
    int reference_edge = -1;
    std::array<long double, 2> reference_edge_homogeneous{};
    int boundary_edge = -1;
    std::size_t boundary_strand = 0;
};

struct FaceSegment {
    int final_face = -1;
    int reference_edge = -1;
    ArrangementVertex first{}, second{};
};

struct ArrangementPolygon {
    std::vector<ArrangementVertex> vertex;
    int reference_face = -1;
};

struct IntermediateTargetCell {
    int intermediate_face = -1;
    int final_face = -1;
    std::array<HomogeneousBarycentric, 3> intermediate{};
    std::array<HomogeneousBarycentric, 3> final{};
    std::array<Vec4, 3> target{};
    // Base-Penner coefficients, including the light-cone intersection rho
    // scale but excluding the per-vertex exp(-s_i) factor.  One logarithmic
    // gauge is shared by all three corners of this cell.
    std::array<std::array<AtlasScalar,3>,3> gamma{};
};

HVec3 hvec(const HomogeneousBarycentric& value) {
    return {value[0], value[1], value[2]};
}

HomogeneousBarycentric normalized_barycentric(HomogeneousBarycentric value) {
    long double sum = value[0] + value[1] + value[2];
    if (sum < 0.0L) {
        for (long double& coordinate : value) coordinate = -coordinate;
        sum = -sum;
    }
    if (!(sum > 1e-24L) || !std::isfinite(sum))
        throw std::runtime_error(
            "zero homogeneous barycentric denominator (" +
            std::to_string(static_cast<double>(value[0])) + ", " +
            std::to_string(static_cast<double>(value[1])) + ", " +
            std::to_string(static_cast<double>(value[2])) + ")");
    for (long double& coordinate : value) coordinate /= sum;
    return value;
}

long double barycentric_distance(const ArrangementVertex& a,
                                 const ArrangementVertex& b) {
    long double result = 0.0L;
    for (int coordinate = 0; coordinate < 3; ++coordinate)
        result = std::max(result, std::abs(
            a.final_barycentric[coordinate] - b.final_barycentric[coordinate]));
    return result;
}

HomogeneousBarycentric final_face_vertex_barycentric(
    const Triangulation& tri, int face, int vertex) {
    const auto vertices = tri.face_vertices(face);
    HomogeneousBarycentric result{};
    for (int corner = 0; corner < 3; ++corner)
        if (vertices[corner] == vertex) {
            result[corner] = 1.0L;
            return result;
        }
    throw std::runtime_error("traced reference endpoint is not in its final face");
}

ArrangementVertex crossing_in_face(const Triangulation& tri, int final_face,
                                   int reference_edge,
                                   const GeometricCrossing& crossing) {
    ArrangementVertex result;
    result.reference_edge = reference_edge;
    result.reference_edge_homogeneous =
        crossing.reference_edge_homogeneous;
    result.target_log_scale=crossing.target_log_scale;
    result.target_log_scale_atlas=crossing.atlas_companion
        ? crossing.target_log_scale_atlas
        : AtlasScalar(crossing.target_log_scale);
    result.atlas_companion=crossing.atlas_companion;
    const int h = crossing.halfedge;
    result.boundary_edge=tri.halfedges[h].edge;
    const std::size_t normal=tri.tracking.normal[result.boundary_edge];
    if (crossing.strand_index==0 || crossing.strand_index>normal)
        throw std::runtime_error(
            "crossing has an invalid normal-coordinate strand identity");
    const int canonical=tri.edges[result.boundary_edge].halfedge;
    if (h==canonical) {
        result.boundary_strand=crossing.strand_index;
    } else if (tri.halfedges[h].twin==canonical) {
        result.boundary_strand=normal+1-crossing.strand_index;
    } else {
        throw std::runtime_error(
            "crossing halfedge disagrees with its boundary-edge identity");
    }
    const int a = tri.halfedges[h].origin;
    const int b = tri.destination(h);
    const auto vertices = tri.face_vertices(final_face);
    bool found_a = false, found_b = false;
    for (int corner = 0; corner < 3; ++corner) {
        if (vertices[corner] == a) {
            result.final_barycentric[corner] = crossing.current_edge_homogeneous[0];
            result.final_barycentric_atlas[corner] =
                crossing.atlas_companion
                    ? crossing.current_edge_homogeneous_atlas[0]
                    : AtlasScalar(crossing.current_edge_homogeneous[0]);
            found_a = true;
        }
        if (vertices[corner] == b) {
            result.final_barycentric[corner] = crossing.current_edge_homogeneous[1];
            result.final_barycentric_atlas[corner] =
                crossing.atlas_companion
                    ? crossing.current_edge_homogeneous_atlas[1]
                    : AtlasScalar(crossing.current_edge_homogeneous[1]);
            found_b = true;
        }
    }
    if (!found_a || !found_b)
        throw std::runtime_error("geometric crossing is not on the requested final face");
    result.final_barycentric = normalized_barycentric(result.final_barycentric);
    AtlasScalar atlas_sum=0;
    for (const AtlasScalar& value:result.final_barycentric_atlas)
        atlas_sum+=value;
    if (!(atlas_sum>0))
        throw std::runtime_error(
            "binary512 crossing barycentric denominator vanished");
    for (AtlasScalar& value:result.final_barycentric_atlas)
        value/=atlas_sum;
    return result;
}

std::vector<FaceSegment> face_segments_from_path(const Triangulation& tri,
                                                 const GeometricPath& path) {
    std::vector<FaceSegment> result;
    const auto endpoint = [&](int face, int vertex) {
        ArrangementVertex value;
        value.common_vertex = vertex;
        value.final_barycentric = final_face_vertex_barycentric(tri, face, vertex);
        for (int coordinate=0;coordinate<3;++coordinate)
            value.final_barycentric_atlas[coordinate]=
                AtlasScalar(value.final_barycentric[coordinate]);
        value.atlas_companion=true;
        return value;
    };
    if (path.crossing_geometry.empty()) {
        const int directed=path.coincident_halfedge;
        if (directed<0 ||
            tri.halfedges[directed].origin!=path.start_vertex ||
            tri.destination(directed)!=path.end_vertex)
            throw std::runtime_error(
                "zero-crossing reference edge lost its exact final occurrence");
        for (int h : {directed, tri.halfedges[directed].twin}) {
            const int face = tri.halfedges[h].face;
            result.push_back({face, path.reference_edge,
                              endpoint(face, path.start_vertex),
                              endpoint(face, path.end_vertex)});
        }
        return result;
    }
    const auto& first_crossing = path.crossing_geometry.front();
    int face = tri.halfedges[first_crossing.halfedge].face;
    result.push_back({face, path.reference_edge, endpoint(face, path.start_vertex),
                      crossing_in_face(tri, face, path.reference_edge, first_crossing)});
    for (std::size_t item = 0; item + 1 < path.crossing_geometry.size(); ++item) {
        const auto& first = path.crossing_geometry[item];
        const auto& second = path.crossing_geometry[item + 1];
        face = tri.halfedges[tri.halfedges[first.halfedge].twin].face;
        if (tri.halfedges[second.halfedge].face != face)
            throw std::runtime_error("straightened reference strip skipped a final face");
        result.push_back({face, path.reference_edge,
                          crossing_in_face(tri, face, path.reference_edge, first),
                          crossing_in_face(tri, face, path.reference_edge, second)});
    }
    const auto& last_crossing = path.crossing_geometry.back();
    face = tri.halfedges[tri.halfedges[last_crossing.halfedge].twin].face;
    result.push_back({face, path.reference_edge,
                      crossing_in_face(tri, face, path.reference_edge, last_crossing),
                      endpoint(face, path.end_vertex)});
    return result;
}

bool same_arrangement_identity(const ArrangementVertex& first,
                               const ArrangementVertex& second) {
    if (first.common_vertex>=0 || second.common_vertex>=0)
        return first.common_vertex>=0 &&
               first.common_vertex==second.common_vertex;
    return first.boundary_edge>=0 &&
           first.boundary_edge==second.boundary_edge &&
           first.boundary_strand>0 &&
           first.boundary_strand==second.boundary_strand;
}

int arrangement_vertex_index(const ArrangementPolygon& polygon,
                             const ArrangementVertex& point) {
    for (int index=0; index<static_cast<int>(polygon.vertex.size()); ++index)
        if (same_arrangement_identity(polygon.vertex[index],point))
            return index;
    return -1;
}

ArrangementPolygon initial_arrangement_polygon(
    const Triangulation& tri, int face,
    const std::vector<FaceSegment>& segments) {
    // Boundary topology is exact normal-coordinate data.  Populate every
    // crossing before drawing any reference segment, in canonical strand
    // order, so no floating-point proximity test can merge two distinct
    // strands or merge a pole-near crossing with a common vertex.
    std::map<std::pair<int,std::size_t>,ArrangementVertex> crossing;
    const auto collect=[&](const ArrangementVertex& vertex) {
        if (vertex.common_vertex>=0) return;
        if (vertex.boundary_edge<0 || vertex.boundary_strand==0)
            throw std::runtime_error(
                "arrangement boundary endpoint lacks a crossing identity");
        const auto key=std::make_pair(
            vertex.boundary_edge,vertex.boundary_strand);
        const auto [position,inserted]=crossing.emplace(key,vertex);
        if (!inserted) {
            const ArrangementVertex& previous=position->second;
            if (previous.reference_edge!=vertex.reference_edge ||
                barycentric_distance(previous,vertex)>1e-24L)
                throw std::runtime_error(
                    "one normal-coordinate crossing has inconsistent provenance");
        }
    };
    for (const FaceSegment& segment : segments) {
        collect(segment.first);
        collect(segment.second);
    }
    ArrangementPolygon result;
    int h=tri.faces[face].halfedge;
    for (int corner=0; corner<3; ++corner) {
        ArrangementVertex common;
        common.common_vertex=tri.halfedges[h].origin;
        common.final_barycentric=
            final_face_vertex_barycentric(tri,face,common.common_vertex);
        for (int coordinate=0;coordinate<3;++coordinate)
            common.final_barycentric_atlas[coordinate]=
                AtlasScalar(common.final_barycentric[coordinate]);
        common.atlas_companion=true;
        result.vertex.push_back(common);
        const int edge=tri.halfedges[h].edge;
        const std::size_t normal=tri.tracking.normal[edge];
        std::vector<const ArrangementVertex*> edge_crossing;
        for (const auto& [key,vertex] : crossing)
            if (key.first==edge) edge_crossing.push_back(&vertex);
        if (edge_crossing.size()!=normal)
            throw std::runtime_error(
                "arrangement face does not contain every boundary strand");
        const bool canonical=h==tri.edges[edge].halfedge;
        if (!canonical && tri.halfedges[h].twin!=tri.edges[edge].halfedge)
            throw std::runtime_error(
                "arrangement face edge has no canonical orientation");
        std::sort(edge_crossing.begin(),edge_crossing.end(),
                  [&](const auto* first,const auto* second) {
                      return canonical
                          ? first->boundary_strand<second->boundary_strand
                          : first->boundary_strand>second->boundary_strand;
                  });
        for (const ArrangementVertex* vertex : edge_crossing)
            result.vertex.push_back(*vertex);
        h=tri.halfedges[h].next;
    }
    return result;
}

void split_arrangement_polygon(std::vector<ArrangementPolygon>& polygons,
                               const FaceSegment& segment) {
    if (same_arrangement_identity(segment.first,segment.second)) return;
    for (std::size_t polygon_index = 0; polygon_index < polygons.size(); ++polygon_index) {
        ArrangementPolygon candidate = polygons[polygon_index];
        int first=arrangement_vertex_index(candidate,segment.first);
        int second=arrangement_vertex_index(candidate,segment.second);
        if (first < 0 || second < 0) continue;
        if (first == second) return;
        const int count = static_cast<int>(candidate.vertex.size());
        if ((first + 1) % count == second || (second + 1) % count == first) return;
        ArrangementPolygon one, two;
        for (int index = first;; index = (index + 1) % count) {
            one.vertex.push_back(candidate.vertex[index]);
            if (index == second) break;
        }
        for (int index = second;; index = (index + 1) % count) {
            two.vertex.push_back(candidate.vertex[index]);
            if (index == first) break;
        }
        polygons[polygon_index] = std::move(one);
        polygons.push_back(std::move(two));
        return;
    }
    throw std::runtime_error("straightened reference segment did not split a final-face cell");
}

int infer_reference_face(const NormalTracking& tracking,
                         const std::vector<std::vector<int>>& incident_faces,
                         const ArrangementPolygon& polygon, int final_face) {
    std::vector<int> candidates;
    const ArrangementVertex& seed = polygon.vertex.front();
    if (seed.common_vertex >= 0) {
        candidates = incident_faces.at(seed.common_vertex);
    } else {
        const auto adjacent = tracking.reference_edge_faces[seed.reference_edge];
        candidates = {adjacent[0], adjacent[1]};
    }
    std::vector<int> compatible_faces;
    for (int face : candidates) {
        if (face < 0) continue;
        bool compatible = true;
        for (const ArrangementVertex& vertex : polygon.vertex) {
            const auto reference_face = tracking.reference_faces[face];
            if (vertex.common_vertex >= 0) {
                if (std::find(reference_face.begin(), reference_face.end(),
                              vertex.common_vertex) == reference_face.end()) {
                    compatible = false;
                    break;
                }
            } else {
                const auto adjacent = tracking.reference_edge_faces[vertex.reference_edge];
                if (face != adjacent[0] && face != adjacent[1]) {
                    compatible = false;
                    break;
                }
            }
        }
        if (compatible) compatible_faces.push_back(face);
    }
    if (compatible_faces.size() != 1) {
        std::ostringstream message;
        message << "common-refinement cell in final face " << final_face << " has "
                << compatible_faces.size() << " compatible reference faces; vertices";
        for (const auto& vertex : polygon.vertex) {
            if (vertex.common_vertex >= 0) message << " v" << vertex.common_vertex;
            else message << " e" << vertex.reference_edge;
        }
        throw std::runtime_error(message.str());
    }
    return compatible_faces.front();
}

HomogeneousBarycentric intermediate_barycentric(
    const NormalTracking& tracking, int reference_face,
    const ArrangementVertex& vertex) {
    HomogeneousBarycentric result{};
    const auto face = tracking.reference_faces[reference_face];
    if (vertex.common_vertex >= 0) {
        int matches = 0;
        for (int corner = 0; corner < 3; ++corner)
            if (face[corner] == vertex.common_vertex) {
                result[corner] = 1.0L;
                ++matches;
            }
        if (matches != 1)
            throw std::runtime_error("ambiguous common vertex in reference face");
        return result;
    }
    if (vertex.reference_edge < 0)
        throw std::runtime_error("common-refinement vertex lacks reference coordinates");
    const auto edge = tracking.reference_edges[vertex.reference_edge];
    int matches = 0;
    for (int corner = 0; corner < 3; ++corner) {
        if (face[corner] == edge[0]) {
            result[corner] = vertex.reference_edge_homogeneous[0];
            ++matches;
        } else if (face[corner] == edge[1]) {
            result[corner] = vertex.reference_edge_homogeneous[1];
            ++matches;
        }
    }
    if (matches != 2)
        throw std::runtime_error("crossing reference edge is not in its labeled face");
    return normalized_barycentric(result);
}

Vec4 target_homogeneous(const Triangulation& tri, int final_face,
                        HomogeneousBarycentric barycentric,
                        const std::vector<Vec3>& sphere,
                        const std::vector<double>& scale) {
    const auto face = tri.face_vertices(final_face);
    Vec4 result{};
    double scale_origin = std::numeric_limits<double>::infinity();
    for (int vertex : face) scale_origin = std::min(scale_origin, scale[vertex]);
    if (!std::isfinite(scale_origin))
        throw std::runtime_error("final face has no finite projective scale");
    for (int corner = 0; corner < 3; ++corner) {
        const int vertex = face[corner];
        const double weight = static_cast<double>(barycentric[corner]) *
                              std::exp(-(scale[vertex] - scale_origin));
        result.x += weight * sphere[vertex].x;
        result.y += weight * sphere[vertex].y;
        result.z += weight * sphere[vertex].z;
        result.w += weight;
    }
    if (!(result.w > 0.0) || !std::isfinite(result.x + result.y + result.z + result.w))
        throw std::runtime_error("non-positive final projective denominator");
    return result;
}

template <class Scale>
std::vector<IntermediateTargetCell> intermediate_target_refinement(
    const Triangulation& tri, const std::vector<Vec3>& sphere,
    const std::vector<Scale>& straightening_scale,
    const std::vector<double>& target_scale,
    const std::vector<Scale>& pole_limit_scale, int pole,
    Certificate& certificate) {
    std::vector<std::vector<FaceSegment>> segments(tri.faces.size());
    std::vector<std::vector<int>> incident_reference_faces(tri.positions.size());
    for (int face = 0; face < static_cast<int>(tri.tracking.reference_faces.size()); ++face)
        for (int vertex : tri.tracking.reference_faces[face])
            incident_reference_faces[vertex].push_back(face);
    std::vector<GeometricPath> paths;
    paths.reserve(tri.tracking.reference_edges.size());
    const auto light_cone_paths_started = std::chrono::steady_clock::now();
    std::size_t total_light_cone_crossings = 0;
    std::size_t maximum_light_cone_crossings = 0;
    AtlasScalar minimum_target_log_scale=
        std::numeric_limits<AtlasScalar>::infinity();
    AtlasScalar maximum_target_log_scale=-
        std::numeric_limits<AtlasScalar>::infinity();
    const auto face_contains_pole=[&](int face) {
        if (face<0) return false;
        const auto vertex=tri.face_vertices(face);
        return vertex[0]==pole || vertex[1]==pole || vertex[2]==pole;
    };
    for (int edge = 0;
         edge < static_cast<int>(tri.tracking.reference_edges.size()); ++edge) {
        GeometricPath path=straighten_reference_edge_light_cone(
            tri,edge,straightening_scale);
        total_light_cone_crossings += path.crossed_halfedges.size();
        maximum_light_cone_crossings = std::max(
            maximum_light_cone_crossings, path.crossed_halfedges.size());
        for (const GeometricCrossing& crossing:path.crossing_geometry) {
            if (!crossing.atlas_companion)
                throw std::runtime_error(
                    "light-cone crossing lost its binary512 rho companion");
            minimum_target_log_scale=std::min(
                minimum_target_log_scale,crossing.target_log_scale_atlas);
            maximum_target_log_scale=std::max(
                maximum_target_log_scale,crossing.target_log_scale_atlas);
        }
        bool touches_pole=path.start_vertex==pole || path.end_vertex==pole;
        for (int h : path.crossed_halfedges)
            touches_pole=touches_pole ||
                face_contains_pole(tri.halfedges[h].face) ||
                face_contains_pole(
                    tri.halfedges[tri.halfedges[h].twin].face);
        if (touches_pole) {
            const GeometricPath audit=straighten_reference_edge_light_cone(
                tri,edge,pole_limit_scale);
            if (audit.crossing_geometry.size()!=path.crossing_geometry.size() ||
                audit.crossed_halfedges!=path.crossed_halfedges ||
                audit.crossed_indices!=path.crossed_indices)
                throw std::runtime_error(
                    "pole-limit replay changed normal-coordinate topology");
            ++certificate.pole_limit_paths_checked;
            for (std::size_t item=0; item<path.crossing_geometry.size(); ++item) {
                const GeometricCrossing& first=path.crossing_geometry[item];
                const GeometricCrossing& second=audit.crossing_geometry[item];
                for (int endpoint=0; endpoint<2; ++endpoint) {
                    certificate.maximum_pole_limit_coordinate_change=std::max(
                        certificate.maximum_pole_limit_coordinate_change,
                        static_cast<double>(std::abs(
                            first.current_edge_homogeneous[endpoint]-
                            second.current_edge_homogeneous[endpoint])));
                    certificate.maximum_pole_limit_coordinate_change=std::max(
                        certificate.maximum_pole_limit_coordinate_change,
                        static_cast<double>(std::abs(
                            first.reference_edge_homogeneous[endpoint]-
                            second.reference_edge_homogeneous[endpoint])));
                }
                certificate.maximum_pole_limit_log_scale_change=std::max(
                    certificate.maximum_pole_limit_log_scale_change,
                    static_cast<double>(std::abs(
                        first.target_log_scale-second.target_log_scale)));
            }
        }
        paths.push_back(std::move(path));
    }
    if (std::getenv("REYA_RIVIN_TRACE"))
        std::cerr << "binary512 light-cone paths=" << paths.size()
                  << " crossings=" << total_light_cone_crossings
                  << " max-path=" << maximum_light_cone_crossings
                  << " seconds="
                  << std::chrono::duration<double>(
                         std::chrono::steady_clock::now() -
                         light_cone_paths_started)
                         .count()
                  << '\n';
    certificate.pole_limit_stable=
        certificate.pole_limit_paths_checked>0 &&
        certificate.maximum_pole_limit_coordinate_change<=1e-12 &&
        certificate.maximum_pole_limit_log_scale_change<=1e-12;
    if (!certificate.pole_limit_stable)
        throw std::runtime_error(
            "finite puncture surrogate failed its pole-limit replay certificate");
    certificate.wide_common_refinement_target_crossings=
        total_light_cone_crossings;
    certificate.wide_common_refinement_target_log_scale_span=
        total_light_cone_crossings==0 ? 0.0 :
        (maximum_target_log_scale-minimum_target_log_scale)
            .convert_to<double>();

    // Normal coordinates provide the exact 1-based order of crossings on
    // every final edge.  The paired binary113 strip developments must realize
    // that same order directly.  This is a certificate, not a license to sort
    // coordinates after the fact: reassigning an edge parameter would detach
    // it from the matching reference-edge parameter computed in its strip.
    std::vector<std::vector<GeometricCrossing*>> crossings_by_edge(
        tri.edges.size());
    for (GeometricPath& path : paths) {
        if (path.crossing_geometry.size() != path.crossed_indices.size())
            throw std::runtime_error(
                "geometric path lost a discrete crossing index");
        const GeometricCrossing* previous_crossing=nullptr;
        for (GeometricCrossing& crossing : path.crossing_geometry) {
            const auto& reference=crossing.reference_edge_homogeneous;
            if (!(reference[0]>0.0L && reference[1]>0.0L))
                throw std::runtime_error(
                    "normal trace crossing is not strictly inside its reference edge");
            if (previous_crossing) {
                const auto& previous=
                    previous_crossing->reference_edge_homogeneous;
                // Compare second/(first+second) without forming a complement
                // or rounding a pole-near value to exactly one.
                if (!(previous[1]*reference[0] <
                      reference[1]*previous[0]))
                    throw std::runtime_error(
                        "binary113 path crossing order disagrees with strip order");
            }
            crossings_by_edge[tri.halfedges[crossing.halfedge].edge]
                .push_back(&crossing);
            previous_crossing=&crossing;
        }
    }
    for (int edge = 0; edge < static_cast<int>(tri.edges.size()); ++edge) {
        auto& crossings = crossings_by_edge[edge];
        const std::size_t normal = tri.tracking.normal[edge];
        if (crossings.size() != normal)
            throw std::runtime_error(
                "normal trace crossing count disagrees with its final edge");
        if (crossings.empty()) continue;
        const int canonical_halfedge = tri.edges[edge].halfedge;
        const auto canonical_index = [&](const GeometricCrossing* crossing) {
            if (crossing->strand_index == 0 ||
                crossing->strand_index > normal)
                throw std::runtime_error(
                    "normal trace has an out-of-range strand index");
            if (crossing->halfedge == canonical_halfedge)
                return crossing->strand_index;
            if (tri.halfedges[crossing->halfedge].twin != canonical_halfedge)
                throw std::runtime_error(
                    "normal trace crossing is on the wrong edge slot");
            return normal + 1 - crossing->strand_index;
        };
        const auto canonical_pair = [&](const GeometricCrossing* crossing) {
            const auto& pair=crossing->current_edge_homogeneous;
            return crossing->halfedge == canonical_halfedge
                ? pair : std::array<long double,2>{pair[1],pair[0]};
        };
        std::sort(crossings.begin(), crossings.end(),
                  [&](const auto* first, const auto* second) {
                      return canonical_index(first) < canonical_index(second);
                  });
        std::array<long double,2> previous_pair{};
        for (std::size_t item = 0; item < crossings.size(); ++item) {
            if (canonical_index(crossings[item]) != item + 1)
                throw std::runtime_error(
                    "normal trace strand indices are not a permutation");
            const auto pair=canonical_pair(crossings[item]);
            if (!(pair[0]>0.0L && pair[1]>0.0L))
                throw std::runtime_error(
                    "normal trace crossing is not strictly inside its final edge");
            if (item>0 && !(previous_pair[1]*pair[0] <
                            pair[1]*previous_pair[0]))
                throw std::runtime_error(
                    "binary113 final-edge strand order disagrees with normal coordinates");
            previous_pair=pair;
        }
    }
    for (const GeometricPath& path : paths)
        for (FaceSegment segment : face_segments_from_path(tri, path))
            segments[segment.final_face].push_back(std::move(segment));
    const auto target_arrangement_started = std::chrono::steady_clock::now();
    std::vector<IntermediateTargetCell> result;
    for (int final_face = 0; final_face < static_cast<int>(tri.faces.size()); ++final_face) {
        std::vector<ArrangementPolygon> polygons{
            initial_arrangement_polygon(tri,final_face,segments[final_face])};
        for (const FaceSegment& segment : segments[final_face])
            split_arrangement_polygon(polygons, segment);
        for (ArrangementPolygon& polygon : polygons) {
            try {
                polygon.reference_face = infer_reference_face(
                    tri.tracking, incident_reference_faces, polygon, final_face);
            } catch (const std::runtime_error& error) {
                std::ostringstream message;
                message << error.what() << "; constraints";
                for (const auto& segment : segments[final_face]) {
                    message << " e" << segment.reference_edge << '[';
                    for (int coordinate = 0; coordinate < 3; ++coordinate)
                        message << (coordinate ? "," : "")
                                << static_cast<double>(segment.first.final_barycentric[coordinate]);
                    message << "->";
                    for (int coordinate = 0; coordinate < 3; ++coordinate)
                        message << (coordinate ? "," : "")
                                << static_cast<double>(segment.second.final_barycentric[coordinate]);
                    message << ']';
                }
                message << "; final-edge normals";
                int h = tri.faces[final_face].halfedge;
                for (int corner = 0; corner < 3; ++corner) {
                    message << ' ' << tri.tracking.normal[tri.halfedges[h].edge];
                    h = tri.halfedges[h].next;
                }
                throw std::runtime_error(message.str());
            }
            for (std::size_t item = 1; item + 1 < polygon.vertex.size(); ++item) {
                IntermediateTargetCell cell;
                cell.intermediate_face = polygon.reference_face;
                cell.final_face = final_face;
                std::array<ArrangementVertex, 3> corners = {
                    polygon.vertex[0], polygon.vertex[item], polygon.vertex[item + 1]};
                long double target_log_gauge=-
                    std::numeric_limits<long double>::infinity();
                AtlasScalar target_log_gauge_atlas=-
                    std::numeric_limits<AtlasScalar>::infinity();
                for (const ArrangementVertex& corner : corners) {
                    if (!corner.atlas_companion)
                        throw std::runtime_error(
                            "arrangement corner lacks its binary512 carrier companion");
                    target_log_gauge=std::max(
                        target_log_gauge,corner.target_log_scale);
                    target_log_gauge_atlas=std::max(
                        target_log_gauge_atlas,
                        corner.target_log_scale_atlas);
                }
                const auto reference_coordinates = [&](const ArrangementVertex& vertex) {
                    return intermediate_barycentric(
                        tri.tracking, polygon.reference_face, vertex);
                };
                auto intermediate0 = reference_coordinates(corners[0]);
                auto intermediate1 = reference_coordinates(corners[1]);
                auto intermediate2 = reference_coordinates(corners[2]);
                const long double intermediate_orientation = determinant(
                    hvec(intermediate0), hvec(intermediate1), hvec(intermediate2));
                const long double final_orientation = determinant(
                    hvec(corners[0].final_barycentric),
                    hvec(corners[1].final_barycentric),
                    hvec(corners[2].final_barycentric));
                // Swapping corners in both charts changes both determinant
                // signs and cannot repair a reversed map: it leaves their
                // product unchanged.  A negative product is therefore an
                // upstream normal-trace/geometry defect, not an ordering
                // convention to hide here.
                if (!(intermediate_orientation * final_orientation > 0.0L)) {
                    std::ostringstream message;
                    message << std::setprecision(18)
                            << "intermediate-to-final normal-trace cell is not "
                               "orientation preserving; intermediate_face "
                            << polygon.reference_face << "; final_face "
                            << final_face << "; intermediate_orientation "
                            << static_cast<double>(intermediate_orientation)
                            << "; final_orientation "
                            << static_cast<double>(final_orientation);
                    throw std::runtime_error(message.str());
                }
                for (int corner = 0; corner < 3; ++corner) {
                    cell.intermediate[corner] = corner == 0 ? intermediate0
                                               : corner == 1 ? intermediate1
                                                             : intermediate2;
                    cell.final[corner] = corners[corner].final_barycentric;
                    const AtlasScalar rho=exp(
                        corners[corner].target_log_scale_atlas-
                        target_log_gauge_atlas);
                    for (int coordinate=0;coordinate<3;++coordinate) {
                        cell.gamma[corner][coordinate]=rho*
                            corners[corner]
                                .final_barycentric_atlas[coordinate];
                        if (!(cell.gamma[corner][coordinate]>=0))
                            throw std::runtime_error(
                                "binary512 arrangement produced a negative "
                                "base-Penner coefficient");
                    }
                    cell.target[corner] = target_homogeneous(
                        tri, final_face, corners[corner].final_barycentric,
                        sphere, target_scale);
                    const double projective_scale=static_cast<double>(std::exp(
                        corners[corner].target_log_scale-target_log_gauge));
                    cell.target[corner].x*=projective_scale;
                    cell.target[corner].y*=projective_scale;
                    cell.target[corner].z*=projective_scale;
                    cell.target[corner].w*=projective_scale;
                }
                result.push_back(std::move(cell));
            }
        }
    }
    if (std::getenv("REYA_RIVIN_TRACE"))
        std::cerr << "target arrangement cells=" << result.size()
                  << " seconds="
                  << std::chrono::duration<double>(
                         std::chrono::steady_clock::now() -
                         target_arrangement_started)
                         .count()
                  << '\n';
    return result;
}

std::vector<RefinementCell> input_intermediate_refinement(
    const Triangulation& tri) {
    const auto input_refinement_started = std::chrono::steady_clock::now();
    std::vector<std::vector<FaceSegment>> segments(tri.faces.size());
    std::vector<std::vector<int>> incident_reference_faces(tri.positions.size());
    for (int face = 0; face < static_cast<int>(tri.tracking.reference_faces.size()); ++face)
        for (int vertex : tri.tracking.reference_faces[face])
            incident_reference_faces[vertex].push_back(face);
    for (int edge = 0; edge < static_cast<int>(tri.tracking.reference_edges.size()); ++edge) {
        const GeometricPath path = straighten_reference_edge_euclidean(tri, edge);
        for (FaceSegment segment : face_segments_from_path(tri, path))
            segments[segment.final_face].push_back(std::move(segment));
    }
    const auto input_arrangement_started = std::chrono::steady_clock::now();
    std::vector<RefinementCell> result;
    for (int intermediate_face = 0;
         intermediate_face < static_cast<int>(tri.faces.size()); ++intermediate_face) {
        std::vector<ArrangementPolygon> polygons{
            initial_arrangement_polygon(
                tri,intermediate_face,segments[intermediate_face])};
        for (const FaceSegment& segment : segments[intermediate_face])
            split_arrangement_polygon(polygons, segment);
        for (ArrangementPolygon& polygon : polygons) {
            polygon.reference_face = infer_reference_face(
                tri.tracking, incident_reference_faces, polygon, intermediate_face);
            for (std::size_t item = 1; item + 1 < polygon.vertex.size(); ++item) {
                RefinementCell cell;
                cell.input_face = polygon.reference_face;
                cell.current_face = intermediate_face;
                const std::array<ArrangementVertex,3> corners = {
                    polygon.vertex[0], polygon.vertex[item], polygon.vertex[item+1]};
                for (int corner = 0; corner < 3; ++corner) {
                    cell.source[corner] = intermediate_barycentric(
                        tri.tracking, polygon.reference_face, corners[corner]);
                    cell.current[corner] = corners[corner].final_barycentric;
                }
                result.push_back(std::move(cell));
            }
        }
    }
    if (std::getenv("REYA_RIVIN_TRACE"))
        std::cerr << "input arrangement cells=" << result.size()
                  << " trace-seconds="
                  << std::chrono::duration<double>(
                         input_arrangement_started - input_refinement_started)
                         .count()
                  << " arrangement-seconds="
                  << std::chrono::duration<double>(
                         std::chrono::steady_clock::now() -
                         input_arrangement_started)
                         .count()
                  << '\n';
    return result;
}

struct BarycentricClipVertex {
    HVec3 point{};
    HomogeneousBarycentric source{};
    std::array<AtlasScalar,3> point_atlas{};
    std::array<AtlasScalar,3> source_atlas{};
    std::array<AtlasScalar,3> target{};
};

std::vector<BarycentricClipVertex> clip_barycentric_polygon(
    const std::vector<BarycentricClipVertex>& polygon,
    int target_coordinate) {
    std::vector<BarycentricClipVertex> output;
    if (polygon.empty()) return output;
    if (target_coordinate<0 || target_coordinate>=3)
        throw std::runtime_error(
            "invalid binary512 clipping coordinate");
    for (std::size_t item = 0; item < polygon.size(); ++item) {
        const auto& first = polygon[item];
        const auto& second = polygon[(item + 1) % polygon.size()];
        const AtlasScalar first_side=first.target[target_coordinate];
        const AtlasScalar second_side=second.target[target_coordinate];
        const bool first_inside=first_side>=0;
        const bool second_inside=second_side>=0;
        if (first_inside) output.push_back(first);
        if (first_inside == second_inside) continue;
        const AtlasScalar interpolation_atlas=
            first_side/(first_side-second_side);
        if (!(interpolation_atlas>=0 && interpolation_atlas<=1))
            throw std::runtime_error(
                "binary512 common-refinement clipping left its segment");
        BarycentricClipVertex intersection;
        for (int coordinate=0;coordinate<3;++coordinate) {
            intersection.point_atlas[coordinate]=
                (AtlasScalar(1)-interpolation_atlas)*
                    first.point_atlas[coordinate]+
                interpolation_atlas*second.point_atlas[coordinate];
            intersection.source_atlas[coordinate]=
                (AtlasScalar(1)-interpolation_atlas)*
                    first.source_atlas[coordinate]+
                interpolation_atlas*second.source_atlas[coordinate];
            intersection.target[coordinate]=
                (AtlasScalar(1)-interpolation_atlas)*
                    first.target[coordinate]+
                interpolation_atlas*second.target[coordinate];
        }
        // This coordinate is zero by the exact intersection equation.  Store
        // the structural zero.  Point, source, and target companions otherwise
        // use the identical Atlas interpolation parameter; compatibility
        // views are narrowed only after that shared update.
        intersection.target[target_coordinate]=0;
        intersection.point={
            intersection.point_atlas[0].convert_to<long double>(),
            intersection.point_atlas[1].convert_to<long double>(),
            intersection.point_atlas[2].convert_to<long double>()};
        for (int coordinate=0;coordinate<3;++coordinate)
            intersection.source[coordinate]=
                intersection.source_atlas[coordinate]
                    .convert_to<long double>();
        output.push_back(intersection);
    }
    std::vector<BarycentricClipVertex> clean;
    const auto normalized_point = [](HVec3 point) {
        const long double sum = point.x + point.y + point.z;
        if (!(std::abs(sum) > 1e-24L))
            throw std::runtime_error("zero barycentric clipping denominator");
        return (1.0L / sum) * point;
    };
    for (const auto& vertex : output) {
        if (!clean.empty() &&
            hnorm(normalized_point(clean.back().point) - normalized_point(vertex.point)) <=
                2e-13L) continue;
        clean.push_back(vertex);
    }
    if (clean.size() > 1 &&
        hnorm(normalized_point(clean.front().point) - normalized_point(clean.back().point)) <=
            2e-13L) clean.pop_back();
    return clean;
}

template <class Scale>
std::vector<RefinementTriangle> build_common_refinement(
    const Mesh& input, const Triangulation& intermediate_triangulation,
    const Triangulation& final_triangulation,
    const std::vector<Vec3>& precenter_sphere,
    const std::vector<Scale>& optimized_scale,
    const std::vector<double>& target_scale,
    const WideProjectiveGauge& universal_gauge,
    UniversalCarrierSidecar& carrier_sidecar,
    Certificate& certificate) {
    if (target_scale.size() != precenter_sphere.size())
        throw std::runtime_error(
            "authoritative projective scale has the wrong vertex count");
    if (universal_gauge.ray.size()!=precenter_sphere.size() ||
        universal_gauge.scale.size()!=precenter_sphere.size())
        throw std::runtime_error(
            "universal binary512 target carrier has the wrong vertex count");
    if (std::getenv("REYA_RIVIN_TRACE")) {
        long double normal_sum = 0.0L;
        std::size_t normal_maximum = 0, nonzero_normals = 0;
        for (std::size_t value : final_triangulation.tracking.normal) {
            normal_sum += static_cast<long double>(value);
            normal_maximum = std::max(normal_maximum, value);
            if (value) ++nonzero_normals;
        }
        const auto trace_started = std::chrono::steady_clock::now();
        std::size_t path_sum = 0, path_maximum = 0;
        for (int edge = 0; edge < static_cast<int>(
                 final_triangulation.tracking.reference_edges.size()); ++edge) {
            const TopologicalPath path =
                trace_reference_edge(final_triangulation, edge);
            path_sum += path.crossed_halfedges.size();
            path_maximum = std::max(
                path_maximum, path.crossed_halfedges.size());
        }
        std::cerr << "common refinement preflight normals="
                  << nonzero_normals << '/'
                  << final_triangulation.tracking.normal.size()
                  << " sum=" << normal_sum << " max=" << normal_maximum
                  << " paths="
                  << final_triangulation.tracking.reference_edges.size()
                  << " crossing-sum=" << path_sum
                  << " crossing-max=" << path_maximum
                  << " transitions=" << final_triangulation.transitions.size()
                  << " trace-seconds="
                  << std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - trace_started)
                         .count()
                  << '\n';
    }
    std::vector<Scale> straightening_scale = optimized_scale;
    double largest_finite = -std::numeric_limits<double>::infinity();
    for (const Scale& value : straightening_scale) {
        const double approximate = approximate_scale_value(value);
        if (std::isfinite(approximate))
            largest_finite = std::max(largest_finite, approximate);
    }
    if (!std::isfinite(largest_finite))
        throw std::runtime_error("common refinement has no finite optimized scale");
    // The distinguished puncture is represented by u=+infinity.  A common
    // additive gauge leaves every projective intersection unchanged; a
    // finite value well beyond the other scales evaluates the limiting chart
    // without introducing a zero light-cone vector.
    for (Scale& value : straightening_scale)
        if (!std::isfinite(approximate_scale_value(value)))
            value = Scale(largest_finite + 40.0);
    std::vector<Scale> pole_limit_scale=optimized_scale;
    for (Scale& value : pole_limit_scale)
        if (!std::isfinite(approximate_scale_value(value)))
            value=Scale(largest_finite+80.0);
    const std::vector<IntermediateTargetCell> target_cells =
        intermediate_target_refinement(final_triangulation, precenter_sphere,
                                       straightening_scale, target_scale,
                                       pole_limit_scale,certificate.pole,
                                       certificate);
    const std::vector<RefinementCell> cells =
        input_intermediate_refinement(intermediate_triangulation);
    const auto composition_started = std::chrono::steady_clock::now();

    std::vector<RefinementTriangle> output;
    struct WideRefinementCarrier {
        std::array<std::array<AtlasScalar,3>,3> source{};
        std::array<std::array<AtlasScalar,3>,3> gamma{};
        int source_power_of_two_exponent = 0;
        int gamma_power_of_two_exponent = 0;
        std::array<std::array<double,3>,3> source_high{};
        std::array<std::array<double,3>,3> source_low{};
        std::array<std::array<double,3>,3> source_radius{};
        std::array<std::array<double,3>,3> gamma_high{};
        std::array<std::array<double,3>,3> gamma_low{};
        std::array<std::array<double,3>,3> gamma_radius{};
        std::array<std::array<AtlasScalar,4>,3> target{};
        std::array<std::array<AtlasScalar,4>,3> exact_shadow{};
        std::array<Vec4,3> shadow_high{};
        std::array<Vec4,3> shadow_low{};
        std::array<Vec4,3> shadow_residual{};
        int shadow_power_of_two_exponent = 0;
    };
    std::vector<WideRefinementCarrier> wide_output;
    const auto atlas_hvec=[](HVec3 value) {
        return std::array<AtlasScalar,3>{
            AtlasScalar(value.x),AtlasScalar(value.y),AtlasScalar(value.z)};
    };
    const auto atlas_determinant=[](
        const std::array<AtlasScalar,3>& first,
        const std::array<AtlasScalar,3>& second,
        const std::array<AtlasScalar,3>& third) {
        return first[0]*(second[1]*third[2]-second[2]*third[1])-
               first[1]*(second[0]*third[2]-second[2]*third[0])+
               first[2]*(second[0]*third[1]-second[1]*third[0]);
    };
    const auto atlas_homogeneous_coordinates=[&](
        const std::array<std::array<AtlasScalar,3>,3>& basis,
        const std::array<AtlasScalar,3>& p) {
        const std::array<AtlasScalar,3>& b0=basis[0];
        const std::array<AtlasScalar,3>& b1=basis[1];
        const std::array<AtlasScalar,3>& b2=basis[2];
        const AtlasScalar denominator=atlas_determinant(b0,b1,b2);
        if (denominator==0)
            throw std::runtime_error(
                "binary512 common-refinement chart is singular");
        std::array<AtlasScalar,3> coefficient{
            atlas_determinant(p,b1,b2)/denominator,
            atlas_determinant(b0,p,b2)/denominator,
            atlas_determinant(b0,b1,p)/denominator};
        std::array<AtlasScalar,3> replay{};
        for (int basis_index=0;basis_index<3;++basis_index)
            for (int coordinate=0;coordinate<3;++coordinate)
                replay[coordinate]+=coefficient[basis_index]*
                    basis[basis_index][coordinate];
        AtlasScalar replay_error=0,point_scale=1;
        for (int coordinate=0;coordinate<3;++coordinate) {
            replay_error=std::max(
                replay_error,abs(replay[coordinate]-p[coordinate]));
            point_scale=std::max(point_scale,abs(p[coordinate]));
        }
        if (replay_error>ldexp(AtlasScalar(1),-400)*point_scale)
            throw std::runtime_error(
                "binary512 common-refinement coordinate replay failed");
        return coefficient;
    };
    std::vector<double> coverage(input.faces.size(), 0.0);
    certificate.minimum_common_refinement_source_area =
        std::numeric_limits<double>::infinity();
    certificate.minimum_common_refinement_target_area =
        std::numeric_limits<double>::infinity();
    std::vector<std::vector<const IntermediateTargetCell*>> target_by_face(
        intermediate_triangulation.faces.size());
    for (const auto& target_cell : target_cells) {
        if (target_cell.intermediate_face < 0 ||
            target_cell.intermediate_face >= static_cast<int>(target_by_face.size()))
            throw std::runtime_error("common-refinement intermediate face is out of range");
        target_by_face[target_cell.intermediate_face].push_back(&target_cell);
    }
    for (const RefinementCell& cell : cells) {
        if (!cell.active) continue;
        const long double source_orientation = determinant(
            hvec(cell.source[0]), hvec(cell.source[1]), hvec(cell.source[2]));
        const long double intermediate_orientation = determinant(
            hvec(cell.current[0]), hvec(cell.current[1]), hvec(cell.current[2]));
        if (source_orientation * intermediate_orientation <= 0.0L)
            throw std::runtime_error(
                "input-to-intermediate replay produced a non-positive projective cell");
        for (const IntermediateTargetCell* target_cell : target_by_face[cell.current_face]) {
            std::array<HVec3, 3> target_basis{};
            for (int corner = 0; corner < 3; ++corner)
                target_basis[corner] = hvec(target_cell->intermediate[corner]);
            const std::array<std::array<AtlasScalar,3>,3> target_basis_atlas{
                atlas_hvec(target_basis[0]),atlas_hvec(target_basis[1]),
                atlas_hvec(target_basis[2])};
            const long double target_basis_determinant=determinant(
                target_basis[0],target_basis[1],target_basis[2]);
            if (std::abs(target_basis_determinant)<=1e-30L)
                throw std::runtime_error(
                    "collapsed intermediate-target refinement cell (determinant "+
                    std::to_string(
                        static_cast<double>(target_basis_determinant))+")");
            std::vector<BarycentricClipVertex> polygon;
            for (int corner=0;corner<3;++corner) {
                BarycentricClipVertex vertex;
                vertex.point=hvec(cell.current[corner]);
                vertex.source=cell.source[corner];
                vertex.point_atlas=atlas_hvec(vertex.point);
                for (int coordinate=0;coordinate<3;++coordinate)
                    vertex.source_atlas[coordinate]=
                        AtlasScalar(vertex.source[coordinate]);
                vertex.target=atlas_homogeneous_coordinates(
                    target_basis_atlas,vertex.point_atlas);
                polygon.push_back(std::move(vertex));
            }
            for (int coordinate=0;
                 coordinate<3 && polygon.size()>=3;++coordinate)
                polygon=clip_barycentric_polygon(polygon,coordinate);
            for (std::size_t item = 1; item + 1 < polygon.size(); ++item) {
                const std::array<BarycentricClipVertex, 3> composed = {
                    polygon[0], polygon[item], polygon[item + 1]};
                RefinementTriangle triangle;
                triangle.input_face = cell.input_face;
                triangle.final_face = target_cell->final_face;
                WideRefinementCarrier wide_triangle;
                std::array<HomogeneousBarycentric, 3> triangle_source{};
                std::array<HomogeneousBarycentric, 3> triangle_final{};
                for (int corner = 0; corner < 3; ++corner) {
                    for (int coordinate = 0; coordinate < 3; ++coordinate) {
                        wide_triangle.source[corner][coordinate]=
                            composed[corner].source_atlas[coordinate];
                        if (wide_triangle.source[corner][coordinate]<0)
                            throw std::runtime_error(
                                "binary512 common-refinement source "
                                "coordinate is negative");
                        triangle_source[corner][coordinate]=
                            wide_triangle.source[corner][coordinate]
                                .template convert_to<long double>();
                        triangle.source_homogeneous[corner][coordinate] =
                            wide_triangle.source[corner][coordinate]
                                .template convert_to<double>();
                    }
                    const std::array<AtlasScalar,3> coefficient_atlas=
                        composed[corner].target;
                    HomogeneousBarycentric coefficient{};
                    for (int coordinate=0;coordinate<3;++coordinate)
                        coefficient[coordinate]=
                            coefficient_atlas[coordinate]
                                .convert_to<long double>();
                    for (const AtlasScalar& value:coefficient_atlas)
                        if (value<0)
                            throw std::runtime_error(
                                "binary512 common-refinement coordinate "
                                "left its target cell: "+atlas_decimal(value));
                    const long double minimum_coefficient = *std::min_element(
                        coefficient.begin(), coefficient.end());
                    if (minimum_coefficient < -1e-9L)
                        throw std::runtime_error(
                            "common-refinement composition left an intermediate cell: " +
                            std::to_string(static_cast<double>(minimum_coefficient)));
                    Vec4 target{};
                    for (int basis = 0; basis < 3; ++basis) {
                        const double weight = static_cast<double>(coefficient[basis]);
                        for (int coordinate = 0; coordinate < 3; ++coordinate)
                            triangle_final[corner][coordinate] +=
                                coefficient[basis] *
                                target_cell->final[basis][coordinate];
                        target.x += weight * target_cell->target[basis].x;
                        target.y += weight * target_cell->target[basis].y;
                        target.z += weight * target_cell->target[basis].z;
                        target.w += weight * target_cell->target[basis].w;
                        for (int final_corner=0;final_corner<3;++final_corner)
                            wide_triangle.gamma[corner][final_corner]+=
                                coefficient_atlas[basis]*
                                target_cell->gamma[basis][final_corner];
                    }
                    for (const AtlasScalar& gamma:
                         wide_triangle.gamma[corner])
                        if (gamma<0)
                            throw std::runtime_error(
                                "binary512 common-refinement composition "
                                "produced a negative base-Penner coefficient");
                    if (!(std::abs(target.w) > 1e-18) ||
                        !std::isfinite(target.x + target.y + target.z + target.w))
                        throw std::runtime_error("invalid composed projective denominator");
                    if (target.w < 0.0) {
                        target.x = -target.x; target.y = -target.y;
                        target.z = -target.z; target.w = -target.w;
                    }
                    triangle.target_homogeneous[corner] = target;
                }
                const auto normalized_source = [&](int corner) {
                    const long double total = triangle_source[corner][0] +
                                              triangle_source[corner][1] +
                                              triangle_source[corner][2];
            if (!(std::abs(total) > 1e-18L))
                throw std::runtime_error("zero source homogeneous denominator");
            return std::array<double, 3>{
                        static_cast<double>(triangle_source[corner][0] / total),
                        static_cast<double>(triangle_source[corner][1] / total),
                        static_cast<double>(triangle_source[corner][2] / total)};
                };
                const auto s0 = normalized_source(0), s1 = normalized_source(1),
                           s2 = normalized_source(2);
                double source_area =
                    (s1[1] - s0[1]) * (s2[2] - s0[2]) -
                    (s1[2] - s0[2]) * (s2[1] - s0[1]);
                const auto normalized_final = [&](int corner) {
                    const auto value = normalized_barycentric(triangle_final[corner]);
                    return std::array<double, 3>{static_cast<double>(value[0]),
                                                 static_cast<double>(value[1]),
                                                 static_cast<double>(value[2])};
                };
                const auto f0 = normalized_final(0), f1 = normalized_final(1),
                           f2 = normalized_final(2);
                const double final_area =
                    (f1[1] - f0[1]) * (f2[2] - f0[2]) -
                    (f1[2] - f0[2]) * (f2[1] - f0[1]);
                if (source_area * final_area <= 0.0) {
                    std::ostringstream message;
                    message << std::setprecision(18)
                            << "composed common-refinement cell is not orientation preserving"
                            << "; input_face " << cell.input_face
                            << "; current_face " << cell.current_face
                            << "; intermediate_face "
                            << target_cell->intermediate_face
                            << "; final_face " << target_cell->final_face
                            << "; source_area " << source_area
                            << "; final_area " << final_area
                            << "; source_orientation "
                            << static_cast<double>(source_orientation)
                            << "; intermediate_orientation "
                            << static_cast<double>(intermediate_orientation);
                    const auto append_triplet = [&](const char* label,
                                                    const auto& triplet) {
                        message << "; " << label;
                        for (int row = 0; row < 3; ++row) {
                            message << (row == 0 ? " [" : " ") << '[';
                            for (int coordinate = 0; coordinate < 3; ++coordinate)
                                message << (coordinate == 0 ? "" : ",")
                                        << static_cast<double>(
                                               triplet[row][coordinate]);
                            message << ']';
                        }
                        message << ']';
                    };
                    append_triplet("cell_source", cell.source);
                    append_triplet("cell_current", cell.current);
                    append_triplet("target_intermediate",
                                   target_cell->intermediate);
                    append_triplet("target_final", target_cell->final);
                    append_triplet("composed_source", triangle_source);
                    append_triplet("composed_final", triangle_final);
                    message << "; composed_intermediate";
                    for (int row = 0; row < 3; ++row)
                        message << (row == 0 ? " [[" : " [")
                                << static_cast<double>(composed[row].point.x) << ','
                                << static_cast<double>(composed[row].point.y) << ','
                                << static_cast<double>(composed[row].point.z) << ']';
                    message << ']';
                    throw std::runtime_error(message.str());
                }
                const double final_denominator =
                    std::hypot(f1[1] - f0[1], f1[2] - f0[2]) *
                    std::hypot(f2[1] - f0[1], f2[2] - f0[2]);
                if (!(final_denominator > 0.0))
                    throw std::runtime_error("collapsed final common-refinement cell");
                certificate.minimum_common_refinement_target_area = std::min(
                    certificate.minimum_common_refinement_target_area,
                    std::abs(final_area) / final_denominator);
                // Input face orientation may use the other affine chart
                // orientation.  The refinement must consistently cover its
                // unit barycentric simplex, whose unsigned area is one here.
                    if (source_area < 0.0) {
                    std::swap(triangle.source_homogeneous[1],
                              triangle.source_homogeneous[2]);
                    std::swap(triangle.target_homogeneous[1],
                              triangle.target_homogeneous[2]);
                    std::swap(wide_triangle.gamma[1],wide_triangle.gamma[2]);
                    std::swap(wide_triangle.source[1],wide_triangle.source[2]);
                    source_area = -source_area;
                }
                coverage[cell.input_face] += source_area;
                certificate.minimum_common_refinement_source_area = std::min(
                    certificate.minimum_common_refinement_source_area, source_area);
                const double source_denominator =
                    std::hypot(s1[1] - s0[1], s1[2] - s0[2]) *
                    std::hypot(s2[1] - s0[1], s2[2] - s0[2]);
                const double normalized_source_area = source_denominator > 0.0
                                                          ? source_area / source_denominator
                                                          : 0.0;
                if (normalized_source_area <= 1e-14)
                    ++certificate.collapsed_common_refinement_triangles;
                output.push_back(std::move(triangle));
                wide_output.push_back(std::move(wide_triangle));
            }
        }
    }
    for (double area : coverage)
        certificate.maximum_common_refinement_coverage_error = std::max(
            certificate.maximum_common_refinement_coverage_error, std::abs(area - 1.0));
    if (std::getenv("REYA_RIVIN_TRACE"))
        std::cerr << "common-refinement composition target-cells="
                  << target_cells.size() << " input-cells=" << cells.size()
                  << " output-cells=" << output.size() << " seconds="
                  << std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - composition_started)
                         .count()
                  << '\n';
    if (wide_output.size()!=output.size())
        throw std::runtime_error(
            "binary512 common-refinement carrier lost cell alignment");

    // Build the universal carrier from base-Penner Gamma and the deterministic
    // mean-gauged vertex rays.  The legacy Vec4 path remains public in Patch A;
    // it is replayed below only as a parity oracle on cast-safe maps.
    double maximum_legacy_carrier_parity_error=0.0;
    double maximum_shadow_atlas_residual=0.0;
    double maximum_source_roundtrip_error=0.0;
    double maximum_source_cast_residual=0.0;
    double maximum_gamma_roundtrip_error=0.0;
    double maximum_shadow_roundtrip_error=0.0;
    double maximum_shadow_twofold_error_bound=0.0;
    double minimum_shadow_w=std::numeric_limits<double>::infinity();
    AtlasScalar minimum_positive_gamma=
        std::numeric_limits<AtlasScalar>::infinity();
    AtlasScalar minimum_source_sigma=
        std::numeric_limits<AtlasScalar>::infinity();
    AtlasScalar minimum_universal_carrier_support=
        std::numeric_limits<AtlasScalar>::infinity();
    const auto vec4_array=[](Vec4 value) {
        return std::array<double,4>{value.x,value.y,value.z,value.w};
    };
    const auto make_vec4=[](const std::array<double,4>& value) {
        return Vec4{value[0],value[1],value[2],value[3]};
    };
    const auto split_expansion=[](
        const AtlasScalar& exact,double& high,double& low,double& radius) {
        high=exact.convert_to<double>();
        low=(exact-AtlasScalar(high)).convert_to<double>();
        const AtlasScalar omitted=abs(
            exact-AtlasScalar(high)-AtlasScalar(low));
        radius=omitted.convert_to<double>();
        if (omitted>0)
            radius=std::nextafter(
                radius,std::numeric_limits<double>::infinity());
        return std::max(
            AtlasScalar(0),omitted-AtlasScalar(radius));
    };
    const auto expansion_value=[](double high,double low,double radius) {
        return RadiusDouble{
            high+low,
            radius+binary64_unit*(std::abs(high)+std::abs(low))};
    };
    const auto determinant_expansion=[&](
        const std::array<std::array<double,3>,3>& high,
        const std::array<std::array<double,3>,3>& low,
        const std::array<std::array<double,3>,3>& radius) {
        std::array<std::array<RadiusDouble,3>,3> value{};
        for (int row=0;row<3;++row)
            for (int coordinate=0;coordinate<3;++coordinate)
                value[row][coordinate]=expansion_value(
                    high[row][coordinate],low[row][coordinate],
                    radius[row][coordinate]);
        RadiusDouble result=bounded_add(
            bounded_subtract(
                bounded_multiply(value[0][0],bounded_subtract(
                    bounded_multiply(value[1][1],value[2][2]),
                    bounded_multiply(value[1][2],value[2][1]))),
                bounded_multiply(value[0][1],bounded_subtract(
                    bounded_multiply(value[1][0],value[2][2]),
                    bounded_multiply(value[1][2],value[2][0])))),
            bounded_multiply(value[0][2],bounded_subtract(
                bounded_multiply(value[1][0],value[2][1]),
                bounded_multiply(value[1][1],value[2][0]))));
        result.radius=certified_nonnegative_radius(result.radius,256);
        return result;
    };
    for (std::size_t index=0;index<output.size();++index) {
        RefinementTriangle& triangle=output[index];
        WideRefinementCarrier& wide=wide_output[index];
        const auto face=final_triangulation.face_vertices(triangle.final_face);
        std::array<AtlasScalar,3> source_sigma{};
        AtlasScalar maximum_source=0;
        for (const auto& corner:wide.source)
            for (const AtlasScalar& value:corner)
                maximum_source=std::max(maximum_source,value);
        if (!(maximum_source>0))
            throw std::runtime_error(
                "binary512 common-refinement source gauge vanished");
        const AtlasScalar log_two=log(AtlasScalar(2));
        wide.source_power_of_two_exponent=
            (floor(log(maximum_source)/log_two).convert_to<int>())+1;
        const AtlasScalar source_scale=ldexp(
            AtlasScalar(1),-wide.source_power_of_two_exponent);
        for (int corner=0;corner<3;++corner) {
            RadiusDouble serialized_sigma=exact_double(0.0);
            for (int coordinate=0;coordinate<3;++coordinate) {
                const AtlasScalar exact_source=
                    wide.source[corner][coordinate];
                if (exact_source<0)
                    throw std::runtime_error(
                        "binary512 common-refinement source coordinate "
                        "is negative");
                source_sigma[corner]+=exact_source;
                maximum_source_cast_residual=std::max(
                    maximum_source_cast_residual,
                    abs(AtlasScalar(
                            triangle.source_homogeneous[corner][coordinate])-
                        exact_source).convert_to<double>());
                const AtlasScalar scaled_source=source_scale*exact_source;
                const AtlasScalar excess=split_expansion(
                    scaled_source,
                    wide.source_high[corner][coordinate],
                    wide.source_low[corner][coordinate],
                    wide.source_radius[corner][coordinate]);
                maximum_source_roundtrip_error=std::max(
                    maximum_source_roundtrip_error,
                    excess.convert_to<double>());
                const RadiusDouble serialized=expansion_value(
                    wide.source_high[corner][coordinate],
                    wide.source_low[corner][coordinate],
                    wide.source_radius[corner][coordinate]);
                if (serialized.value-serialized.radius<0.0)
                    throw std::runtime_error(
                        "version-8 source expansion lost nonnegativity");
                serialized_sigma=bounded_add(serialized_sigma,serialized);
            }
            if (!(source_sigma[corner]>0))
                throw std::runtime_error(
                    "binary512 common-refinement source gauge is not positive");
            minimum_source_sigma=std::min(
                minimum_source_sigma,source_sigma[corner]);
            serialized_sigma.radius=certified_nonnegative_radius(
                serialized_sigma.radius,32);
            if (!(serialized_sigma.value>serialized_sigma.radius))
                throw std::runtime_error(
                    "version-8 source expansion lost positive sigma");
        }
        AtlasScalar maximum_gamma=0;
        for (const auto& corner:wide.gamma)
            for (const AtlasScalar& gamma:corner) {
                maximum_gamma=std::max(maximum_gamma,gamma);
            }
        if (!(maximum_gamma>0))
            throw std::runtime_error(
                "binary512 common-refinement Gamma gauge vanished");
        const int gamma_exponent=(floor(log(maximum_gamma)/log_two)
                                      .convert_to<int>())+1;
        const AtlasScalar gamma_scale=ldexp(
            AtlasScalar(1),-gamma_exponent);
        wide.gamma_power_of_two_exponent=gamma_exponent;
        for (int corner=0;corner<3;++corner) {
            RadiusDouble serialized_sum=exact_double(0.0);
            for (int basis=0;basis<3;++basis) {
                wide.gamma[corner][basis]*=gamma_scale;
                if (wide.gamma[corner][basis]>0)
                    minimum_positive_gamma=std::min(
                        minimum_positive_gamma,wide.gamma[corner][basis]);
                const AtlasScalar excess=split_expansion(
                    wide.gamma[corner][basis],
                    wide.gamma_high[corner][basis],
                    wide.gamma_low[corner][basis],
                    wide.gamma_radius[corner][basis]);
                maximum_gamma_roundtrip_error=std::max(
                    maximum_gamma_roundtrip_error,
                    excess.convert_to<double>());
                const RadiusDouble serialized=expansion_value(
                    wide.gamma_high[corner][basis],
                    wide.gamma_low[corner][basis],
                    wide.gamma_radius[corner][basis]);
                if (serialized.value-serialized.radius<0.0)
                    throw std::runtime_error(
                        "version-8 Gamma expansion lost nonnegativity");
                serialized_sum=bounded_add(serialized_sum,serialized);
            }
            serialized_sum.radius=certified_nonnegative_radius(
                serialized_sum.radius,32);
            if (!(serialized_sum.value>serialized_sum.radius))
                throw std::runtime_error(
                    "version-8 Gamma expansion lost its positive sum");
        }
        const RadiusDouble source_determinant=determinant_expansion(
            wide.source_high,wide.source_low,wide.source_radius);
        const RadiusDouble gamma_determinant=determinant_expansion(
            wide.gamma_high,wide.gamma_low,wide.gamma_radius);
        if (!(std::abs(source_determinant.value)>source_determinant.radius) ||
            !(std::abs(gamma_determinant.value)>gamma_determinant.radius) ||
            !(source_determinant.value*gamma_determinant.value>0.0))
            throw std::runtime_error(
                "version-8 source/Gamma expansions lost certified orientation");
        AtlasScalar universal_scale_origin=
            std::numeric_limits<AtlasScalar>::infinity();
        double legacy_scale_origin=std::numeric_limits<double>::infinity();
        for (int vertex:face) {
            universal_scale_origin=std::min(
                universal_scale_origin,universal_gauge.scale[vertex]);
                legacy_scale_origin=std::min(
                legacy_scale_origin,target_scale[vertex]);
        }
        std::array<std::array<AtlasScalar,4>,3> legacy_replay{};
        for (int corner=0;corner<3;++corner) {
            for (int basis=0;basis<3;++basis) {
                const int vertex=face[basis];
                const AtlasScalar gamma=wide.gamma[corner][basis];
                const AtlasScalar universal_weight=gamma*exp(-(
                    universal_gauge.scale[vertex]-universal_scale_origin));
                wide.target[corner][0]+=
                    universal_weight*universal_gauge.ray[vertex].x;
                wide.target[corner][1]+=
                    universal_weight*universal_gauge.ray[vertex].y;
                wide.target[corner][2]+=
                    universal_weight*universal_gauge.ray[vertex].z;
                wide.target[corner][3]+=universal_weight;

                const AtlasScalar legacy_weight=gamma*exp(-(
                    AtlasScalar(target_scale[vertex])-
                    AtlasScalar(legacy_scale_origin)));
                legacy_replay[corner][0]+=
                    legacy_weight*AtlasScalar(precenter_sphere[vertex].x);
                legacy_replay[corner][1]+=
                    legacy_weight*AtlasScalar(precenter_sphere[vertex].y);
                legacy_replay[corner][2]+=
                    legacy_weight*AtlasScalar(precenter_sphere[vertex].z);
                legacy_replay[corner][3]+=legacy_weight;
            }
            if (!(wide.target[corner][3]>0))
                throw std::runtime_error(
                    "binary512 common-refinement target left the positive cone");
            const AtlasScalar spatial_norm=sqrt(
                wide.target[corner][0]*wide.target[corner][0]+
                wide.target[corner][1]*wide.target[corner][1]+
                wide.target[corner][2]*wide.target[corner][2]);
            if (!(spatial_norm>0))
                throw std::runtime_error(
                    "binary512 common-refinement target hit the radial origin");
        }

        AtlasScalar legacy_wide_sum=0;
        double legacy_public_sum=0;
        double legacy_public_scale=0;
        for (int corner=0;corner<3;++corner) {
            legacy_wide_sum+=legacy_replay[corner][3];
            const auto old=vec4_array(triangle.target_homogeneous[corner]);
            legacy_public_sum+=old[3];
            for (double value:old)
                legacy_public_scale=std::max(
                    legacy_public_scale,std::abs(value));
        }
        if (!(legacy_wide_sum>0) || !(legacy_public_sum>0) ||
            !(legacy_public_scale>0))
            throw std::runtime_error(
                "common-refinement legacy carrier parity gauge vanished");
        const AtlasScalar legacy_alignment=
            AtlasScalar(legacy_public_sum)/legacy_wide_sum;
        for (int corner=0;corner<3;++corner) {
            const auto old=vec4_array(triangle.target_homogeneous[corner]);
            for (int coordinate=0;coordinate<4;++coordinate) {
                const AtlasScalar difference=abs(
                    AtlasScalar(old[coordinate])-
                    legacy_alignment*legacy_replay[corner][coordinate]);
                maximum_legacy_carrier_parity_error=std::max(
                    maximum_legacy_carrier_parity_error,
                    (difference/AtlasScalar(legacy_public_scale))
                        .convert_to<double>());
            }
        }

        const AtlasVec3 owner0=universal_gauge.ray[face[0]];
        const AtlasVec3 owner1=universal_gauge.ray[face[1]];
        const AtlasVec3 owner2=universal_gauge.ray[face[2]];
        AtlasVec3 owner_normal=atlas_cross(owner1-owner0,owner2-owner0);
        const AtlasScalar owner_length=atlas_norm(owner_normal);
        if (!(owner_length>0))
            throw std::runtime_error(
                "binary512 common-refinement owner face collapsed");
        owner_normal=AtlasScalar(1)/owner_length*owner_normal;
        if (atlas_dot(owner_normal,owner0)<0)
            owner_normal=AtlasScalar(-1)*owner_normal;
        const AtlasScalar owner_orientation=
            atlas_dot(owner0,atlas_cross(owner1,owner2));
        std::array<AtlasVec3,3> target_spatial{};
        for (int corner=0;corner<3;++corner) {
            target_spatial[corner]={wide.target[corner][0],
                                    wide.target[corner][1],
                                    wide.target[corner][2]};
            const AtlasScalar target_norm=atlas_norm(target_spatial[corner]);
            const AtlasScalar support=
                atlas_dot(owner_normal,target_spatial[corner])/target_norm;
            minimum_universal_carrier_support=std::min(
                minimum_universal_carrier_support,support);
            if (!(support>0))
                throw std::runtime_error(
                    "binary512 common-refinement target left its owner cone");
        }
        const AtlasScalar target_orientation=atlas_dot(
            target_spatial[0],atlas_cross(
                target_spatial[1],target_spatial[2]));
        if (!(owner_orientation*target_orientation>0))
            throw std::runtime_error(
                "binary512 common-refinement target reversed orientation");

        // Pair the target with the source column gauge used by density:
        // P_j=T_j/sigma_j.  The one cell-wide dyadic scale below is shared
        // by every corner and component; no corner is normalized on its own.
        std::array<std::array<AtlasScalar,4>,3> paired_target{};
        AtlasScalar maximum_component=0;
        for (int corner=0;corner<3;++corner) {
            for (int coordinate=0;coordinate<4;++coordinate) {
                paired_target[corner][coordinate]=
                    wide.target[corner][coordinate]/source_sigma[corner];
                maximum_component=std::max(
                    maximum_component,
                    abs(paired_target[corner][coordinate]));
            }
        }
        if (!(maximum_component>0))
            throw std::runtime_error(
                "binary512 common-refinement shadow gauge vanished");
        const int exponent=(floor(log(maximum_component)/log_two)
                                .convert_to<int>())+1;
        wide.shadow_power_of_two_exponent=exponent;
        triangle.target_shadow_power_of_two_exponent=exponent;
        const AtlasScalar shadow_scale=ldexp(AtlasScalar(1),-exponent);
        double cell_residual_bound=0.0;
        double cell_maximum_component=0.0;
        for (int corner=0;corner<3;++corner) {
            std::array<double,4> high{},low{},residual{};
            for (int coordinate=0;coordinate<4;++coordinate) {
                const AtlasScalar scaled=
                    shadow_scale*paired_target[corner][coordinate];
                wide.exact_shadow[corner][coordinate]=scaled;
                high[coordinate]=scaled.convert_to<double>();
                low[coordinate]=(
                    scaled-AtlasScalar(high[coordinate])).convert_to<double>();
                const AtlasScalar exact_residual=abs(
                    scaled-AtlasScalar(high[coordinate])-
                    AtlasScalar(low[coordinate]));
                double bound=exact_residual.convert_to<double>();
                if (exact_residual>0)
                    bound=std::nextafter(
                        bound,std::numeric_limits<double>::infinity());
                residual[coordinate]=bound;
                cell_residual_bound=std::max(cell_residual_bound,bound);
                cell_maximum_component=std::max(
                    cell_maximum_component,
                    std::abs(high[coordinate])+std::abs(low[coordinate]));
                maximum_shadow_atlas_residual=std::max(
                    maximum_shadow_atlas_residual,bound);
                const AtlasScalar reconstructed=
                    AtlasScalar(high[coordinate])+AtlasScalar(low[coordinate]);
                const AtlasScalar excess=std::max(
                    AtlasScalar(0),abs(scaled-reconstructed)-AtlasScalar(bound));
                maximum_shadow_roundtrip_error=std::max(
                    maximum_shadow_roundtrip_error,
                    excess.convert_to<double>());
            }
            wide.shadow_high[corner]=make_vec4(high);
            wide.shadow_low[corner]=make_vec4(low);
            wide.shadow_residual[corner]=make_vec4(residual);
            triangle.target_shadow_high[corner]=make_vec4(high);
            triangle.target_shadow_correction[corner]=make_vec4(low);
            triangle.target_shadow_residual[corner]=make_vec4(residual);
            minimum_shadow_w=std::min(
                minimum_shadow_w,high[3]+low[3]-residual[3]);
        }
        // A conservative componentwise bound for three positive barycentric
        // products and their Twofold sum.  The exact Atlas remainder is kept
        // separately above; this bound is metadata for Patch B2's adaptive
        // evaluator and does not yet alter density control flow.
        const double twofold_unit=std::ldexp(1.0,-106);
        const double cell_twofold_bound=std::nextafter(
            cell_residual_bound+1024.0*twofold_unit*
                std::max(1.0,cell_maximum_component),
            std::numeric_limits<double>::infinity());
        triangle.target_shadow_twofold_error_bound=cell_twofold_bound;
        maximum_shadow_twofold_error_bound=std::max(
            maximum_shadow_twofold_error_bound,cell_twofold_bound);
    }

    // One cold structure-of-arrays payload.  Only O(V) global projective data
    // retains full fixed-width Atlas records.  The exact scaled paired target
    // adds twelve Atlas records per cell.  Each cell also contributes two
    // dyadic gauge exponents and high/low/radius binary64 expansions for its
    // source and Gamma matrices.
    carrier_sidecar=UniversalCarrierSidecar{};
    carrier_sidecar.vertex_count=universal_gauge.ray.size();
    carrier_sidecar.cell_count=wide_output.size();
    carrier_sidecar.ray_value_count=3*carrier_sidecar.vertex_count;
    carrier_sidecar.scale_value_count=carrier_sidecar.vertex_count;
    carrier_sidecar.center_value_count=3;
    carrier_sidecar.target_value_count=12*carrier_sidecar.cell_count;
    carrier_sidecar.source_value_count=9*carrier_sidecar.cell_count;
    carrier_sidecar.gamma_value_count=9*carrier_sidecar.cell_count;
    carrier_sidecar.source_exponent_count=carrier_sidecar.cell_count;
    carrier_sidecar.gamma_exponent_count=carrier_sidecar.cell_count;
    carrier_sidecar.global_value_count=
        carrier_sidecar.ray_value_count+
        carrier_sidecar.scale_value_count+
        carrier_sidecar.center_value_count;
    carrier_sidecar.value_count=
        carrier_sidecar.global_value_count+
        carrier_sidecar.target_value_count+
        carrier_sidecar.source_value_count+
        carrier_sidecar.gamma_value_count;
    std::vector<std::uint8_t> carrier_bytes;
    carrier_bytes.reserve(
        4*(carrier_sidecar.source_exponent_count+
           carrier_sidecar.gamma_exponent_count)+
        static_cast<std::size_t>(carrier_sidecar.scalar_record_bytes)*
            (carrier_sidecar.global_value_count+
             carrier_sidecar.target_value_count)+
        static_cast<std::size_t>(carrier_sidecar.expansion_record_bytes)*
            (carrier_sidecar.source_value_count+
             carrier_sidecar.gamma_value_count));
    for (const WideRefinementCarrier& wide:wide_output)
        append_big_endian_int32(
            carrier_bytes,
            static_cast<std::int32_t>(wide.source_power_of_two_exponent));
    for (const WideRefinementCarrier& wide:wide_output)
        append_big_endian_int32(
            carrier_bytes,
            static_cast<std::int32_t>(wide.gamma_power_of_two_exponent));
    AtlasScalar maximum_blob_remainder=0;
    AtlasScalar maximum_blob_roundtrip_error=0;
    AtlasScalar maximum_ray_roundtrip_error=0;
    AtlasScalar maximum_scale_roundtrip_error=0;
    const auto append_scalar=[&](const AtlasScalar& value,
                                 AtlasScalar& group_error) {
        const AtlasBinaryRecord encoded=encode_atlas_binary512(value);
        carrier_bytes.insert(carrier_bytes.end(),encoded.byte.begin(),
                             encoded.byte.end());
        const AtlasScalar error=abs(encoded.replay-value);
        group_error=std::max(group_error,error);
        maximum_blob_roundtrip_error=std::max(
            maximum_blob_roundtrip_error,error);
        maximum_blob_remainder=std::max(
            maximum_blob_remainder,encoded.remainder);
    };
    for (int axis=0;axis<3;++axis)
        for (const AtlasVec3& ray:universal_gauge.ray) {
            const std::array<AtlasScalar,3> coordinate{ray.x,ray.y,ray.z};
            append_scalar(coordinate[axis],maximum_ray_roundtrip_error);
        }
    for (const AtlasScalar& scale:universal_gauge.scale)
        append_scalar(scale,maximum_scale_roundtrip_error);
    const std::array<AtlasScalar,3> mean_center{
        universal_gauge.center.x,universal_gauge.center.y,
        universal_gauge.center.z};
    for (const AtlasScalar& coordinate:mean_center)
        append_scalar(coordinate,maximum_blob_roundtrip_error);
    for (int coordinate=0;coordinate<4;++coordinate)
        for (int corner=0;corner<3;++corner)
            for (const WideRefinementCarrier& wide:wide_output)
                append_scalar(wide.exact_shadow[corner][coordinate],
                              maximum_blob_roundtrip_error);
    for (int limb=0;limb<3;++limb)
        for (int coordinate=0;coordinate<3;++coordinate)
            for (int corner=0;corner<3;++corner)
                for (const WideRefinementCarrier& wide:wide_output) {
                    const double value=limb==0
                        ? wide.source_high[corner][coordinate]
                        : limb==1
                            ? wide.source_low[corner][coordinate]
                            : wide.source_radius[corner][coordinate];
                    append_big_endian_double(carrier_bytes,value);
                }
    for (int limb=0;limb<3;++limb)
        for (int basis=0;basis<3;++basis)
            for (int corner=0;corner<3;++corner)
                for (const WideRefinementCarrier& wide:wide_output) {
                    const double value=limb==0
                        ? wide.gamma_high[corner][basis]
                        : limb==1
                            ? wide.gamma_low[corner][basis]
                            : wide.gamma_radius[corner][basis];
                    append_big_endian_double(carrier_bytes,value);
                }
    const std::size_t expected_bytes=
        4*(carrier_sidecar.source_exponent_count+
           carrier_sidecar.gamma_exponent_count)+
        static_cast<std::size_t>(carrier_sidecar.scalar_record_bytes)*
            (carrier_sidecar.global_value_count+
             carrier_sidecar.target_value_count)+
        static_cast<std::size_t>(carrier_sidecar.expansion_record_bytes)*
            (carrier_sidecar.source_value_count+
             carrier_sidecar.gamma_value_count);
    if (carrier_bytes.size()!=expected_bytes)
        throw std::runtime_error(
            "version-8 carrier blob has an inconsistent fixed-width layout");
    carrier_sidecar.decoded_byte_count=carrier_bytes.size();
    carrier_sidecar.payload_hash=fnv1a64_hex(carrier_bytes);
    carrier_sidecar.payload_base64=base64_encode(carrier_bytes);
    carrier_sidecar.maximum_encoding_remainder=
        maximum_blob_remainder.convert_to<double>();
    carrier_sidecar.maximum_roundtrip_error=std::max({
        maximum_blob_roundtrip_error.convert_to<double>(),
        maximum_source_roundtrip_error,maximum_gamma_roundtrip_error});
    certificate.maximum_universal_projective_ray_roundtrip_error=
        maximum_ray_roundtrip_error.convert_to<double>();
    certificate.maximum_universal_projective_scale_roundtrip_error=
        maximum_scale_roundtrip_error.convert_to<double>();
    certificate.universal_carrier_blob_encoding_version=
        carrier_sidecar.encoding_version;
    certificate.universal_carrier_blob_precision_bits=
        carrier_sidecar.precision_bits;
    certificate.universal_carrier_blob_value_count=
        carrier_sidecar.value_count;
    certificate.universal_carrier_blob_byte_count=
        carrier_sidecar.decoded_byte_count;
    certificate.universal_carrier_blob_hash=carrier_sidecar.payload_hash;
    certificate.maximum_universal_carrier_blob_remainder=
        carrier_sidecar.maximum_encoding_remainder;
    certificate.maximum_universal_carrier_blob_roundtrip_error=
        carrier_sidecar.maximum_roundtrip_error;
    certificate.universal_carrier_blob_certified=
        carrier_sidecar.encoding==
            "base64-atlas512-global-target-f64x2-radius-soa-be" &&
        carrier_sidecar.encoding_version==3 &&
        carrier_sidecar.precision_bits==512 &&
        carrier_sidecar.scalar_record_bytes==69 &&
        carrier_sidecar.expansion_record_bytes==24 &&
        carrier_sidecar.value_count>0 &&
        carrier_sidecar.decoded_byte_count==expected_bytes &&
        carrier_sidecar.payload_hash.size()==16 &&
        maximum_blob_remainder==0 && maximum_blob_roundtrip_error==0 &&
        maximum_source_roundtrip_error==0.0 &&
        maximum_gamma_roundtrip_error==0.0;
    certificate.universal_projective_carrier_certified=
        certificate.universal_projective_carrier_certified &&
        certificate.universal_carrier_blob_certified &&
        maximum_ray_roundtrip_error==0 &&
        maximum_scale_roundtrip_error==0;
    if (minimum_positive_gamma==
            std::numeric_limits<AtlasScalar>::infinity() ||
        minimum_source_sigma==
            std::numeric_limits<AtlasScalar>::infinity() ||
        !(minimum_positive_gamma>0) || !(minimum_source_sigma>0) ||
        !(minimum_shadow_w>0) ||
        !certificate.universal_projective_carrier_certified ||
        !certificate.universal_carrier_blob_certified ||
        !std::isfinite(minimum_shadow_w) ||
        !std::isfinite(maximum_source_roundtrip_error) ||
        !std::isfinite(maximum_source_cast_residual) ||
        !std::isfinite(maximum_gamma_roundtrip_error) ||
        !std::isfinite(maximum_shadow_atlas_residual) ||
        !std::isfinite(maximum_shadow_twofold_error_bound) ||
        !std::isfinite(maximum_shadow_roundtrip_error))
        throw std::runtime_error(
            "version-8 common-refinement carrier serialization failed");
    certificate.wide_common_refinement_cells=output.size();
    certificate.minimum_wide_common_refinement_source_sigma=
        minimum_source_sigma.convert_to<double>();
    certificate.maximum_wide_common_refinement_source_roundtrip_error=
        maximum_source_roundtrip_error;
    certificate.maximum_wide_common_refinement_source_cast_residual=
        maximum_source_cast_residual;
    certificate.minimum_wide_common_refinement_gamma=
        minimum_positive_gamma.convert_to<double>();
    certificate.maximum_wide_common_refinement_gamma_roundtrip_error=
        maximum_gamma_roundtrip_error;
    certificate.maximum_wide_common_refinement_shadow_residual=
        maximum_shadow_atlas_residual;
    certificate.maximum_wide_common_refinement_shadow_twofold_error_bound=
        maximum_shadow_twofold_error_bound;
    certificate.maximum_wide_common_refinement_shadow_roundtrip_error=
        maximum_shadow_roundtrip_error;
    certificate.minimum_wide_common_refinement_shadow_w=minimum_shadow_w;
    certificate.wide_common_refinement_roundtrip_certified=
        !output.empty() && minimum_source_sigma>0 &&
        maximum_source_roundtrip_error==0.0 &&
        maximum_gamma_roundtrip_error==0.0 &&
        maximum_shadow_roundtrip_error==0.0 &&
        maximum_shadow_atlas_residual<=maximum_shadow_twofold_error_bound &&
        minimum_shadow_w>0.0;
    if (!certificate.wide_common_refinement_roundtrip_certified)
        throw std::runtime_error(
            "version-8 common-refinement carrier roundtrip was not certified");
    // Eight stages of three-term positive homogeneous arithmetic in the v7
    // path have a first-order bound far below this value; 1e-11 also leaves a
    // full order of magnitude below the public 1e-10 map tolerance.  This is
    // a migration parity gate only, not the future carrier certificate.
    if (!(maximum_legacy_carrier_parity_error<=1e-11))
        throw std::runtime_error(
            "binary512 Gamma carrier disagrees with the v7 target path");
    if (std::getenv("REYA_RIVIN_TRACE"))
        std::cerr << "universal Gamma carrier cells=" << wide_output.size()
                  << " legacy-parity="
                  << maximum_legacy_carrier_parity_error
                  << " min-support="
                  << minimum_universal_carrier_support
                  << " shadow-residual="
                  << maximum_shadow_atlas_residual
                  << " shadow-twofold="
                  << maximum_shadow_twofold_error_bound
                  << " min-source-sigma=" << minimum_source_sigma
                  << " source-roundtrip="
                  << maximum_source_roundtrip_error
                  << " source-cast-residual="
                  << maximum_source_cast_residual
                  << " gamma-roundtrip="
                  << maximum_gamma_roundtrip_error
                  << " shadow-roundtrip="
                  << maximum_shadow_roundtrip_error
                  << " min-shadow-w=" << minimum_shadow_w << '\n';

    const auto target_carrier_started = std::chrono::steady_clock::now();
    certificate.minimum_common_refinement_target_ray_margin =
        std::numeric_limits<double>::infinity();
    certificate.minimum_common_refinement_target_ray_sine =
        std::numeric_limits<double>::infinity();
    certificate.minimum_common_refinement_target_centroid_norm =
        std::numeric_limits<double>::infinity();
    int target_carrier_trace_count = 0;
    for (const RefinementTriangle& triangle : output) {
        if (triangle.final_face < 0 ||
            triangle.final_face >= static_cast<int>(final_triangulation.faces.size()))
            throw std::runtime_error(
                "common-refinement target carrier has an invalid final face");
        const auto face_vertex =
            final_triangulation.face_vertices(triangle.final_face);
        const auto wide_vec3 = [](Vec3 value) {
            return AtlasVec3{AtlasScalar(value.x),AtlasScalar(value.y),
                             AtlasScalar(value.z)};
        };
        const AtlasVec3 face_a=wide_vec3(precenter_sphere[face_vertex[0]]);
        const AtlasVec3 face_b=wide_vec3(precenter_sphere[face_vertex[1]]);
        const AtlasVec3 face_c=wide_vec3(precenter_sphere[face_vertex[2]]);
        AtlasVec3 face_normal=atlas_cross(face_b-face_a,face_c-face_a);
        const AtlasScalar face_normal_length=atlas_norm(face_normal);
        if (!(face_normal_length>0))
            throw std::runtime_error(
                "common-refinement target carrier has a collapsed owner face");
        const AtlasScalar owner_orientation=
            atlas_dot(face_a,atlas_cross(face_b,face_c));
        if (owner_orientation==0)
            throw std::runtime_error(
                "common-refinement target carrier owner orientation vanished");
        face_normal=AtlasScalar(1)/face_normal_length*face_normal;
        if (atlas_dot(face_normal,face_a)<0)
            face_normal=AtlasScalar(-1)*face_normal;
        std::array<AtlasVec3,3> radial{};
        AtlasVec3 centroid_spatial{};
        AtlasScalar centroid_w=0;
        for (int corner = 0; corner < 3; ++corner) {
            const Vec4 value = triangle.target_homogeneous[corner];
            if (!(value.w > 0.0) ||
                !std::isfinite(value.x + value.y + value.z + value.w))
                throw std::runtime_error(
                    "common-refinement target carrier has a non-positive corner");
            const AtlasVec3 spatial{
                AtlasScalar(value.x),AtlasScalar(value.y),AtlasScalar(value.z)};
            const AtlasScalar spatial_norm=atlas_norm(spatial);
            if (!(spatial_norm>0))
                throw std::runtime_error(
                    "common-refinement target carrier hit the radial origin");
            radial[corner]=AtlasScalar(1)/spatial_norm*spatial;
            certificate.minimum_common_refinement_target_ray_margin = std::min(
                certificate.minimum_common_refinement_target_ray_margin,
                atlas_dot(face_normal,radial[corner]).convert_to<double>());
            centroid_spatial=centroid_spatial+spatial;
            centroid_w+=AtlasScalar(value.w);
        }
        const AtlasScalar centroid_norm=atlas_norm(centroid_spatial);
        if (!(centroid_w>0) || !(centroid_norm>0))
            throw std::runtime_error(
                "common-refinement target carrier centroid hit the radial origin");
        certificate.minimum_common_refinement_target_centroid_norm = std::min(
            certificate.minimum_common_refinement_target_centroid_norm,
            (centroid_norm/centroid_w).convert_to<double>());
        certificate.minimum_common_refinement_target_ray_margin = std::min(
            certificate.minimum_common_refinement_target_ray_margin,
            atlas_dot(face_normal,AtlasScalar(1)/centroid_norm*centroid_spatial)
                .convert_to<double>());
        for (int edge = 0; edge < 3; ++edge) {
            const AtlasScalar edge_length=
                atlas_norm(radial[(edge+1)%3]-radial[edge]);
            if (!(edge_length>0))
                ++certificate.duplicate_common_refinement_target_edges;
        }
        const AtlasVec3 first_edge=radial[1]-radial[0];
        const AtlasVec3 second_edge=radial[2]-radial[0];
        const AtlasScalar edge_product=
            atlas_norm(first_edge)*atlas_norm(second_edge);
        const AtlasScalar wide_sine=edge_product>0
            ? atlas_norm(atlas_cross(first_edge,second_edge))/edge_product
            : AtlasScalar(0);
        const double sine=wide_sine.convert_to<double>();
        certificate.minimum_common_refinement_target_ray_sine = std::min(
            certificate.minimum_common_refinement_target_ray_sine, sine);
        const bool collapsed=!(wide_sine>AtlasScalar("1e-14"));
        if (collapsed)
            ++certificate.collapsed_common_refinement_target_triangles;
        const AtlasScalar radial_determinant=
            atlas_dot(radial[0],atlas_cross(radial[1],radial[2]));
        const bool reversed=!(owner_orientation*radial_determinant>0);
        if (reversed)
            ++certificate.reversed_common_refinement_target_triangles;
        if (std::getenv("REYA_RIVIN_TRACE") && (collapsed || reversed) &&
            target_carrier_trace_count++ < 64) {
            const auto precise_determinant = [](const Vec4& a,const Vec4& b,
                                                const Vec4& c) {
                const AtlasScalar ax(a.x),ay(a.y),az(a.z);
                const AtlasScalar bx(b.x),by(b.y),bz(b.z);
                const AtlasScalar cx(c.x),cy(c.y),cz(c.z);
                return ax*(by*cz-bz*cy)-ay*(bx*cz-bz*cx)+
                       az*(bx*cy-by*cx);
            };
            std::cerr << std::setprecision(17)
                      << "common-refinement target carrier defect input="
                      << triangle.input_face << " final=" << triangle.final_face
                      << " sine=" << sine
                      << " owner-det=" << owner_orientation
                      << " radial-det=" << radial_determinant
                      << " serialized-wide-det="
                      << precise_determinant(
                             triangle.target_homogeneous[0],
                             triangle.target_homogeneous[1],
                             triangle.target_homogeneous[2])
                      << " H=";
            for (const Vec4& value : triangle.target_homogeneous)
                std::cerr << '[' << value.x << ',' << value.y << ','
                          << value.z << ',' << value.w << ']';
            std::cerr << '\n';
        }
    }
    certificate.common_refinement_target_carrier_certified =
        !output.empty() &&
        certificate.duplicate_common_refinement_target_edges == 0 &&
        certificate.collapsed_common_refinement_target_triangles == 0 &&
        certificate.reversed_common_refinement_target_triangles == 0 &&
        certificate.minimum_common_refinement_target_ray_margin > 1e-12 &&
        certificate.minimum_common_refinement_target_centroid_norm > 1e-12;
    if (std::getenv("REYA_RIVIN_TRACE"))
        std::cerr << "common-refinement target carrier cells=" << output.size()
                  << " seconds="
                  << std::chrono::duration<double>(
                         std::chrono::steady_clock::now() -
                         target_carrier_started)
                         .count()
                  << '\n';
    certificate.common_refinement_triangles = output.size();
    certificate.common_refinement_available =
        !output.empty() && certificate.reversed_common_refinement_triangles == 0 &&
        certificate.collapsed_common_refinement_triangles == 0 &&
        certificate.maximum_common_refinement_coverage_error <= 1e-9 &&
        certificate.common_refinement_target_carrier_certified;
    return output;
}

void certify_precenter_common_refinement(
    const std::vector<RefinementTriangle>& refinement,
    Certificate& certificate) {
    if (refinement.empty())
        throw std::runtime_error("cannot certify an empty common refinement");
    certificate.common_refinement_available =
        certificate.common_refinement_available &&
        certificate.reversed_common_refinement_triangles == 0 &&
        certificate.collapsed_common_refinement_triangles == 0;
}

std::string escape_json(const std::string& value) {
    std::string result;
    for (char c : value) {
        if (c == '\\' || c == '"') result.push_back('\\');
        if (c == '\n') { result += "\\n"; continue; }
        result.push_back(c);
    }
    return result;
}

}  // namespace

static Result uniformize_intrinsic_once(const Mesh& input, int explicit_pole,
                                        const Options& options) {
    const auto started = std::chrono::steady_clock::now();
    Result result;
    try {
        Mesh working = input;
        // Topology repair and physical charge are deliberately outside this
        // endpoint. The hierarchy owns both the repaired proxy and its mass.
        Triangulation tri(working, false);
        const long chi = tri.euler_characteristic();
        result.certificate.topology_valid = chi == 2;
        if (chi != 2)
            throw std::runtime_error(
                "intrinsic endpoint requires a repaired closed genus-zero proxy");
        result.certificate.optimizer_attempted = true;
        result.certificate.optimizer_tolerance = options.gradient_tolerance;
        const int pole = validate_explicit_pole(working, explicit_pole);
        result.certificate.pole = pole;
        if (std::getenv("REYA_RIVIN_TRACE"))
            std::cerr << "Rivin uniformization pole=" << pole << '\n';
        std::vector<double> zero(tri.positions.size(), 0.0);
        result.certificate.initial_delaunay_flips = tri.make_delaunay(
            zero, -1, options.delaunay_tolerance, options.maximum_flips_per_evaluation);
        const Triangulation intermediate_triangulation = tri;
        // From this point onward, track the intermediate Delaunay
        // triangulation over the changing Penner triangulation.  The saved
        // copy above retains the input-over-intermediate normal coordinates.
        tri.reset_normal_tracking();
        result.lower_bounds = construct_bounds(
            tri, pole, options, result.certificate.bound_construction_flips);
        // A uniform finite scale preserves every triangle inequality exactly.
        // Taking it above the largest lower bound gives a deterministic point
        // in the open metric domain.  Setting each vertex independently just
        // above its own bound can destroy a triangle before Newton begins.
        double initial_scale = 0.0;
        for (int v = 0; v < static_cast<int>(tri.positions.size()); ++v)
            if (v != pole)
                initial_scale = std::max(
                    initial_scale, result.lower_bounds[v] + 0.1);
        result.scale_factors.assign(tri.positions.size(), initial_scale);
        result.scale_factors[pole] = std::numeric_limits<double>::infinity();
        result.certificate.optimization_flips += tri.make_delaunay(
            result.scale_factors, pole, options.delaunay_tolerance,
            options.maximum_flips_per_evaluation);

        for (int step = 0; step < options.maximum_newton_steps; ++step) {
            const auto diff = differential(tri, result.scale_factors, result.lower_bounds,
                                           pole, options.active_bound_tolerance);
            if (step == 0 && std::getenv("REYA_RIVIN_CHECK_DERIVATIVE")) {
                int checked = 0;
                for (int test_v = 0; test_v < static_cast<int>(tri.positions.size()) && checked < 5;
                     ++test_v) {
                    if (test_v == pole || result.scale_factors[test_v] <=
                                              result.lower_bounds[test_v] + 1e-6)
                        continue;
                    Triangulation perturbed = tri;
                    auto perturbed_u = result.scale_factors;
                    const double epsilon = 1e-6;
                    perturbed_u[test_v] += epsilon;
                    perturbed.make_delaunay(perturbed_u, pole, options.delaunay_tolerance,
                                             options.maximum_flips_per_evaluation);
                    const auto perturbed_diff = differential(
                        perturbed, perturbed_u, result.lower_bounds, pole,
                        options.active_bound_tolerance);
                    const int index = test_v < pole ? test_v : test_v - 1;
                    std::cerr << "Hessian vertex " << test_v << " analytic diagonal "
                              << diff.hessian.coeff(index, index)
                              << " numeric "
                              << (perturbed_diff.gradient[index] - diff.gradient[index]) / epsilon
                              << '\n';
                    ++checked;
                }
            }
            result.certificate.newton_steps = step;
            result.certificate.maximum_kkt_residual = diff.maximum_residual;
            result.certificate.active_bounds = diff.active_bounds;
            if (diff.maximum_residual <= options.gradient_tolerance) {
                result.certificate.optimizer_converged = true;
                break;
            }
            const int variables = static_cast<int>(diff.gradient.size());
            std::vector<int> vertex;
            for (int v = 0; v < static_cast<int>(tri.positions.size()); ++v)
                if (v != pole) vertex.push_back(v);
            std::vector<int> free_variables;
            for (int i = 0; i < variables; ++i) {
                const int v = vertex[i];
                const bool active = result.scale_factors[v] <= result.lower_bounds[v] +
                                        options.active_bound_tolerance &&
                                    diff.gradient[i] > 0.0;
                if (!active) free_variables.push_back(i);
            }
            if (free_variables.empty()) break;
            std::vector<int> reduced_index(variables, -1);
            for (int i = 0; i < static_cast<int>(free_variables.size()); ++i)
                reduced_index[free_variables[i]] = i;
            std::vector<Eigen::Triplet<double>> entries;
            for (int k = 0; k < diff.hessian.outerSize(); ++k)
                for (Eigen::SparseMatrix<double>::InnerIterator it(diff.hessian, k); it; ++it)
                    if (reduced_index[it.row()] >= 0 && reduced_index[it.col()] >= 0)
                        entries.emplace_back(reduced_index[it.row()], reduced_index[it.col()], it.value());
            Eigen::SparseMatrix<double> reduced(free_variables.size(), free_variables.size());
            reduced.setFromTriplets(entries.begin(), entries.end());
            for (int i = 0; i < reduced.rows(); ++i) reduced.coeffRef(i, i) += 1e-10;
            Eigen::VectorXd rhs(free_variables.size());
            for (int i = 0; i < static_cast<int>(free_variables.size()); ++i)
                rhs[i] = -diff.gradient[free_variables[i]];
            Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
            solver.compute(reduced);
            if (solver.info() != Eigen::Success)
                throw std::runtime_error(
                    "Rivin Newton Hessian factorization failed");
            Eigen::VectorXd reduced_direction = solver.solve(rhs);
            if (solver.info() != Eigen::Success || !reduced_direction.allFinite())
                throw std::runtime_error("Rivin Newton Hessian solve failed");
            Eigen::VectorXd direction = Eigen::VectorXd::Zero(variables);
            for (int i = 0; i < static_cast<int>(free_variables.size()); ++i)
                direction[free_variables[i]] = reduced_direction[i];
            const double infinity_norm = direction.lpNorm<Eigen::Infinity>();
            if (infinity_norm > options.maximum_newton_step)
                direction *= options.maximum_newton_step / infinity_norm;
            // A variable exactly on its lower bound cannot move farther down.
            // Blocking that component avoids a zero feasible step; the next
            // active-set rebuild accounts for the changed coupling.
            for (int i = 0; i < variables; ++i) {
                const int v = vertex[i];
                if (result.scale_factors[v] <= result.lower_bounds[v] +
                                                  options.active_bound_tolerance &&
                    direction[i] < 0.0)
                    direction[i] = 0.0;
            }
            double feasible = 1.0;
            for (int i = 0; i < variables; ++i) {
                const int v = vertex[i];
                if (direction[i] < 0.0)
                    feasible = std::min(feasible,
                        (result.scale_factors[v] - result.lower_bounds[v]) / -direction[i]);
            }
            if (std::getenv("REYA_RIVIN_TRACE"))
                std::cerr << "Newton " << step << " residual " << diff.maximum_residual
                          << " active " << diff.active_bounds << " feasible " << feasible
                          << " direction " << direction.lpNorm<Eigen::Infinity>() << '\n';
            bool accepted = false;
            for (int line = 0; line < options.maximum_line_search_steps; ++line) {
                const double alpha = feasible * std::ldexp(1.0, -line);
                try {
                    Triangulation trial = tri;
                    auto trial_u = result.scale_factors;
                    for (int i = 0; i < variables; ++i)
                        trial_u[vertex[i]] = std::max(result.lower_bounds[vertex[i]],
                                                       trial_u[vertex[i]] + alpha * direction[i]);
                    std::size_t flips = trial.make_delaunay(
                        trial_u, pole, options.delaunay_tolerance,
                        options.maximum_flips_per_evaluation);
                    const auto trial_diff = differential(trial, trial_u, result.lower_bounds,
                                                          pole, options.active_bound_tolerance);
                    Eigen::VectorXd displacement(variables);
                    for (int i = 0; i < variables; ++i)
                        displacement[i] = trial_u[vertex[i]] - result.scale_factors[vertex[i]];
                    // The Rivin energy is convex across the Penner cells. If
                    // its directional derivative is negative at both ends of
                    // the segment, it is negative everywhere on the segment,
                    // hence the trial strictly lowers the energy. Requiring
                    // the curvature-residual norm itself to fall rejected
                    // valid Newton steps at deterministic Delaunay crossings.
                    const bool certified_energy_descent =
                        diff.gradient.dot(displacement) < 0.0 &&
                        trial_diff.gradient.dot(displacement) <= 0.0;
                    if (certified_energy_descent ||
                        trial_diff.squared_residual < diff.squared_residual ||
                        (trial_diff.squared_residual <= diff.squared_residual &&
                         trial_diff.active_bounds > diff.active_bounds)) {
                        tri = std::move(trial);
                        result.scale_factors = std::move(trial_u);
                        result.certificate.optimization_flips += flips;
                        accepted = true;
                        break;
                    }
                } catch (const std::runtime_error&) {
                    // A Newton trial can leave the open triangle-inequality
                    // domain. Backtracking restores a valid metric.
                }
            }
            if (!accepted) {
                result.certificate.failure_stage = "optimization";
                result.certificate.message =
                    "certified Newton line search stalled";
                break;
            }
        }
        if (!result.certificate.optimizer_converged) {
            if (result.certificate.failure_stage.empty())
                result.certificate.failure_stage = "optimization";
            if (result.certificate.message.empty())
                result.certificate.message = "maximum Newton steps reached";
        } else {
            result.certificate.optimization_flips += tri.adjust_punctured_faces(
                result.scale_factors,
                std::max(1e-6, 100.0 * options.delaunay_tolerance));
            PolishedMetric polished = polish_metric(
                tri, result.scale_factors, result.lower_bounds, pole, options);
            result.certificate.pre_polish_kkt_residual = polished.pre_residual;
            result.certificate.post_polish_kkt_residual = polished.post_residual;
            result.certificate.fixed_cell_polish_iterations = polished.iterations;
            result.certificate.mixed_precision_polish_iterations = 0;
            if (std::getenv("REYA_RIVIN_TRACE"))
                std::cerr << "fixed-cell polish " << polished.iterations
                          << " iterations residual " << polished.pre_residual
                          << " -> " << polished.post_residual << '\n';
            // Develop the converged metric without altering it.  Active
            // lower bounds are complementary-slackness conditions, not a
            // license to project every vertex in the final pole link onto its
            // bound.  That former post-processing step changed inactive scale
            // factors after convergence and could violate triangle
            // inequalities.  Ptolemy flips preserve the optimized metric, so
            // the punctured complex below must use those factors verbatim.
            result.certificate.failure_stage = "intrinsic flat development";
            result.certificate.reconstruction_method =
                "deterministic intrinsic flat development";
            result.certificate.development_attempted = true;
            std::vector<int> all_vertices(polished.scale.size());
            std::iota(all_vertices.begin(), all_vertices.end(), 0);
            const ConditionedRingDirection precise_direction =
                conditioned_ring_direction(
                    tri, polished.scale, result.lower_bounds, pole,
                    all_vertices, options);
            result.certificate.conditioned_ring_vertices =
                precise_direction.selected_free_vertices;
            result.certificate.maximum_conditioned_ring_residual =
                precise_direction.maximum_selected_residual;
            result.certificate.binary113_pre_curvature_residual =
                precise_direction.maximum_selected_residual;
            if (precise_direction.selected_free_vertices > 0 &&
                precise_direction.maximum_selected_residual > 0.0) {
                bool accepted = false;
                for (int line = 0; line < 8 && !accepted; ++line) {
                    const double alpha = std::ldexp(1.0, -line);
                    auto candidate_scale = polished.scale;
                    std::vector<double> candidate_double(candidate_scale.size());
                    bool bounds_valid = true;
                    for (int vertex = 0;
                         vertex < static_cast<int>(candidate_scale.size()); ++vertex) {
                        if (vertex != pole)
                            candidate_scale[vertex] = candidate_scale[vertex] +
                                Twofold(alpha * precise_direction.value[vertex]);
                        candidate_double[vertex] =
                            twofold_value(candidate_scale[vertex]);
                        if (vertex != pole &&
                            ring_polish_value(candidate_scale[vertex]) <
                                RingPolishScalar(result.lower_bounds[vertex]))
                            bounds_valid = false;
                    }
                    if (!bounds_valid) continue;
                    try {
                        // Re-evaluate the open metric and fixed Penner cell
                        // before accepting the single precise correction.
                        (void)differential(
                            tri, candidate_double, result.lower_bounds, pole,
                            options.active_bound_tolerance);
                        bool cell_valid = true;
                        for (int edge = 0;
                             edge < static_cast<int>(tri.edges.size()); ++edge) {
                            const double quantity =
                                tri.essential_quantity(edge, candidate_double, pole);
                            if (quantity < -options.delaunay_tolerance &&
                                !tri.incident_on_degree_one_vertex(edge)) {
                                cell_valid = false;
                                break;
                            }
                        }
                        if (!cell_valid) continue;
                        polished.scale = std::move(candidate_scale);
                        accepted = true;
                    } catch (const std::runtime_error&) {
                    }
                }
                if (!accepted)
                    throw std::runtime_error(
                        "binary113 global polish could not stay in its fixed Penner cell");
                result.certificate.mixed_precision_polish_iterations = 1;
                result.certificate.conditioned_ring_polish_iterations = 1;
            }
            result.scale_factors.resize(polished.scale.size());
            result.scale_factor_corrections.resize(polished.scale.size());
            for (int vertex = 0;
                 vertex < static_cast<int>(polished.scale.size()); ++vertex) {
                result.scale_factors[vertex] = polished.scale[vertex].hi;
                result.scale_factor_corrections[vertex] = polished.scale[vertex].lo;
            }
            result.certificate.final_scale_representation =
                "binary64 high plus binary64 correction";
            std::vector<double> final_metric_double(polished.scale.size());
            for (int vertex = 0;
                 vertex < static_cast<int>(polished.scale.size()); ++vertex) {
                final_metric_double[vertex] =
                    twofold_value(polished.scale[vertex]);
                if (vertex != pole &&
                    ring_polish_value(polished.scale[vertex]) <
                        RingPolishScalar(result.lower_bounds[vertex]))
                    throw std::runtime_error(
                        "final binary113 metric violates a Rivin lower bound");
            }
            (void)differential(
                tri, final_metric_double, result.lower_bounds, pole,
                options.active_bound_tolerance);
            for (int edge = 0; edge < static_cast<int>(tri.edges.size()); ++edge) {
                const double quantity =
                    tri.essential_quantity(edge, final_metric_double, pole);
                if (quantity < -options.delaunay_tolerance &&
                    !tri.incident_on_degree_one_vertex(edge))
                    throw std::runtime_error(
                        "final binary113 metric is outside its Penner cell");
            }
            const ConditionedRingDirection post_precise_direction =
                conditioned_ring_direction(
                    tri, polished.scale, result.lower_bounds, pole,
                    all_vertices, options);
            result.certificate.binary113_post_curvature_residual =
                post_precise_direction.maximum_selected_residual;
            if (precise_direction.maximum_selected_residual > 0.0 &&
                post_precise_direction.maximum_selected_residual >
                    precise_direction.maximum_selected_residual * (1.0 + 1e-6))
                throw std::runtime_error(
                    "binary113 global polish increased the curvature residual");
            if (std::getenv("REYA_RIVIN_TRACE"))
                std::cerr << "binary113 global curvature polish vertices="
                          << precise_direction.selected_free_vertices
                          << " residual="
                          << precise_direction.maximum_selected_residual << " -> "
                          << post_precise_direction.maximum_selected_residual
                          << '\n';
            double edge_residual = 0.0;
            auto reconstruction = develop_planar_to_sphere_precisely(
                tri, polished.scale, pole, edge_residual, false);
            std::optional<std::vector<AtlasScalar>> wide_scale;
            if (edge_residual > 1e-9) {
                wide_scale.emplace(polished.scale.size());
                for (int vertex = 0;
                     vertex < static_cast<int>(polished.scale.size()); ++vertex) {
                    (*wide_scale)[vertex] = vertex == pole
                        ? std::numeric_limits<AtlasScalar>::infinity()
                        : atlas_scale_value(polished.scale[vertex]);
                }
                result.certificate.binary512_pre_development_seam =
                    edge_residual;
                double previous_ring_residual =
                    std::numeric_limits<double>::infinity();
                for (int iteration = 0;
                     iteration < 4 && edge_residual > 1e-9; ++iteration) {
                    const ConditionedRingDirection direction =
                        wide_conditioned_ring_direction(
                            tri, *wide_scale, result.lower_bounds, pole,
                            all_vertices, options);
                    if (iteration == 0)
                        result.certificate.binary512_pre_curvature_residual =
                            direction.maximum_selected_residual;
                    if (!(direction.maximum_selected_residual > 0.0) ||
                        direction.selected_free_vertices == 0)
                        break;
                    if (direction.maximum_selected_residual >
                        previous_ring_residual * (1.0 + 1e-6))
                        throw std::runtime_error(
                            "binary512 curvature refinement increased its residual");
                    previous_ring_residual =
                        direction.maximum_selected_residual;
                    bool accepted = false;
                    for (int line = 0; line < 8 && !accepted; ++line) {
                        const double alpha = std::ldexp(1.0, -line);
                        auto candidate_scale = *wide_scale;
                        std::vector<double> candidate_double(
                            candidate_scale.size());
                        bool bounds_valid = true;
                        for (int vertex = 0;
                             vertex < static_cast<int>(candidate_scale.size());
                             ++vertex) {
                            if (vertex != pole)
                                candidate_scale[vertex] += AtlasScalar(
                                    alpha * direction.value[vertex]);
                            candidate_double[vertex] =
                                candidate_scale[vertex].convert_to<double>();
                            if (vertex != pole &&
                                candidate_scale[vertex] <
                                    AtlasScalar(result.lower_bounds[vertex]))
                                bounds_valid = false;
                        }
                        if (!bounds_valid) continue;
                        try {
                            (void)differential(
                                tri, candidate_double, result.lower_bounds,
                                pole, options.active_bound_tolerance);
                            bool cell_valid = true;
                            for (int edge = 0;
                                 edge < static_cast<int>(tri.edges.size());
                                 ++edge) {
                                const double quantity = tri.essential_quantity(
                                    edge, candidate_double, pole);
                                if (quantity < -options.delaunay_tolerance &&
                                    !tri.incident_on_degree_one_vertex(edge)) {
                                    cell_valid = false;
                                    break;
                                }
                            }
                            if (!cell_valid) continue;
                            double candidate_edge_residual = 0.0;
                            auto candidate_reconstruction =
                                develop_planar_to_sphere_precisely(
                                    tri, candidate_scale, pole,
                                    candidate_edge_residual, false);
                            if (!(candidate_edge_residual < edge_residual))
                                continue;
                            *wide_scale = std::move(candidate_scale);
                            reconstruction =
                                std::move(candidate_reconstruction);
                            edge_residual = candidate_edge_residual;
                            accepted = true;
                        } catch (const std::runtime_error&) {
                        }
                    }
                    if (!accepted)
                        throw std::runtime_error(
                            "binary512 curvature refinement could not reduce "
                            "the strict global development seam");
                    ++result.certificate.binary512_curvature_polish_iterations;
                }
                const ConditionedRingDirection final_direction =
                    wide_conditioned_ring_direction(
                        tri, *wide_scale, result.lower_bounds, pole,
                        all_vertices, options);
                result.certificate.binary512_post_curvature_residual =
                    final_direction.maximum_selected_residual;
                if (result.certificate.binary512_pre_curvature_residual > 0.0 &&
                    result.certificate.binary512_post_curvature_residual >
                        result.certificate.binary512_pre_curvature_residual *
                            (1.0 + 1e-6))
                    throw std::runtime_error(
                        "binary512 curvature refinement increased its final residual");
                result.certificate.mixed_precision_polish_iterations +=
                    result.certificate.binary512_curvature_polish_iterations;
                result.certificate.conditioned_ring_polish_iterations +=
                    result.certificate.binary512_curvature_polish_iterations;
                result.certificate.final_scale_representation =
                    "binary512 decimal with binary64 high/correction "
                    "compatibility view";
                result.map.final_log_scale_factors_binary512.resize(
                    wide_scale->size());
                for (int vertex = 0;
                     vertex < static_cast<int>(wide_scale->size()); ++vertex) {
                    if (vertex == pole) {
                        result.scale_factors[vertex] =
                            std::numeric_limits<double>::infinity();
                        result.scale_factor_corrections[vertex] = 0.0;
                        result.map.final_log_scale_factors_binary512[vertex] =
                            "null";
                        continue;
                    }
                    const double high =
                        (*wide_scale)[vertex].convert_to<double>();
                    const double low =
                        ((*wide_scale)[vertex] - AtlasScalar(high))
                            .convert_to<double>();
                    result.scale_factors[vertex] = high;
                    result.scale_factor_corrections[vertex] = low;
                    std::ostringstream exact;
                    exact << std::setprecision(
                        std::numeric_limits<AtlasScalar>::max_digits10)
                          << (*wide_scale)[vertex];
                    result.map.final_log_scale_factors_binary512[vertex] =
                        exact.str();
                }
                if (std::getenv("REYA_RIVIN_TRACE"))
                    std::cerr << "binary512 conditioned curvature polish "
                              << result.certificate
                                     .binary512_curvature_polish_iterations
                              << " iterations residual "
                              << result.certificate
                                     .binary512_pre_curvature_residual
                              << " -> "
                              << result.certificate
                                     .binary512_post_curvature_residual
                              << " seam "
                              << result.certificate
                                     .binary512_pre_development_seam
                              << " -> " << edge_residual << '\n';
            }
            const bool final_atlas_ready_for_conditioning =
                edge_residual <= 1e-9 &&
                reconstruction.precise_orientation_valid &&
                reconstruction.maximum_projective_scale_disagreement <=
                    1e-9 &&
                reconstruction.maximum_projective_edge_log_relation_residual <=
                    1e-9;
            WideProjectiveGauge universal_projective_gauge;
            if (final_atlas_ready_for_conditioning) {
                double conditioned_edge_residual = 0.0;
                if (wide_scale.has_value())
                    reconstruction = develop_planar_to_sphere_precisely(
                        tri, *wide_scale, pole, conditioned_edge_residual,
                        true,&universal_projective_gauge);
                else
                    reconstruction = develop_planar_to_sphere_precisely(
                        tri, polished.scale, pole, conditioned_edge_residual,
                        true,&universal_projective_gauge);
                edge_residual = conditioned_edge_residual;
            }
            if (final_atlas_ready_for_conditioning) {
                const std::size_t projective_vertices=
                    universal_projective_gauge.ray.size();
                if (projective_vertices!=tri.positions.size() ||
                    universal_projective_gauge.scale.size()!=projective_vertices)
                    throw std::runtime_error(
                        "universal projective carrier lost a vertex");
                AtlasScalar maximum_ray_norm_error=0;
                for (std::size_t vertex=0;vertex<projective_vertices;++vertex) {
                    const AtlasVec3 ray=universal_projective_gauge.ray[vertex];
                    maximum_ray_norm_error=std::max(
                        maximum_ray_norm_error,
                        abs(atlas_norm(ray)-AtlasScalar(1)));
                }
                result.certificate.universal_projective_carrier_precision_bits=
                    512;
                result.certificate.minimum_universal_projective_support=
                    universal_projective_gauge.minimum_support
                        .convert_to<double>();
                result.certificate.maximum_universal_projective_ray_norm_error=
                    maximum_ray_norm_error.convert_to<double>();
                result.certificate
                    .maximum_universal_projective_ray_roundtrip_error=
                    0.0;
                result.certificate
                    .maximum_universal_projective_scale_roundtrip_error=
                    0.0;
                result.certificate.universal_projective_carrier_certified=
                    universal_projective_gauge.minimum_support>
                        ldexp(AtlasScalar(1),-200) &&
                    maximum_ray_norm_error<=ldexp(AtlasScalar(1),-400);
                if (!result.certificate.universal_projective_carrier_certified)
                    throw std::runtime_error(
                        "universal binary512 projective carrier failed its "
                        "roundtrip certificate");
            }
            result.certificate.pre_conditioning_seam_measured = false;
            result.certificate.post_conditioning_seam = edge_residual;
            result.certificate.reconstruction_edge_residual = edge_residual;
            result.certificate.maximum_elementary_holonomy =
                reconstruction.maximum_elementary_holonomy;
            result.certificate.maximum_global_holonomy =
                reconstruction.maximum_global_holonomy;
            result.certificate.reconstruction_gate_kind =
                reconstruction.gate_kind;
            result.certificate.reconstruction_gate_face_a =
                reconstruction.gate_face_a;
            result.certificate.reconstruction_gate_face_b =
                reconstruction.gate_face_b;
            result.certificate.reconstruction_gate_vertex =
                reconstruction.gate_vertex;
            result.certificate.development_non_tree_gates_checked =
                reconstruction.precise_non_tree_gates_checked;
            result.certificate.development_repeated_occurrences_checked =
                reconstruction.precise_repeated_occurrences_checked;
            result.certificate.development_elementary_rings_checked =
                reconstruction.precise_elementary_rings_checked;
            result.certificate.projective_radialization_certified =
                reconstruction.projective_ray_conditioning_certified;
            result.certificate.projective_conditioning_precision_bits = 512;
            result.certificate.maximum_projective_scale_disagreement =
                reconstruction.maximum_projective_scale_disagreement;
            result.certificate.maximum_projective_edge_log_relation_residual =
                reconstruction.maximum_projective_edge_log_relation_residual;
            result.certificate.maximum_projective_scale_cast_error =
                reconstruction.maximum_projective_scale_cast_error;
            result.certificate.projective_scale_certified =
                reconstruction.maximum_projective_scale_disagreement <= 1e-9 &&
                reconstruction.maximum_projective_edge_log_relation_residual <=
                    1e-9 &&
                reconstruction.maximum_projective_scale_cast_error <= 1e-12;
            result.certificate.projective_conditioning_applied =
                reconstruction.projective_ray_conditioning_applied;
            result.certificate.minimum_projective_radialization_margin =
                reconstruction.minimum_projective_radial_margin;
            result.certificate.minimum_projective_edge_ulp_separation =
                reconstruction.minimum_projective_edge_ulp_separation;
            result.certificate.minimum_projective_face_sine =
                reconstruction.minimum_projective_face_sine;
            result.certificate.projective_conditioning_lobe_a =
                reconstruction.projective_ray_lobe_a;
            result.certificate.projective_conditioning_lobe_b =
                reconstruction.projective_ray_lobe_b;
            result.certificate.projective_conditioning_phase_vertex =
                reconstruction.projective_ray_phase_vertex;
            result.certificate.projective_conditioning_bias_exponent =
                reconstruction.projective_ray_bias_exponent;
            result.certificate.projective_conditioning_interior_blend_exponent =
                reconstruction.projective_ray_interior_blend_exponent;
            result.certificate.projective_conditioning_candidates_tested =
                reconstruction.projective_ray_candidates_tested;
            result.certificate.projective_conditioning_wall_seconds =
                reconstruction.projective_ray_conditioning_seconds;
            result.certificate.projective_rotation_orthogonality_residual =
                reconstruction.projective_rotation_orthogonality_residual;
            result.certificate.projective_rotation_determinant =
                reconstruction.projective_rotation_determinant;
            result.certificate.conditioning_region_valid =
                reconstruction.conditioning_region_valid;
            result.certificate.conditioning_region_components =
                reconstruction.conditioning_region_components;
            result.certificate.conditioning_barrier_edges =
                reconstruction.conditioning_barrier_edges;
            result.certificate.worst_fundamental_cycle_faces =
                reconstruction.worst_cycle_faces;
            result.certificate.worst_fundamental_cycle_vertices =
                static_cast<int>(reconstruction.worst_cycle_vertices.size());
            // The convex realization is carried by the final intrinsic
            // Delaunay triangulation.  Transferring it to the input triangles
            // is a separate common-refinement/projective-interpolation step;
            // certifying the original straight triangles here would report
            // artificial folds after legal intrinsic flips.
            certify_factorized_map(
                tri, reconstruction.plane, pole, result.certificate);
            // The coordinates above are the final binary64 serialization of
            // the authoritative binary113 rays.  Preserve the orientation
            // receipt computed before that cast; topology-only boundary
            // simplicity remains the responsibility of the routine above.
            result.certificate.minimum_signed_planar_area =
                reconstruction.precise_minimum_signed_planar_area;
            result.certificate.reversed_planar_faces =
                reconstruction.precise_reversed_planar_faces;
            result.certificate.collapsed_planar_faces =
                reconstruction.precise_collapsed_planar_faces;
            result.certificate.orientation_valid =
                reconstruction.precise_orientation_valid;
            certify_chord_surrogate(
                tri.connectivity_with_positions(reconstruction.sphere),
                result.certificate);
            result.certificate.development_orientation_valid =
                result.certificate.orientation_valid &&
                result.certificate.planar_boundary_simple;
            result.certificate.planar_layout_valid =
                edge_residual <= 1e-9 &&
                result.certificate.development_orientation_valid;
            if (!result.certificate.projective_scale_certified)
                throw std::runtime_error(
                    "binary512 projective scale equations exceed the 1e-9 "
                    "map-carrier tolerance");
            if (edge_residual > 1e-9)
                throw std::runtime_error(
                    "binary512 intrinsic development lacks a comfortable "
                    "margin below the relative edge tolerance");
            if (!result.certificate.development_orientation_valid)
                throw std::runtime_error(
                    "intrinsic flat development failed its orientation certificate");
            result.map.normalized_input = working;
            result.map.final_log_scale_factors = result.scale_factors;
            result.map.final_log_scale_factor_corrections =
                result.scale_factor_corrections;
            result.map.punctured_planar_vertices = reconstruction.plane;
            result.map.flip_transitions = tri.transitions;
            result.map.pole = pole;
            result.map.homogeneous_convexification_applied =
                reconstruction.projective_ray_conditioning_applied;
            result.map.homogeneous_convexification_center =
                reconstruction.projective_ray_center;
            result.map.homogeneous_convexification_rotation =
                reconstruction.projective_ray_rotation;
            result.map.homogeneous_convexification_lobe_a =
                reconstruction.projective_ray_lobe_a;
            result.map.homogeneous_convexification_lobe_b =
                reconstruction.projective_ray_lobe_b;
            result.map.homogeneous_convexification_phase_vertex =
                reconstruction.projective_ray_phase_vertex;
            result.map.homogeneous_convexification_bias_exponent =
                reconstruction.projective_ray_bias_exponent;
            result.map.homogeneous_convexification_interior_blend_exponent =
                reconstruction.projective_ray_interior_blend_exponent;
            result.map.homogeneous_convexification_precision_bits = 512;
            result.spherical_mesh =
                tri.connectivity_with_positions(reconstruction.sphere);
            result.certificate.failure_stage = "common-refinement construction";
            const auto common_refinement_started =
                std::chrono::steady_clock::now();
            if (std::getenv("REYA_RIVIN_TRACE"))
                std::cerr << "common refinement begin\n";
            if (wide_scale.has_value())
                result.map.common_refinement = build_common_refinement(
                    working, intermediate_triangulation, tri,
                    reconstruction.sphere, *wide_scale,
                    reconstruction.projective_scale,
                    universal_projective_gauge,
                    result.map.universal_carrier,result.certificate);
            else
                result.map.common_refinement = build_common_refinement(
                    working, intermediate_triangulation, tri,
                    reconstruction.sphere, polished.scale,
                    reconstruction.projective_scale,
                    universal_projective_gauge,
                    result.map.universal_carrier,result.certificate);
            if (std::getenv("REYA_RIVIN_TRACE"))
                std::cerr << "common refinement end cells="
                          << result.map.common_refinement.size()
                          << " seconds="
                          << std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() -
                                 common_refinement_started)
                                 .count()
                          << '\n';
            result.certificate.failure_stage = "projective radialization";
            if (!result.certificate.projective_radialization_certified)
                throw std::runtime_error(
                    "binary512 projective ray conditioning was not certified");
            // This endpoint deliberately returns the intrinsic factorization
            // in its projective gauge.  Continuous charge and Mobius centering
            // belong to the downstream bulk pipeline, so no center is created
            // or applied here.
            result.certificate.failure_stage = "common-refinement certificate";
            certify_precenter_common_refinement(
                result.map.common_refinement,result.certificate);
            // This indexed-face certificate is useful for the final intrinsic
            // triangulation, but it is not yet a certificate for every input
            // triangle.  A Mobius map preserves the intrinsic circular arcs,
            // whereas this check joins transformed vertices by fresh straight
            // chords.  The common refinement must carry the input faces and
            // supply the eventual dense-map certificate.
            certify_chord_surrogate(result.spherical_mesh, result.certificate);
            result.map.final_intrinsic_mesh = result.spherical_mesh;
            result.certificate.intrinsic_map_injective =
                result.certificate.topology_valid &&
                result.certificate.optimizer_converged &&
                result.certificate.factorized_map_available &&
                result.certificate.common_refinement_available &&
                result.certificate.projective_radialization_certified &&
                result.certificate.common_refinement_target_carrier_certified;
            result.certificate.precenter_intrinsic_orientation_valid =
                result.certificate.common_refinement_available &&
                result.certificate.minimum_common_refinement_target_area > 0.0;
            result.certificate.spherical_coordinates_usable = true;
            for (const Vec3 vertex : result.spherical_mesh.vertices) {
                const double radius = norm(vertex);
                if (!std::isfinite(radius) || std::abs(radius - 1.0) > 1e-10) {
                    result.certificate.spherical_coordinates_usable = false;
                    break;
                }
            }
            result.certificate.failure_stage.clear();
            if (!result.certificate.factorized_map_available)
                result.certificate.failure_stage = "flip-transition certificate";
            else if (!result.certificate.common_refinement_available)
                result.certificate.failure_stage = "common-refinement certificate";
            else if (!result.certificate.projective_radialization_certified)
                result.certificate.failure_stage =
                    "projective radialization certificate";
            else if (!result.certificate.intrinsic_map_injective)
                result.certificate.failure_stage = "factorized map certificate";
            else if (!result.certificate.spherical_coordinates_usable)
                result.certificate.failure_stage = "spherical coordinate reconstruction";
        }
    } catch (const std::exception& error) {
        if (result.certificate.failure_stage.empty())
            result.certificate.failure_stage = result.certificate.optimizer_attempted
                                                   ? "uniformization"
                                                   : "input construction";
        result.certificate.message = error.what();
    }
    result.certificate.wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    return result;
}

Result uniformize_intrinsic(const Mesh& input, int pole) {
    if (pole < 0 || static_cast<std::size_t>(pole) >= input.vertices.size())
        throw std::invalid_argument(
            "intrinsic endpoint pole is outside the input vertex range");
    const Options fixed_options{};
    Result result = uniformize_intrinsic_once(input, pole, fixed_options);
    result.certificate.pole_trials = 1;
    result.certificate.attempted_poles = {pole};
    return result;
}

namespace {

constexpr double evaluation_epsilon=std::numeric_limits<double>::epsilon();
constexpr double barycentric_tolerance=64.0*evaluation_epsilon;
constexpr double unit_query_tolerance=128.0*evaluation_epsilon;
constexpr double normalized_margin_gate=32.0*evaluation_epsilon;
constexpr double public_roundtrip_gate=1e-10;
constexpr double public_log_jacobian_width_gate=1e-10;

struct Interval {
    double lower=0.0;
    double upper=0.0;
};

double downward(double value) {
    return std::nextafter(value,-std::numeric_limits<double>::infinity());
}

double upward(double value) {
    return std::nextafter(value,std::numeric_limits<double>::infinity());
}

Interval interval_add(Interval a,Interval b) {
    if (a.lower==0.0 && a.upper==0.0) return b;
    if (b.lower==0.0 && b.upper==0.0) return a;
    return {downward(a.lower+b.lower),upward(a.upper+b.upper)};
}

Interval interval_negate(Interval a) {
    return {-a.upper,-a.lower};
}

Interval interval_subtract(Interval a,Interval b) {
    return interval_add(a,interval_negate(b));
}

Interval interval_multiply(Interval a,Interval b) {
    if ((a.lower==0.0 && a.upper==0.0) ||
        (b.lower==0.0 && b.upper==0.0))
        return {0.0,0.0};
    const std::array<double,4> product{
        a.lower*b.lower,a.lower*b.upper,a.upper*b.lower,a.upper*b.upper};
    return {
        downward(*std::min_element(product.begin(),product.end())),
        upward(*std::max_element(product.begin(),product.end()))};
}

Interval centered_interval(double center,double radius) {
    if (radius==0.0) return {center,center};
    return {downward(center-radius),upward(center+radius)};
}

double atlas_cast_radius(const AtlasScalar& exact,double center) {
    const AtlasScalar exact_error=abs(exact-AtlasScalar(center));
    double radius=exact_error.convert_to<double>();
    if (AtlasScalar(radius)<exact_error)
        radius=upward(radius);
    return radius;
}

Interval atlas_cast_interval(const AtlasScalar& exact) {
    const double center=exact.convert_to<double>();
    const double radius=atlas_cast_radius(exact,center);
    if (!std::isfinite(center+radius))
        throw std::runtime_error(
            "binary512 value does not fit a binary64 enclosure");
    return centered_interval(center,radius);
}

Interval positive_log_interval(Interval value) {
    if (!(value.lower>0.0) || !std::isfinite(value.upper))
        throw std::runtime_error(
            "logarithm interval is not finite and positive");
    return {downward(std::log(value.lower)),
            upward(std::log(value.upper))};
}

Interval interval_divide_positive(Interval numerator,Interval denominator) {
    if (!(denominator.lower>0.0))
        throw std::runtime_error(
            "interval division has a non-positive denominator");
    return interval_multiply(numerator,
        {downward(1.0/denominator.upper),
         upward(1.0/denominator.lower)});
}

double vector_component(Vec4 value,int coordinate) {
    if (coordinate==0) return value.x;
    if (coordinate==1) return value.y;
    if (coordinate==2) return value.z;
    return value.w;
}

double vector_component(Vec3 value,int coordinate) {
    if (coordinate==0) return value.x;
    if (coordinate==1) return value.y;
    return value.z;
}

Vec3 eigen_vec3(const Eigen::Vector3d& value) {
    return {value[0],value[1],value[2]};
}

Eigen::Vector3d eigen_vec3(Vec3 value) {
    return {value.x,value.y,value.z};
}

double infinity_norm(const Eigen::Matrix3d& matrix) {
    return matrix.cwiseAbs().rowwise().sum().maxCoeff();
}

double column_norm_product(const Eigen::Matrix3d& matrix) {
    return matrix.col(0).norm()*matrix.col(1).norm()*matrix.col(2).norm();
}

struct UniversalOwnerRay {
    AtlasVec3 exact{};
    Vec3 value{};
    Vec3 radius{};
};

struct DecodedCarrierCell {
    std::array<std::array<AtlasScalar,4>,3> exact_target{};
    Eigen::Matrix3d source=Eigen::Matrix3d::Zero();
    Eigen::Matrix3d source_radius=Eigen::Matrix3d::Zero();
    Eigen::Matrix3d gamma=Eigen::Matrix3d::Zero();
    Eigen::Matrix3d gamma_radius=Eigen::Matrix3d::Zero();
    int source_exponent=0;
    int gamma_exponent=0;
};

struct DecodedUniversalCarrier {
    std::vector<UniversalOwnerRay> owner_rays;
    std::vector<AtlasScalar> projective_scale;
    std::vector<DecodedCarrierCell> cells;
};

std::vector<std::uint8_t> decode_carrier_base64(const std::string& input) {
    std::array<int,256> digit{};
    digit.fill(-1);
    const std::string alphabet=
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int index=0;index<64;++index)
        digit[static_cast<unsigned char>(alphabet[index])]=index;
    std::vector<std::uint8_t> output;
    std::uint32_t word=0;
    int bits=0;
    bool padded=false;
    for (char character:input) {
        if (character=='=') {
            padded=true;
            continue;
        }
        if (padded || digit[static_cast<unsigned char>(character)]<0)
            throw std::runtime_error(
                "universal carrier payload is not canonical base64");
        word=(word<<6)|static_cast<std::uint32_t>(
            digit[static_cast<unsigned char>(character)]);
        bits+=6;
        if (bits>=8) {
            bits-=8;
            output.push_back(static_cast<std::uint8_t>(word>>bits));
            word&=(UINT32_C(1)<<bits)-1;
        }
    }
    if (bits>=6 || word!=0)
        throw std::runtime_error(
            "universal carrier payload has nonzero base64 padding bits");
    return output;
}

AtlasScalar decode_atlas512_record(
    const std::vector<std::uint8_t>& input,std::size_t offset) {
    constexpr std::size_t record_bytes=69;
    if (offset+record_bytes>input.size())
        throw std::runtime_error(
            "universal carrier Atlas512 record exceeds its payload");
    const int sign=input[offset];
    if (sign==0) {
        for (std::size_t byte=1;byte<record_bytes;++byte)
            if (input[offset+byte]!=0)
                throw std::runtime_error(
                    "zero Atlas512 record has a nonzero payload");
        return 0;
    }
    if (sign!=1 && sign!=2)
        throw std::runtime_error(
            "universal carrier Atlas512 record has an invalid sign");
    std::uint32_t exponent_bits=0;
    for (int byte=0;byte<4;++byte)
        exponent_bits=(exponent_bits<<8)|input[offset+1+byte];
    std::int32_t exponent=0;
    std::memcpy(&exponent,&exponent_bits,sizeof(exponent));
    AtlasScalar fraction=0;
    for (int item=63;item>=0;--item)
        fraction=ldexp(
            fraction+AtlasScalar(input[offset+5+item]),-8);
    AtlasScalar value=ldexp(fraction,exponent);
    return sign==2 ? -value : value;
}

std::int32_t decode_big_endian_int32(
    const std::vector<std::uint8_t>& input,std::size_t offset) {
    if (offset+4>input.size())
        throw std::runtime_error(
            "universal carrier int32 exceeds its payload");
    std::uint32_t bits=0;
    for (int byte=0;byte<4;++byte)
        bits=(bits<<8)|input[offset+byte];
    std::int32_t result=0;
    std::memcpy(&result,&bits,sizeof(result));
    return result;
}

double decode_big_endian_double(
    const std::vector<std::uint8_t>& input,std::size_t offset) {
    if (offset+8>input.size())
        throw std::runtime_error(
            "universal carrier double exceeds its payload");
    std::uint64_t bits=0;
    for (int byte=0;byte<8;++byte)
        bits=(bits<<8)|input[offset+byte];
    double result=0.0;
    std::memcpy(&result,&bits,sizeof(result));
    if (!std::isfinite(result))
        throw std::runtime_error(
            "universal carrier expansion is not finite");
    return result;
}

DecodedUniversalCarrier decode_universal_carrier(
    const FactorizedMap& map) {
    const UniversalCarrierSidecar& carrier=map.universal_carrier;
    if (carrier.encoding!=
            "base64-atlas512-global-target-f64x2-radius-soa-be" ||
        carrier.encoding_version!=3 || carrier.precision_bits!=512 ||
        carrier.scalar_record_bytes!=69 ||
        carrier.expansion_record_bytes!=24 ||
        carrier.vertex_count!=map.final_intrinsic_mesh.vertices.size() ||
        carrier.cell_count!=map.common_refinement.size() ||
        carrier.ray_value_count!=3*carrier.vertex_count ||
        carrier.scale_value_count!=carrier.vertex_count ||
        carrier.center_value_count!=3 ||
        carrier.target_value_count!=12*carrier.cell_count ||
        carrier.source_value_count!=9*carrier.cell_count ||
        carrier.gamma_value_count!=9*carrier.cell_count ||
        carrier.source_exponent_count!=carrier.cell_count ||
        carrier.gamma_exponent_count!=carrier.cell_count ||
        carrier.global_value_count!=4*carrier.vertex_count+3 ||
        carrier.value_count!=carrier.global_value_count+
            carrier.target_value_count+
            carrier.source_value_count+carrier.gamma_value_count ||
        carrier.maximum_encoding_remainder!=0.0 ||
        carrier.maximum_roundtrip_error!=0.0)
        throw std::runtime_error(
            "version-8 universal carrier metadata is inconsistent");
    const std::vector<std::uint8_t> bytes=
        decode_carrier_base64(carrier.payload_base64);
    const std::size_t expected_bytes=
        8*carrier.cell_count+
        static_cast<std::size_t>(carrier.scalar_record_bytes)*
            (carrier.global_value_count+carrier.target_value_count)+
        static_cast<std::size_t>(carrier.expansion_record_bytes)*
            (carrier.source_value_count+carrier.gamma_value_count);
    if (bytes.size()!=expected_bytes ||
        bytes.size()!=carrier.decoded_byte_count ||
        fnv1a64_hex(bytes)!=carrier.payload_hash)
        throw std::runtime_error(
            "version-8 universal carrier payload failed size or hash validation");
    const std::size_t scalar_base=8*carrier.cell_count;
    DecodedUniversalCarrier output;
    output.owner_rays.resize(carrier.vertex_count);
    for (int axis=0;axis<3;++axis)
        for (std::size_t vertex=0;vertex<carrier.vertex_count;++vertex) {
            const std::size_t value_index=
                static_cast<std::size_t>(axis)*carrier.vertex_count+vertex;
            const AtlasScalar exact=decode_atlas512_record(
                bytes,scalar_base+69*value_index);
            const double center=exact.convert_to<double>();
            const double cast_error=
                abs(exact-AtlasScalar(center)).convert_to<double>();
            const double radius=cast_error==0.0 ? 0.0 :
                upward(cast_error);
            if (!std::isfinite(center+radius))
                throw std::runtime_error(
                    "universal owner ray does not fit binary64 intervals");
            if (axis==0) {
                output.owner_rays[vertex].exact.x=exact;
                output.owner_rays[vertex].value.x=center;
                output.owner_rays[vertex].radius.x=radius;
            } else if (axis==1) {
                output.owner_rays[vertex].exact.y=exact;
                output.owner_rays[vertex].value.y=center;
                output.owner_rays[vertex].radius.y=radius;
            } else {
                output.owner_rays[vertex].exact.z=exact;
                output.owner_rays[vertex].value.z=center;
                output.owner_rays[vertex].radius.z=radius;
            }
        }
    output.projective_scale.resize(carrier.vertex_count);
    for (std::size_t vertex=0;vertex<carrier.vertex_count;++vertex)
        output.projective_scale[vertex]=decode_atlas512_record(
            bytes,scalar_base+69*(3*carrier.vertex_count+vertex));
    const std::size_t target_base=
        scalar_base+69*carrier.global_value_count;
    output.cells.resize(carrier.cell_count);
    for (int coordinate=0;coordinate<4;++coordinate)
        for (int corner=0;corner<3;++corner)
            for (std::size_t cell_index=0;
                 cell_index<carrier.cell_count;++cell_index) {
                const std::size_t value_index=
                    (static_cast<std::size_t>(coordinate)*3+corner)*
                        carrier.cell_count+cell_index;
                output.cells[cell_index].exact_target[corner][coordinate]=
                    decode_atlas512_record(
                        bytes,target_base+69*value_index);
            }
    const std::size_t expansion_base=
        target_base+69*carrier.target_value_count;
    const std::size_t expansion_group_bytes=3*9*carrier.cell_count*8;
    for (std::size_t cell_index=0;cell_index<carrier.cell_count;++cell_index) {
        DecodedCarrierCell& cell=output.cells[cell_index];
        cell.source_exponent=decode_big_endian_int32(
            bytes,4*cell_index);
        cell.gamma_exponent=decode_big_endian_int32(
            bytes,4*carrier.cell_count+4*cell_index);
        for (int group=0;group<2;++group)
            for (int row=0;row<3;++row)
                for (int column=0;column<3;++column) {
                    const std::size_t value_index=
                        (static_cast<std::size_t>(row)*3+column)*
                            carrier.cell_count+cell_index;
                    const std::size_t group_base=expansion_base+
                        static_cast<std::size_t>(group)*
                            expansion_group_bytes;
                    const double high=decode_big_endian_double(
                        bytes,group_base+8*value_index);
                    const double low=decode_big_endian_double(
                        bytes,group_base+8*(9*carrier.cell_count+
                                           value_index));
                    const double stored_radius=decode_big_endian_double(
                        bytes,group_base+8*(18*carrier.cell_count+
                                           value_index));
                    if (stored_radius<0.0)
                        throw std::runtime_error(
                            "universal carrier expansion has a negative radius");
                    const long double wide=
                        static_cast<long double>(high)+low;
                    const double center=static_cast<double>(wide);
                    const double total_radius=stored_radius+
                        static_cast<double>(std::abs(
                            wide-static_cast<long double>(center)));
                    const double radius=total_radius==0.0 ? 0.0 :
                        upward(total_radius);
                    if (group==0) {
                        cell.source(row,column)=center;
                        cell.source_radius(row,column)=radius;
                    } else {
                        cell.gamma(row,column)=center;
                        cell.gamma_radius(row,column)=radius;
                    }
                }
    }
    return output;
}

struct PreparedOwnerFace {
    int index=-1;
    std::array<int,3> vertices{-1,-1,-1};
    std::array<AtlasVec3,3> exact_ray{};
    std::array<AtlasVec3,3> exact_adjugate_row{};
    AtlasScalar exact_determinant=0;
    Eigen::Vector3d box_lower=Eigen::Vector3d::Zero();
    Eigen::Vector3d box_upper=Eigen::Vector3d::Zero();
};

std::vector<PreparedOwnerFace> prepare_owner_faces(
    const FactorizedMap& map,const DecodedUniversalCarrier& carrier) {
    std::vector<PreparedOwnerFace> output(
        map.final_intrinsic_mesh.faces.size());
    for (int face_index=0;
         face_index<static_cast<int>(output.size());++face_index) {
        PreparedOwnerFace& face=output[face_index];
        face.index=face_index;
        face.vertices=map.final_intrinsic_mesh.faces[face_index];
        for (int column=0;column<3;++column) {
            const int vertex=face.vertices[column];
            if (vertex<0 ||
                vertex>=static_cast<int>(carrier.owner_rays.size()))
                throw std::runtime_error(
                    "final owner face has an invalid vertex index");
            face.exact_ray[column]=
                carrier.owner_rays[vertex].exact;
            if (!(atlas_norm(face.exact_ray[column])>0))
                throw std::runtime_error(
                    "universal owner ray is exactly zero");
        }
        face.exact_adjugate_row={
            atlas_cross(face.exact_ray[1],face.exact_ray[2]),
            atlas_cross(face.exact_ray[2],face.exact_ray[0]),
            atlas_cross(face.exact_ray[0],face.exact_ray[1])};
        face.exact_determinant=atlas_dot(
            face.exact_ray[0],face.exact_adjugate_row[0]);
        if (face.exact_determinant==0)
            throw std::runtime_error(
                "universal owner face exact determinant is zero");

        // The dual positive-cone normal, rather than the vertex average, is
        // guaranteed to place every ray of any nonsingular owner cone in one
        // open hemisphere.  Multiplication by sign(det R) avoids an inverse:
        // each exact support is |det R|.
        const AtlasScalar orientation=
            face.exact_determinant>0 ? AtlasScalar(1) : AtlasScalar(-1);
        const AtlasVec3 cap_normal=orientation*(
            face.exact_adjugate_row[0]+face.exact_adjugate_row[1]+
            face.exact_adjugate_row[2]);
        const AtlasScalar cap_normal_norm=atlas_norm(cap_normal);
        if (!(cap_normal_norm>0))
            throw std::runtime_error(
                "universal owner face lacks an exact spherical cap center");
        AtlasScalar cap_cosine=1;
        for (int column=0;column<3;++column) {
            const AtlasScalar dual_support=atlas_dot(
                cap_normal,face.exact_ray[column]);
            if (!(dual_support>0))
                throw std::runtime_error(
                    "universal owner face lacks exact positive dual support");
            const AtlasScalar ray_norm=
                atlas_norm(face.exact_ray[column]);
            const AtlasScalar normalized_support=dual_support/
                (cap_normal_norm*ray_norm);
            if (!(normalized_support>0))
                throw std::runtime_error(
                    "universal owner face leaves its exact dual hemisphere");
            cap_cosine=std::min(cap_cosine,normalized_support);
        }
        cap_cosine=std::min(cap_cosine,AtlasScalar(1));
        if (!(cap_cosine>0))
            throw std::runtime_error(
                "universal owner face lacks a convex hemispherical cap");
        const AtlasScalar cap_sine=sqrt(std::max(
            AtlasScalar(0),AtlasScalar(1)-cap_cosine*cap_cosine));
        const std::array<AtlasScalar,3> cap_coordinate{
            cap_normal.x/cap_normal_norm,
            cap_normal.y/cap_normal_norm,
            cap_normal.z/cap_normal_norm};
        for (int axis=0;axis<3;++axis) {
            const AtlasScalar axial=cap_coordinate[axis];
            const AtlasScalar transverse=sqrt(std::max(
                AtlasScalar(0),AtlasScalar(1)-axial*axial));
            const AtlasScalar exact_upper=axial>=cap_cosine ?
                AtlasScalar(1) :
                axial*cap_cosine+transverse*cap_sine;
            const AtlasScalar exact_lower=-axial>=cap_cosine ?
                AtlasScalar(-1) :
                axial*cap_cosine-transverse*cap_sine;
            face.box_upper[axis]=std::min(
                1.0,atlas_cast_interval(exact_upper).upper);
            face.box_lower[axis]=std::max(
                -1.0,atlas_cast_interval(exact_lower).lower);
            // normalize_unit_query returns a binary64 ray whose Euclidean
            // norm can differ from one by the fixed public unit-query gate.
            // Expand the pruning-only box by that same radial envelope.
            face.box_upper[axis]=upward(
                face.box_upper[axis]+unit_query_tolerance);
            face.box_lower[axis]=downward(
                face.box_lower[axis]-unit_query_tolerance);
        }
    }
    return output;
}

struct OwnerFaceIndexNode {
    Eigen::Vector3d lower=Eigen::Vector3d::Zero();
    Eigen::Vector3d upper=Eigen::Vector3d::Zero();
    int left=-1;
    int right=-1;
    std::size_t begin=0;
    std::size_t count=0;
};

struct OwnerFaceIndex {
    std::vector<int> order;
    std::vector<OwnerFaceIndexNode> node;
};

int build_owner_face_index_node(
    OwnerFaceIndex& index,const std::vector<PreparedOwnerFace>& faces,
    std::size_t begin,std::size_t end) {
    OwnerFaceIndexNode node;
    node.lower=Eigen::Vector3d::Constant(
        std::numeric_limits<double>::infinity());
    node.upper=Eigen::Vector3d::Constant(
        -std::numeric_limits<double>::infinity());
    for (std::size_t item=begin;item<end;++item) {
        const PreparedOwnerFace& face=faces[index.order[item]];
        node.lower=node.lower.cwiseMin(face.box_lower);
        node.upper=node.upper.cwiseMax(face.box_upper);
    }
    const int node_index=static_cast<int>(index.node.size());
    index.node.push_back(node);
    if (end-begin<=8) {
        index.node[node_index].begin=begin;
        index.node[node_index].count=end-begin;
        return node_index;
    }
    const Eigen::Vector3d extent=node.upper-node.lower;
    int axis=0;
    if (extent[1]>extent[axis]) axis=1;
    if (extent[2]>extent[axis]) axis=2;
    const std::size_t middle=begin+(end-begin)/2;
    std::nth_element(
        index.order.begin()+static_cast<std::ptrdiff_t>(begin),
        index.order.begin()+static_cast<std::ptrdiff_t>(middle),
        index.order.begin()+static_cast<std::ptrdiff_t>(end),
        [&](int first,int second) {
            const double first_center=
                faces[first].box_lower[axis]+faces[first].box_upper[axis];
            const double second_center=
                faces[second].box_lower[axis]+faces[second].box_upper[axis];
            if (first_center!=second_center)
                return first_center<second_center;
            return first<second;
        });
    index.node[node_index].left=build_owner_face_index_node(
        index,faces,begin,middle);
    index.node[node_index].right=build_owner_face_index_node(
        index,faces,middle,end);
    return node_index;
}

OwnerFaceIndex build_owner_face_index(
    const std::vector<PreparedOwnerFace>& faces) {
    if (faces.empty())
        throw std::runtime_error(
            "universal owner face index is empty");
    OwnerFaceIndex result;
    result.order.resize(faces.size());
    std::iota(result.order.begin(),result.order.end(),0);
    build_owner_face_index_node(result,faces,0,result.order.size());
    return result;
}

struct PreparedEvaluationCell {
    std::size_t index=0;
    int input_face=-1;
    int final_face=-1;
    Eigen::Matrix3d source=Eigen::Matrix3d::Zero();
    Eigen::Matrix3d source_inverse=Eigen::Matrix3d::Zero();
    Eigen::Matrix3d target=Eigen::Matrix3d::Zero();
    Eigen::Matrix3d target_radius=Eigen::Matrix3d::Zero();
    Eigen::Matrix3d target_inverse=Eigen::Matrix3d::Zero();
    Eigen::Matrix3d target_inverse_radius=Eigen::Matrix3d::Zero();
    std::array<AtlasVec3,3> target_adjugate_row{};
    AtlasScalar exact_target_determinant=0;
    Eigen::Vector3d target_w=Eigen::Vector3d::Zero();
    Eigen::Vector3d target_w_radius=Eigen::Vector3d::Zero();
    double source_determinant=0.0;
    double source_determinant_lower=0.0;
    double source_determinant_upper=0.0;
    Interval target_determinant{};
    double target_determinant_value=0.0;
    double source_determinant_margin=0.0;
    double target_determinant_margin=0.0;
    double target_inverse_residual=0.0;
    double source_doubled_area=0.0;
    double source_doubled_area_lower=0.0;
    double source_doubled_area_upper=0.0;
    double target_shared_scale=0.0;
    double twofold_error_bound=0.0;
    std::array<std::array<bool,3>,3> zero_owner_support{};
};

std::array<double,3> normalize_barycentric(
    const std::array<double,3>& input,const char* label) {
    const double sum=input[0]+input[1]+input[2];
    const double magnitude=std::abs(input[0])+std::abs(input[1])+
                           std::abs(input[2]);
    if (!std::isfinite(sum+magnitude) || !(sum>0.0) ||
        std::abs(sum-1.0)>barycentric_tolerance*std::max(1.0,magnitude))
        throw std::invalid_argument(std::string(label)+
                                    " barycentric sum is not one");
    std::array<double,3> output{};
    for (int coordinate=0;coordinate<3;++coordinate) {
        output[coordinate]=input[coordinate]/sum;
        if (!std::isfinite(output[coordinate]) ||
            output[coordinate]<-barycentric_tolerance ||
            output[coordinate]>1.0+barycentric_tolerance)
            throw std::invalid_argument(std::string(label)+
                                        " barycentric coordinate is outside the triangle");
        if (output[coordinate]<0.0) output[coordinate]=0.0;
        if (output[coordinate]>1.0) output[coordinate]=1.0;
    }
    const double corrected_sum=output[0]+output[1]+output[2];
    for (double& coordinate:output) coordinate/=corrected_sum;
    return output;
}

Vec3 normalize_unit_query(Vec3 input) {
    const double radius=norm(input);
    if (!std::isfinite(radius) ||
        std::abs(radius-1.0)>unit_query_tolerance)
        throw std::invalid_argument(
            "inverse precenter query is not a unit direction");
    const Vec3 output=(1.0/radius)*input;
    const double output_radius=norm(output);
    if (!std::isfinite(output_radius) ||
        std::abs(output_radius-1.0)>unit_query_tolerance)
        throw std::runtime_error(
            "normalized inverse query lacks its radial envelope");
    return output;
}

void validate_precenter_map(const FactorizedMap& map) {
    if (map.format_version!=8)
        throw std::invalid_argument(
            "bidirectional evaluation requires a version-8 factorized map");
    if (!map.mobius_translation_centers.empty() ||
        !map.mobius_translation_center_corrections.empty() ||
        map.mobius_original_translation_moves!=0 ||
        map.mobius_translation_collapse_applied)
        throw std::invalid_argument(
            "bidirectional evaluation requires an uncentered precenter map");
    for (const std::string& coordinate:
         map.mobius_translation_center_binary512)
        if (ChargeScalar(coordinate)!=0)
            throw std::invalid_argument(
                "precenter map retains a nonzero exact Mobius center");
    if (map.common_refinement.empty())
        throw std::invalid_argument(
            "version-8 factorized map has no common-refinement cells");
    if (map.normalized_input.faces.empty() ||
        map.final_intrinsic_mesh.faces.empty())
        throw std::invalid_argument(
            "factorized map is missing its source or final triangulation");
}

PreparedEvaluationCell prepare_evaluation_cell(
    const FactorizedMap& map,std::size_t cell_index,
    const PreparedOwnerFace& owner_face,
    const DecodedUniversalCarrier& carrier) {
    const RefinementTriangle& triangle=map.common_refinement[cell_index];
    PreparedEvaluationCell cell;
    cell.index=cell_index;
    cell.input_face=triangle.input_face;
    cell.final_face=triangle.final_face;
    if (cell.input_face<0 ||
        cell.input_face>=static_cast<int>(map.normalized_input.faces.size()) ||
        cell.final_face<0 ||
        cell.final_face>=static_cast<int>(map.final_intrinsic_mesh.faces.size()))
        throw std::runtime_error(
            "common-refinement cell has an invalid source or final face");

    for (int column=0;column<3;++column) {
        const auto& homogeneous=triangle.source_homogeneous[column];
        const double sigma=homogeneous[0]+homogeneous[1]+homogeneous[2];
        if (!(sigma>0.0) || !std::isfinite(sigma))
            throw std::runtime_error(
                "common-refinement source column has a non-positive gauge");
        for (int row=0;row<3;++row) {
            cell.source(row,column)=homogeneous[row]/sigma;
            if (!std::isfinite(cell.source(row,column)) ||
                cell.source(row,column)<-barycentric_tolerance ||
                cell.source(row,column)>1.0+barycentric_tolerance)
                throw std::runtime_error(
                    "common-refinement source column left its input face");
        }
    }
    const DecodedCarrierCell& cold=carrier.cells[cell_index];
    std::array<Interval,3> cold_source_sigma{};
    for (int column=0;column<3;++column) {
        Interval sigma{0.0,0.0};
        std::array<Interval,3> component{};
        for (int row=0;row<3;++row) {
            component[row]=centered_interval(
                cold.source(row,column),cold.source_radius(row,column));
            if (component[row].lower<0.0)
                throw std::runtime_error(
                    "cold source carrier has a negative lower bound");
            sigma=interval_add(sigma,component[row]);
        }
        if (!(sigma.lower>0.0))
            throw std::runtime_error(
                "cold source carrier column has no positive mass");
        cold_source_sigma[column]=sigma;
        for (int row=0;row<3;++row) {
            const Interval normalized=interval_divide_positive(
                component[row],sigma);
            if (cell.source(row,column)<normalized.lower ||
                cell.source(row,column)>normalized.upper)
                throw std::runtime_error(
                    "hot source column disagrees with the cold carrier");
        }
    }
    const std::array<AtlasVec3,3> exact_source_column{{
        {AtlasScalar(cell.source(0,0)),AtlasScalar(cell.source(1,0)),
         AtlasScalar(cell.source(2,0))},
        {AtlasScalar(cell.source(0,1)),AtlasScalar(cell.source(1,1)),
         AtlasScalar(cell.source(2,1))},
        {AtlasScalar(cell.source(0,2)),AtlasScalar(cell.source(1,2)),
         AtlasScalar(cell.source(2,2))}}};
    const AtlasScalar exact_source_determinant=atlas_dot(
        exact_source_column[0],
        atlas_cross(exact_source_column[1],exact_source_column[2]));
    const Interval source_determinant_interval=
        atlas_cast_interval(exact_source_determinant);
    cell.source_determinant=
        exact_source_determinant.convert_to<double>();
    const double source_product=column_norm_product(cell.source);
    cell.source_determinant_lower=source_determinant_interval.lower;
    cell.source_determinant_upper=source_determinant_interval.upper;
    cell.source_determinant_margin=
        cell.source_determinant_lower/source_product;
    if (!(cell.source_determinant>0.0) ||
        !(cell.source_determinant_lower>0.0) ||
        !(cell.source_determinant_margin>normalized_margin_gate))
        throw std::runtime_error(
            "common-refinement source matrix is reversed, singular, or uncertified");
    cell.source_inverse=cell.source.inverse();
    if (!cell.source_inverse.allFinite() ||
        (cell.source*cell.source_inverse-Eigen::Matrix3d::Identity())
                .cwiseAbs().maxCoeff()>public_roundtrip_gate)
        throw std::runtime_error(
            "common-refinement source inverse failed its residual gate");

    double target_shared_scale=0.0;
    for (int column=0;column<3;++column) {
        for (int row=0;row<4;++row) {
            const double high=vector_component(
                triangle.target_shadow_high[column],row);
            const double correction=vector_component(
                triangle.target_shadow_correction[column],row);
            const double residual=vector_component(
                triangle.target_shadow_residual[column],row);
            if (!std::isfinite(high+correction+residual) || residual<0.0)
                throw std::runtime_error(
                    "common-refinement target interval is invalid");
            const AtlasScalar& exact=cold.exact_target[column][row];
            const AtlasScalar hot_center=
                AtlasScalar(high)+AtlasScalar(correction);
            const AtlasScalar hot_radius=AtlasScalar(residual);
            if (exact<hot_center-hot_radius ||
                exact>hot_center+hot_radius)
                throw std::runtime_error(
                    "exact target escaped the paired hot shadow enclosure");
            const double center=exact.convert_to<double>();
            const double cast_error=atlas_cast_radius(exact,center);
            if (!std::isfinite(center+cast_error))
                throw std::runtime_error(
                    "exact target does not fit a binary64 enclosure");
            if (row<3) {
                cell.target(row,column)=center;
                cell.target_radius(row,column)=cast_error;
            } else {
                cell.target_w[column]=center;
                cell.target_w_radius[column]=cast_error;
            }
            target_shared_scale=std::max(
                target_shared_scale,std::abs(center)+cast_error);
        }
    }
    if (!(target_shared_scale>0.0) || !std::isfinite(target_shared_scale))
        throw std::runtime_error(
            "common-refinement target cell has a zero shared gauge");
    cell.target_shared_scale=target_shared_scale;
    for (int column=0;column<3;++column)
        if (!(cell.target_w[column]-cell.target_w_radius[column]>0.0))
            throw std::runtime_error(
                "common-refinement target interval left the positive cone");
    if (!std::isfinite(triangle.target_shadow_twofold_error_bound) ||
        triangle.target_shadow_twofold_error_bound<0.0)
        throw std::runtime_error(
            "common-refinement target Twofold bound is invalid");
    // The exact record supersedes the hot Twofold evaluation view.
    cell.twofold_error_bound=0.0;
    const std::array<AtlasVec3,3> exact_target_column{{
        {cold.exact_target[0][0],cold.exact_target[0][1],
         cold.exact_target[0][2]},
        {cold.exact_target[1][0],cold.exact_target[1][1],
         cold.exact_target[1][2]},
        {cold.exact_target[2][0],cold.exact_target[2][1],
         cold.exact_target[2][2]}}};
    const AtlasScalar exact_target_determinant=atlas_dot(
        exact_target_column[0],
        atlas_cross(exact_target_column[1],exact_target_column[2]));
    cell.exact_target_determinant=exact_target_determinant;
    cell.target_adjugate_row={
        atlas_cross(exact_target_column[1],exact_target_column[2]),
        atlas_cross(exact_target_column[2],exact_target_column[0]),
        atlas_cross(exact_target_column[0],exact_target_column[1])};
    cell.target_determinant=
        atlas_cast_interval(exact_target_determinant);
    cell.target_determinant_value=
        exact_target_determinant.convert_to<double>();
    double target_abs_lower=0.0,target_abs_upper=0.0;
    if (cell.target_determinant.lower>0.0) {
        target_abs_lower=cell.target_determinant.lower;
        target_abs_upper=cell.target_determinant.upper;
    } else if (cell.target_determinant.upper<0.0) {
        target_abs_lower=-cell.target_determinant.upper;
        target_abs_upper=-cell.target_determinant.lower;
    } else {
        throw std::runtime_error(
            "common-refinement target determinant interval contains zero");
    }
    if (owner_face.index!=cell.final_face ||
        (owner_face.exact_determinant>0)!=
            (cell.target_determinant_value>0.0))
        throw std::runtime_error(
            "common-refinement target orientation disagrees with its final face");
    // The cold Gamma coefficients are the authoritative owner-cone support.
    // Their nonnegative intervals prove containment, and exact zero intervals
    // retain owner-edge/vertex ancestry.  Replaying those coefficients through
    // the cold universal rays/scales must enclose the serialized exact target;
    // that same exact record was checked against the paired hot shadow above.
    AtlasScalar face_scale=carrier.projective_scale[
        owner_face.vertices[0]];
    for (int basis=1;basis<3;++basis)
        face_scale=std::min(face_scale,carrier.projective_scale[
            owner_face.vertices[basis]]);
    std::array<Interval,3> attenuation{};
    for (int basis=0;basis<3;++basis) {
        const AtlasScalar exact=exp(-(
            carrier.projective_scale[owner_face.vertices[basis]]-
            face_scale));
        const double center=exact.convert_to<double>();
        const double cast_error=atlas_cast_radius(exact,center);
        attenuation[basis]=centered_interval(
            center,cast_error);
        if (!(attenuation[basis].lower>0.0))
            throw std::runtime_error(
                "cold projective attenuation lacks a positive interval");
    }
    // build_common_refinement scales wide.gamma in place before forming the
    // target numerator.  The serialized Gamma and that numerator therefore
    // already share the Gamma gauge; only the serialized source denominator
    // and the paired hot-shadow gauge remain to be undone here.
    const long long replay_exponent=-static_cast<long long>(
        cold.source_exponent)-static_cast<long long>(
            triangle.target_shadow_power_of_two_exponent);
    if (replay_exponent<std::numeric_limits<int>::min() ||
        replay_exponent>std::numeric_limits<int>::max())
        throw std::runtime_error(
            "cold target replay exponent is outside the int range");
    const double replay_scale=std::ldexp(
        1.0,static_cast<int>(replay_exponent));
    if (!(replay_scale>0.0) || !std::isfinite(replay_scale))
        throw std::runtime_error(
            "cold target replay scale is not finite and positive");
    for (int corner=0;corner<3;++corner) {
        std::array<Interval,3> gamma{};
        Interval gamma_sum{0.0,0.0};
        for (int basis=0;basis<3;++basis) {
            gamma[basis]=centered_interval(
                cold.gamma(basis,corner),
                cold.gamma_radius(basis,corner));
            if (gamma[basis].lower<0.0)
                throw std::runtime_error(
                    "cold Gamma carrier has a negative lower bound");
            cell.zero_owner_support[corner][basis]=
                gamma[basis].lower==0.0 && gamma[basis].upper==0.0;
            gamma_sum=interval_add(gamma_sum,gamma[basis]);
        }
        if (!(gamma_sum.lower>0.0))
            throw std::runtime_error(
                "cold Gamma carrier column has no positive support");
        std::array<Interval,4> numerator{
            Interval{0.0,0.0},Interval{0.0,0.0},
            Interval{0.0,0.0},Interval{0.0,0.0}};
        for (int basis=0;basis<3;++basis) {
            const Interval weight=interval_multiply(
                gamma[basis],attenuation[basis]);
            numerator[3]=interval_add(numerator[3],weight);
            for (int coordinate=0;coordinate<3;++coordinate) {
                const int vertex=owner_face.vertices[basis];
                const UniversalOwnerRay& ray=carrier.owner_rays[vertex];
                const Interval ray_component=centered_interval(
                    vector_component(ray.value,coordinate),
                    vector_component(ray.radius,coordinate));
                numerator[coordinate]=interval_add(
                    numerator[coordinate],
                    interval_multiply(weight,ray_component));
            }
        }
        for (int coordinate=0;coordinate<4;++coordinate) {
            Interval expected=interval_divide_positive(
                numerator[coordinate],cold_source_sigma[corner]);
            expected=interval_multiply(
                expected,{replay_scale,replay_scale});
            if (!std::isfinite(expected.lower+expected.upper))
                throw std::runtime_error(
                    "cold target replay produced a non-finite interval");
            const AtlasScalar& exact=
                cold.exact_target[corner][coordinate];
            if (exact<AtlasScalar(expected.lower) ||
                exact>AtlasScalar(expected.upper)) {
                std::ostringstream message;
                message << std::setprecision(17)
                        << "common-refinement cell " << cell_index
                        << " corner " << corner << " coordinate "
                        << coordinate
                        << " exact target escaped the cold Gamma/source "
                           "replay interval ["
                        << expected.lower << ',' << expected.upper
                        << "] source exponent " << cold.source_exponent
                        << " shadow exponent "
                        << triangle.target_shadow_power_of_two_exponent;
                throw std::runtime_error(message.str());
            }
        }
    }
    const double target_product=
        (cell.target.col(0).norm()+cell.target_radius.col(0).norm())*
        (cell.target.col(1).norm()+cell.target_radius.col(1).norm())*
        (cell.target.col(2).norm()+cell.target_radius.col(2).norm());
    cell.target_determinant_margin=target_abs_lower/target_product;
    if (!(target_product>0.0) ||
        !(cell.target_determinant_margin>normalized_margin_gate))
        throw std::runtime_error(
            "common-refinement target matrix lacks a determinant margin");
    for (int row=0;row<3;++row) {
        const std::array<AtlasScalar,3> exact_inverse_row{
            cell.target_adjugate_row[row].x/
                cell.exact_target_determinant,
            cell.target_adjugate_row[row].y/
                cell.exact_target_determinant,
            cell.target_adjugate_row[row].z/
                cell.exact_target_determinant};
        for (int column=0;column<3;++column) {
            const AtlasScalar& exact=exact_inverse_row[column];
            const double center=exact.convert_to<double>();
            cell.target_inverse(row,column)=center;
            cell.target_inverse_radius(row,column)=
                atlas_cast_radius(exact,center);
        }
    }
    if (!cell.target_inverse.allFinite() ||
        (cell.target*cell.target_inverse-Eigen::Matrix3d::Identity())
                .cwiseAbs().maxCoeff()>public_roundtrip_gate)
        throw std::runtime_error(
            "common-refinement target inverse failed its residual gate");
    cell.target_inverse_residual=0.0;
    for (int row=0;row<3;++row) {
        double row_residual=0.0;
        for (int column=0;column<3;++column) {
            Interval product{0.0,0.0};
            for (int inner=0;inner<3;++inner)
                product=interval_add(product,interval_multiply(
                    centered_interval(
                        cell.target_inverse(row,inner),
                        cell.target_inverse_radius(row,inner)),
                    centered_interval(
                        cell.target(inner,column),
                        cell.target_radius(inner,column))));
            product=interval_subtract(
                product,{row==column ? 1.0 : 0.0,
                         row==column ? 1.0 : 0.0});
            row_residual+=std::max(
                std::abs(product.lower),std::abs(product.upper));
        }
        cell.target_inverse_residual=std::max(
            cell.target_inverse_residual,row_residual);
    }
    if (!std::isfinite(cell.target_inverse_residual) ||
        !(cell.target_inverse_residual<1.0))
        throw std::runtime_error(
            "common-refinement target inverse interval has rho at least one");

    const auto source_face=map.normalized_input.faces[cell.input_face];
    for (int vertex:source_face)
        if (vertex<0 ||
            vertex>=static_cast<int>(map.normalized_input.vertices.size()))
            throw std::runtime_error(
                "source face has an invalid vertex index");
    const Vec3 a=map.normalized_input.vertices[source_face[0]];
    const Vec3 b=map.normalized_input.vertices[source_face[1]];
    const Vec3 c=map.normalized_input.vertices[source_face[2]];
    const AtlasVec3 exact_a{
        AtlasScalar(a.x),AtlasScalar(a.y),AtlasScalar(a.z)};
    const AtlasVec3 exact_b{
        AtlasScalar(b.x),AtlasScalar(b.y),AtlasScalar(b.z)};
    const AtlasVec3 exact_c{
        AtlasScalar(c.x),AtlasScalar(c.y),AtlasScalar(c.z)};
    const AtlasScalar exact_source_doubled_area=atlas_norm(
        atlas_cross(exact_b-exact_a,exact_c-exact_a));
    const Interval source_area_interval=
        atlas_cast_interval(exact_source_doubled_area);
    cell.source_doubled_area=
        exact_source_doubled_area.convert_to<double>();
    const double edge_scale=std::max({norm(b-a),norm(c-a),norm(c-b)});
    cell.source_doubled_area_lower=source_area_interval.lower;
    cell.source_doubled_area_upper=source_area_interval.upper;
    if (!std::isfinite(cell.source_doubled_area+edge_scale) ||
        !(cell.source_doubled_area_lower>0.0) ||
        !(cell.source_doubled_area_lower>
            normalized_margin_gate*edge_scale*edge_scale))
        throw std::runtime_error(
            "source physical face lacks a strict area margin");
    (void)target_abs_upper;
    return cell;
}

struct PreparedEvaluationMap {
    DecodedUniversalCarrier carrier;
    std::vector<PreparedOwnerFace> owner_face;
    OwnerFaceIndex owner_index;
    std::vector<PreparedEvaluationCell> cell;
    std::vector<std::vector<std::size_t>> cells_by_input_face;
    std::vector<std::vector<std::size_t>> cells_by_final_face;
    std::vector<std::vector<int>> owner_faces_by_vertex;
    std::unordered_map<std::uint64_t,std::vector<int>> owner_faces_by_edge;
};

PreparedEvaluationMap prepare_evaluation_map(
    const FactorizedMap& map) {
    validate_precenter_map(map);
    PreparedEvaluationMap output;
    output.carrier=decode_universal_carrier(map);
    output.owner_face=prepare_owner_faces(map,output.carrier);
    output.owner_index=build_owner_face_index(output.owner_face);
    output.cell.reserve(map.common_refinement.size());
    output.cells_by_input_face.resize(map.normalized_input.faces.size());
    output.cells_by_final_face.resize(map.final_intrinsic_mesh.faces.size());
    output.owner_faces_by_vertex.resize(
        map.final_intrinsic_mesh.vertices.size());
    for (std::size_t index=0;index<map.common_refinement.size();++index) {
        const int final_face=map.common_refinement[index].final_face;
        if (final_face<0 ||
            final_face>=static_cast<int>(output.owner_face.size()))
            throw std::runtime_error(
                "common-refinement cell has an invalid final face");
        output.cell.push_back(prepare_evaluation_cell(
            map,index,output.owner_face[final_face],output.carrier));
    }
    for (std::size_t index=0;index<output.cell.size();++index) {
        output.cells_by_input_face[output.cell[index].input_face]
            .push_back(index);
        output.cells_by_final_face[output.cell[index].final_face]
            .push_back(index);
    }
    for (int face_index=0;
         face_index<static_cast<int>(output.owner_face.size());++face_index) {
        const auto vertices=output.owner_face[face_index].vertices;
        for (int vertex:vertices)
            output.owner_faces_by_vertex[vertex].push_back(face_index);
        for (int edge=0;edge<3;++edge)
            output.owner_faces_by_edge[edge_key(
                vertices[edge],vertices[(edge+1)%3])].push_back(face_index);
    }
    for (auto& incident:output.owner_faces_by_vertex)
        std::sort(incident.begin(),incident.end());
    for (auto& [key,incident]:output.owner_faces_by_edge) {
        (void)key;
        std::sort(incident.begin(),incident.end());
    }
    return output;
}

struct LocatedOwnerFaces {
    std::vector<int> faces;
    int stratum_dimension=-1;
    std::array<int,3> stratum_vertices{-1,-1,-1};
    std::array<double,3> stratum_weights{};
    std::array<double,3> stratum_weight_error{};
};

struct OwnerLocationCandidate {
    int face=-1;
    bool interior=false;
    int stratum_dimension=-1;
    std::array<int,3> stratum_vertices{-1,-1,-1};
    std::array<double,3> stratum_weights{};
    std::array<double,3> stratum_weight_error{};
};

bool point_in_box(const Eigen::Vector3d& point,
                  const Eigen::Vector3d& lower,
                  const Eigen::Vector3d& upper) {
    for (int axis=0;axis<3;++axis)
        if (point[axis]<lower[axis] || point[axis]>upper[axis])
            return false;
    return true;
}

std::vector<int> indexed_owner_face_candidates(
    const PreparedEvaluationMap& prepared,const Eigen::Vector3d& query) {
    if (prepared.owner_index.node.empty())
        throw std::runtime_error("universal owner face index has no root");
    std::vector<int> output;
    std::vector<int> stack{0};
    while (!stack.empty()) {
        const int node_index=stack.back();
        stack.pop_back();
        if (node_index<0 ||
            node_index>=static_cast<int>(prepared.owner_index.node.size()))
            throw std::runtime_error(
                "universal owner face index has an invalid child");
        const OwnerFaceIndexNode& node=
            prepared.owner_index.node[node_index];
        if (!point_in_box(query,node.lower,node.upper)) continue;
        if (node.count!=0) {
            for (std::size_t item=node.begin;
                 item<node.begin+node.count;++item) {
                const int face=prepared.owner_index.order[item];
                if (point_in_box(query,
                        prepared.owner_face[face].box_lower,
                        prepared.owner_face[face].box_upper))
                    output.push_back(face);
            }
        } else {
            // Reverse push preserves the deterministic left-to-right walk.
            stack.push_back(node.right);
            stack.push_back(node.left);
        }
    }
    std::sort(output.begin(),output.end());
    output.erase(std::unique(output.begin(),output.end()),output.end());
    return output;
}

OwnerLocationCandidate classify_owner_face(
    const PreparedOwnerFace& face,const AtlasVec3& query) {
    std::array<AtlasScalar,3> exact_z{};
    for (int coordinate=0;coordinate<3;++coordinate) {
        exact_z[coordinate]=atlas_dot(
            face.exact_adjugate_row[coordinate],query)/
            face.exact_determinant;
        if (exact_z[coordinate]<0) return {};
    }
    const AtlasScalar exact_z_sum=
        exact_z[0]+exact_z[1]+exact_z[2];
    if (!(exact_z_sum>0)) return {};

    std::vector<std::pair<int,int>> active;
    bool has_zero_support=false;
    for (int coordinate=0;coordinate<3;++coordinate) {
        if (exact_z[coordinate]>0) {
            active.emplace_back(face.vertices[coordinate],coordinate);
        } else if (exact_z[coordinate]==0) {
            has_zero_support=true;
        }
    }
    if (active.empty())
        throw std::runtime_error(
            "universal owner-face candidate has no positive support");
    if (!has_zero_support && active.size()!=3)
        throw std::runtime_error(
            "universal owner-face support classification is inconsistent");

    OwnerLocationCandidate result;
    result.face=face.index;
    result.interior=active.size()==3 && !has_zero_support;
    result.stratum_dimension=static_cast<int>(active.size())-1;
    std::sort(active.begin(),active.end(),
        [](const auto& first,const auto& second) {
            return first.first<second.first;
        });
    AtlasScalar exact_active_sum=0;
    for (const auto [vertex,coordinate]:active) {
        (void)vertex;
        exact_active_sum+=exact_z[coordinate];
    }
    if (!(exact_active_sum>0))
        throw std::runtime_error(
            "universal owner stratum has no positive exact mass");
    for (std::size_t index=0;index<active.size();++index) {
        const auto [vertex,coordinate]=active[index];
        const AtlasScalar exact_weight=
            exact_z[coordinate]/exact_active_sum;
        const double center=exact_weight.convert_to<double>();
        const Interval enclosure=atlas_cast_interval(exact_weight);
        result.stratum_vertices[index]=vertex;
        result.stratum_weights[index]=center;
        result.stratum_weight_error[index]=std::max(
            center-enclosure.lower,enclosure.upper-center);
    }
    return result;
}

LocatedOwnerFaces locate_owner_faces(
    const PreparedEvaluationMap& prepared,const Eigen::Vector3d& query) {
    const AtlasVec3 exact_query{
        AtlasScalar(query[0]),AtlasScalar(query[1]),
        AtlasScalar(query[2])};
    std::vector<OwnerLocationCandidate> candidates;
    for (const int face_index:
        indexed_owner_face_candidates(prepared,query)) {
        OwnerLocationCandidate candidate=classify_owner_face(
            prepared.owner_face[face_index],exact_query);
        if (candidate.face>=0) candidates.push_back(std::move(candidate));
    }
    if (candidates.empty())
        throw std::runtime_error(
            "sphere direction is uncovered by the universal owner index");
    std::vector<std::size_t> interiors;
    for (std::size_t index=0;index<candidates.size();++index)
        if (candidates[index].interior) interiors.push_back(index);
    if (interiors.size()>1 ||
        (interiors.size()==1 && candidates.size()!=1))
        throw std::runtime_error(
            "universal owner-face index found an overlap");

    LocatedOwnerFaces result;
    if (interiors.size()==1) {
        const OwnerLocationCandidate& selected=
            candidates[interiors.front()];
        result.faces={selected.face};
        result.stratum_dimension=2;
        result.stratum_vertices=selected.stratum_vertices;
        result.stratum_weights=selected.stratum_weights;
        result.stratum_weight_error=selected.stratum_weight_error;
        return result;
    }

    const OwnerLocationCandidate& reference=candidates.front();
    if (reference.stratum_dimension<0 ||
        reference.stratum_dimension>1)
        throw std::runtime_error(
            "universal owner boundary lacks an edge or vertex stratum");
    for (const OwnerLocationCandidate& candidate:candidates) {
        if (candidate.interior ||
            candidate.stratum_dimension!=reference.stratum_dimension ||
            candidate.stratum_vertices!=reference.stratum_vertices)
            throw std::runtime_error(
                "universal owner boundary candidates disagree topologically");
        for (int coordinate=0;
             coordinate<=reference.stratum_dimension;++coordinate)
            if (std::abs(candidate.stratum_weights[coordinate]-
                         reference.stratum_weights[coordinate])>
                public_roundtrip_gate+
                candidate.stratum_weight_error[coordinate]+
                reference.stratum_weight_error[coordinate])
                throw std::runtime_error(
                    "universal owner boundary candidates disagree on weights");
        result.faces.push_back(candidate.face);
    }
    std::sort(result.faces.begin(),result.faces.end());
    result.faces.erase(std::unique(result.faces.begin(),result.faces.end()),
                       result.faces.end());
    std::vector<int> expected;
    if (reference.stratum_dimension==0) {
        expected=prepared.owner_faces_by_vertex[
            reference.stratum_vertices[0]];
    } else {
        const auto found=prepared.owner_faces_by_edge.find(edge_key(
            reference.stratum_vertices[0],reference.stratum_vertices[1]));
        if (found!=prepared.owner_faces_by_edge.end()) expected=found->second;
    }
    if (expected.size()<2 || result.faces!=expected)
        throw std::runtime_error(
            "universal owner boundary lacks complete certified adjacency");
    result.stratum_dimension=reference.stratum_dimension;
    result.stratum_vertices=reference.stratum_vertices;
    result.stratum_weights=reference.stratum_weights;
    result.stratum_weight_error=reference.stratum_weight_error;
    return result;
}

bool cell_certifies_owner_boundary(
    const PreparedEvaluationCell& cell,const PreparedOwnerFace& owner,
    const LocatedOwnerFaces& location,const Eigen::Vector3d& alpha,
    const Eigen::Vector3d& alpha_error) {
    if (location.stratum_dimension==2) return true;
    for (int basis=0;basis<3;++basis) {
        bool active_owner_vertex=false;
        for (int index=0;index<=location.stratum_dimension;++index)
            active_owner_vertex=active_owner_vertex ||
                owner.vertices[basis]==location.stratum_vertices[index];
        if (active_owner_vertex) continue;
        for (int corner=0;corner<3;++corner) {
            if (cell.zero_owner_support[corner][basis]) continue;
            if ((alpha-alpha_error)[corner]>normalized_margin_gate ||
                std::abs(alpha[corner])>
                    alpha_error[corner]+barycentric_tolerance)
                return false;
        }
    }
    return true;
}

struct CandidateEvaluation {
    ForwardEvaluation forward;
    Eigen::Vector3d source_barycentric=Eigen::Vector3d::Zero();
    Eigen::Vector3d source_barycentric_error=Eigen::Vector3d::Zero();
    bool interior=false;
    bool boundary_certified=false;
    bool external_source_boundary=false;
};

std::array<double,3> canonical_cell_barycentric(Eigen::Vector3d alpha) {
    for (int coordinate=0;coordinate<3;++coordinate)
        if (alpha[coordinate]<0.0 &&
            alpha[coordinate]>=-barycentric_tolerance)
            alpha[coordinate]=0.0;
    const double sum=alpha.sum();
    if (!(sum>0.0) || !alpha.allFinite())
        throw std::runtime_error("cell barycentric gauge vanished");
    alpha/=sum;
    return {alpha[0],alpha[1],alpha[2]};
}

struct InverseRadialCertificate {
    double z_sum=0.0;
    Interval z_sum_interval{};
    double query_norm=0.0;
    Interval query_norm_interval{};
};

CandidateEvaluation evaluate_prepared_cell(
    const PreparedEvaluationCell& cell,
    const Eigen::Vector3d& input_barycentric,
    const Eigen::Vector3d& alpha,const Eigen::Vector3d& alpha_error,
    bool interior,bool boundary_certified,
    bool external_source_boundary,
    const InverseRadialCertificate* inverse_radial=nullptr) {
    CandidateEvaluation result;
    result.interior=interior;
    result.boundary_certified=boundary_certified;
    result.external_source_boundary=external_source_boundary;
    result.source_barycentric=input_barycentric;
    result.source_barycentric_error=
        cell.source.cwiseAbs()*alpha_error;
    result.source_barycentric_error.array()+=
        16.0*evaluation_epsilon*
        std::max(1.0,input_barycentric.cwiseAbs().maxCoeff());
    Eigen::Vector3d ray=Eigen::Vector3d::Zero();
    for (int coordinate=0;coordinate<3;++coordinate) {
        long double wide=0.0L;
        for (int corner=0;corner<3;++corner)
            wide+=static_cast<long double>(alpha[corner])*
                static_cast<long double>(cell.target(coordinate,corner));
        ray[coordinate]=static_cast<double>(wide);
    }
    Eigen::Vector3d ray_error=
        cell.target_radius*alpha.cwiseAbs()+
        cell.target.cwiseAbs()*alpha_error;
    ray_error.array()+=
        16.0*evaluation_epsilon*cell.target_shared_scale*
        std::max(1.0,alpha.cwiseAbs().sum());
    const double target_w=cell.target_w.dot(alpha);
    const double target_w_error=
        cell.target_w_radius.dot(alpha.cwiseAbs())+
        cell.target_w.cwiseAbs().dot(alpha_error)+
        16.0*evaluation_epsilon*cell.target_shared_scale*
            std::max(1.0,alpha.cwiseAbs().sum());
    if (!(target_w-target_w_error>0.0) ||
        !std::isfinite(target_w+target_w_error))
        throw std::runtime_error(
            "query target homogeneous interval left the positive cone");
    const double ray_error_norm=ray_error.norm();
    const double ray_norm=ray.norm();
    const double ray_norm_lower=downward(ray_norm-ray_error_norm);
    const double ray_norm_upper=upward(ray_norm+ray_error_norm);
    if (!(ray_norm_lower>0.0) || !std::isfinite(ray_norm_upper))
        throw std::runtime_error(
            "common-refinement target ray interval contains the origin");
    const double ray_margin=ray_norm_lower/ray_norm_upper;
    if (!(ray_margin>normalized_margin_gate))
        throw std::runtime_error(
            "common-refinement target ray lacks a normalized margin");
    const Eigen::Vector3d unit=ray/ray_norm;
    if (!unit.allFinite() ||
        std::abs(unit.norm()-1.0)>unit_query_tolerance)
        throw std::runtime_error(
            "common-refinement target radialization left the unit sphere");

    double jacobian_ray_norm=ray_norm;
    Interval jacobian_ray_norm_interval{
        ray_norm_lower,ray_norm_upper};
    if (inverse_radial!=nullptr) {
        jacobian_ray_norm_interval=interval_divide_positive(
            inverse_radial->query_norm_interval,
            inverse_radial->z_sum_interval);
        jacobian_ray_norm=
            inverse_radial->query_norm/inverse_radial->z_sum;
        if (!(jacobian_ray_norm>0.0) ||
            jacobian_ray_norm<jacobian_ray_norm_interval.lower ||
            jacobian_ray_norm>jacobian_ray_norm_interval.upper)
            throw std::runtime_error(
                "inverse radial identity escaped its certified interval");
    }

    double target_abs_lower=0.0,target_abs_upper=0.0;
    if (cell.target_determinant.lower>0.0) {
        target_abs_lower=cell.target_determinant.lower;
        target_abs_upper=cell.target_determinant.upper;
    } else {
        target_abs_lower=-cell.target_determinant.upper;
        target_abs_upper=-cell.target_determinant.lower;
    }
    Interval log_interval=positive_log_interval(
        {target_abs_lower,target_abs_upper});
    log_interval=interval_subtract(log_interval,positive_log_interval(
        {cell.source_determinant_lower,
         cell.source_determinant_upper}));
    log_interval=interval_subtract(log_interval,interval_multiply(
        {3.0,3.0},positive_log_interval(
            jacobian_ray_norm_interval)));
    log_interval=interval_subtract(log_interval,positive_log_interval(
        {cell.source_doubled_area_lower,
         cell.source_doubled_area_upper}));
    const double log_lower=log_interval.lower;
    const double log_upper=log_interval.upper;
    if (!std::isfinite(log_lower+log_upper) || log_upper<log_lower ||
        upward(log_upper-log_lower)>public_log_jacobian_width_gate)
        throw std::runtime_error(
            "pointwise log-area-Jacobian interval exceeds its error gate");

    const double log_jacobian=
        std::log(std::abs(cell.target_determinant_value))-
        std::log(std::abs(cell.source_determinant))-
        3.0*std::log(jacobian_ray_norm)-
        std::log(cell.source_doubled_area);
    if (log_jacobian<log_lower || log_jacobian>log_upper)
        throw std::runtime_error(
            "central log-area Jacobian escaped its certified interval");
    const Eigen::Vector3d recovered=
        cell.source*alpha;
    const double source_roundtrip=(recovered-input_barycentric).norm();
    const Eigen::Vector3d inverse_ray=cell.target_inverse*unit;
    const double inverse_sum=inverse_ray.sum();
    double inverse_roundtrip=std::numeric_limits<double>::infinity();
    if (inverse_sum>0.0 && inverse_ray.allFinite())
        inverse_roundtrip=(inverse_ray/inverse_sum-alpha/alpha.sum()).norm();
    const double roundtrip=std::max(source_roundtrip,inverse_roundtrip);
    if (!std::isfinite(roundtrip) || roundtrip>public_roundtrip_gate)
        throw std::runtime_error(
            "common-refinement point failed its roundtrip gate");

    const double carrier_error=upward(
        2.0*ray_error_norm/ray_norm_lower+
        cell.twofold_error_bound/ray_norm_lower+
        16.0*evaluation_epsilon);
    if (!std::isfinite(carrier_error) || carrier_error>public_roundtrip_gate)
        throw std::runtime_error(
            "common-refinement target carrier exceeds its error gate");

    result.forward.precenter_sphere=eigen_vec3(unit);
    result.forward.log_area_jacobian=log_jacobian;
    result.forward.input_face=cell.input_face;
    result.forward.final_face=cell.final_face;
    result.forward.refinement_cell=cell.index;
    result.forward.cell_barycentric=canonical_cell_barycentric(alpha);
    result.forward.on_boundary=!interior;
    EvaluationCertificate& certificate=result.forward.certificate;
    certificate.certified=true;
    certificate.candidate_cells=1;
    certificate.agreeing_boundary_cells=interior ? 0 : 1;
    certificate.source_determinant_margin=cell.source_determinant_margin;
    certificate.target_determinant_margin=cell.target_determinant_margin;
    certificate.minimum_cell_margin=(alpha-alpha_error).minCoeff();
    certificate.target_ray_margin=ray_margin;
    certificate.target_inverse_residual=cell.target_inverse_residual;
    certificate.carrier_error_bound=carrier_error;
    certificate.roundtrip_error_bound=roundtrip;
    certificate.log_area_jacobian_error_bound=upward(
        std::max(log_jacobian-log_lower,log_upper-log_jacobian)+
        8.0*evaluation_epsilon*std::max(1.0,std::abs(log_jacobian)));
    return result;
}

void require_forward_agreement(const CandidateEvaluation& first,
                               const CandidateEvaluation& second) {
    const Vec3 a=first.forward.precenter_sphere;
    const Vec3 b=second.forward.precenter_sphere;
    const double error=norm(a-b);
    const double allowance=public_roundtrip_gate+
        first.forward.certificate.carrier_error_bound+
        second.forward.certificate.carrier_error_bound;
    if (!std::isfinite(error) || error>allowance)
        throw std::runtime_error(
            "boundary common-refinement candidates disagree");
}

struct SourceStratum {
    int dimension=-1;
    int face=-1;
    std::array<int,3> vertices{-1,-1,-1};
    std::array<double,3> weights{};
    std::array<double,3> weight_error{};
};

SourceStratum source_stratum(const FactorizedMap& map,
                             const CandidateEvaluation& candidate) {
    SourceStratum result;
    const auto face=map.normalized_input.faces[
        candidate.forward.input_face];
    std::vector<std::pair<int,double>> active;
    std::vector<double> active_error;
    for (int corner=0;corner<3;++corner) {
        const double value=candidate.source_barycentric[corner];
        const double error=candidate.source_barycentric_error[corner];
        if (value-error>normalized_margin_gate) {
            active.emplace_back(face[corner],
                                value);
            active_error.push_back(error);
        } else if (std::abs(value)>error+barycentric_tolerance) {
            throw std::runtime_error(
                "inverse source stratum support is unresolved");
        }
    }
    if (active.empty())
        throw std::runtime_error(
            "inverse candidate has no certified source stratum");
    std::vector<std::pair<std::pair<int,double>,double>> ordered;
    for (std::size_t index=0;index<active.size();++index)
        ordered.push_back({active[index],active_error[index]});
    std::sort(ordered.begin(),ordered.end(),
        [](const auto& a,const auto& b) {
            return a.first.first<b.first.first;
        });
    double sum=0.0;
    double sum_error=0.0;
    for (const auto& item:ordered) {
        sum+=item.first.second;
        sum_error+=item.second;
    }
    if (!(sum-sum_error>0.0))
        throw std::runtime_error(
            "inverse source stratum normalization is unresolved");
    result.dimension=static_cast<int>(ordered.size())-1;
    result.face=result.dimension==2 ? candidate.forward.input_face : -1;
    for (std::size_t index=0;index<ordered.size();++index) {
        result.vertices[index]=ordered[index].first.first;
        result.weights[index]=ordered[index].first.second/sum;
        result.weight_error[index]=upward(
            (ordered[index].second*std::abs(sum)+
             std::abs(ordered[index].first.second)*sum_error)/
            ((sum-sum_error)*(sum-sum_error)));
    }
    return result;
}

void require_inverse_agreement(const FactorizedMap& map,
                               const CandidateEvaluation& first,
                               const CandidateEvaluation& second) {
    require_forward_agreement(first,second);
    const SourceStratum a=source_stratum(map,first);
    const SourceStratum b=source_stratum(map,second);
    if (a.dimension!=b.dimension || a.face!=b.face ||
        a.vertices!=b.vertices)
        throw std::runtime_error(
            "inverse boundary candidates occupy different source strata");
    for (int coordinate=0;coordinate<=a.dimension;++coordinate)
        if (std::abs(a.weights[coordinate]-b.weights[coordinate])>
            public_roundtrip_gate+a.weight_error[coordinate]+
                b.weight_error[coordinate])
            throw std::runtime_error(
                "inverse boundary candidates disagree on source weights");
}

CandidateEvaluation select_candidates(
    const FactorizedMap& map,std::vector<CandidateEvaluation> candidates,
    bool inverse) {
    if (candidates.empty())
        throw std::runtime_error(
            "point was not covered by the common refinement");
    std::vector<std::size_t> interiors;
    for (std::size_t index=0;index<candidates.size();++index) {
        if (candidates[index].interior) interiors.push_back(index);
        else if (!candidates[index].boundary_certified)
            throw std::runtime_error(
                "cell membership is neither strict interior nor certified boundary");
    }
    if (interiors.size()>1)
        throw std::runtime_error(
            "point lies in overlapping common-refinement interiors");
    if (interiors.size()==1 && candidates.size()!=1)
        throw std::runtime_error(
            "strict interior overlaps another common-refinement candidate");
    if (candidates.size()==1 && interiors.empty() &&
        (inverse || !candidates.front().external_source_boundary))
        throw std::runtime_error(
            "lone common-refinement boundary candidate lacks certified adjacency");
    for (std::size_t left=0;left<candidates.size();++left)
        for (std::size_t right=left+1;right<candidates.size();++right) {
            if (inverse)
                require_inverse_agreement(
                    map,candidates[left],candidates[right]);
            else
                require_forward_agreement(candidates[left],candidates[right]);
        }
    std::size_t selected=0;
    if (interiors.size()==1) {
        selected=interiors.front();
    } else {
        selected=static_cast<std::size_t>(std::distance(
            candidates.begin(),std::min_element(
                candidates.begin(),candidates.end(),
                [](const CandidateEvaluation& a,const CandidateEvaluation& b) {
                    return a.forward.refinement_cell<
                           b.forward.refinement_cell;
                })));
    }
    CandidateEvaluation output=candidates[selected];
    output.forward.certificate.candidate_cells=candidates.size();
    output.forward.certificate.agreeing_boundary_cells=
        interiors.empty() ? candidates.size() : 0;
    return output;
}

EvaluationCertificate empty_batch_certificate() {
    EvaluationCertificate result;
    result.certified=true;
    result.source_determinant_margin=1.0;
    result.target_determinant_margin=1.0;
    result.minimum_cell_margin=1.0;
    result.target_ray_margin=1.0;
    return result;
}

void accumulate_certificate(EvaluationCertificate& batch,
                            const EvaluationCertificate& query) {
    batch.candidate_cells+=query.candidate_cells;
    batch.agreeing_boundary_cells+=query.agreeing_boundary_cells;
    batch.source_determinant_margin=std::min(
        batch.source_determinant_margin,query.source_determinant_margin);
    batch.target_determinant_margin=std::min(
        batch.target_determinant_margin,query.target_determinant_margin);
    batch.minimum_cell_margin=std::min(
        batch.minimum_cell_margin,query.minimum_cell_margin);
    batch.target_ray_margin=std::min(
        batch.target_ray_margin,query.target_ray_margin);
    batch.target_inverse_residual=std::max(
        batch.target_inverse_residual,query.target_inverse_residual);
    batch.carrier_error_bound=std::max(
        batch.carrier_error_bound,query.carrier_error_bound);
    batch.roundtrip_error_bound=std::max(
        batch.roundtrip_error_bound,query.roundtrip_error_bound);
    batch.log_area_jacobian_error_bound=std::max(
        batch.log_area_jacobian_error_bound,
        query.log_area_jacobian_error_bound);
}

bool certified_external_source_boundary(
    const PreparedEvaluationCell& cell,
    const Eigen::Vector3d& query_barycentric,
    const Eigen::Vector3d& alpha,const Eigen::Vector3d& alpha_error) {
    for (int opposite=0;opposite<3;++opposite) {
        if ((alpha-alpha_error)[opposite]>barycentric_tolerance ||
            (alpha+alpha_error)[opposite]<-barycentric_tolerance)
            continue;
        const int first=(opposite+1)%3;
        const int second=(opposite+2)%3;
        for (int raw=0;raw<3;++raw)
            if (query_barycentric[raw]<=barycentric_tolerance &&
                std::abs(cell.source(raw,first))<=
                    barycentric_tolerance &&
                std::abs(cell.source(raw,second))<=
                    barycentric_tolerance)
                return true;
    }
    return false;
}

}  // namespace

struct PreparedFactorizedMapEvaluator::Impl {
    FactorizedMap map;
    PreparedEvaluationMap prepared;
    EvaluatorPreparationReceipt receipt;

    explicit Impl(FactorizedMap&& input)
        : map(std::move(input)) {
        const auto started=std::chrono::steady_clock::now();
        prepared=prepare_evaluation_map(map);
        receipt.prepare_count=1;
        receipt.prepare_wall_seconds=std::chrono::duration<double>(
            std::chrono::steady_clock::now()-started).count();
        if (!std::isfinite(receipt.prepare_wall_seconds) ||
            receipt.prepare_wall_seconds<0.0)
            throw std::runtime_error(
                "evaluator preparation produced an invalid duration");
    }
};

PreparedFactorizedMapEvaluator::PreparedFactorizedMapEvaluator(
    FactorizedMap&& map)
    : impl_(std::make_unique<const Impl>(std::move(map))) {}

PreparedFactorizedMapEvaluator::~PreparedFactorizedMapEvaluator()=default;

PreparedFactorizedMapEvaluator::PreparedFactorizedMapEvaluator(
    PreparedFactorizedMapEvaluator&&) noexcept=default;

PreparedFactorizedMapEvaluator&
PreparedFactorizedMapEvaluator::operator=(
    PreparedFactorizedMapEvaluator&&) noexcept=default;

ForwardBatch PreparedFactorizedMapEvaluator::evaluate_batch(
    std::span<const SurfaceLocation> queries) const {
    if (!impl_)
        throw std::logic_error("prepared evaluator was moved from");
    const FactorizedMap& map=impl_->map;
    const PreparedEvaluationMap& prepared=impl_->prepared;

    ForwardBatch batch;
    batch.evaluations.reserve(queries.size());
    batch.certificate=empty_batch_certificate();
    for (std::size_t query_index=0;query_index<queries.size();++query_index) {
        try {
            const SurfaceLocation& query=queries[query_index];
            if (query.input_face<0 ||
                query.input_face>=static_cast<int>(
                    map.normalized_input.faces.size()))
                throw std::out_of_range(
                    "input face is outside the factorized map");
            const std::array<double,3> normalized_barycentric=
                normalize_barycentric(query.barycentric,"input");
            const Eigen::Vector3d barycentric{
                normalized_barycentric[0],normalized_barycentric[1],
                normalized_barycentric[2]};
            std::vector<CandidateEvaluation> candidates;
            for (std::size_t prepared_index:
                 prepared.cells_by_input_face[query.input_face]) {
                const PreparedEvaluationCell& cell=
                    prepared.cell[prepared_index];
                const Eigen::Vector3d alpha=
                    cell.source_inverse*barycentric;
                if (!alpha.allFinite())
                    throw std::runtime_error(
                        "source cell solve returned a non-finite coordinate");
                const double solve_residual=
                    (cell.source*alpha-barycentric).cwiseAbs().maxCoeff();
                const double alpha_error_scalar=upward(
                    infinity_norm(cell.source_inverse)*solve_residual+
                    32.0*evaluation_epsilon*
                        std::max(1.0,alpha.cwiseAbs().maxCoeff()));
                const Eigen::Vector3d alpha_error=
                    Eigen::Vector3d::Constant(alpha_error_scalar);
                bool outside=false;
                for (int coordinate=0;coordinate<3;++coordinate)
                    outside=outside ||
                        alpha[coordinate]+alpha_error[coordinate]<
                            -barycentric_tolerance;
                if (outside) continue;
                const bool interior=(alpha-alpha_error).minCoeff()>
                    normalized_margin_gate;
                bool boundary_certified=false;
                for (int coordinate=0;coordinate<3;++coordinate)
                    boundary_certified=boundary_certified ||
                        ((alpha-alpha_error)[coordinate]<=
                             barycentric_tolerance &&
                         (alpha+alpha_error)[coordinate]>=
                             -barycentric_tolerance);
                if (!interior && !boundary_certified)
                    throw std::runtime_error(
                        "source cell membership lacks an interior or boundary margin");
                const bool external_source_boundary=
                    certified_external_source_boundary(
                        cell,barycentric,alpha,alpha_error);
                candidates.push_back(evaluate_prepared_cell(
                    cell,barycentric,alpha,alpha_error,interior,
                    boundary_certified,external_source_boundary));
            }
            CandidateEvaluation selected=select_candidates(
                map,std::move(candidates),false);
            batch.evaluations.push_back(selected.forward);
            accumulate_certificate(
                batch.certificate,selected.forward.certificate);
        } catch (const std::exception& error) {
            throw std::runtime_error(
                "forward query "+std::to_string(query_index)+": "+
                error.what());
        }
    }
    return batch;
}

InverseBatch PreparedFactorizedMapEvaluator::inverse_precenter_batch(
    std::span<const Vec3> queries) const {
    if (!impl_)
        throw std::logic_error("prepared evaluator was moved from");
    const FactorizedMap& map=impl_->map;
    const PreparedEvaluationMap& prepared=impl_->prepared;
    InverseBatch batch;
    batch.evaluations.reserve(queries.size());
    batch.certificate=empty_batch_certificate();
    for (std::size_t query_index=0;query_index<queries.size();++query_index) {
        try {
            const Vec3 normalized_query=normalize_unit_query(
                queries[query_index]);
            const Eigen::Vector3d query=eigen_vec3(normalized_query);
            const AtlasVec3 exact_query{
                AtlasScalar(query[0]),AtlasScalar(query[1]),
                AtlasScalar(query[2])};
            const AtlasScalar exact_query_norm=atlas_norm(exact_query);
            const double query_norm=
                exact_query_norm.convert_to<double>();
            const Interval query_norm_interval=
                atlas_cast_interval(exact_query_norm);
            const LocatedOwnerFaces located=locate_owner_faces(
                prepared,query);
            std::vector<CandidateEvaluation> candidates;
            for (const int final_face:located.faces)
              for (const std::size_t prepared_index:
                   prepared.cells_by_final_face[final_face]) {
                const PreparedEvaluationCell& cell=
                    prepared.cell[prepared_index];
                std::array<AtlasScalar,3> exact_z{};
                for (int coordinate=0;coordinate<3;++coordinate)
                    exact_z[coordinate]=atlas_dot(
                        cell.target_adjugate_row[coordinate],exact_query)/
                        cell.exact_target_determinant;
                const AtlasScalar exact_z_sum=
                    exact_z[0]+exact_z[1]+exact_z[2];
                if (!(exact_z_sum>0)) continue;
                const double z_sum=exact_z_sum.convert_to<double>();
                const Interval z_sum_interval=
                    atlas_cast_interval(exact_z_sum);
                if (!(z_sum_interval.lower>0.0))
                    throw std::runtime_error(
                        "inverse radial gauge lacks a positive enclosure");
                Eigen::Vector3d alpha;
                Eigen::Vector3d alpha_error;
                bool outside=false;
                bool exact_boundary=false;
                for (int coordinate=0;coordinate<3;++coordinate) {
                    const AtlasScalar exact_alpha=
                        exact_z[coordinate]/exact_z_sum;
                    const double center=exact_alpha.convert_to<double>();
                    const Interval enclosure=
                        atlas_cast_interval(exact_alpha);
                    alpha[coordinate]=center;
                    alpha_error[coordinate]=std::max(
                        center-enclosure.lower,enclosure.upper-center);
                    outside=outside || exact_alpha<0;
                    exact_boundary=exact_boundary || exact_alpha==0;
                }
                if (outside) continue;
                const bool interior=!exact_boundary;
                const bool boundary_certified=exact_boundary;
                if (!interior && !boundary_certified)
                    throw std::runtime_error(
                        "target cell membership lacks an interior or boundary margin");
                if (!cell_certifies_owner_boundary(
                        cell,prepared.owner_face[final_face],located,
                        alpha,alpha_error))
                    throw std::runtime_error(
                        "target boundary lacks exact cold Gamma ancestry");
                Eigen::Vector3d source=cell.source*alpha;
                const double source_sum=source.sum();
                if (!(source_sum>0.0) || !source.allFinite()) continue;
                source/=source_sum;
                if (source.minCoeff()<-barycentric_tolerance) continue;
                const InverseRadialCertificate inverse_radial{
                    z_sum,z_sum_interval,query_norm,
                    query_norm_interval};
                CandidateEvaluation candidate=evaluate_prepared_cell(
                    cell,source,alpha,alpha_error,interior,
                    boundary_certified,false,&inverse_radial);
                const double query_roundtrip=norm(
                    candidate.forward.precenter_sphere-normalized_query);
                if (!std::isfinite(query_roundtrip) ||
                    query_roundtrip>public_roundtrip_gate+
                        candidate.forward.certificate.carrier_error_bound)
                    throw std::runtime_error(
                        "inverse cell failed its forward roundtrip gate");
                candidate.forward.certificate.roundtrip_error_bound=std::max(
                    candidate.forward.certificate.roundtrip_error_bound,
                    query_roundtrip);
                candidates.push_back(std::move(candidate));
            }
            CandidateEvaluation selected=select_candidates(
                map,std::move(candidates),true);
            InverseEvaluation output;
            output.source.input_face=selected.forward.input_face;
            output.source.barycentric={
                selected.source_barycentric[0],
                selected.source_barycentric[1],
                selected.source_barycentric[2]};
            output.precenter_sphere=selected.forward.precenter_sphere;
            output.log_area_jacobian=
                selected.forward.log_area_jacobian;
            output.final_face=selected.forward.final_face;
            output.refinement_cell=selected.forward.refinement_cell;
            output.cell_barycentric=
                selected.forward.cell_barycentric;
            output.on_boundary=selected.forward.on_boundary;
            output.certificate=selected.forward.certificate;
            batch.evaluations.push_back(output);
            accumulate_certificate(batch.certificate,output.certificate);
        } catch (const std::exception& error) {
            throw std::runtime_error(
                "inverse query "+std::to_string(query_index)+": "+
                error.what());
        }
    }
    return batch;
}

EvaluatorPreparationReceipt
PreparedFactorizedMapEvaluator::preparation_receipt() const {
    if (!impl_)
        throw std::logic_error("prepared evaluator was moved from");
    return impl_->receipt;
}

int PreparedFactorizedMapEvaluator::pole() const {
    if (!impl_)
        throw std::logic_error("prepared evaluator was moved from");
    return impl_->map.pole;
}

int PreparedFactorizedMapEvaluator::format_version() const {
    if (!impl_)
        throw std::logic_error("prepared evaluator was moved from");
    return impl_->map.format_version;
}

Mesh read_off(const std::string& path) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("cannot open input mesh");
    std::string header;
    stream >> header;
    if (header != "OFF") throw std::runtime_error("input is not ASCII OFF");
    std::size_t vertices = 0, faces = 0, edges = 0;
    stream >> vertices >> faces >> edges;
    (void)edges;
    Mesh mesh;
    mesh.vertices.resize(vertices);
    for (auto& vertex : mesh.vertices) stream >> vertex.x >> vertex.y >> vertex.z;
    mesh.faces.reserve(faces);
    for (std::size_t i = 0; i < faces; ++i) {
        int count = 0;
        std::array<int, 3> face{};
        stream >> count;
        if (count != 3) throw std::runtime_error("input contains a non-triangle face");
        stream >> face[0] >> face[1] >> face[2];
        mesh.faces.push_back(face);
    }
    if (!stream) throw std::runtime_error("malformed OFF input");
    return mesh;
}

void write_off(const Mesh& mesh, const std::string& path) {
    std::ofstream stream(path);
    if (!stream) throw std::runtime_error("cannot open output mesh");
    stream << "OFF\n" << mesh.vertices.size() << ' ' << mesh.faces.size() << " 0\n";
    stream << std::setprecision(17);
    for (const auto& v : mesh.vertices) stream << v.x << ' ' << v.y << ' ' << v.z << '\n';
    for (const auto& f : mesh.faces) stream << "3 " << f[0] << ' ' << f[1] << ' ' << f[2] << '\n';
}

std::string certificate_json(const Certificate& c) {
    std::ostringstream out;
    out << std::setprecision(17) << "{\n"
        << "  \"topology_valid\": " << (c.topology_valid ? "true" : "false") << ",\n"
        << "  \"optimizer_attempted\": " << (c.optimizer_attempted ? "true" : "false") << ",\n"
        << "  \"topology_warning\": \"" << escape_json(c.topology_warning) << "\",\n"
        << "  \"split_nonmanifold_vertices\": " << c.split_nonmanifold_vertices << ",\n"
        << "  \"added_vertex_copies\": " << c.added_vertex_copies << ",\n"
        << "  \"capped_boundary_loops\": " << c.capped_boundary_loops << ",\n"
        << "  \"added_cap_vertices\": " << c.added_cap_vertices << ",\n"
        << "  \"added_cap_faces\": " << c.added_cap_faces << ",\n"
        << "  \"compressed_handles\": " << c.compressed_handles << ",\n"
        << "  \"compression_cut_edges\": " << c.compression_cut_edges << ",\n"
        << "  \"compression_vertex_copies\": " << c.compression_vertex_copies << ",\n"
        << "  \"compression_cap_faces\": " << c.compression_cap_faces << ",\n"
        << "  \"optimizer_converged\": " << (c.optimizer_converged ? "true" : "false") << ",\n"
        << "  \"planar_layout_valid\": " << (c.planar_layout_valid ? "true" : "false") << ",\n"
        << "  \"orientation_valid\": " << (c.orientation_valid ? "true" : "false") << ",\n"
        << "  \"convexity_valid\": " << (c.convexity_valid ? "true" : "false") << ",\n"
        << "  \"intrinsic_map_injective\": "
        << (c.intrinsic_map_injective ? "true" : "false") << ",\n"
        << "  \"factorized_map_available\": "
        << (c.factorized_map_available ? "true" : "false") << ",\n"
        << "  \"precenter_intrinsic_orientation_valid\": "
        << (c.precenter_intrinsic_orientation_valid ? "true" : "false") << ",\n"
        << "  \"spherical_coordinates_usable\": "
        << (c.spherical_coordinates_usable ? "true" : "false") << ",\n"
        << "  \"common_refinement_available\": "
        << (c.common_refinement_available ? "true" : "false") << ",\n"
        << "  \"common_refinement_triangles\": "
        << c.common_refinement_triangles << ",\n"
        << "  \"reversed_common_refinement_triangles\": "
        << c.reversed_common_refinement_triangles << ",\n"
        << "  \"collapsed_common_refinement_triangles\": "
        << c.collapsed_common_refinement_triangles << ",\n"
        << "  \"maximum_common_refinement_coverage_error\": "
        << c.maximum_common_refinement_coverage_error << ",\n"
        << "  \"maximum_common_refinement_barycentric_correction\": "
        << c.maximum_common_refinement_barycentric_correction << ",\n"
        << "  \"minimum_common_refinement_source_area\": "
        << c.minimum_common_refinement_source_area << ",\n"
        << "  \"minimum_common_refinement_target_area\": "
        << c.minimum_common_refinement_target_area << ",\n"
        << "  \"pole_limit_paths_checked\": "
        << c.pole_limit_paths_checked << ",\n"
        << "  \"maximum_pole_limit_coordinate_change\": "
        << c.maximum_pole_limit_coordinate_change << ",\n"
        << "  \"maximum_pole_limit_log_scale_change\": "
        << c.maximum_pole_limit_log_scale_change << ",\n"
        << "  \"pole_limit_stable\": "
        << (c.pole_limit_stable ? "true" : "false") << ",\n"
        << "  \"projective_scale_certified\": "
        << (c.projective_scale_certified ? "true" : "false") << ",\n"
        << "  \"projective_conditioning_precision_bits\": "
        << c.projective_conditioning_precision_bits << ",\n"
        << "  \"maximum_projective_scale_disagreement\": "
        << c.maximum_projective_scale_disagreement << ",\n"
        << "  \"maximum_projective_edge_log_relation_residual\": "
        << c.maximum_projective_edge_log_relation_residual << ",\n"
        << "  \"maximum_projective_scale_cast_error\": "
        << c.maximum_projective_scale_cast_error << ",\n"
        << "  \"projective_radialization_certified\": "
        << (c.projective_radialization_certified ? "true" : "false") << ",\n"
        << "  \"projective_conditioning_applied\": "
        << (c.projective_conditioning_applied ? "true" : "false") << ",\n"
        << "  \"minimum_projective_radialization_margin\": "
        << c.minimum_projective_radialization_margin << ",\n"
        << "  \"minimum_projective_edge_ulp_separation\": "
        << c.minimum_projective_edge_ulp_separation << ",\n"
        << "  \"minimum_projective_face_sine\": "
        << c.minimum_projective_face_sine << ",\n"
        << "  \"projective_conditioning_lobe_a\": "
        << c.projective_conditioning_lobe_a << ",\n"
        << "  \"projective_conditioning_lobe_b\": "
        << c.projective_conditioning_lobe_b << ",\n"
        << "  \"projective_conditioning_phase_vertex\": "
        << c.projective_conditioning_phase_vertex << ",\n"
        << "  \"projective_conditioning_bias_exponent\": "
        << c.projective_conditioning_bias_exponent << ",\n"
        << "  \"projective_conditioning_interior_blend_exponent\": "
        << c.projective_conditioning_interior_blend_exponent << ",\n"
        << "  \"projective_conditioning_candidates_tested\": "
        << c.projective_conditioning_candidates_tested << ",\n"
        << "  \"projective_conditioning_wall_seconds\": "
        << c.projective_conditioning_wall_seconds << ",\n"
        << "  \"projective_rotation_orthogonality_residual\": "
        << c.projective_rotation_orthogonality_residual << ",\n"
        << "  \"projective_rotation_determinant\": "
        << c.projective_rotation_determinant << ",\n"
        << "  \"common_refinement_target_carrier_certified\": "
        << (c.common_refinement_target_carrier_certified ? "true" : "false")
        << ",\n"
        << "  \"minimum_common_refinement_target_ray_margin\": "
        << c.minimum_common_refinement_target_ray_margin << ",\n"
        << "  \"minimum_common_refinement_target_ray_sine\": "
        << c.minimum_common_refinement_target_ray_sine << ",\n"
        << "  \"minimum_common_refinement_target_centroid_norm\": "
        << c.minimum_common_refinement_target_centroid_norm << ",\n"
        << "  \"duplicate_common_refinement_target_edges\": "
        << c.duplicate_common_refinement_target_edges << ",\n"
        << "  \"collapsed_common_refinement_target_triangles\": "
        << c.collapsed_common_refinement_target_triangles << ",\n"
        << "  \"reversed_common_refinement_target_triangles\": "
        << c.reversed_common_refinement_target_triangles << ",\n"
        << "  \"universal_projective_carrier_certified\": "
        << (c.universal_projective_carrier_certified ? "true" : "false")
        << ",\n"
        << "  \"universal_projective_carrier_precision_bits\": "
        << c.universal_projective_carrier_precision_bits << ",\n"
        << "  \"minimum_universal_projective_support\": "
        << c.minimum_universal_projective_support << ",\n"
        << "  \"maximum_universal_projective_ray_norm_error\": "
        << c.maximum_universal_projective_ray_norm_error << ",\n"
        << "  \"maximum_universal_projective_ray_roundtrip_error\": "
        << c.maximum_universal_projective_ray_roundtrip_error << ",\n"
        << "  \"maximum_universal_projective_scale_roundtrip_error\": "
        << c.maximum_universal_projective_scale_roundtrip_error << ",\n"
        << "  \"universal_carrier_blob_certified\": "
        << (c.universal_carrier_blob_certified ? "true" : "false")
        << ",\n"
        << "  \"universal_carrier_blob_encoding_version\": "
        << c.universal_carrier_blob_encoding_version << ",\n"
        << "  \"universal_carrier_blob_precision_bits\": "
        << c.universal_carrier_blob_precision_bits << ",\n"
        << "  \"universal_carrier_blob_value_count\": "
        << c.universal_carrier_blob_value_count << ",\n"
        << "  \"universal_carrier_blob_byte_count\": "
        << c.universal_carrier_blob_byte_count << ",\n"
        << "  \"universal_carrier_blob_hash\": \""
        << escape_json(c.universal_carrier_blob_hash) << "\",\n"
        << "  \"maximum_universal_carrier_blob_remainder\": "
        << c.maximum_universal_carrier_blob_remainder << ",\n"
        << "  \"maximum_universal_carrier_blob_roundtrip_error\": "
        << c.maximum_universal_carrier_blob_roundtrip_error << ",\n"
        << "  \"wide_common_refinement_roundtrip_certified\": "
        << (c.wide_common_refinement_roundtrip_certified ? "true" : "false")
        << ",\n"
        << "  \"wide_common_refinement_cells\": "
        << c.wide_common_refinement_cells << ",\n"
        << "  \"wide_common_refinement_target_crossings\": "
        << c.wide_common_refinement_target_crossings << ",\n"
        << "  \"wide_common_refinement_target_log_scale_span\": "
        << c.wide_common_refinement_target_log_scale_span << ",\n"
        << "  \"minimum_wide_common_refinement_source_sigma\": "
        << c.minimum_wide_common_refinement_source_sigma << ",\n"
        << "  \"maximum_wide_common_refinement_source_roundtrip_error\": "
        << c.maximum_wide_common_refinement_source_roundtrip_error << ",\n"
        << "  \"maximum_wide_common_refinement_source_cast_residual\": "
        << c.maximum_wide_common_refinement_source_cast_residual << ",\n"
        << "  \"minimum_wide_common_refinement_gamma\": "
        << c.minimum_wide_common_refinement_gamma << ",\n"
        << "  \"maximum_wide_common_refinement_gamma_roundtrip_error\": "
        << c.maximum_wide_common_refinement_gamma_roundtrip_error << ",\n"
        << "  \"maximum_wide_common_refinement_shadow_residual\": "
        << c.maximum_wide_common_refinement_shadow_residual << ",\n"
        << "  \"maximum_wide_common_refinement_shadow_twofold_error_bound\": "
        << c.maximum_wide_common_refinement_shadow_twofold_error_bound
        << ",\n"
        << "  \"maximum_wide_common_refinement_shadow_roundtrip_error\": "
        << c.maximum_wide_common_refinement_shadow_roundtrip_error << ",\n"
        << "  \"minimum_wide_common_refinement_shadow_w\": "
        << c.minimum_wide_common_refinement_shadow_w << ",\n"
        << "  \"degenerate_delta_faces\": " << c.degenerate_delta_faces << ",\n"
        << "  \"certified_flip_transitions\": "
        << c.certified_flip_transitions << ",\n"
        << "  \"invalid_flip_transitions\": " << c.invalid_flip_transitions << ",\n"
        << "  \"maximum_flip_relation_residual\": "
        << c.maximum_flip_relation_residual << ",\n"
        << "  \"planar_boundary_edges\": " << c.planar_boundary_edges << ",\n"
        << "  \"minimum_signed_planar_area\": "
        << c.minimum_signed_planar_area << ",\n"
        << "  \"reversed_planar_faces\": " << c.reversed_planar_faces << ",\n"
        << "  \"collapsed_planar_faces\": " << c.collapsed_planar_faces << ",\n"
        << "  \"planar_boundary_simple\": "
        << (c.planar_boundary_simple ? "true" : "false") << ",\n"
        << "  \"chord_surrogate_orientation_valid\": "
        << (c.chord_surrogate_orientation_valid ? "true" : "false") << ",\n"
        << "  \"chord_surrogate_convexity_valid\": "
        << (c.chord_surrogate_convexity_valid ? "true" : "false") << ",\n"
        << "  \"pole\": " << c.pole << ",\n"
        << "  \"pole_trials\": " << c.pole_trials << ",\n"
        << "  \"attempted_poles\": [";
    for (std::size_t index = 0; index < c.attempted_poles.size(); ++index) {
        if (index) out << ", ";
        out << c.attempted_poles[index];
    }
    out << "],\n"
        << "  \"newton_steps\": " << c.newton_steps << ",\n"
        << "  \"initial_delaunay_flips\": " << c.initial_delaunay_flips << ",\n"
        << "  \"bound_construction_flips\": " << c.bound_construction_flips << ",\n"
        << "  \"optimization_flips\": " << c.optimization_flips << ",\n"
        << "  \"active_bounds\": " << c.active_bounds << ",\n"
        << "  \"optimizer_tolerance\": " << c.optimizer_tolerance << ",\n"
        << "  \"maximum_kkt_residual\": " << c.maximum_kkt_residual << ",\n"
        << "  \"pre_polish_kkt_residual\": " << c.pre_polish_kkt_residual << ",\n"
        << "  \"post_polish_kkt_residual\": " << c.post_polish_kkt_residual << ",\n"
        << "  \"fixed_cell_polish_iterations\": "
        << c.fixed_cell_polish_iterations << ",\n"
        << "  \"mixed_precision_polish_iterations\": "
        << c.mixed_precision_polish_iterations << ",\n"
        << "  \"conditioned_ring_polish_iterations\": "
        << c.conditioned_ring_polish_iterations << ",\n"
        << "  \"conditioned_ring_vertices\": "
        << c.conditioned_ring_vertices << ",\n"
        << "  \"maximum_conditioned_ring_residual\": "
        << c.maximum_conditioned_ring_residual << ",\n"
        << "  \"binary113_pre_curvature_residual\": "
        << c.binary113_pre_curvature_residual << ",\n"
        << "  \"binary113_post_curvature_residual\": "
        << c.binary113_post_curvature_residual << ",\n"
        << "  \"binary512_curvature_polish_iterations\": "
        << c.binary512_curvature_polish_iterations << ",\n"
        << "  \"binary512_pre_curvature_residual\": "
        << c.binary512_pre_curvature_residual << ",\n"
        << "  \"binary512_post_curvature_residual\": "
        << c.binary512_post_curvature_residual << ",\n"
        << "  \"binary512_pre_development_seam\": "
        << c.binary512_pre_development_seam << ",\n"
        << "  \"pre_conditioning_seam\": ";
    if (c.pre_conditioning_seam_measured) out << c.pre_conditioning_seam;
    else out << "null";
    out << ",\n"
        << "  \"pre_conditioning_seam_measured\": "
        << (c.pre_conditioning_seam_measured ? "true" : "false") << ",\n"
        << "  \"post_conditioning_seam\": " << c.post_conditioning_seam << ",\n"
        << "  \"final_scale_representation\": \""
        << escape_json(c.final_scale_representation) << "\",\n"
        << "  \"reconstruction_method\": \"" << escape_json(c.reconstruction_method) << "\",\n"
        << "  \"development_attempted\": "
        << (c.development_attempted ? "true" : "false") << ",\n"
        << "  \"development_orientation_valid\": "
        << (c.development_orientation_valid ? "true" : "false") << ",\n"
        << "  \"reconstruction_edge_residual\": " << c.reconstruction_edge_residual << ",\n"
        << "  \"maximum_elementary_holonomy\": "
        << c.maximum_elementary_holonomy << ",\n"
        << "  \"maximum_global_holonomy\": "
        << c.maximum_global_holonomy << ",\n"
        << "  \"reconstruction_gate_kind\": \""
        << escape_json(c.reconstruction_gate_kind) << "\",\n"
        << "  \"reconstruction_gate_face_a\": "
        << c.reconstruction_gate_face_a << ",\n"
        << "  \"reconstruction_gate_face_b\": "
        << c.reconstruction_gate_face_b << ",\n"
        << "  \"reconstruction_gate_vertex\": "
        << c.reconstruction_gate_vertex << ",\n"
        << "  \"development_non_tree_gates_checked\": "
        << c.development_non_tree_gates_checked << ",\n"
        << "  \"development_repeated_occurrences_checked\": "
        << c.development_repeated_occurrences_checked << ",\n"
        << "  \"development_elementary_rings_checked\": "
        << c.development_elementary_rings_checked << ",\n"
        << "  \"conditioning_region_valid\": "
        << (c.conditioning_region_valid ? "true" : "false") << ",\n"
        << "  \"conditioning_region_components\": "
        << c.conditioning_region_components << ",\n"
        << "  \"conditioning_barrier_edges\": "
        << c.conditioning_barrier_edges << ",\n"
        << "  \"worst_fundamental_cycle_faces\": "
        << c.worst_fundamental_cycle_faces << ",\n"
        << "  \"worst_fundamental_cycle_vertices\": "
        << c.worst_fundamental_cycle_vertices << ",\n"
        << "  \"continuous_charge_centroid_residual\": "
        << c.continuous_charge_centroid_residual << ",\n"
        << "  \"continuous_charge_certified\": "
        << (c.continuous_charge_certified ? "true" : "false") << ",\n"
        << "  \"continuous_charge_primary_centroid_residual\": "
        << c.continuous_charge_primary_centroid_residual << ",\n"
        << "  \"continuous_charge_input_mass\": "
        << c.continuous_charge_input_mass << ",\n"
        << "  \"continuous_charge_quadrature_mass\": "
        << c.continuous_charge_quadrature_mass << ",\n"
        << "  \"continuous_charge_relative_mass_defect\": "
        << c.continuous_charge_relative_mass_defect << ",\n"
        << "  \"continuous_charge_first_moment_discrepancy\": "
        << c.continuous_charge_first_moment_discrepancy << ",\n"
        << "  \"continuous_charge_second_moment_discrepancy\": "
        << c.continuous_charge_second_moment_discrepancy << ",\n"
        << "  \"continuous_charge_raw_first_moment_discrepancy\": "
        << c.continuous_charge_raw_first_moment_discrepancy << ",\n"
        << "  \"continuous_charge_raw_second_moment_discrepancy\": "
        << c.continuous_charge_raw_second_moment_discrepancy << ",\n"
        << "  \"continuous_charge_first_action_error_allowance\": "
        << c.continuous_charge_first_action_error_allowance << ",\n"
        << "  \"continuous_charge_second_action_error_allowance\": "
        << c.continuous_charge_second_action_error_allowance << ",\n"
        << "  \"continuous_charge_quadrature_mass_upper_bound\": "
        << c.continuous_charge_quadrature_mass_upper_bound << ",\n"
        << "  \"continuous_charge_primary_points\": "
        << c.continuous_charge_primary_points << ",\n"
        << "  \"continuous_charge_audit_points\": "
        << c.continuous_charge_audit_points << ",\n"
        << "  \"continuous_charge_refined_cells\": "
        << c.continuous_charge_refined_cells << ",\n"
        << "  \"continuous_charge_maximum_depth\": "
        << c.continuous_charge_maximum_depth << ",\n"
        << "  \"continuous_charge_zero_mass_faces\": "
        << c.continuous_charge_zero_mass_faces << ",\n"
        << "  \"continuous_charge_wall_seconds\": "
        << c.continuous_charge_wall_seconds << ",\n"
        << "  \"continuous_charge_original_translation_moves\": "
        << c.continuous_charge_original_translation_moves << ",\n"
        << "  \"continuous_charge_translation_collapse_applied\": "
        << (c.continuous_charge_translation_collapse_applied ? "true" : "false")
        << ",\n"
        << "  \"continuous_charge_translation_center_correction_magnitude\": "
        << c.continuous_charge_translation_center_correction_magnitude << ",\n"
        << "  \"continuous_charge_translation_center_cast_error\": "
        << c.continuous_charge_translation_center_cast_error << ",\n"
        << "  \"continuous_charge_translation_action_cast_error\": "
        << c.continuous_charge_translation_action_cast_error << ",\n"
        << "  \"continuous_charge_translation_hi_only_action_defect\": "
        << c.continuous_charge_translation_hi_only_action_defect << ",\n"
        << "  \"continuous_charge_translation_hi_only_action_usable\": "
        << (c.continuous_charge_translation_hi_only_action_usable
                ? "true" : "false") << ",\n"
        << "  \"continuous_charge_translation_center_serialization_action_error\": "
        << c.continuous_charge_translation_center_serialization_action_error
        << ",\n"
        << "  \"continuous_charge_translation_evaluator_arithmetic_error\": "
        << c.continuous_charge_translation_evaluator_arithmetic_error << ",\n"
        << "  \"continuous_charge_translation_origin_residual\": "
        << c.continuous_charge_translation_origin_residual << ",\n"
        << "  \"continuous_charge_translation_inverse_origin_ball_margin\": "
        << c.continuous_charge_translation_inverse_origin_ball_margin << ",\n"
        << "  \"continuous_charge_translation_composition_precision_bits\": "
        << c.continuous_charge_translation_composition_precision_bits << ",\n"
        << "  \"continuous_charge_translation_estimated_conditioning_bits\": "
        << c.continuous_charge_translation_estimated_conditioning_bits << ",\n"
        << "  \"continuous_charge_translation_available_precision_bits\": "
        << c.continuous_charge_translation_available_precision_bits << ",\n"
        << "  \"continuous_charge_translation_collapse_stages\": "
        << c.continuous_charge_translation_collapse_stages << ",\n"
        << "  \"continuous_charge_maximum_action_condition\": "
        << c.continuous_charge_maximum_action_condition << ",\n"
        << "  \"continuous_charge_maximum_action_error_bound\": "
        << c.continuous_charge_maximum_action_error_bound << ",\n"
        << "  \"continuous_charge_binary64_points\": "
        << c.continuous_charge_binary64_points << ",\n"
        << "  \"continuous_charge_binary64_identity_points\": "
        << c.continuous_charge_binary64_identity_points << ",\n"
        << "  \"continuous_charge_binary106_points\": "
        << c.continuous_charge_binary106_points << ",\n"
        << "  \"continuous_charge_binary113_fallback_points\": "
        << c.continuous_charge_binary113_fallback_points << ",\n"
        << "  \"continuous_charge_binary512_fallback_points\": "
        << c.continuous_charge_binary512_fallback_points << ",\n"
        << "  \"continuous_charge_decomposition_residual\": "
        << c.continuous_charge_decomposition_residual << ",\n"
        << "  \"continuous_charge_decomposition_rotation_orthogonality_error\": "
        << c.continuous_charge_decomposition_rotation_orthogonality_error << ",\n"
        << "  \"continuous_charge_decomposition_rotation_determinant\": "
        << c.continuous_charge_decomposition_rotation_determinant << ",\n"
        << "  \"continuous_charge_decomposition_replay_error\": "
        << c.continuous_charge_decomposition_replay_error << ",\n"
        << "  \"minimum_signed_spherical_area\": " << c.minimum_signed_spherical_area << ",\n"
        << "  \"signed_spherical_area\": " << c.signed_spherical_area << ",\n"
        << "  \"absolute_sphere_area_error\": " << c.absolute_sphere_area_error << ",\n"
        << "  \"minimum_convexity_margin\": " << c.minimum_convexity_margin << ",\n"
        << "  \"wall_seconds\": " << c.wall_seconds << ",\n"
        << "  \"failure_stage\": \"" << escape_json(c.failure_stage) << "\",\n"
        << "  \"message\": \"" << escape_json(c.message) << "\"\n} \n";
    return out.str();
}

std::string factorized_map_json(const FactorizedMap& map) {
    std::ostringstream out;
    out << std::setprecision(17) << "{\n"
        << "  \"format\": \"REYA factorized discrete-conformal map version "
        << map.format_version << "\",\n"
        << "  \"pole\": " << map.pole << ",\n";
    const auto write_vec3 = [&](Vec3 value) {
        out << '[' << value.x << ',' << value.y << ',' << value.z << ']';
    };
    const auto write_face = [&](const std::array<int, 3>& face) {
        out << '[' << face[0] << ',' << face[1] << ',' << face[2] << ']';
    };
    out << "  \"homogeneous_convexification_applied\": "
        << (map.homogeneous_convexification_applied ? "true" : "false")
        << ",\n  \"homogeneous_convexification_center\": ";
    write_vec3(map.homogeneous_convexification_center);
    out << ",\n  \"homogeneous_convexification_rotation\": [";
    for (int row = 0; row < 3; ++row) {
        if (row) out << ',';
        write_vec3(map.homogeneous_convexification_rotation[row]);
    }
    out << "],\n  \"homogeneous_convexification_lobe_a\": "
        << map.homogeneous_convexification_lobe_a
        << ",\n  \"homogeneous_convexification_lobe_b\": "
        << map.homogeneous_convexification_lobe_b
        << ",\n  \"homogeneous_convexification_phase_vertex\": "
        << map.homogeneous_convexification_phase_vertex
        << ",\n  \"homogeneous_convexification_bias_exponent\": "
        << map.homogeneous_convexification_bias_exponent
        << ",\n  \"homogeneous_convexification_interior_blend_exponent\": "
        << map.homogeneous_convexification_interior_blend_exponent
        << ",\n  \"homogeneous_convexification_precision_bits\": "
        << map.homogeneous_convexification_precision_bits
        << ",\n  \"normalized_input_vertices\": [";
    for (std::size_t index = 0; index < map.normalized_input.vertices.size(); ++index) {
        if (index) out << ',';
        write_vec3(map.normalized_input.vertices[index]);
    }
    out << "],\n  \"normalized_input_faces\": [";
    for (std::size_t index = 0; index < map.normalized_input.faces.size(); ++index) {
        if (index) out << ',';
        write_face(map.normalized_input.faces[index]);
    }
    out << "],\n  \"final_log_scale_factors\": [";
    for (std::size_t index = 0; index < map.final_log_scale_factors.size(); ++index) {
        if (index) out << ',';
        const double value = map.final_log_scale_factors[index];
        if (std::isfinite(value)) out << value;
        else out << "null";
    }
    out << "],\n  \"final_log_scale_factor_corrections\": [";
    for (std::size_t index = 0;
         index < map.final_log_scale_factor_corrections.size(); ++index) {
        if (index) out << ',';
        const double value = map.final_log_scale_factor_corrections[index];
        if (std::isfinite(value)) out << value;
        else out << "null";
    }
    out << "],\n  \"final_log_scale_factors_binary512\": [";
    for (std::size_t index = 0;
         index < map.final_log_scale_factors_binary512.size(); ++index) {
        if (index) out << ',';
        const std::string& value =
            map.final_log_scale_factors_binary512[index];
        if (value == "null") out << "null";
        else out << '"' << escape_json(value) << '"';
    }
    const UniversalCarrierSidecar& carrier=map.universal_carrier;
    out << "],\n  \"universal_carrier\": {"
        << "\"encoding\":\"" << escape_json(carrier.encoding) << "\""
        << ",\"encoding_version\":" << carrier.encoding_version
        << ",\"precision_bits\":" << carrier.precision_bits
        << ",\"scalar_record_bytes\":" << carrier.scalar_record_bytes
        << ",\"expansion_record_bytes\":"
        << carrier.expansion_record_bytes
        << ",\"vertex_count\":" << carrier.vertex_count
        << ",\"cell_count\":" << carrier.cell_count
        << ",\"ray_value_count\":" << carrier.ray_value_count
        << ",\"scale_value_count\":" << carrier.scale_value_count
        << ",\"center_value_count\":" << carrier.center_value_count
        << ",\"target_value_count\":" << carrier.target_value_count
        << ",\"source_value_count\":" << carrier.source_value_count
        << ",\"gamma_value_count\":" << carrier.gamma_value_count
        << ",\"source_exponent_count\":"
        << carrier.source_exponent_count
        << ",\"gamma_exponent_count\":"
        << carrier.gamma_exponent_count
        << ",\"global_value_count\":" << carrier.global_value_count
        << ",\"value_count\":" << carrier.value_count
        << ",\"decoded_byte_count\":" << carrier.decoded_byte_count
        << ",\"hash_algorithm\":\""
        << escape_json(carrier.hash_algorithm) << "\""
        << ",\"payload_hash\":\""
        << escape_json(carrier.payload_hash) << "\""
        << ",\"maximum_encoding_remainder\":"
        << carrier.maximum_encoding_remainder
        << ",\"maximum_roundtrip_error\":"
        << carrier.maximum_roundtrip_error
        << ",\"payload\":\"" << carrier.payload_base64 << "\"},\n"
        << "  \"punctured_planar_vertices\": [";
    for (std::size_t index = 0; index < map.punctured_planar_vertices.size(); ++index) {
        if (index) out << ',';
        const Vec2 value = map.punctured_planar_vertices[index];
        if (std::isfinite(value.x) && std::isfinite(value.y))
            out << '[' << value.x << ',' << value.y << ']';
        else
            out << "null";
    }
    out << "],\n  \"final_intrinsic_vertices\": [";
    for (std::size_t index = 0; index < map.final_intrinsic_mesh.vertices.size(); ++index) {
        if (index) out << ',';
        write_vec3(map.final_intrinsic_mesh.vertices[index]);
    }
    out << "],\n  \"final_intrinsic_faces\": [";
    for (std::size_t index = 0; index < map.final_intrinsic_mesh.faces.size(); ++index) {
        if (index) out << ',';
        write_face(map.final_intrinsic_mesh.faces[index]);
    }
    out << "],\n  \"mobius_translation_centers\": [";
    for (std::size_t index = 0; index < map.mobius_translation_centers.size(); ++index) {
        if (index) out << ',';
        write_vec3(map.mobius_translation_centers[index]);
    }
    out << "],\n  \"mobius_translation_center_corrections\": [";
    for (std::size_t index=0;
         index<map.mobius_translation_center_corrections.size();++index) {
        if (index) out << ',';
        write_vec3(map.mobius_translation_center_corrections[index]);
    }
    out << "],\n  \"mobius_translation_center_binary512\": [";
    for (int coordinate=0;coordinate<3;++coordinate) {
        if (coordinate) out << ',';
        out << '"' << escape_json(
            map.mobius_translation_center_binary512[coordinate]) << '"';
    }
    out << "],\n  \"mobius_original_translation_moves\": "
        << map.mobius_original_translation_moves
        << ",\n  \"mobius_translation_collapse_applied\": "
        << (map.mobius_translation_collapse_applied ? "true" : "false")
        << ",\n  \"mobius_discarded_rotation\": [";
    for (int row=0;row<3;++row) {
        if (row) out << ',';
        write_vec3(map.mobius_discarded_rotation[row]);
    }
    out << "],\n  \"flip_transitions\": [";
    for (std::size_t index = 0; index < map.flip_transitions.size(); ++index) {
        if (index) out << ',';
        const auto& transition = map.flip_transitions[index];
        out << "{\"edge_slot\":" << transition.edge_slot
            << ",\"face_slots\":[" << transition.face_slots[0] << ','
            << transition.face_slots[1] << ']'
            << ",\"old_diagonal\":[" << transition.old_diagonal[0] << ','
            << transition.old_diagonal[1] << ']'
            << ",\"new_diagonal\":[" << transition.new_diagonal[0] << ','
            << transition.new_diagonal[1] << ']'
            << ",\"old_faces\":[";
        write_face(transition.old_faces[0]); out << ','; write_face(transition.old_faces[1]);
        out << "],\"new_faces\":[";
        write_face(transition.new_faces[0]); out << ','; write_face(transition.new_faces[1]);
        out << "],\"old_face_chart_corners\":[";
        write_face(transition.old_face_chart_corners[0]); out << ',';
        write_face(transition.old_face_chart_corners[1]);
        out << "],\"new_face_chart_corners\":[";
        write_face(transition.new_face_chart_corners[0]); out << ',';
        write_face(transition.new_face_chart_corners[1]);
        out << "],\"old_log_lambda\":" << transition.old_log_lambda
            << ",\"new_log_lambda\":" << transition.new_log_lambda
            << ",\"neighborhood_log_lambdas\":[";
        for (int item = 0; item < 5; ++item) {
            if (item) out << ',';
            out << transition.neighborhood_log_lambdas[item];
        }
        out << "],\"relation_residual\":" << transition.relation_residual
            << ",\"ptolemy\":" << (transition.ptolemy ? "true" : "false")
            << ",\"locally_valid\":" << (transition.locally_valid ? "true" : "false")
            << '}';
    }
    out << "],\n  \"common_refinement\": [";
    for (std::size_t index = 0; index < map.common_refinement.size(); ++index) {
        if (index) out << ',';
        const auto& triangle = map.common_refinement[index];
        out << "{\"input_face\":" << triangle.input_face
            << ",\"final_face\":" << triangle.final_face
            << ",\"source_homogeneous\":[";
        for (int corner = 0; corner < 3; ++corner) {
            if (corner) out << ',';
            out << '[' << triangle.source_homogeneous[corner][0] << ','
                << triangle.source_homogeneous[corner][1] << ','
                << triangle.source_homogeneous[corner][2] << ']';
        }
        out << "],\"target_homogeneous\":[";
        for (int corner = 0; corner < 3; ++corner) {
            if (corner) out << ',';
            const Vec4 value = triangle.target_homogeneous[corner];
            out << '[' << value.x << ',' << value.y << ',' << value.z << ',' << value.w << ']';
        }
        const auto write_vec4_array=[&](const std::array<Vec4,3>& values) {
            out << '[';
            for (int corner=0;corner<3;++corner) {
                if (corner) out << ',';
                const Vec4 value=values[corner];
                out << '[' << value.x << ',' << value.y << ',' << value.z
                    << ',' << value.w << ']';
            }
            out << ']';
        };
        out << "],\"target_shadow_high\":";
        write_vec4_array(triangle.target_shadow_high);
        out << ",\"target_shadow_correction\":";
        write_vec4_array(triangle.target_shadow_correction);
        out << ",\"target_shadow_residual\":";
        write_vec4_array(triangle.target_shadow_residual);
        out << ",\"target_shadow_power_of_two_exponent\":"
            << triangle.target_shadow_power_of_two_exponent
            << ",\"target_shadow_twofold_error_bound\":"
            << triangle.target_shadow_twofold_error_bound << '}';
    }
    out << "]\n}\n";
    return out.str();
}

}  // namespace reya::rivin
