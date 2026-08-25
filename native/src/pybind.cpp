#include "reya/rivin.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

using F64Array = py::array_t<double, py::array::c_style>;
using I64Array = py::array_t<std::int64_t, py::array::c_style>;
using reya::rivin::Certificate;
using reya::rivin::EvaluationCertificate;
using reya::rivin::FactorizedMap;
using reya::rivin::Mesh;
using reya::rivin::PreparedFactorizedMapEvaluator;
using reya::rivin::Result;
using reya::rivin::SurfaceLocation;
using reya::rivin::Vec3;

constexpr const char* evaluator_lifecycle =
    "move-owned-eager-single-preparation-per-factorized-map-v1";

py::dict evaluation_receipt(const EvaluationCertificate& value) {
    py::dict result;
    result["certified"] = value.certified;
    result["candidate_cells"] = value.candidate_cells;
    result["agreeing_boundary_cells"] = value.agreeing_boundary_cells;
    result["source_determinant_margin"] = value.source_determinant_margin;
    result["target_determinant_margin"] = value.target_determinant_margin;
    result["minimum_cell_margin"] = value.minimum_cell_margin;
    result["target_ray_margin"] = value.target_ray_margin;
    result["target_inverse_residual"] = value.target_inverse_residual;
    result["carrier_error_bound"] = value.carrier_error_bound;
    result["roundtrip_error_bound"] = value.roundtrip_error_bound;
    result["log_area_jacobian_error_bound"] =
        value.log_area_jacobian_error_bound;
    return result;
}

void require_certified_result(const Result& result, int pole) {
    const Certificate& c = result.certificate;
    const auto& carrier = result.map.universal_carrier;
    const bool no_repair =
        c.split_nonmanifold_vertices == 0 && c.added_vertex_copies == 0 &&
        c.capped_boundary_loops == 0 && c.added_cap_vertices == 0 &&
        c.added_cap_faces == 0 && c.compressed_handles == 0 &&
        c.compression_cut_edges == 0 && c.compression_vertex_copies == 0 &&
        c.compression_cap_faces == 0;
    const bool one_pole =
        c.pole == pole && c.pole_trials == 1 &&
        c.attempted_poles == std::vector<int>{pole} &&
        result.map.pole == pole;
    const bool complete =
        c.topology_valid && c.optimizer_converged && c.planar_layout_valid &&
        c.orientation_valid && c.development_orientation_valid &&
        c.projective_scale_certified &&
        c.projective_radialization_certified &&
        c.factorized_map_available && c.common_refinement_available &&
        c.common_refinement_target_carrier_certified &&
        c.universal_projective_carrier_certified &&
        c.universal_carrier_blob_certified &&
        c.wide_common_refinement_roundtrip_certified &&
        c.intrinsic_map_injective &&
        c.precenter_intrinsic_orientation_valid &&
        c.spherical_coordinates_usable;
    const bool exact_carrier =
        c.universal_carrier_blob_encoding_version == 3 &&
        c.universal_carrier_blob_precision_bits == 512 &&
        carrier.encoding ==
            "base64-atlas512-global-target-f64x2-radius-soa-be" &&
        carrier.encoding_version == 3 && carrier.precision_bits == 512 &&
        carrier.target_value_count == 12 * result.map.common_refinement.size() &&
        carrier.payload_hash == c.universal_carrier_blob_hash &&
        carrier.decoded_byte_count == c.universal_carrier_blob_byte_count;
    const bool precenter =
        result.map.format_version == 8 &&
        result.map.mobius_translation_centers.empty() &&
        result.map.mobius_translation_center_corrections.empty();
    if (c.failure_stage.empty() && c.message.empty() && no_repair && one_pole &&
        complete && exact_carrier && precenter)
        return;
    std::string message = "native intrinsic result failed its owning binding gate";
    if (!c.failure_stage.empty()) message += " at " + c.failure_stage;
    if (!c.message.empty()) message += ": " + c.message;
    throw std::runtime_error(message);
}

class CertifiedFactorizedMap {
  public:
    CertifiedFactorizedMap(FactorizedMap&& map,std::string certificate_json)
        : evaluator_(std::move(map)),
          certificate_json_(std::move(certificate_json)) {}

    py::tuple forward(const I64Array& face_indices,
                      const F64Array& barycentric) const {
        const py::buffer_info face_info = face_indices.request();
        const py::buffer_info bary_info = barycentric.request();
        if (face_info.ndim != 1 || bary_info.ndim != 2 ||
            bary_info.shape[0] != face_info.shape[0] ||
            bary_info.shape[1] != 3)
            throw py::value_error(
                "forward arrays must have shapes (n,) and (n, 3)");
        const py::ssize_t count = face_info.shape[0];
        if (count < 1)
            throw py::value_error("forward batch must contain at least one query");
        const auto face = face_indices.unchecked<1>();
        const auto bary = barycentric.unchecked<2>();
        std::vector<SurfaceLocation> queries;
        queries.reserve(static_cast<std::size_t>(count));
        for (py::ssize_t row = 0; row < count; ++row) {
            const std::int64_t value = face(row);
            if (value < std::numeric_limits<int>::min() ||
                value > std::numeric_limits<int>::max())
                throw py::value_error("forward face index exceeds native int range");
            queries.push_back(
                {static_cast<int>(value), {bary(row, 0), bary(row, 1), bary(row, 2)}});
        }
        reya::rivin::ForwardBatch batch;
        {
            py::gil_scoped_release release;
            batch = evaluator_.evaluate_batch(queries);
        }
        if (!batch.certificate.certified ||
            batch.evaluations.size() != static_cast<std::size_t>(count))
            throw std::runtime_error("native forward batch omitted its certificate");
        py::array_t<double> points({count, py::ssize_t{3}});
        py::array_t<double> log_jacobian({count});
        auto point = points.mutable_unchecked<2>();
        auto log_j = log_jacobian.mutable_unchecked<1>();
        for (py::ssize_t row = 0; row < count; ++row) {
            const auto& value = batch.evaluations[static_cast<std::size_t>(row)];
            if (!value.certificate.certified)
                throw std::runtime_error(
                    "native forward query omitted its certificate");
            point(row, 0) = value.precenter_sphere.x;
            point(row, 1) = value.precenter_sphere.y;
            point(row, 2) = value.precenter_sphere.z;
            log_j(row) = value.log_area_jacobian;
        }
        return py::make_tuple(
            std::move(points), std::move(log_jacobian),
            evaluation_receipt(batch.certificate));
    }

    py::tuple inverse(const F64Array& points) const {
        const py::buffer_info info = points.request();
        if (info.ndim != 2 || info.shape[1] != 3)
            throw py::value_error("inverse points must have shape (n, 3)");
        const py::ssize_t count = info.shape[0];
        if (count < 1)
            throw py::value_error("inverse batch must contain at least one query");
        const auto point = points.unchecked<2>();
        std::vector<Vec3> queries;
        queries.reserve(static_cast<std::size_t>(count));
        for (py::ssize_t row = 0; row < count; ++row)
            queries.push_back({point(row, 0), point(row, 1), point(row, 2)});
        reya::rivin::InverseBatch batch;
        {
            py::gil_scoped_release release;
            batch = evaluator_.inverse_precenter_batch(queries);
        }
        if (!batch.certificate.certified ||
            batch.evaluations.size() != static_cast<std::size_t>(count))
            throw std::runtime_error("native inverse batch omitted its certificate");
        py::array_t<std::int64_t> faces({count});
        py::array_t<double> barycentric({count, py::ssize_t{3}});
        auto face = faces.mutable_unchecked<1>();
        auto bary = barycentric.mutable_unchecked<2>();
        for (py::ssize_t row = 0; row < count; ++row) {
            const auto& value = batch.evaluations[static_cast<std::size_t>(row)];
            if (!value.certificate.certified)
                throw std::runtime_error(
                    "native inverse query omitted its certificate");
            face(row) = value.source.input_face;
            bary(row, 0) = value.source.barycentric[0];
            bary(row, 1) = value.source.barycentric[1];
            bary(row, 2) = value.source.barycentric[2];
        }
        return py::make_tuple(
            std::move(faces), std::move(barycentric),
            evaluation_receipt(batch.certificate));
    }

    const std::string& certificate_json() const { return certificate_json_; }
    int pole() const { return evaluator_.pole(); }
    int format_version() const { return evaluator_.format_version(); }

    py::dict evaluator_preparation_receipt() const {
        const auto receipt=evaluator_.preparation_receipt();
        py::dict result;
        result["prepare_count"]=receipt.prepare_count;
        result["prepare_wall_seconds"]=receipt.prepare_wall_seconds;
        result["lifecycle"]=evaluator_lifecycle;
        return result;
    }

  private:
    PreparedFactorizedMapEvaluator evaluator_;
    std::string certificate_json_;
};

std::unique_ptr<CertifiedFactorizedMap> uniformize_intrinsic(
    const F64Array& vertices, const I64Array& faces, int pole) {
    const py::buffer_info vertex_info = vertices.request();
    const py::buffer_info face_info = faces.request();
    if (vertex_info.ndim != 2 || vertex_info.shape[1] != 3 ||
        face_info.ndim != 2 || face_info.shape[1] != 3)
        throw py::value_error(
            "native mesh arrays must have shapes (vertices, 3) and (faces, 3)");
    if (vertex_info.shape[0] > std::numeric_limits<int>::max())
        throw py::value_error("native mesh has too many vertices");
    const auto vertex = vertices.unchecked<2>();
    const auto face = faces.unchecked<2>();
    Mesh mesh;
    mesh.vertices.reserve(static_cast<std::size_t>(vertex_info.shape[0]));
    for (py::ssize_t row = 0; row < vertex_info.shape[0]; ++row) {
        const Vec3 value{vertex(row, 0), vertex(row, 1), vertex(row, 2)};
        if (!std::isfinite(value.x + value.y + value.z))
            throw py::value_error("native mesh vertices must be finite");
        mesh.vertices.push_back(value);
    }
    mesh.faces.reserve(static_cast<std::size_t>(face_info.shape[0]));
    for (py::ssize_t row = 0; row < face_info.shape[0]; ++row) {
        std::array<int, 3> triangle{};
        for (int corner = 0; corner < 3; ++corner) {
            const std::int64_t value = face(row, corner);
            if (value < 0 || value >= vertex_info.shape[0] ||
                value > std::numeric_limits<int>::max())
                throw py::value_error("native mesh face index is out of range");
            triangle[corner] = static_cast<int>(value);
        }
        mesh.faces.push_back(triangle);
    }
    std::unique_ptr<CertifiedFactorizedMap> output;
    {
        py::gil_scoped_release release;
        Result result=reya::rivin::uniformize_intrinsic(mesh, pole);
        require_certified_result(result, pole);
        std::string certificate_json=
            reya::rivin::certificate_json(result.certificate);
        output=std::make_unique<CertifiedFactorizedMap>(
            std::move(result.map),std::move(certificate_json));
    }
    return output;
}

}  // namespace

PYBIND11_MODULE(_rivin, module) {
    module.doc() = "Private owning binding for the certified REYA v8 carrier";
    py::class_<CertifiedFactorizedMap>(module, "CertifiedFactorizedMap")
        .def(
            "forward", &CertifiedFactorizedMap::forward,
            py::arg("face_indices").noconvert(),
            py::arg("barycentric").noconvert())
        .def(
            "inverse", &CertifiedFactorizedMap::inverse,
            py::arg("precenter_points").noconvert())
        .def_property_readonly(
            "certificate_json", &CertifiedFactorizedMap::certificate_json)
        .def_property_readonly("pole", &CertifiedFactorizedMap::pole)
        .def_property_readonly(
            "format_version", &CertifiedFactorizedMap::format_version)
        .def_property_readonly(
            "evaluator_preparation_receipt",
            &CertifiedFactorizedMap::evaluator_preparation_receipt);
    module.def(
        "_uniformize_intrinsic", &uniformize_intrinsic,
        py::arg("vertices").noconvert(), py::arg("faces").noconvert(),
        py::arg("pole"));
}
