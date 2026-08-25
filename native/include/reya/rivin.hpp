#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace reya::rivin {

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

struct Vec4 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 0.0;
};

struct FlipTransition {
    int edge_slot = -1;
    std::array<int, 2> face_slots{-1, -1};
    std::array<int, 2> old_diagonal{-1, -1};
    std::array<int, 2> new_diagonal{-1, -1};
    std::array<std::array<int, 3>, 2> old_faces{};
    std::array<std::array<int, 3>, 2> new_faces{};
    std::array<std::array<int, 3>, 2> old_face_chart_corners{};
    std::array<std::array<int, 3>, 2> new_face_chart_corners{};
    double old_log_lambda = 0.0;
    double new_log_lambda = 0.0;
    std::array<double, 5> neighborhood_log_lambdas{};
    double relation_residual = 0.0;
    bool ptolemy = false;
    bool locally_valid = false;
};

struct Mesh {
    std::vector<Vec3> vertices;
    std::vector<std::array<int, 3>> faces;
};

struct Certificate {
    bool topology_valid = false;
    bool optimizer_attempted = false;
    std::string topology_warning;
    int split_nonmanifold_vertices = 0;
    int added_vertex_copies = 0;
    int capped_boundary_loops = 0;
    int added_cap_vertices = 0;
    int added_cap_faces = 0;
    int compressed_handles = 0;
    int compression_cut_edges = 0;
    int compression_vertex_copies = 0;
    int compression_cap_faces = 0;
    bool optimizer_converged = false;
    bool planar_layout_valid = false;
    bool orientation_valid = false;
    bool convexity_valid = false;
    bool intrinsic_map_injective = false;
    bool factorized_map_available = false;
    bool precenter_intrinsic_orientation_valid = false;
    bool spherical_coordinates_usable = false;
    bool common_refinement_available = false;
    std::size_t common_refinement_triangles = 0;
    int reversed_common_refinement_triangles = 0;
    int collapsed_common_refinement_triangles = 0;
    double maximum_common_refinement_coverage_error = 0.0;
    double maximum_common_refinement_barycentric_correction = 0.0;
    double minimum_common_refinement_source_area = 0.0;
    double minimum_common_refinement_target_area = 0.0;
    int pole_limit_paths_checked = 0;
    double maximum_pole_limit_coordinate_change = 0.0;
    double maximum_pole_limit_log_scale_change = 0.0;
    bool pole_limit_stable = false;
    bool projective_scale_certified = false;
    int projective_conditioning_precision_bits = 0;
    double maximum_projective_scale_disagreement = 0.0;
    double maximum_projective_edge_log_relation_residual = 0.0;
    double maximum_projective_scale_cast_error = 0.0;
    bool projective_radialization_certified = false;
    bool projective_conditioning_applied = false;
    double minimum_projective_radialization_margin = 0.0;
    double minimum_projective_edge_ulp_separation = 0.0;
    double minimum_projective_face_sine = 0.0;
    int projective_conditioning_lobe_a = -1;
    int projective_conditioning_lobe_b = -1;
    int projective_conditioning_phase_vertex = -1;
    int projective_conditioning_bias_exponent = 0;
    int projective_conditioning_interior_blend_exponent = -1;
    int projective_conditioning_candidates_tested = 0;
    double projective_conditioning_wall_seconds = 0.0;
    double projective_rotation_orthogonality_residual = 0.0;
    double projective_rotation_determinant = 1.0;
    bool common_refinement_target_carrier_certified = false;
    double minimum_common_refinement_target_ray_margin = 0.0;
    double minimum_common_refinement_target_ray_sine = 0.0;
    double minimum_common_refinement_target_centroid_norm = 0.0;
    int duplicate_common_refinement_target_edges = 0;
    int collapsed_common_refinement_target_triangles = 0;
    int reversed_common_refinement_target_triangles = 0;
    // Version-8 universal carrier receipts.  These certify the Atlas512
    // mean-gauged target and its serialized Gamma/Twofold evaluator view.
    bool universal_projective_carrier_certified = false;
    int universal_projective_carrier_precision_bits = 0;
    double minimum_universal_projective_support = 0.0;
    double maximum_universal_projective_ray_norm_error = 0.0;
    double maximum_universal_projective_ray_roundtrip_error = 0.0;
    double maximum_universal_projective_scale_roundtrip_error = 0.0;
    bool universal_carrier_blob_certified = false;
    int universal_carrier_blob_encoding_version = 0;
    int universal_carrier_blob_precision_bits = 0;
    std::size_t universal_carrier_blob_value_count = 0;
    std::size_t universal_carrier_blob_byte_count = 0;
    std::string universal_carrier_blob_hash;
    double maximum_universal_carrier_blob_remainder = 0.0;
    double maximum_universal_carrier_blob_roundtrip_error = 0.0;
    bool wide_common_refinement_roundtrip_certified = false;
    std::size_t wide_common_refinement_cells = 0;
    std::size_t wide_common_refinement_target_crossings = 0;
    double wide_common_refinement_target_log_scale_span = 0.0;
    double minimum_wide_common_refinement_source_sigma = 0.0;
    double maximum_wide_common_refinement_source_roundtrip_error = 0.0;
    double maximum_wide_common_refinement_source_cast_residual = 0.0;
    double minimum_wide_common_refinement_gamma = 0.0;
    double maximum_wide_common_refinement_gamma_roundtrip_error = 0.0;
    double maximum_wide_common_refinement_shadow_residual = 0.0;
    double maximum_wide_common_refinement_shadow_twofold_error_bound = 0.0;
    double maximum_wide_common_refinement_shadow_roundtrip_error = 0.0;
    double minimum_wide_common_refinement_shadow_w = 0.0;
    int degenerate_delta_faces = 0;
    std::size_t certified_flip_transitions = 0;
    std::size_t invalid_flip_transitions = 0;
    double maximum_flip_relation_residual = 0.0;
    int planar_boundary_edges = 0;
    double minimum_signed_planar_area = 0.0;
    int reversed_planar_faces = 0;
    int collapsed_planar_faces = 0;
    bool planar_boundary_simple = false;
    bool chord_surrogate_orientation_valid = false;
    bool chord_surrogate_convexity_valid = false;
    int pole = -1;
    int pole_trials = 0;
    std::vector<int> attempted_poles;
    int newton_steps = 0;
    std::size_t initial_delaunay_flips = 0;
    std::size_t bound_construction_flips = 0;
    std::size_t optimization_flips = 0;
    int active_bounds = 0;
    double optimizer_tolerance = 0.0;
    double maximum_kkt_residual = 0.0;
    double pre_polish_kkt_residual = 0.0;
    double post_polish_kkt_residual = 0.0;
    int fixed_cell_polish_iterations = 0;
    int mixed_precision_polish_iterations = 0;
    int conditioned_ring_polish_iterations = 0;
    int conditioned_ring_vertices = 0;
    double maximum_conditioned_ring_residual = 0.0;
    double binary113_pre_curvature_residual = 0.0;
    double binary113_post_curvature_residual = 0.0;
    int binary512_curvature_polish_iterations = 0;
    double binary512_pre_curvature_residual = 0.0;
    double binary512_post_curvature_residual = 0.0;
    double binary512_pre_development_seam = 0.0;
    double pre_conditioning_seam = 0.0;
    bool pre_conditioning_seam_measured = false;
    double post_conditioning_seam = 0.0;
    std::string final_scale_representation;
    std::string reconstruction_method;
    bool development_attempted = false;
    bool development_orientation_valid = false;
    double reconstruction_edge_residual = 0.0;
    double maximum_elementary_holonomy = 0.0;
    double maximum_global_holonomy = 0.0;
    std::string reconstruction_gate_kind;
    int reconstruction_gate_face_a = -1;
    int reconstruction_gate_face_b = -1;
    int reconstruction_gate_vertex = -1;
    int development_non_tree_gates_checked = 0;
    int development_repeated_occurrences_checked = 0;
    int development_elementary_rings_checked = 0;
    bool conditioning_region_valid = false;
    int conditioning_region_components = 0;
    int conditioning_barrier_edges = 0;
    int worst_fundamental_cycle_faces = 0;
    int worst_fundamental_cycle_vertices = 0;
    double continuous_charge_centroid_residual = 0.0;
    bool continuous_charge_certified = false;
    double continuous_charge_primary_centroid_residual = 0.0;
    double continuous_charge_input_mass = 0.0;
    double continuous_charge_quadrature_mass = 0.0;
    double continuous_charge_relative_mass_defect = 0.0;
    double continuous_charge_first_moment_discrepancy = 0.0;
    double continuous_charge_second_moment_discrepancy = 0.0;
    double continuous_charge_raw_first_moment_discrepancy = 0.0;
    double continuous_charge_raw_second_moment_discrepancy = 0.0;
    double continuous_charge_first_action_error_allowance = 0.0;
    double continuous_charge_second_action_error_allowance = 0.0;
    double continuous_charge_quadrature_mass_upper_bound = 0.0;
    std::size_t continuous_charge_primary_points = 0;
    std::size_t continuous_charge_audit_points = 0;
    std::size_t continuous_charge_refined_cells = 0;
    int continuous_charge_maximum_depth = 0;
    int continuous_charge_zero_mass_faces = 0;
    double continuous_charge_wall_seconds = 0.0;
    int continuous_charge_original_translation_moves = 0;
    bool continuous_charge_translation_collapse_applied = false;
    double continuous_charge_translation_center_correction_magnitude = 0.0;
    double continuous_charge_translation_center_cast_error = 0.0;
    double continuous_charge_translation_action_cast_error = 0.0;
    double continuous_charge_translation_hi_only_action_defect = 0.0;
    bool continuous_charge_translation_hi_only_action_usable = true;
    double continuous_charge_translation_center_serialization_action_error = 0.0;
    double continuous_charge_translation_evaluator_arithmetic_error = 0.0;
    double continuous_charge_translation_origin_residual = 0.0;
    double continuous_charge_translation_inverse_origin_ball_margin = 1.0;
    int continuous_charge_translation_composition_precision_bits = 0;
    int continuous_charge_translation_estimated_conditioning_bits = 0;
    int continuous_charge_translation_available_precision_bits = 0;
    int continuous_charge_translation_collapse_stages = 0;
    double continuous_charge_maximum_action_condition = 1.0;
    double continuous_charge_maximum_action_error_bound = 0.0;
    std::size_t continuous_charge_binary64_points = 0;
    std::size_t continuous_charge_binary64_identity_points = 0;
    std::size_t continuous_charge_binary106_points = 0;
    std::size_t continuous_charge_binary113_fallback_points = 0;
    std::size_t continuous_charge_binary512_fallback_points = 0;
    double continuous_charge_decomposition_residual = 0.0;
    double continuous_charge_decomposition_rotation_orthogonality_error = 0.0;
    double continuous_charge_decomposition_rotation_determinant = 1.0;
    double continuous_charge_decomposition_replay_error = 0.0;
    double minimum_signed_spherical_area = 0.0;
    double signed_spherical_area = 0.0;
    double absolute_sphere_area_error = 0.0;
    double minimum_convexity_margin = 0.0;
    double wall_seconds = 0.0;
    std::string failure_stage;
    std::string message;
};

// One projective triangle in the common refinement of the repaired input
// triangulation and the final intrinsic triangulation.  source_homogeneous
// locates each corner in homogeneous barycentric coordinates of an input
// face.  target_homogeneous stores the
// corresponding pre-Mobius point as (x,y,z,w); division by w followed by
// radial normalization gives its point on the sphere.
struct RefinementTriangle {
    int input_face = -1;
    int final_face = -1;
    std::array<std::array<double, 3>, 3> source_homogeneous{};
    std::array<Vec4, 3> target_homogeneous{};
    // Density-ready paired target columns T_j/sigma_j.  One additional
    // power-of-two gauge is shared by all corners and components.  The exact
    // Atlas value lies within high+correction +/- residual componentwise.
    std::array<Vec4, 3> target_shadow_high{};
    std::array<Vec4, 3> target_shadow_correction{};
    std::array<Vec4, 3> target_shadow_residual{};
    int target_shadow_power_of_two_exponent = 0;
    double target_shadow_twofold_error_bound = 0.0;
};

// Cold authoritative carrier for format v8.  O(V) global projective rays,
// scales, and the mean-gauge center retain fixed-width binary512 records, as
// does the exact density-paired target of every cell corner.  O(cells)
// source/Gamma coefficients use one dyadic gauge per matrix and a
// structure-of-arrays high+low+outward-radius binary64 expansion.
struct UniversalCarrierSidecar {
    std::string encoding =
        "base64-atlas512-global-target-f64x2-radius-soa-be";
    int encoding_version = 3;
    int precision_bits = 512;
    int scalar_record_bytes = 69;
    int expansion_record_bytes = 24;
    std::size_t vertex_count = 0;
    std::size_t cell_count = 0;
    std::size_t ray_value_count = 0;
    std::size_t scale_value_count = 0;
    std::size_t center_value_count = 0;
    std::size_t target_value_count = 0;
    std::size_t source_value_count = 0;
    std::size_t gamma_value_count = 0;
    std::size_t source_exponent_count = 0;
    std::size_t gamma_exponent_count = 0;
    std::size_t global_value_count = 0;
    std::size_t value_count = 0;
    std::size_t decoded_byte_count = 0;
    std::string hash_algorithm = "fnv1a64";
    std::string payload_hash;
    std::string payload_base64;
    double maximum_encoding_remainder = 0.0;
    double maximum_roundtrip_error = 0.0;
};

struct FactorizedMap {
    int format_version = 8;
    Mesh normalized_input;
    Mesh final_intrinsic_mesh;
    std::vector<double> final_log_scale_factors;
    std::vector<double> final_log_scale_factor_corrections;
    // Populated only when conditioned development needs more than the
    // binary64 high-plus-correction compatibility view.  Decimal strings
    // retain the exact binary512 values used by the authoritative atlas and
    // common refinement without asking JSON readers to round them to double.
    std::vector<std::string> final_log_scale_factors_binary512;
    // PROJECTIVE rays/scales and exact source/Gamma companions live in this
    // one cold, hashed binary sidecar; curvature variables u remain above.
    UniversalCarrierSidecar universal_carrier;
    std::vector<Vec2> punctured_planar_vertices;
    std::vector<FlipTransition> flip_transitions;
    std::vector<Vec3> mobius_translation_centers;
    // Each correction is the low part of the corresponding binary64 center.
    // The authoritative centering parameter is center+correction and is
    // evaluated with compensated arithmetic.  The list has length zero for
    // legacy maps and otherwise exactly matches mobius_translation_centers.
    std::vector<Vec3> mobius_translation_center_corrections;
    std::array<std::string, 3> mobius_translation_center_binary512{
        "0", "0", "0"};
    int mobius_original_translation_moves = 0;
    bool mobius_translation_collapse_applied = false;
    // F=R*T_c for the most recently collapsed sequence (the prior canonical
    // representative followed by all moves accepted in that stage).  The
    // cumulative raw-move count is stored separately.  The centered
    // representative deliberately discards R, since rotations are the
    // residual gauge after hyperbolic barycentering.
    std::array<Vec3, 3> mobius_discarded_rotation{
        Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};
    bool homogeneous_convexification_applied = false;
    Vec3 homogeneous_convexification_center{};
    std::array<Vec3, 3> homogeneous_convexification_rotation{
        Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};
    int homogeneous_convexification_lobe_a = -1;
    int homogeneous_convexification_lobe_b = -1;
    int homogeneous_convexification_phase_vertex = -1;
    int homogeneous_convexification_bias_exponent = 0;
    int homogeneous_convexification_interior_blend_exponent = -1;
    int homogeneous_convexification_precision_bits = 0;
    std::vector<RefinementTriangle> common_refinement;
    int pole = -1;
};

struct Result {
    Mesh spherical_mesh;
    std::vector<double> scale_factors;
    std::vector<double> scale_factor_corrections;
    std::vector<double> lower_bounds;
    FactorizedMap map;
    Certificate certificate;
};

// A point in one triangle of the repaired input surface.  Public evaluation
// accepts no chart, pole, or carrier-selection option: the version-8 common
// refinement is the sole authoritative map.
struct SurfaceLocation {
    int input_face = -1;
    std::array<double, 3> barycentric{};
};

// Per-query, fail-closed arithmetic receipt.  Margins are dimensionless after
// column normalization; error bounds are absolute.  Batch receipts contain
// the worst error and minimum margin over all their query receipts.
struct EvaluationCertificate {
    bool certified = false;
    std::size_t candidate_cells = 0;
    std::size_t agreeing_boundary_cells = 0;
    double source_determinant_margin = 0.0;
    double target_determinant_margin = 0.0;
    double minimum_cell_margin = 0.0;
    double target_ray_margin = 0.0;
    double target_inverse_residual = 0.0;
    double carrier_error_bound = 0.0;
    double roundtrip_error_bound = 0.0;
    double log_area_jacobian_error_bound = 0.0;
};

struct ForwardEvaluation {
    Vec3 precenter_sphere{};
    double log_area_jacobian = 0.0;
    int input_face = -1;
    int final_face = -1;
    std::size_t refinement_cell = 0;
    std::array<double, 3> cell_barycentric{};
    bool on_boundary = false;
    EvaluationCertificate certificate;
};

struct InverseEvaluation {
    SurfaceLocation source;
    Vec3 precenter_sphere{};
    double log_area_jacobian = 0.0;
    int final_face = -1;
    std::size_t refinement_cell = 0;
    std::array<double, 3> cell_barycentric{};
    bool on_boundary = false;
    EvaluationCertificate certificate;
};

struct ForwardBatch {
    std::vector<ForwardEvaluation> evaluations;
    EvaluationCertificate certificate;
};

struct InverseBatch {
    std::vector<InverseEvaluation> evaluations;
    EvaluationCertificate certificate;
};

struct EvaluatorPreparationReceipt {
    std::size_t prepare_count = 0;
    double prepare_wall_seconds = 0.0;
};

// The only public evaluation route.  Construction eagerly consumes and
// validates one factorized map, then owns its immutable decoded carrier and
// indices for the evaluator's complete lifetime.
class PreparedFactorizedMapEvaluator final {
  public:
    explicit PreparedFactorizedMapEvaluator(FactorizedMap&& map);
    ~PreparedFactorizedMapEvaluator();

    PreparedFactorizedMapEvaluator(
        PreparedFactorizedMapEvaluator&&) noexcept;
    PreparedFactorizedMapEvaluator& operator=(
        PreparedFactorizedMapEvaluator&&) noexcept;

    PreparedFactorizedMapEvaluator(
        const PreparedFactorizedMapEvaluator&) = delete;
    PreparedFactorizedMapEvaluator& operator=(
        const PreparedFactorizedMapEvaluator&) = delete;

    ForwardBatch evaluate_batch(
        std::span<const SurfaceLocation> queries) const;
    InverseBatch inverse_precenter_batch(
        std::span<const Vec3> queries) const;

    EvaluatorPreparationReceipt preparation_receipt() const;
    int pole() const;
    int format_version() const;

  private:
    struct Impl;
    std::unique_ptr<const Impl> impl_;
};

// Construct the certified intrinsic, factorized map for one caller-selected
// pole and stop before continuous-charge/Mobius centering.  The input must
// already be a repaired, closed genus-zero proxy. Solver parameters and
// topology repair are intentionally not public execution choices.
Result uniformize_intrinsic(const Mesh& input, int pole);
Mesh read_off(const std::string& path);
void write_off(const Mesh& mesh, const std::string& path);
std::string certificate_json(const Certificate& certificate);
std::string factorized_map_json(const FactorizedMap& map);

}  // namespace reya::rivin
