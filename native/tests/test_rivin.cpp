#include "reya/rivin.hpp"

#include <Eigen/LU>

#include <boost/multiprecision/cpp_bin_float.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::vector<std::uint8_t> decode_base64(const std::string& input) {
    std::array<int,256> value{};
    value.fill(-1);
    const std::string alphabet=
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int index=0;index<64;++index)
        value[static_cast<unsigned char>(alphabet[index])]=index;
    std::vector<std::uint8_t> output;
    std::uint32_t word=0;
    int bits=0;
    for (char character:input) {
        if (character=='=') break;
        const int digit=value[static_cast<unsigned char>(character)];
        require(digit>=0,"carrier payload is not valid base64");
        word=(word<<6)|static_cast<std::uint32_t>(digit);
        bits+=6;
        if (bits>=8) {
            bits-=8;
            output.push_back(static_cast<std::uint8_t>(word>>bits));
            word&=(UINT32_C(1)<<bits)-1;
        }
    }
    return output;
}

std::string fnv1a64_hex(const std::vector<std::uint8_t>& input) {
    std::uint64_t hash=UINT64_C(14695981039346656037);
    for (std::uint8_t byte:input) {
        hash^=byte;
        hash*=UINT64_C(1099511628211);
    }
    const char digit[]="0123456789abcdef";
    std::string output(16,'0');
    for (int index=15;index>=0;--index) {
        output[index]=digit[hash&15];
        hash>>=4;
    }
    return output;
}

std::string encode_base64(const std::vector<std::uint8_t>& input) {
    const std::string alphabet=
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string output;
    for (std::size_t offset=0;offset<input.size();offset+=3) {
        const std::size_t remaining=input.size()-offset;
        const std::uint32_t word=
            (static_cast<std::uint32_t>(input[offset])<<16) |
            (remaining>1 ? static_cast<std::uint32_t>(input[offset+1])<<8 : 0) |
            (remaining>2 ? static_cast<std::uint32_t>(input[offset+2]) : 0);
        output.push_back(alphabet[(word>>18)&63]);
        output.push_back(alphabet[(word>>12)&63]);
        output.push_back(remaining>1 ? alphabet[(word>>6)&63] : '=');
        output.push_back(remaining>2 ? alphabet[word&63] : '=');
    }
    return output;
}

void write_big_endian_int32(std::vector<std::uint8_t>& output,
                            std::size_t offset,std::int32_t value) {
    require(offset+4<=output.size(),"carrier int32 write exceeds its payload");
    std::uint32_t bits=0;
    std::memcpy(&bits,&value,sizeof(bits));
    for (int byte=3;byte>=0;--byte) {
        output[offset+byte]=static_cast<std::uint8_t>(bits&255);
        bits>>=8;
    }
}

void write_big_endian_double(std::vector<std::uint8_t>& output,
                             std::size_t offset,double value) {
    require(offset+8<=output.size(),"carrier double write exceeds its payload");
    std::uint64_t bits=0;
    std::memcpy(&bits,&value,sizeof(bits));
    for (int byte=7;byte>=0;--byte) {
        output[offset+byte]=static_cast<std::uint8_t>(bits&255);
        bits>>=8;
    }
}

void write_atlas_double_record(std::vector<std::uint8_t>& output,
                               std::size_t base,double value) {
    require(base+69<=output.size(),
            "Atlas512 record write exceeds its payload");
    std::fill(output.begin()+static_cast<std::ptrdiff_t>(base),
              output.begin()+static_cast<std::ptrdiff_t>(base+69),0);
    require(std::isfinite(value),
            "test carrier requires a finite Atlas value");
    if (value==0.0) return;
    output[base]=value<0.0 ? 2 : 1;
    int exponent=0;
    double fraction=std::frexp(std::abs(value),&exponent);
    std::uint32_t exponent_bits=0;
    const std::int32_t signed_exponent=exponent;
    std::memcpy(&exponent_bits,&signed_exponent,sizeof(exponent_bits));
    for (int byte=0;byte<4;++byte)
        output[base+1+byte]=static_cast<std::uint8_t>(
            exponent_bits>>(8*(3-byte)));
    for (int byte=0;byte<64;++byte) {
        fraction*=256.0;
        const int digit=static_cast<int>(fraction);
        output[base+5+byte]=static_cast<std::uint8_t>(digit);
        fraction-=digit;
    }
    require(fraction==0.0,
            "test binary64 value did not fit an Atlas512 record");
}

reya::rivin::UniversalCarrierSidecar make_unit_owner_carrier(
    const reya::rivin::FactorizedMap& map,int source_exponent=0,
    int gamma_exponent=0) {
    const auto& owner_rays=map.final_intrinsic_mesh.vertices;
    const std::size_t cell_count=map.common_refinement.size();
    reya::rivin::UniversalCarrierSidecar carrier;
    carrier.vertex_count=owner_rays.size();
    carrier.cell_count=cell_count;
    carrier.ray_value_count=3*carrier.vertex_count;
    carrier.scale_value_count=carrier.vertex_count;
    carrier.center_value_count=3;
    carrier.target_value_count=12*carrier.cell_count;
    carrier.source_value_count=9*carrier.cell_count;
    carrier.gamma_value_count=9*carrier.cell_count;
    carrier.source_exponent_count=carrier.cell_count;
    carrier.gamma_exponent_count=carrier.cell_count;
    carrier.global_value_count=4*carrier.vertex_count+3;
    carrier.value_count=carrier.global_value_count+
        carrier.target_value_count+
        carrier.source_value_count+carrier.gamma_value_count;
    std::vector<std::uint8_t> bytes(8*cell_count,0);
    const auto append_atlas_double=[&](double value) {
        const std::size_t base=bytes.size();
        bytes.resize(base+69,0);
        write_atlas_double_record(bytes,base,value);
    };
    for (int axis=0;axis<3;++axis)
        for (const auto ray:owner_rays)
            append_atlas_double(axis==0 ? ray.x : axis==1 ? ray.y : ray.z);
    for (std::size_t vertex=0;vertex<carrier.vertex_count;++vertex)
        append_atlas_double(0.0);
    for (int coordinate=0;coordinate<3;++coordinate)
        append_atlas_double(0.0);
    for (int coordinate=0;coordinate<4;++coordinate)
        for (int corner=0;corner<3;++corner)
            for (std::size_t cell=0;cell<cell_count;++cell) {
                const auto& triangle=map.common_refinement[cell];
                const double high=coordinate==0 ?
                    triangle.target_shadow_high[corner].x :
                    coordinate==1 ? triangle.target_shadow_high[corner].y :
                    coordinate==2 ? triangle.target_shadow_high[corner].z :
                                    triangle.target_shadow_high[corner].w;
                const double correction=coordinate==0 ?
                    triangle.target_shadow_correction[corner].x :
                    coordinate==1 ?
                        triangle.target_shadow_correction[corner].y :
                    coordinate==2 ?
                        triangle.target_shadow_correction[corner].z :
                        triangle.target_shadow_correction[corner].w;
                append_atlas_double(high+correction);
            }
    const std::size_t expansion_base=bytes.size();
    const std::size_t expansion_group_bytes=3*9*cell_count*8;
    bytes.resize(bytes.size()+
        static_cast<std::size_t>(carrier.expansion_record_bytes)*
            (carrier.source_value_count+carrier.gamma_value_count),0);
    for (std::size_t cell=0;cell<cell_count;++cell) {
        write_big_endian_int32(bytes,4*cell,source_exponent);
        write_big_endian_int32(
            bytes,4*cell_count+4*cell,gamma_exponent);
        for (int row=0;row<3;++row)
            for (int column=0;column<3;++column) {
                const std::size_t value_index=
                    (static_cast<std::size_t>(row)*3+column)*cell_count+cell;
                const double source=std::ldexp(
                    map.common_refinement[cell]
                        .source_homogeneous[column][row],-source_exponent);
                write_big_endian_double(
                    bytes,expansion_base+8*value_index,source);
                write_big_endian_double(
                    bytes,expansion_base+expansion_group_bytes+
                        8*value_index,row==column ? 1.0 : 0.0);
            }
    }
    carrier.decoded_byte_count=bytes.size();
    carrier.payload_hash=fnv1a64_hex(bytes);
    carrier.payload_base64=encode_base64(bytes);
    return carrier;
}

std::int32_t read_big_endian_int32(
    const std::vector<std::uint8_t>& input,std::size_t offset) {
    require(offset+4<=input.size(),"carrier int32 exceeds its payload");
    std::uint32_t bits=0;
    for (int byte=0;byte<4;++byte)
        bits=(bits<<8)|input[offset+byte];
    std::int32_t result=0;
    std::memcpy(&result,&bits,sizeof(result));
    return result;
}

double read_big_endian_double(
    const std::vector<std::uint8_t>& input,std::size_t offset) {
    require(offset+8<=input.size(),"carrier double exceeds its payload");
    std::uint64_t bits=0;
    for (int byte=0;byte<8;++byte)
        bits=(bits<<8)|input[offset+byte];
    double result=0.0;
    std::memcpy(&result,&bits,sizeof(result));
    require(std::isfinite(result),"carrier double is not finite");
    return result;
}

long double decode_atlas512_record(
    const std::vector<std::uint8_t>& input,std::size_t offset) {
    require(offset+69<=input.size(),"carrier scalar exceeds its payload");
    const int sign=input[offset];
    if (sign==0) return 0.0L;
    require(sign==1 || sign==2,"carrier scalar has an invalid sign tag");
    const int exponent=read_big_endian_int32(input,offset+1);
    long double fraction=0.0L;
    for (int item=63;item>=0;--item)
        fraction=std::ldexp(
            fraction+static_cast<long double>(input[offset+5+item]),-8);
    const long double value=std::ldexp(fraction,exponent);
    return sign==2 ? -value : value;
}

reya::rivin::Vec3 evaluate_one(
    const reya::rivin::PreparedFactorizedMapEvaluator& evaluator,
    int input_face,const std::array<double,3>& barycentric) {
    const std::array<reya::rivin::SurfaceLocation,1> query{{
        {input_face,barycentric}}};
    return evaluator.evaluate_batch(query).evaluations.front().precenter_sphere;
}

bool same_evaluation_certificate(
    const reya::rivin::EvaluationCertificate& first,
    const reya::rivin::EvaluationCertificate& second) {
    return first.certified==second.certified &&
        first.candidate_cells==second.candidate_cells &&
        first.agreeing_boundary_cells==second.agreeing_boundary_cells &&
        first.source_determinant_margin==second.source_determinant_margin &&
        first.target_determinant_margin==second.target_determinant_margin &&
        first.minimum_cell_margin==second.minimum_cell_margin &&
        first.target_ray_margin==second.target_ray_margin &&
        first.target_inverse_residual==second.target_inverse_residual &&
        first.carrier_error_bound==second.carrier_error_bound &&
        first.roundtrip_error_bound==second.roundtrip_error_bound &&
        first.log_area_jacobian_error_bound==
            second.log_area_jacobian_error_bound;
}

bool same_forward_batch(const reya::rivin::ForwardBatch& first,
                        const reya::rivin::ForwardBatch& second) {
    if (!same_evaluation_certificate(first.certificate,second.certificate) ||
        first.evaluations.size()!=second.evaluations.size()) return false;
    for (std::size_t index=0;index<first.evaluations.size();++index) {
        const auto& a=first.evaluations[index];
        const auto& b=second.evaluations[index];
        if (a.precenter_sphere.x!=b.precenter_sphere.x ||
            a.precenter_sphere.y!=b.precenter_sphere.y ||
            a.precenter_sphere.z!=b.precenter_sphere.z ||
            a.log_area_jacobian!=b.log_area_jacobian ||
            a.input_face!=b.input_face || a.final_face!=b.final_face ||
            a.refinement_cell!=b.refinement_cell ||
            a.cell_barycentric!=b.cell_barycentric ||
            a.on_boundary!=b.on_boundary ||
            !same_evaluation_certificate(a.certificate,b.certificate))
            return false;
    }
    return true;
}

bool same_inverse_batch(const reya::rivin::InverseBatch& first,
                        const reya::rivin::InverseBatch& second) {
    if (!same_evaluation_certificate(first.certificate,second.certificate) ||
        first.evaluations.size()!=second.evaluations.size()) return false;
    for (std::size_t index=0;index<first.evaluations.size();++index) {
        const auto& a=first.evaluations[index];
        const auto& b=second.evaluations[index];
        if (a.source.input_face!=b.source.input_face ||
            a.source.barycentric!=b.source.barycentric ||
            a.precenter_sphere.x!=b.precenter_sphere.x ||
            a.precenter_sphere.y!=b.precenter_sphere.y ||
            a.precenter_sphere.z!=b.precenter_sphere.z ||
            a.log_area_jacobian!=b.log_area_jacobian ||
            a.final_face!=b.final_face ||
            a.refinement_cell!=b.refinement_cell ||
            a.cell_barycentric!=b.cell_barycentric ||
            a.on_boundary!=b.on_boundary ||
            !same_evaluation_certificate(a.certificate,b.certificate))
            return false;
    }
    return true;
}

static_assert(std::is_move_constructible_v<
              reya::rivin::PreparedFactorizedMapEvaluator>);
static_assert(std::is_move_assignable_v<
              reya::rivin::PreparedFactorizedMapEvaluator>);
static_assert(!std::is_copy_constructible_v<
              reya::rivin::PreparedFactorizedMapEvaluator>);
static_assert(!std::is_copy_assignable_v<
              reya::rivin::PreparedFactorizedMapEvaluator>);

int main() {
    using reya::rivin::Mesh;
    Mesh tetrahedron;
    const double s = 1.0 / std::sqrt(3.0);
    tetrahedron.vertices = {{s, s, s}, {-s, -s, s}, {-s, s, -s}, {s, -s, -s}};
    tetrahedron.faces = {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}};
    constexpr int explicit_pole = 0;
    auto result = reya::rivin::uniformize_intrinsic(
        tetrahedron, explicit_pole);
    const std::string certificate_json =
        reya::rivin::certificate_json(result.certificate);
    std::cout << certificate_json;
    require(certificate_json.find("\"pre_polish_kkt_residual\"") !=
                std::string::npos,
            "certificate serialization omitted the pre-polish residual");
    require(certificate_json.find("\"post_polish_kkt_residual\"") !=
                std::string::npos,
            "certificate serialization omitted the post-polish residual");
    require(certificate_json.find("\"mixed_precision_polish_iterations\"") !=
                std::string::npos,
            "certificate serialization omitted the polish iteration count");
    require(certificate_json.find("\"maximum_global_holonomy\"") !=
                std::string::npos,
            "certificate serialization omitted the global holonomy");
    require(certificate_json.find("\"worst_fundamental_cycle_vertices\"") !=
                std::string::npos,
            "certificate serialization omitted the conditioning region");
    require(certificate_json.find("\"universal_projective_carrier_certified\"") !=
                std::string::npos &&
                certificate_json.find(
                    "\"wide_common_refinement_roundtrip_certified\"") !=
                    std::string::npos &&
                certificate_json.find(
                    "\"maximum_wide_common_refinement_shadow_residual\"") !=
                    std::string::npos,
            "certificate serialization omitted version-8 carrier receipts");
    require(result.certificate.reconstruction_method ==
                "deterministic intrinsic flat development",
            "homogeneous arithmetic changed the direct-method identity");
    require(result.certificate.topology_valid, "topology rejected");
    require(result.certificate.optimizer_converged, "optimizer did not converge");
    require(result.certificate.failure_stage.empty() &&
                result.certificate.message.empty(),
            "certified precenter endpoint did not finish cleanly");
    require(result.certificate.pole == explicit_pole &&
                result.certificate.pole_trials == 1 &&
                result.certificate.attempted_poles ==
                    std::vector<int>{explicit_pole},
            "intrinsic endpoint did not retain exactly one explicit pole");
    require(result.certificate.split_nonmanifold_vertices == 0 &&
                result.certificate.added_vertex_copies == 0 &&
                result.certificate.capped_boundary_loops == 0 &&
                result.certificate.added_cap_vertices == 0 &&
                result.certificate.added_cap_faces == 0 &&
                result.certificate.compressed_handles == 0 &&
                result.certificate.compression_cut_edges == 0 &&
                result.certificate.compression_vertex_copies == 0 &&
                result.certificate.compression_cap_faces == 0,
            "intrinsic endpoint performed a native topology repair");
    bool negative_pole_rejected=false;
    try {
        (void)reya::rivin::uniformize_intrinsic(tetrahedron,-1);
    } catch (const std::invalid_argument&) {
        negative_pole_rejected=true;
    }
    require(negative_pole_rejected,
            "intrinsic endpoint accepted an implicit pole request");
    bool out_of_range_pole_rejected=false;
    try {
        (void)reya::rivin::uniformize_intrinsic(
            tetrahedron,static_cast<int>(tetrahedron.vertices.size()));
    } catch (const std::invalid_argument&) {
        out_of_range_pole_rejected=true;
    }
    require(out_of_range_pole_rejected,
            "intrinsic endpoint stamped an out-of-range pole attempt");
    require(result.certificate.orientation_valid, "sphere orientation rejected");
    require(result.certificate.intrinsic_map_injective, "analytic map was not injective");
    require(!result.certificate.convexity_valid,
            "precenter endpoint aliased injectivity to an uncertified convexity claim");
    require(result.certificate.spherical_coordinates_usable,
            "spherical vertex coordinates were not usable");
    require(result.certificate.factorized_map_available, "factorized map was not recorded");
    require(result.certificate.common_refinement_available,
            "common refinement was not certified");
    require(result.certificate.projective_radialization_certified,
            "projective target was not certified for radialization");
    require(result.certificate.projective_scale_certified,
            "projective vertex scales were not certified");
    require(result.certificate.projective_conditioning_precision_bits == 512,
            "projective carrier was not evaluated in binary512");
    require(result.certificate.maximum_projective_scale_disagreement <= 1e-9 &&
                result.certificate.maximum_projective_edge_log_relation_residual <=
                    1e-9 &&
                result.certificate.maximum_projective_scale_cast_error <= 1e-12,
            "projective scale equations were inconsistent");
    require(result.certificate.minimum_projective_edge_ulp_separation >= 64.0,
            "serialized projective edge lacked a 64-ULP margin");
    require(result.certificate.minimum_projective_face_sine > 1e-10,
            "serialized projective face was numerically collapsed");
    require(result.certificate.common_refinement_target_carrier_certified &&
                result.certificate.minimum_common_refinement_target_ray_margin >
                    1e-12 &&
                result.certificate.minimum_common_refinement_target_ray_sine >
                    1e-14 &&
                result.certificate.duplicate_common_refinement_target_edges == 0 &&
                result.certificate.collapsed_common_refinement_target_triangles ==
                    0 &&
                result.certificate.reversed_common_refinement_target_triangles ==
                    0,
            "serialized common-refinement target carrier was not injective");
    require(result.certificate.universal_projective_carrier_certified &&
                result.certificate.universal_projective_carrier_precision_bits==512 &&
                result.certificate.minimum_universal_projective_support>0.0 &&
                result.certificate.maximum_universal_projective_ray_roundtrip_error==0.0 &&
                result.certificate.maximum_universal_projective_scale_roundtrip_error==0.0,
            "version-8 universal projective carrier was not certified");
    require(result.certificate.universal_carrier_blob_certified &&
                result.certificate.universal_carrier_blob_encoding_version==3 &&
                result.certificate.universal_carrier_blob_precision_bits==512 &&
                result.certificate.universal_carrier_blob_value_count>0 &&
                result.certificate.universal_carrier_blob_byte_count>0 &&
                result.certificate.universal_carrier_blob_hash.size()==16 &&
                result.certificate.maximum_universal_carrier_blob_remainder==0.0 &&
                result.certificate
                        .maximum_universal_carrier_blob_roundtrip_error==0.0,
            "version-8 universal carrier blob was not certified");
    require(result.certificate.wide_common_refinement_roundtrip_certified &&
                result.certificate.wide_common_refinement_cells==
                    result.map.common_refinement.size() &&
                result.certificate
                        .minimum_wide_common_refinement_source_sigma>0.0 &&
                result.certificate
                        .maximum_wide_common_refinement_source_roundtrip_error==
                    0.0 &&
                result.certificate
                        .maximum_wide_common_refinement_source_cast_residual<=
                    1e-15 &&
                result.certificate.minimum_wide_common_refinement_gamma>0.0 &&
                result.certificate.maximum_wide_common_refinement_gamma_roundtrip_error==0.0 &&
                result.certificate.maximum_wide_common_refinement_shadow_roundtrip_error==0.0 &&
                result.certificate.minimum_wide_common_refinement_shadow_w>0.0,
            "version-8 common-refinement carrier did not roundtrip");
    require(result.certificate.minimum_projective_radialization_margin > 1e-12,
            "convexifying homogeneous boost lacks a strict face-plane margin");
    require(result.certificate.precenter_intrinsic_orientation_valid,
            "precenter intrinsic orientation was not certified");
    require(!result.certificate.continuous_charge_certified &&
                result.certificate.continuous_charge_primary_points == 0 &&
                result.certificate.continuous_charge_audit_points == 0 &&
                result.certificate.continuous_charge_original_translation_moves == 0 &&
                result.map.mobius_translation_centers.empty() &&
                result.map.mobius_translation_center_corrections.empty() &&
                result.map.mobius_original_translation_moves == 0 &&
                !result.map.mobius_translation_collapse_applied,
            "precenter intrinsic endpoint ran Mobius centering");
    require(result.map.homogeneous_convexification_applied ==
                result.certificate.projective_conditioning_applied,
            "map and certificate disagree on projective conditioning");
    require(result.certificate.projective_rotation_orthogonality_residual <=
                1e-12 &&
                result.certificate.projective_rotation_determinant > 0.0,
            "stored projective rotation is not orientation-preserving SO(3)");
    require(result.certificate.common_refinement_triangles == tetrahedron.faces.size(),
            "identity common refinement has the wrong triangle count");
    require(result.certificate.invalid_flip_transitions == 0, "a flip transition is invalid");
    require(result.map.punctured_planar_vertices.size() == tetrahedron.vertices.size(),
            "planar chart has the wrong vertex count");
    require(result.map.final_intrinsic_mesh.faces.size() == tetrahedron.faces.size(),
            "final intrinsic connectivity has the wrong face count");
    require(result.map.flip_transitions.size() ==
                result.certificate.initial_delaunay_flips +
                    result.certificate.optimization_flips,
            "flip history does not reproduce the reported transition count");
    const std::string map_json = reya::rivin::factorized_map_json(result.map);
    require(result.map.format_version==8,
            "factorized map did not advertise the version-8 carrier");
    const auto& carrier=result.map.universal_carrier;
    const std::vector<std::uint8_t> carrier_bytes=
        decode_base64(carrier.payload_base64);
    require(carrier.encoding==
                "base64-atlas512-global-target-f64x2-radius-soa-be" &&
                carrier.encoding_version==3 && carrier.precision_bits==512 &&
                carrier.scalar_record_bytes==69 &&
                carrier.expansion_record_bytes==24 &&
                carrier.vertex_count==result.map.final_intrinsic_mesh.vertices.size() &&
                carrier.cell_count==result.map.common_refinement.size() &&
                carrier.source_exponent_count==carrier.cell_count &&
                carrier.gamma_exponent_count==carrier.cell_count &&
                carrier.global_value_count==4*carrier.vertex_count+3 &&
                carrier.target_value_count==12*carrier.cell_count &&
                carrier.decoded_byte_count==carrier_bytes.size() &&
                carrier.payload_hash==fnv1a64_hex(carrier_bytes) &&
                carrier.maximum_encoding_remainder==0.0 &&
                carrier.maximum_roundtrip_error==0.0,
            "factorized map lost its fixed-width universal carrier sidecar");
    for (const auto& triangle:result.map.common_refinement) {
        require(triangle.target_shadow_twofold_error_bound>0.0 &&
                    std::isfinite(triangle.target_shadow_twofold_error_bound),
                "paired target shadow lacks its Twofold error bound");
        for (int corner=0;corner<3;++corner) {
            require(triangle.target_shadow_high[corner].w+
                        triangle.target_shadow_correction[corner].w-
                        triangle.target_shadow_residual[corner].w>0.0,
                    "paired target shadow left the positive cone");
        }
    }
    require(map_json.find("\"flip_transitions\"") != std::string::npos,
            "factorized map serialization omitted transitions");
    require(map_json.find("\"mobius_translation_centers\": []") !=
                std::string::npos,
            "precenter factorized map serialization retained a Mobius center");
    require(map_json.find("\"mobius_translation_center_corrections\"") !=
                std::string::npos &&
                map_json.find("\"mobius_translation_center_binary512\"") !=
                    std::string::npos &&
                map_json.find("\"mobius_discarded_rotation\"") !=
                    std::string::npos,
            "factorized map serialization omitted empty centering provenance");
    require(map_json.find("\"final_log_scale_factors\"") != std::string::npos,
            "factorized map serialization omitted conformal scales");
    require(map_json.find("\"final_log_scale_factor_corrections\"") !=
                std::string::npos,
            "factorized map serialization omitted conformal-scale corrections");
    require(map_json.find("\"final_log_scale_factors_binary512\"") !=
                std::string::npos,
            "factorized map serialization omitted exact wide scales");
    require(map_json.find("\"universal_carrier\"") != std::string::npos &&
                map_json.find("\"payload_hash\"") != std::string::npos &&
                map_json.find("\"payload\"") != std::string::npos &&
                map_json.find("\"target_shadow_correction\"") !=
                    std::string::npos &&
                map_json.find("\"target_shadow_residual\"") !=
                    std::string::npos,
            "factorized map serialization omitted the paired carrier shadow");
    require(map_json.find("\"source_homogeneous_binary512\"")==
                std::string::npos &&
                map_json.find("\"target_base_penner_gamma_binary512\"")==
                    std::string::npos,
            "factorized map retained per-cell exact decimal strings");
    std::cerr << "version-8 factorized-map bytes " << map_json.size() << '\n';
    require(map_json.find("\"homogeneous_convexification_rotation\"") !=
                std::string::npos &&
                map_json.find("\"homogeneous_convexification_bias_exponent\"") !=
                    std::string::npos,
            "factorized map serialization omitted conditioning provenance");
    require(map_json.find("\"common_refinement\"") != std::string::npos,
            "factorized map serialization omitted the common refinement");
    require(result.certificate.absolute_sphere_area_error < 1e-6, "sphere area rejected");
    reya::rivin::PreparedFactorizedMapEvaluator result_evaluator{
        reya::rivin::FactorizedMap(result.map)};
    const auto tetra_center=evaluate_one(
        result_evaluator,0,{1.0/3.0,1.0/3.0,1.0/3.0});
    require(std::abs(std::sqrt(tetra_center.x * tetra_center.x +
                               tetra_center.y * tetra_center.y +
                               tetra_center.z * tetra_center.z) - 1.0) < 1e-12,
            "triangle-interior evaluator left the unit sphere");
    int opposite_pole_face = -1;
    for (int face = 0; face < static_cast<int>(tetrahedron.faces.size()); ++face)
        if (std::find(tetrahedron.faces[face].begin(),
                      tetrahedron.faces[face].end(),
                      result.certificate.pole) == tetrahedron.faces[face].end())
            opposite_pole_face = face;
    require(opposite_pole_face >= 0,
            "regular tetrahedron lacks a face opposite the puncture");
    const auto opposite_center=evaluate_one(
        result_evaluator,opposite_pole_face,
        {1.0/3.0,1.0/3.0,1.0/3.0});
    require(std::isfinite(opposite_center.x + opposite_center.y +
                          opposite_center.z),
            "opposite-pole face center hit the old zero spatial ray");
    require(std::abs(std::sqrt(opposite_center.x * opposite_center.x +
                               opposite_center.y * opposite_center.y +
                               opposite_center.z * opposite_center.z) - 1.0) < 1e-12,
            "opposite-pole face center did not radialize to the sphere");
    for (int corner = 0; corner < 3; ++corner) {
        std::array<double, 3> bary{};
        bary[corner] = 1.0;
        const auto mapped=evaluate_one(result_evaluator,0,bary);
        const auto expected = result.spherical_mesh.vertices[tetrahedron.faces[0][corner]];
        const double error = std::sqrt((mapped.x - expected.x) * (mapped.x - expected.x) +
                                       (mapped.y - expected.y) * (mapped.y - expected.y) +
                                       (mapped.z - expected.z) * (mapped.z - expected.z));
        require(error < 1e-10, "common-refinement evaluator changed an input vertex");
    }

    // Evaluator regressions independent of the optimizer start with a
    // well-conditioned identity projective cell.
    reya::rivin::FactorizedMap filtered_map;
    filtered_map.normalized_input.vertices={{0,0,0},{1,0,0},{0,1,0}};
    filtered_map.normalized_input.faces={{0,1,2}};
    filtered_map.final_intrinsic_mesh.vertices={{1,0,0},{0,1,0},{0,0,1}};
    filtered_map.final_intrinsic_mesh.faces={{0,1,2}};
    reya::rivin::RefinementTriangle filtered_cell;
    filtered_cell.input_face=0;
    filtered_cell.final_face=0;
    for (int corner=0;corner<3;++corner)
        filtered_cell.source_homogeneous[corner][corner]=1.0;
    filtered_cell.target_shadow_high={
        reya::rivin::Vec4{1,0,0,1},
        reya::rivin::Vec4{0,1,0,1},
        reya::rivin::Vec4{0,0,1,1}};
    filtered_map.common_refinement={filtered_cell};
    // A nonzero Gamma exponent is deliberate: Gamma is serialization-scaled
    // before the paired hot target is formed, so it must not appear again in
    // the cold-to-hot replay exponent.
    filtered_map.universal_carrier=make_unit_owner_carrier(
        filtered_map,0,17);
    reya::rivin::PreparedFactorizedMapEvaluator filtered_evaluator{
        reya::rivin::FactorizedMap(filtered_map)};
    const auto ordinary_zero_center=evaluate_one(
        filtered_evaluator,0,{0.2,0.3,0.5});
    const long double ordinary_norm=std::sqrt(
        0.2L*0.2L+0.3L*0.3L+0.5L*0.5L);
    const reya::rivin::Vec3 ordinary_oracle{
        static_cast<double>(0.2L/ordinary_norm),
        static_cast<double>(0.3L/ordinary_norm),
        static_cast<double>(0.5L/ordinary_norm)};
    const double ordinary_error=std::hypot(
        ordinary_zero_center.x-ordinary_oracle.x,
        std::hypot(ordinary_zero_center.y-ordinary_oracle.y,
                   ordinary_zero_center.z-ordinary_oracle.z));
    require(ordinary_error<=2.5e-11/1024.0,
            "ordinary zero-center binary64 action escaped its wide oracle");

    // Closed-form B=X=I contract, including one eager preparation, inverse
    // normalization, Jacobian, empty batches, and indexed failures.
    const reya::rivin::FactorizedMap identity_map=filtered_map;
    reya::rivin::PreparedFactorizedMapEvaluator identity_evaluator{
        reya::rivin::FactorizedMap(identity_map)};
    const auto identity_preparation=
        identity_evaluator.preparation_receipt();
    require(identity_preparation.prepare_count==1 &&
                std::isfinite(identity_preparation.prepare_wall_seconds) &&
                identity_preparation.prepare_wall_seconds>=0.0,
            "identity evaluator was not prepared exactly once");
    const std::array<reya::rivin::SurfaceLocation,1> identity_location{{
        {0,{0.2,0.3,0.5}}}};
    const auto identity_forward=
        identity_evaluator.evaluate_batch(identity_location);
    require(identity_forward.certificate.certified &&
                identity_forward.evaluations.size()==1 &&
                identity_forward.evaluations[0].certificate.certified,
            "identity batch lacks an all-or-nothing certificate");
    require(std::abs(identity_forward.evaluations[0].log_area_jacobian+
                3.0*std::log(static_cast<double>(ordinary_norm)))<1e-12,
            "B=X=I log-area Jacobian missed its closed form");
    require(std::hypot(
                identity_forward.evaluations[0].precenter_sphere.x-
                    ordinary_zero_center.x,
                std::hypot(
                    identity_forward.evaluations[0].precenter_sphere.y-
                        ordinary_zero_center.y,
                    identity_forward.evaluations[0].precenter_sphere.z-
                        ordinary_zero_center.z))<1e-15,
            "prepared identity evaluator changed its point result");
    const std::array<reya::rivin::Vec3,1> identity_direction{{
        identity_forward.evaluations[0].precenter_sphere}};
    const auto identity_inverse=
        identity_evaluator.inverse_precenter_batch(identity_direction);
    require(identity_inverse.certificate.certified &&
                identity_inverse.evaluations.size()==1 &&
                identity_inverse.evaluations[0].source.input_face==0,
            "identity inverse did not return its source face");
    for (int coordinate=0;coordinate<3;++coordinate)
        require(std::abs(
                    identity_inverse.evaluations[0].source.barycentric[coordinate]-
                    identity_location[0].barycentric[coordinate])<1e-12,
                "B=X=I inverse missed its source barycentric coordinate");
    const std::vector<reya::rivin::SurfaceLocation> no_locations;
    const std::vector<reya::rivin::Vec3> no_directions;
    require(identity_evaluator.evaluate_batch(no_locations)
                    .certificate.certified &&
                identity_evaluator.inverse_precenter_batch(no_directions)
                    .certificate.certified,
            "empty bidirectional batch was not vacuously certified");
    bool indexed_inverse_failure=false;
    try {
        const std::array<reya::rivin::Vec3,2> mixed_queries{{
            identity_direction[0],{2,0,0}}};
        (void)identity_evaluator.inverse_precenter_batch(mixed_queries);
    } catch (const std::runtime_error& error) {
        indexed_inverse_failure=
            std::string(error.what()).find("inverse query 1:")!=
            std::string::npos;
    }
    require(indexed_inverse_failure,
            "inverse batch did not fail all-or-nothing at the query index");
    const auto identity_preparation_after_use=
        identity_evaluator.preparation_receipt();
    require(identity_preparation_after_use.prepare_count==
                identity_preparation.prepare_count &&
                identity_preparation_after_use.prepare_wall_seconds==
                    identity_preparation.prepare_wall_seconds,
            "forward/inverse calls repeated evaluator preparation");

    // Const batch calls share only immutable prepared state.  Exercise the
    // same handle concurrently and require bit-identical serial receipts.
    std::exception_ptr concurrent_failure;
    std::mutex concurrent_failure_mutex;
    std::vector<std::thread> evaluator_threads;
    for (int thread_index=0;thread_index<4;++thread_index) {
        evaluator_threads.emplace_back([&] {
            try {
                for (int iteration=0;iteration<4;++iteration) {
                    require(same_forward_batch(
                                identity_evaluator.evaluate_batch(
                                    identity_location),identity_forward),
                            "concurrent forward evaluation changed its result");
                    require(same_inverse_batch(
                                identity_evaluator.inverse_precenter_batch(
                                    identity_direction),identity_inverse),
                            "concurrent inverse evaluation changed its result");
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(concurrent_failure_mutex);
                if (!concurrent_failure)
                    concurrent_failure=std::current_exception();
            }
        });
    }
    for (auto& thread:evaluator_threads) thread.join();
    if (concurrent_failure) std::rethrow_exception(concurrent_failure);
    require(identity_evaluator.preparation_receipt().prepare_count==1,
            "concurrent const calls repeated evaluator preparation");

    // The pimpl owns the moved map and remains valid after the originating
    // map and moved-from handle have both been destroyed.
    auto lifetime_evaluator=[&] {
        reya::rivin::FactorizedMap local_map=identity_map;
        reya::rivin::PreparedFactorizedMapEvaluator source{
            std::move(local_map)};
        reya::rivin::PreparedFactorizedMapEvaluator destination{
            std::move(source)};
        bool moved_from_rejected=false;
        try {
            (void)source.preparation_receipt();
        } catch (const std::logic_error&) {
            moved_from_rejected=true;
        }
        require(moved_from_rejected,
                "move construction left the source evaluator callable");
        return destination;
    }();
    reya::rivin::PreparedFactorizedMapEvaluator move_assignment_target{
        reya::rivin::FactorizedMap(identity_map)};
    move_assignment_target=std::move(lifetime_evaluator);
    require(same_forward_batch(
                move_assignment_target.evaluate_batch(identity_location),
                identity_forward) &&
            same_inverse_batch(
                move_assignment_target.inverse_precenter_batch(
                    identity_direction),identity_inverse) &&
            move_assignment_target.preparation_receipt().prepare_count==1,
            "move-owned evaluator lost its prepared map lifetime");
    bool move_assignment_source_rejected=false;
    try {
        (void)lifetime_evaluator.format_version();
    } catch (const std::logic_error&) {
        move_assignment_source_rejected=true;
    }
    require(move_assignment_source_rejected,
            "move assignment left the source evaluator callable");

    // The regular tetrahedron exercises true closed-surface boundary
    // agreement at an interior point, a shared edge, and a shared vertex.
    const std::array<reya::rivin::SurfaceLocation,3> tetra_locations{{
        {0,{0.2,0.3,0.5}},
        {0,{0.5,0.5,0.0}},
        {0,{1.0,0.0,0.0}}}};
    const auto tetra_forward=result_evaluator.evaluate_batch(tetra_locations);
    std::array<reya::rivin::Vec3,3> tetra_directions{};
    double tetra_maximum_inverse_residual=0.0;
    for (int index=0;index<3;++index) {
        tetra_directions[index]=
            tetra_forward.evaluations[index].precenter_sphere;
        tetra_maximum_inverse_residual=std::max(
            tetra_maximum_inverse_residual,
            tetra_forward.evaluations[index].certificate
                .target_inverse_residual);
        require(tetra_forward.evaluations[index].on_boundary==(index>0),
                "tetrahedron boundary classification is not deterministic");
    }
    require(tetra_forward.certificate.target_inverse_residual==
                tetra_maximum_inverse_residual,
            "forward batch did not retain its maximum target inverse residual");
    const auto tetra_inverse=
        result_evaluator.inverse_precenter_batch(tetra_directions);
    for (int index=0;index<3;++index) {
        const auto& inverse=tetra_inverse.evaluations[index];
        const auto inverse_face=result.map.normalized_input.faces[
            inverse.source.input_face];
        reya::rivin::Vec3 inverse_point{};
        for (int corner=0;corner<3;++corner) {
            const auto vertex=result.map.normalized_input.vertices[
                inverse_face[corner]];
            inverse_point.x+=inverse.source.barycentric[corner]*vertex.x;
            inverse_point.y+=inverse.source.barycentric[corner]*vertex.y;
            inverse_point.z+=inverse.source.barycentric[corner]*vertex.z;
        }
        const auto source_face=result.map.normalized_input.faces[0];
        reya::rivin::Vec3 expected{};
        for (int corner=0;corner<3;++corner) {
            const auto vertex=result.map.normalized_input.vertices[
                source_face[corner]];
            expected.x+=tetra_locations[index].barycentric[corner]*vertex.x;
            expected.y+=tetra_locations[index].barycentric[corner]*vertex.y;
            expected.z+=tetra_locations[index].barycentric[corner]*vertex.z;
        }
        require(std::hypot(inverse_point.x-expected.x,
                    std::hypot(inverse_point.y-expected.y,
                               inverse_point.z-expected.z))<1e-10,
                "tetrahedron inverse changed the source surface point");
    }

    // Central finite differences independently audit the physical-to-sphere
    // area density reported by the pointwise analytic Jacobian.
    constexpr double jacobian_step=1e-6;
    const std::array<reya::rivin::SurfaceLocation,5> jacobian_locations{{
        {0,{0.2,0.3,0.5}},
        {0,{0.2+jacobian_step,0.3,0.5-jacobian_step}},
        {0,{0.2-jacobian_step,0.3,0.5+jacobian_step}},
        {0,{0.2,0.3+jacobian_step,0.5-jacobian_step}},
        {0,{0.2,0.3-jacobian_step,0.5+jacobian_step}}}};
    const auto jacobian_batch=
        result_evaluator.evaluate_batch(jacobian_locations);
    const auto difference=[](reya::rivin::Vec3 a,reya::rivin::Vec3 b) {
        return reya::rivin::Vec3{a.x-b.x,a.y-b.y,a.z-b.z};
    };
    const auto scale=[](double factor,reya::rivin::Vec3 a) {
        return reya::rivin::Vec3{factor*a.x,factor*a.y,factor*a.z};
    };
    const auto cross3=[](reya::rivin::Vec3 a,reya::rivin::Vec3 b) {
        return reya::rivin::Vec3{
            a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
    };
    const auto norm3=[](reya::rivin::Vec3 a) {
        return std::sqrt(a.x*a.x+a.y*a.y+a.z*a.z);
    };
    const auto du=scale(0.5/jacobian_step,difference(
        jacobian_batch.evaluations[1].precenter_sphere,
        jacobian_batch.evaluations[2].precenter_sphere));
    const auto dv=scale(0.5/jacobian_step,difference(
        jacobian_batch.evaluations[3].precenter_sphere,
        jacobian_batch.evaluations[4].precenter_sphere));
    const auto physical_u=difference(
        result.map.normalized_input.vertices[tetrahedron.faces[0][0]],
        result.map.normalized_input.vertices[tetrahedron.faces[0][2]]);
    const auto physical_v=difference(
        result.map.normalized_input.vertices[tetrahedron.faces[0][1]],
        result.map.normalized_input.vertices[tetrahedron.faces[0][2]]);
    const double finite_difference_jacobian=
        norm3(cross3(du,dv))/norm3(cross3(physical_u,physical_v));
    const double analytic_jacobian=std::exp(
        jacobian_batch.evaluations[0].log_area_jacobian);
    require(std::abs(finite_difference_jacobian-analytic_jacobian)/
                analytic_jacobian<1e-6,
            "pointwise log-area Jacobian failed its finite-difference audit");

    const auto preparation_failure=[](reya::rivin::FactorizedMap map) {
        try {
            reya::rivin::PreparedFactorizedMapEvaluator evaluator{
                std::move(map)};
            (void)evaluator;
        } catch (const std::exception& error) {
            return std::string(error.what());
        }
        return std::string{};
    };
    const auto preparation_rejects=[&](reya::rivin::FactorizedMap map) {
        return !preparation_failure(std::move(map)).empty();
    };
    const auto forward_rejects=[](reya::rivin::FactorizedMap map,
                                  reya::rivin::SurfaceLocation location) {
        try {
            reya::rivin::PreparedFactorizedMapEvaluator evaluator{
                std::move(map)};
            const std::array<reya::rivin::SurfaceLocation,1> query{{location}};
            (void)evaluator.evaluate_batch(query);
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    const auto forward_failure=[](
            reya::rivin::FactorizedMap map,
            reya::rivin::SurfaceLocation location) {
        try {
            reya::rivin::PreparedFactorizedMapEvaluator evaluator{
                std::move(map)};
            const std::array<reya::rivin::SurfaceLocation,1> query{{location}};
            (void)evaluator.evaluate_batch(query);
        } catch (const std::exception& error) {
            return std::string(error.what());
        }
        return std::string{};
    };
    const auto owner_face_map=[&](
            const std::array<reya::rivin::Vec3,3>& ray) {
        auto map=identity_map;
        map.final_intrinsic_mesh.vertices.assign(ray.begin(),ray.end());
        for (int corner=0;corner<3;++corner) {
            map.common_refinement[0].target_shadow_high[corner]={
                ray[corner].x,ray[corner].y,ray[corner].z,1.0};
            map.common_refinement[0].target_shadow_correction[corner]={};
            map.common_refinement[0].target_shadow_residual[corner]={};
        }
        map.universal_carrier=make_unit_owner_carrier(map,0,17);
        return map;
    };

    // The old component-box determinant loses the smallest subnormal even
    // though the serialized Atlas determinant is exactly nonzero.  Owner
    // preparation must advance to the later pointwise ray gate instead of
    // inventing a singular face from independently rounded components.
    const double micro_xy=std::ldexp(1.0,-500);
    const double micro_z=std::ldexp(1.0,-74);
    const double old_minor_lower=std::nextafter(
        micro_xy*micro_z,-std::numeric_limits<double>::infinity());
    const double old_determinant_lower=std::nextafter(
        micro_xy*old_minor_lower,
        -std::numeric_limits<double>::infinity());
    require(old_determinant_lower==0.0 &&
                micro_xy*micro_xy*micro_z==
                    std::numeric_limits<double>::denorm_min(),
            "micro owner fixture did not straddle zero in the old component box");
    const auto micro_owner=owner_face_map({{
        {micro_xy,0,0},{0,micro_xy,0},{0,0,micro_z}}});
    const std::string micro_failure=forward_failure(
        micro_owner,{0,{0.0,0.0,1.0}});
    require(micro_failure.find(
                "common-refinement target ray interval contains the origin")!=
                std::string::npos,
            "exact micro owner did not pass owner-face preparation");

    // This matrix has a healthy exact determinant and target margin, while
    // Eigen's binary64 inverse leaves a residual above the public 1e-10 gate.
    // The exact adjugate cap must cover an interior forward/inverse roundtrip
    // without consulting that obsolete inverse.
    const std::array<reya::rivin::Vec3,3> ill_owner_ray{{
        {70.353474379845807,0,0},
        {-0.0017991843554644527,0.97083728350748189,0},
        {-44543.283054702762,10.680219962792055,
         0.11936503600408378}}};
    Eigen::Matrix3d old_owner_matrix;
    for (int column=0;column<3;++column) {
        old_owner_matrix(0,column)=ill_owner_ray[column].x;
        old_owner_matrix(1,column)=ill_owner_ray[column].y;
        old_owner_matrix(2,column)=ill_owner_ray[column].z;
    }
    require((old_owner_matrix*old_owner_matrix.inverse()-
                Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff()>1e-10,
            "ill-conditioned owner fixture did not fail the old inverse gate");
    const auto ill_owner=owner_face_map(ill_owner_ray);
    reya::rivin::PreparedFactorizedMapEvaluator ill_evaluator{
        reya::rivin::FactorizedMap(ill_owner)};
    const std::array<reya::rivin::SurfaceLocation,1> ill_location{{
        {0,{1.0/3.0,1.0/3.0,1.0/3.0}}}};
    const auto ill_forward=ill_evaluator.evaluate_batch(ill_location);
    require(ill_forward.certificate.certified,
            "exact owner cap rejected an ill-conditioned nonsingular face");
    const std::array<reya::rivin::Vec3,1> ill_direction{{
        ill_forward.evaluations[0].precenter_sphere}};
    const auto ill_inverse=ill_evaluator.inverse_precenter_batch(
        ill_direction);
    require(ill_inverse.certificate.certified &&
                ill_inverse.evaluations.size()==1,
            "exact owner cap BVH lost an ill-conditioned interior direction");

    // The old target gate cast the Atlas inverse to binary64 and multiplied
    // that rounded matrix back by the target.  This nonsingular triangular
    // target has a healthy normalized determinant margin, but that obsolete
    // product exceeds 1e-10.  Pointwise Atlas Cramer coordinates remain
    // precise enough for the unchanged public forward/inverse gates.
    const std::array<reya::rivin::Vec3,3> ill_target_ray{{
        {70.353474379845807,0,0},
        {-0.0017991843554644527,0.97083728350748189,0},
        {-4.0*44543.283054702762,10.680219962792055,
         0.11936503600408378}}};
    Eigen::Matrix3d old_target_matrix;
    for (int column=0;column<3;++column) {
        old_target_matrix(0,column)=ill_target_ray[column].x;
        old_target_matrix(1,column)=ill_target_ray[column].y;
        old_target_matrix(2,column)=ill_target_ray[column].z;
    }
    using TestWide=boost::multiprecision::number<
        boost::multiprecision::cpp_bin_float<512>>;
    const TestWide wide_a=old_target_matrix(0,0);
    const TestWide wide_b=old_target_matrix(0,1);
    const TestWide wide_c=old_target_matrix(0,2);
    const TestWide wide_d=old_target_matrix(1,1);
    const TestWide wide_e=old_target_matrix(1,2);
    const TestWide wide_f=old_target_matrix(2,2);
    const TestWide wide_inverse_00=TestWide(1)/wide_a;
    const TestWide wide_inverse_01=-wide_b/(wide_a*wide_d);
    const TestWide wide_inverse_02=(wide_b*wide_e-wide_c*wide_d)/
        (wide_a*wide_d*wide_f);
    const TestWide wide_inverse_11=TestWide(1)/wide_d;
    const TestWide wide_inverse_12=-wide_e/(wide_d*wide_f);
    const TestWide wide_inverse_22=TestWide(1)/wide_f;
    Eigen::Matrix3d old_rounded_exact_inverse=Eigen::Matrix3d::Zero();
    old_rounded_exact_inverse(0,0)=wide_inverse_00.convert_to<double>();
    old_rounded_exact_inverse(0,1)=
        wide_inverse_01.convert_to<double>();
    old_rounded_exact_inverse(0,2)=
        wide_inverse_02.convert_to<double>();
    old_rounded_exact_inverse(1,1)=wide_inverse_11.convert_to<double>();
    old_rounded_exact_inverse(1,2)=
        wide_inverse_12.convert_to<double>();
    old_rounded_exact_inverse(2,2)=wide_inverse_22.convert_to<double>();
    require((old_target_matrix*old_rounded_exact_inverse-
                Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff()>1e-10,
            "ill-conditioned target fixture did not fail the old product gate");
    const auto ill_target=owner_face_map(ill_target_ray);
    reya::rivin::PreparedFactorizedMapEvaluator ill_target_evaluator{
        reya::rivin::FactorizedMap(ill_target)};
    const auto ill_target_forward=
        ill_target_evaluator.evaluate_batch(ill_location);
    const std::array<reya::rivin::Vec3,1> ill_target_direction{{
        ill_target_forward.evaluations[0].precenter_sphere}};
    const auto ill_target_inverse=
        ill_target_evaluator.inverse_precenter_batch(ill_target_direction);
    const auto& ill_target_receipt=
        ill_target_forward.evaluations[0].certificate;
    const auto emitted=ill_target_forward.evaluations[0].precenter_sphere;
    const TestWide exact_z0=wide_inverse_00*TestWide(emitted.x)+
        wide_inverse_01*TestWide(emitted.y)+
        wide_inverse_02*TestWide(emitted.z);
    const TestWide exact_z1=wide_inverse_11*TestWide(emitted.y)+
        wide_inverse_12*TestWide(emitted.z);
    const TestWide exact_z2=wide_inverse_22*TestWide(emitted.z);
    const TestWide exact_z_sum=exact_z0+exact_z1+exact_z2;
    const TestWide exact_third=TestWide(1)/TestWide(3);
    const TestWide delta0=exact_z0/exact_z_sum-exact_third;
    const TestWide delta1=exact_z1/exact_z_sum-exact_third;
    const TestWide delta2=exact_z2/exact_z_sum-exact_third;
    const TestWide exact_emitted_discrepancy=sqrt(
        delta0*delta0+delta1*delta1+delta2*delta2);
    require(ill_target_forward.certificate.certified &&
                ill_target_inverse.certificate.certified &&
                ill_target_receipt.target_inverse_residual>0.0 &&
                ill_target_receipt.target_inverse_residual<1e-10 &&
                TestWide(ill_target_receipt.target_inverse_residual)>=
                    exact_emitted_discrepancy &&
                ill_target_receipt.roundtrip_error_bound>=
                    ill_target_receipt.target_inverse_residual &&
                ill_target_forward.certificate.target_inverse_residual==
                    ill_target_receipt.target_inverse_residual &&
                ill_target_inverse.certificate.target_inverse_residual==
                    ill_target_inverse.evaluations[0].certificate
                        .target_inverse_residual,
            "Atlas target Cramer route rejected a nonsingular target");

    const auto zero_owner=owner_face_map({{
        {1,0,0},{0,1,0},{1,1,0}}});
    require(preparation_failure(zero_owner).find(
                "universal owner face exact determinant is zero")!=
                std::string::npos,
            "exactly singular owner face escaped its zero determinant gate");
    auto singular_target=identity_map;
    singular_target.common_refinement[0].target_shadow_high[2]=
        singular_target.common_refinement[0].target_shadow_high[0];
    singular_target.universal_carrier=make_unit_owner_carrier(
        singular_target,0,17);
    require(preparation_failure(std::move(singular_target)).find(
                "target determinant interval contains zero")!=
                std::string::npos,
            "exactly singular target escaped constructor rejection");

    // A shared dyadic gauge changes neither q nor log J.  The error receipt
    // must therefore be relative to the whole cell, never to an absolute 1.
    auto gauge_scaled_map=identity_map;
    const double gauge_scale=std::ldexp(1.0,-80);
    for (auto& cell:gauge_scaled_map.common_refinement) {
        const auto scale_vec4=[&](reya::rivin::Vec4& value) {
            value.x*=gauge_scale;
            value.y*=gauge_scale;
            value.z*=gauge_scale;
            value.w*=gauge_scale;
        };
        for (int corner=0;corner<3;++corner) {
            scale_vec4(cell.target_shadow_high[corner]);
            scale_vec4(cell.target_shadow_correction[corner]);
            scale_vec4(cell.target_shadow_residual[corner]);
        }
        cell.target_shadow_twofold_error_bound*=gauge_scale;
        cell.target_shadow_power_of_two_exponent+=80;
    }
    gauge_scaled_map.universal_carrier=make_unit_owner_carrier(
        gauge_scaled_map,0,17);
    reya::rivin::PreparedFactorizedMapEvaluator gauge_evaluator{
        std::move(gauge_scaled_map)};
    const auto gauge_forward=
        gauge_evaluator.evaluate_batch(identity_location).evaluations[0];
    require(std::hypot(
                gauge_forward.precenter_sphere.x-ordinary_zero_center.x,
                std::hypot(
                    gauge_forward.precenter_sphere.y-ordinary_zero_center.y,
                    gauge_forward.precenter_sphere.z-ordinary_zero_center.z))<
                1e-12 &&
                std::abs(gauge_forward.log_area_jacobian-
                    identity_forward.evaluations[0].log_area_jacobian)<1e-12,
            "shared target gauge changed q or the pointwise Jacobian");

    auto wrong_version=identity_map;
    wrong_version.format_version=7;
    require(preparation_rejects(std::move(wrong_version)),
            "bidirectional evaluator accepted a non-v8 map");
    auto wrong_exact_target_count=identity_map;
    --wrong_exact_target_count.universal_carrier.target_value_count;
    require(preparation_rejects(std::move(wrong_exact_target_count)),
            "evaluator accepted inconsistent exact-target payload metadata");
    auto exact_center_map=identity_map;
    exact_center_map.mobius_translation_center_binary512[0]="1e-30";
    require(preparation_rejects(std::move(exact_center_map)),
            "precenter evaluator ignored a nonzero exact Mobius center");
    auto centered_provenance=identity_map;
    centered_provenance.mobius_original_translation_moves=1;
    require(preparation_rejects(std::move(centered_provenance)),
            "precenter evaluator ignored Mobius move provenance");

    auto reversed_source=identity_map;
    std::swap(reversed_source.common_refinement[0].source_homogeneous[1],
              reversed_source.common_refinement[0].source_homogeneous[2]);
    require(preparation_rejects(std::move(reversed_source)),
            "evaluator accepted a reversed source cell");
    auto reversed_target=identity_map;
    std::swap(reversed_target.common_refinement[0].target_shadow_high[1],
              reversed_target.common_refinement[0].target_shadow_high[2]);
    require(preparation_rejects(std::move(reversed_target)),
            "evaluator accepted a target cell reversed against its owner");
    auto outside_owner_cone=identity_map;
    outside_owner_cone.common_refinement[0].target_shadow_high[2]=
        {-1,-1,1,1};
    require(preparation_rejects(std::move(outside_owner_cone)),
            "same-orientation target escaped its declared final-face cone");
    const auto rewrite_first_gamma=[&](
        reya::rivin::FactorizedMap& map,std::size_t limb,double value) {
        auto bytes=decode_base64(map.universal_carrier.payload_base64);
        const std::size_t cell_count=map.universal_carrier.cell_count;
        const std::size_t expansion_base=8*cell_count+
            map.universal_carrier.scalar_record_bytes*
                (map.universal_carrier.global_value_count+
                 map.universal_carrier.target_value_count);
        const std::size_t expansion_group_bytes=3*9*cell_count*8;
        write_big_endian_double(
            bytes,expansion_base+expansion_group_bytes+
                8*((limb*9)*cell_count),value);
        map.universal_carrier.payload_base64=encode_base64(bytes);
        map.universal_carrier.payload_hash=fnv1a64_hex(bytes);
    };
    auto enclosing_cold_gamma=identity_map;
    rewrite_first_gamma(
        enclosing_cold_gamma,2,
        32.0*std::numeric_limits<double>::epsilon());
    for (auto& residual:
         enclosing_cold_gamma.common_refinement[0].target_shadow_residual)
        residual={1e-12,1e-12,1e-12,1e-12};
    reya::rivin::PreparedFactorizedMapEvaluator enclosing_evaluator{
        std::move(enclosing_cold_gamma)};
    require(enclosing_evaluator.evaluate_batch(identity_location)
                .certificate.certified,
            "independently wider cold and hot enclosures lost their exact target");
    auto corrupt_cold_gamma=identity_map;
    rewrite_first_gamma(
        corrupt_cold_gamma,0,
        1.0+256.0*std::numeric_limits<double>::epsilon());
    require(preparation_rejects(std::move(corrupt_cold_gamma)),
            "exact target accepted a disjoint cold Gamma replay");
    const auto rewrite_first_exact_target=[&](
        reya::rivin::FactorizedMap& map,double value) {
        auto bytes=decode_base64(map.universal_carrier.payload_base64);
        const std::size_t target_base=
            8*map.universal_carrier.cell_count+
            map.universal_carrier.scalar_record_bytes*
                map.universal_carrier.global_value_count;
        write_atlas_double_record(bytes,target_base,value);
        map.universal_carrier.payload_base64=encode_base64(bytes);
        map.universal_carrier.payload_hash=fnv1a64_hex(bytes);
    };
    auto corrupt_exact_target=identity_map;
    rewrite_first_exact_target(corrupt_exact_target,0.5);
    require(preparation_rejects(std::move(corrupt_exact_target)),
            "corrupt exact target remained linked to cold and hot carriers");
    auto malformed_exact_target=identity_map;
    auto malformed_bytes=decode_base64(
        malformed_exact_target.universal_carrier.payload_base64);
    const std::size_t malformed_target_base=
        8*malformed_exact_target.universal_carrier.cell_count+
        malformed_exact_target.universal_carrier.scalar_record_bytes*
            malformed_exact_target.universal_carrier.global_value_count;
    malformed_bytes[malformed_target_base]=3;
    malformed_exact_target.universal_carrier.payload_base64=
        encode_base64(malformed_bytes);
    malformed_exact_target.universal_carrier.payload_hash=
        fnv1a64_hex(malformed_bytes);
    require(preparation_rejects(std::move(malformed_exact_target)),
            "malformed exact target record was decoded");
    auto forged_cold_gamma=identity_map;
    auto forged_bytes=decode_base64(
        forged_cold_gamma.universal_carrier.payload_base64);
    const std::size_t forged_cell_count=
        forged_cold_gamma.universal_carrier.cell_count;
    const std::size_t forged_expansion_base=8*forged_cell_count+
        forged_cold_gamma.universal_carrier.scalar_record_bytes*
            (forged_cold_gamma.universal_carrier.global_value_count+
             forged_cold_gamma.universal_carrier.target_value_count);
    const std::size_t forged_expansion_group_bytes=
        3*9*forged_cell_count*8;
    const std::size_t forged_gamma_10=
        (static_cast<std::size_t>(1)*3+0)*forged_cell_count;
    write_big_endian_double(
        forged_bytes,forged_expansion_base+forged_expansion_group_bytes+
            8*forged_gamma_10,0.25);
    forged_cold_gamma.universal_carrier.payload_base64=
        encode_base64(forged_bytes);
    forged_cold_gamma.universal_carrier.payload_hash=
        fnv1a64_hex(forged_bytes);
    require(preparation_rejects(std::move(forged_cold_gamma)),
            "hot target accepted an independently forged cold Gamma carrier");
    auto duplicate_overlap=identity_map;
    duplicate_overlap.common_refinement.push_back(
        duplicate_overlap.common_refinement.front());
    duplicate_overlap.universal_carrier=make_unit_owner_carrier(
        duplicate_overlap,0,17);
    require(forward_rejects(duplicate_overlap,identity_location[0]),
            "evaluator selected between overlapping cell interiors");

    // One cell edge lies strictly inside the raw input face.  Without its
    // adjacent cell, a boundary query must reject rather than masquerade as
    // an external surface boundary.
    auto missing_neighbor=identity_map;
    auto& missing_cell=missing_neighbor.common_refinement[0];
    missing_cell.source_homogeneous={
        std::array<double,3>{1,0,0},
        std::array<double,3>{0.5,0.5,0},
        std::array<double,3>{0.5,0,0.5}};
    missing_neighbor.universal_carrier=make_unit_owner_carrier(
        missing_neighbor,0,17);
    require(forward_rejects(
                missing_neighbor,{0,{0.5,0.25,0.25}}),
            "lone internal refinement boundary lacked an adjacency proof");

    // Every corner w interval is positive, but the boundary coefficient
    // uncertainty makes the query-level homogeneous interval cross zero.
    auto query_w_corruption=identity_map;
    query_w_corruption.common_refinement[0]
        .target_shadow_high[0].w=1.5e14;
    require(forward_rejects(
                query_w_corruption,{0,{0.0,0.5,0.5}}),
            "evaluator omitted the query-level homogeneous-w gate");

    bool antipode_rejected=false;
    try {
        const std::array<reya::rivin::Vec3,1> antipode{{
            {-ordinary_zero_center.x,-ordinary_zero_center.y,
             -ordinary_zero_center.z}}};
        (void)identity_evaluator.inverse_precenter_batch(antipode);
    } catch (const std::runtime_error&) {
        antipode_rejected=true;
    }
    require(antipode_rejected,
            "inverse accepted the antipodal negative projective ray");

    // Geometrically coincident duplicated sheets are not topological
    // adjacency.  The inverse boundary agreement uses vertex IDs/weights and
    // must reject the two otherwise identical source edge positions.
    reya::rivin::FactorizedMap coincident_sheets;
    coincident_sheets.normalized_input.vertices={
        {0,0,0},{1,0,0},{0,1,0},
        {0,0,0},{1,0,0},{0,1,0}};
    coincident_sheets.normalized_input.faces={{0,1,2},{3,4,5}};
    coincident_sheets.final_intrinsic_mesh.vertices={
        {1,0,0},{0,1,0},{0,0,1},
        {1,0,0},{0,1,0},{0,0,-1}};
    coincident_sheets.final_intrinsic_mesh.faces={{0,1,2},{3,4,5}};
    reya::rivin::RefinementTriangle sheet_a=identity_map.common_refinement[0];
    reya::rivin::RefinementTriangle sheet_b=sheet_a;
    sheet_b.input_face=1;
    sheet_b.final_face=1;
    sheet_b.target_shadow_high[2]={0,0,-1,1};
    coincident_sheets.common_refinement={sheet_a,sheet_b};
    coincident_sheets.universal_carrier=make_unit_owner_carrier(
        coincident_sheets,0,17);
    bool coincident_sheets_rejected=false;
    try {
        reya::rivin::PreparedFactorizedMapEvaluator coincident_evaluator{
            std::move(coincident_sheets)};
        const double edge_radius=std::sqrt(0.5);
        const std::array<reya::rivin::Vec3,1> edge_query{{
            {edge_radius,edge_radius,0}}};
        (void)coincident_evaluator.inverse_precenter_batch(edge_query);
    } catch (const std::runtime_error&) {
        coincident_sheets_rejected=true;
    }
    require(coincident_sheets_rejected,
            "inverse conflated coincident duplicated source sheets");

    // A cancellation cell whose projective target reaches the radial origin
    // is no longer an evaluator fallback case: the matrix certificate rejects
    // it before any point is returned.
    filtered_cell.target_shadow_high={
        reya::rivin::Vec4{1,1,0,1},
        reya::rivin::Vec4{1e-17,-2,1,1},
        reya::rivin::Vec4{-1,1,-1,1}};
    filtered_map.common_refinement={filtered_cell};
    require(preparation_rejects(std::move(filtered_map)),
            "bidirectional evaluator accepted an uncertified near-origin carrier");

    // A deliberately non-Delaunay equatorial edge in this triangular
    // bipyramid is flipped before the optimization snapshot.  Its two input
    // triangles and the flipped intermediate triangles have a genuine
    // nonzero projective crossing.  This locks the Euclidean
    // input-to-intermediate path, whose crossings intentionally do not carry
    // the target-only Atlas rho companion.
    Mesh crossing_bipyramid;
    crossing_bipyramid.vertices={
        {0,0.1,0},{-1,0,0},{1,0,0},{0,0,2},{0,-0.1,0}};
    crossing_bipyramid.faces={
        {0,1,2},{0,2,3},{0,3,1},
        {4,2,1},{4,3,2},{4,1,3}};
    const auto crossing_result=reya::rivin::uniformize_intrinsic(
        crossing_bipyramid, 0);
    require(crossing_result.certificate.initial_delaunay_flips>0,
            "crossing regression did not flip its non-Delaunay input edge");
    require(crossing_result.certificate.common_refinement_triangles>
                crossing_bipyramid.faces.size(),
            "crossing regression did not exercise input-to-intermediate overlay");
    require(crossing_result.certificate.common_refinement_available,
            "crossing regression lost its certified common refinement");
    const std::array<reya::rivin::SurfaceLocation,2> crossing_edge_locations{{
        {0,{0.0,0.5,0.5}},
        {3,{0.0,0.5,0.5}}}};
    reya::rivin::PreparedFactorizedMapEvaluator crossing_evaluator{
        reya::rivin::FactorizedMap(crossing_result.map)};
    const auto crossing_edge_forward=
        crossing_evaluator.evaluate_batch(crossing_edge_locations);
    const auto crossing_edge_a=
        crossing_edge_forward.evaluations[0].precenter_sphere;
    const auto crossing_edge_b=
        crossing_edge_forward.evaluations[1].precenter_sphere;
    require(std::hypot(crossing_edge_a.x-crossing_edge_b.x,
                std::hypot(crossing_edge_a.y-crossing_edge_b.y,
                           crossing_edge_a.z-crossing_edge_b.z))<1e-10,
            "crossing-bipyramid shared source edge was not continuous");
    const std::array<reya::rivin::Vec3,1> crossing_edge_direction{{
        crossing_edge_a}};
    const auto crossing_edge_inverse=
        crossing_evaluator.inverse_precenter_batch(crossing_edge_direction);
    const auto crossing_edge_inverse_again=
        crossing_evaluator.inverse_precenter_batch(crossing_edge_direction);
    // The inverse API receives only the emitted binary64 direction, not the
    // forward boundary provenance.  Its exact Atlas coordinates lie strictly
    // inside one cell after that rounding, so it must not proximity-snap the
    // point back onto the refinement boundary.  Repeated inversion must still
    // choose the same unique cell.
    require(!crossing_edge_inverse.evaluations[0].on_boundary &&
                crossing_edge_inverse.evaluations[0].refinement_cell==
                    crossing_edge_inverse_again.evaluations[0].refinement_cell,
            "rounded crossing inverse did not choose one strict canonical cell");

    // A distorted triangulated cube leaves three nonzero crossings in the
    // intermediate-to-final normal trace.  Their light-cone scale span and
    // the unequal authoritative projective vertex scales make both factors
    // in H=sum_i (rho*b_i)*exp(-(s_i-g))*(R_i,1) observable: omitting either
    // trips the production legacy-parity/roundtrip gate on this fixture.
    Mesh target_crossing_cube;
    target_crossing_cube.vertices={
        {-2,-1,-0.5},{0.4,-1,-1},{1.5,0.6,-1.2},{-1,2,-0.8},
        {-1.2,-0.8,2},{2,-0.5,0.4},{0.6,2,1},{-0.7,0.5,0.7}};
    target_crossing_cube.faces={
        {0,2,1},{0,3,2},{4,5,6},{4,6,7},
        {0,1,5},{0,5,4},{1,2,6},{1,6,5},
        {2,3,7},{2,7,6},{3,0,4},{3,4,7}};
    const auto target_crossing_result=reya::rivin::uniformize_intrinsic(
        target_crossing_cube, 7);
    require(target_crossing_result.certificate
                    .wide_common_refinement_target_crossings==3 &&
                target_crossing_result.certificate
                    .wide_common_refinement_target_log_scale_span>0.1,
            "target-side fixture lost its unequal light-cone rho crossings");
    require(target_crossing_result.certificate
                    .wide_common_refinement_roundtrip_certified &&
                target_crossing_result.certificate.common_refinement_triangles>
                    target_crossing_cube.faces.size(),
            "target-side fixture lost its version-8 Gamma refinement");
    const auto& crossing_carrier=
        target_crossing_result.map.universal_carrier;
    const std::vector<std::uint8_t> crossing_bytes=
        decode_base64(crossing_carrier.payload_base64);
    require(crossing_bytes.size()==crossing_carrier.decoded_byte_count &&
                fnv1a64_hex(crossing_bytes)==crossing_carrier.payload_hash,
            "target-side fixture lost the carrier blob transport receipt");
    const std::size_t vertex_count=crossing_carrier.vertex_count;
    const std::size_t cell_count=crossing_carrier.cell_count;
    const std::size_t scalar_base=8*cell_count;
    const auto global_value=[&](std::size_t value_index) {
        require(value_index<crossing_carrier.global_value_count,
                "global carrier value index is out of range");
        return decode_atlas512_record(
            crossing_bytes,
            scalar_base+crossing_carrier.scalar_record_bytes*value_index);
    };
    const std::size_t exact_target_base=scalar_base+
        crossing_carrier.scalar_record_bytes*
            crossing_carrier.global_value_count;
    const auto exact_target_value=[&](int coordinate,int corner,
                                      std::size_t cell_index) {
        require(coordinate>=0 && coordinate<4 && corner>=0 && corner<3 &&
                    cell_index<cell_count,
                "exact target carrier index is out of range");
        const std::size_t value_index=
            (static_cast<std::size_t>(coordinate)*3+corner)*cell_count+
            cell_index;
        return decode_atlas512_record(
            crossing_bytes,exact_target_base+
                crossing_carrier.scalar_record_bytes*value_index);
    };
    const std::size_t expansion_base=scalar_base+
        crossing_carrier.scalar_record_bytes*
            (crossing_carrier.global_value_count+
             crossing_carrier.target_value_count);
    const std::size_t expansion_group_bytes=3*9*cell_count*8;
    const auto expansion_value=[&](bool gamma,std::size_t value_index,
                                    int limb) {
        require(value_index<9*cell_count && limb>=0 && limb<3,
                "cell carrier expansion index is out of range");
        const std::size_t group_base=expansion_base+
            (gamma ? expansion_group_bytes : 0);
        return read_big_endian_double(
            crossing_bytes,
            group_base+(static_cast<std::size_t>(limb)*9*cell_count+
                        value_index)*8);
    };
    const std::size_t scale_offset=3*vertex_count;
    long double minimum_projective_scale=
        std::numeric_limits<long double>::infinity();
    long double maximum_projective_scale=-
        std::numeric_limits<long double>::infinity();
    for (std::size_t vertex=0;vertex<vertex_count;++vertex) {
        const long double parsed=global_value(scale_offset+vertex);
        minimum_projective_scale=std::min(minimum_projective_scale,parsed);
        maximum_projective_scale=std::max(maximum_projective_scale,parsed);
    }
    require(maximum_projective_scale-minimum_projective_scale>0.1L,
            "target-side fixture lost its unequal projective s factors");
    long double minimum_raw_gamma_sum=
        std::numeric_limits<long double>::infinity();
    long double minimum_projective_attenuation=
        std::numeric_limits<long double>::infinity();
    long double maximum_serialized_shadow_error=0.0L;
    long double maximum_exact_target_hot_error=0.0L;
    for (std::size_t cell_index=0;cell_index<cell_count;++cell_index) {
        const auto& triangle=
            target_crossing_result.map.common_refinement[cell_index];
        const auto face=target_crossing_result.map.final_intrinsic_mesh
                            .faces[triangle.final_face];
        long double face_scale=std::numeric_limits<long double>::infinity();
        std::array<long double,3> scale{};
        std::array<std::array<long double,3>,3> ray{};
        for (int basis=0;basis<3;++basis) {
            scale[basis]=global_value(scale_offset+face[basis]);
            face_scale=std::min(face_scale,scale[basis]);
            for (int coordinate=0;coordinate<3;++coordinate)
                ray[basis][coordinate]=global_value(
                    coordinate*vertex_count+face[basis]);
        }
        const int source_exponent=read_big_endian_int32(
            crossing_bytes,4*cell_index);
        const int gamma_exponent=read_big_endian_int32(
            crossing_bytes,4*cell_count+4*cell_index);
        for (int corner=0;corner<3;++corner) {
            long double sigma=0.0L;
            for (int coordinate=0;coordinate<3;++coordinate) {
                const std::size_t value_index=
                    (coordinate*3+corner)*cell_count+cell_index;
                const long double high=expansion_value(
                    false,value_index,0);
                const long double low=expansion_value(
                    false,value_index,1);
                const long double radius=expansion_value(
                    false,value_index,2);
                require(radius>=0.0L && high+low-radius>=0.0L,
                        "serialized source interval lost nonnegativity");
                sigma+=high+low;
            }
            require(sigma>0.0L,
                    "serialized source expansion lost positive sigma");
            std::array<long double,4> exact_target{};
            long double raw_gamma_sum=0.0L;
            long double weighted_gamma_sum=0.0L;
            for (int basis=0;basis<3;++basis) {
                const std::size_t value_index=
                    (basis*3+corner)*cell_count+cell_index;
                const long double high=expansion_value(
                    true,value_index,0);
                const long double low=expansion_value(
                    true,value_index,1);
                const long double radius=expansion_value(
                    true,value_index,2);
                require(radius>=0.0L && high+low-radius>=0.0L,
                        "serialized Gamma interval lost nonnegativity");
                const long double raw_gamma=std::ldexp(
                    high+low,gamma_exponent);
                raw_gamma_sum+=raw_gamma;
                const long double weighted=raw_gamma*std::exp(
                    -(scale[basis]-face_scale));
                weighted_gamma_sum+=weighted;
                for (int coordinate=0;coordinate<3;++coordinate)
                    exact_target[coordinate]+=weighted*
                        ray[basis][coordinate];
                exact_target[3]+=weighted;
            }
            require(raw_gamma_sum>0.0L && weighted_gamma_sum>0.0L,
                    "serialized exact Gamma replay left the positive cone");
            minimum_raw_gamma_sum=std::min(
                minimum_raw_gamma_sum,raw_gamma_sum);
            minimum_projective_attenuation=std::min(
                minimum_projective_attenuation,
                weighted_gamma_sum/raw_gamma_sum);
            const long double common_scale=std::ldexp(
                1.0L,-source_exponent-gamma_exponent-
                          triangle.target_shadow_power_of_two_exponent);
            const std::array<double,4> high{
                triangle.target_shadow_high[corner].x,
                triangle.target_shadow_high[corner].y,
                triangle.target_shadow_high[corner].z,
                triangle.target_shadow_high[corner].w};
            const std::array<double,4> correction{
                triangle.target_shadow_correction[corner].x,
                triangle.target_shadow_correction[corner].y,
                triangle.target_shadow_correction[corner].z,
                triangle.target_shadow_correction[corner].w};
            const std::array<double,4> residual{
                triangle.target_shadow_residual[corner].x,
                triangle.target_shadow_residual[corner].y,
                triangle.target_shadow_residual[corner].z,
                triangle.target_shadow_residual[corner].w};
            for (int coordinate=0;coordinate<4;++coordinate) {
                const long double expected=
                    common_scale*exact_target[coordinate]/sigma;
                const long double serialized_exact=exact_target_value(
                    coordinate,corner,cell_index);
                const long double observed=
                    static_cast<long double>(high[coordinate])+
                    static_cast<long double>(correction[coordinate]);
                const long double error=std::abs(expected-observed);
                const long double exact_hot_error=
                    std::abs(serialized_exact-observed);
                maximum_serialized_shadow_error=std::max(
                    maximum_serialized_shadow_error,error);
                maximum_exact_target_hot_error=std::max(
                    maximum_exact_target_hot_error,exact_hot_error);
                require(exact_hot_error<=
                            static_cast<long double>(residual[coordinate])+
                            2e-18L*std::max(
                                1.0L,std::abs(serialized_exact)),
                        "serialized exact target escaped its paired hot shadow");
                require(error<=static_cast<long double>(residual[coordinate])+
                                   2e-14L*std::max(1.0L,std::abs(expected)),
                        "serialized Gamma/source/projective replay escaped "
                        "the paired target shadow");
            }
        }
    }
    require(minimum_raw_gamma_sum<0.99L,
            "target-side fixture no longer observes the light-cone rho factor");
    require(minimum_projective_attenuation<0.99L,
            "target-side fixture no longer observes the exp(-s) factor");
    require(maximum_serialized_shadow_error<1e-13L,
            "target-side exact carrier replay lost its shadow enclosure");
    require(maximum_exact_target_hot_error<1e-16L,
            "exact target Atlas payload lost its fixed-record roundtrip");

    // The spherical scale bound is the negative minimal signed horocycle
    // distance to the pole.  With the wrong sign, this example converges to a
    // stationary point whose adjusted triangulation contains a positive-length
    // finite self-edge.  The correct bound makes all three finite vertices the
    // boundary of the one-triangle disk required by Rivin realizability.
    Mesh irregular = tetrahedron;
    irregular.vertices = {
        {0.0, 0.0, 2.0}, {-2.0, -1.0, -0.5},
        {1.5, -0.2, -1.0}, {0.1, 2.0, -0.7},
    };
    auto irregular_result = reya::rivin::uniformize_intrinsic(
        irregular, explicit_pole);
    require(irregular_result.certificate.optimizer_converged,
            "irregular horocycle-bound regression did not converge");
    require(irregular_result.certificate.intrinsic_map_injective,
            "irregular horocycle-bound regression was not injective");
    require(irregular_result.certificate.common_refinement_triangles >= irregular.faces.size(),
            "forced-flip regression lost input-face coverage");
    require(irregular_result.certificate.maximum_common_refinement_coverage_error < 1e-12,
            "forced-flip common refinement does not cover each input face");
    require(irregular_result.certificate.precenter_intrinsic_orientation_valid &&
                irregular_result.map.mobius_translation_centers.empty(),
            "irregular tetrahedron did not retain a certified precenter map");
    reya::rivin::PreparedFactorizedMapEvaluator irregular_evaluator{
        reya::rivin::FactorizedMap(irregular_result.map)};

    // Independent public-interface coverage oracle: uniformly subdivide every
    // input face eight times and evaluate the midpoint of all 4^8 children.
    // Every query must remain covered and radialize to the unit sphere without
    // relying on a downstream Mobius center.
    struct BaryTriangle {
        std::array<double,3> a{},b{},c{};
    };
    std::vector<BaryTriangle> micro{{{{1,0,0}},{{0,1,0}},{{0,0,1}}}};
    const auto midpoint=[](const std::array<double,3>& a,
                           const std::array<double,3>& b) {
        return std::array<double,3>{
            (a[0]+b[0])/2,(a[1]+b[1])/2,(a[2]+b[2])/2};
    };
    for (int depth=0; depth<8; ++depth) {
        std::vector<BaryTriangle> child;
        child.reserve(4*micro.size());
        for (const BaryTriangle& triangle : micro) {
            const auto ab=midpoint(triangle.a,triangle.b);
            const auto bc=midpoint(triangle.b,triangle.c);
            const auto ca=midpoint(triangle.c,triangle.a);
            child.push_back({triangle.a,ab,ca});
            child.push_back({ab,triangle.b,bc});
            child.push_back({ca,bc,triangle.c});
            child.push_back({ab,bc,ca});
        }
        micro=std::move(child);
    }
    double maximum_radius_error=0.0;
    for (int face=0; face<static_cast<int>(irregular.faces.size()); ++face) {
        for (const BaryTriangle& triangle : micro) {
            const std::array<double,3> bary{
                (triangle.a[0]+triangle.b[0]+triangle.c[0])/3,
                (triangle.a[1]+triangle.b[1]+triangle.c[1])/3,
                (triangle.a[2]+triangle.b[2]+triangle.c[2])/3};
            const auto point=evaluate_one(irregular_evaluator,face,bary);
            const double radius=std::sqrt(
                point.x*point.x+point.y*point.y+point.z*point.z);
            require(std::isfinite(point.x+point.y+point.z+radius),
                    "precenter public evaluate returned a non-finite point");
            maximum_radius_error=std::max(
                maximum_radius_error,std::abs(radius-1.0));
        }
    }
    std::cerr << "irregular precenter public-evaluate depth-8 radius error "
              << maximum_radius_error << '\n';
    require(maximum_radius_error<1e-12,
            "precenter public evaluate left the unit sphere");
    const int irregular_pole = irregular_result.certificate.pole;
    int finite_faces = 0;
    for (const auto& face : irregular_result.map.final_intrinsic_mesh.faces) {
        bool finite_face = true;
        for (int corner = 0; corner < 3; ++corner) {
            const int a = face[corner], b = face[(corner + 1) % 3];
            if (a != irregular_pole && b != irregular_pole)
                require(a != b, "adjusted finite subcomplex contains a self-edge");
            finite_face = finite_face && a != irregular_pole;
        }
        if (finite_face) {
            ++finite_faces;
            require(face[0] != face[1] && face[1] != face[2] && face[2] != face[0],
                    "finite Rivin disk has a collapsed triangle");
        }
    }
    require(finite_faces == 1,
            "irregular tetrahedron finite subcomplex is not the required one-triangle disk");

    Mesh punctured = tetrahedron;
    punctured.faces.pop_back();
    const auto punctured_result=reya::rivin::uniformize_intrinsic(
        punctured,explicit_pole);
    require(!punctured_result.certificate.optimizer_converged &&
                !punctured_result.certificate.failure_stage.empty() &&
                punctured_result.certificate.capped_boundary_loops==0 &&
                punctured_result.certificate.added_cap_vertices==0 &&
                punctured_result.certificate.added_cap_faces==0,
            "intrinsic endpoint repaired or accepted a punctured proxy");

    Mesh torus;
    constexpr int major_samples = 8, minor_samples = 6;
    for (int i = 0; i < major_samples; ++i) {
        const double major_angle = 2.0 * 3.14159265358979323846 * i / major_samples;
        for (int j = 0; j < minor_samples; ++j) {
            const double minor_angle = 2.0 * 3.14159265358979323846 * j / minor_samples;
            const double radius = 2.0 + 0.6 * std::cos(minor_angle);
            torus.vertices.push_back({radius * std::cos(major_angle),
                                      radius * std::sin(major_angle),
                                      0.6 * std::sin(minor_angle)});
        }
    }
    const auto torus_index = [](int i, int j) {
        return (i % major_samples) * minor_samples + (j % minor_samples);
    };
    for (int i = 0; i < major_samples; ++i)
        for (int j = 0; j < minor_samples; ++j) {
            const int a = torus_index(i, j), b = torus_index(i + 1, j);
            const int c = torus_index(i + 1, j + 1), d = torus_index(i, j + 1);
            torus.faces.push_back({a, b, c});
            torus.faces.push_back({a, c, d});
        }
    const auto torus_result=reya::rivin::uniformize_intrinsic(
        torus,explicit_pole);
    require(!torus_result.certificate.topology_valid &&
                !torus_result.certificate.optimizer_attempted &&
                !torus_result.certificate.optimizer_converged &&
                torus_result.certificate.compressed_handles==0 &&
                torus_result.certificate.compression_cut_edges==0 &&
                !torus_result.certificate.failure_stage.empty(),
            "intrinsic endpoint repaired or optimized a positive-genus proxy");
}
