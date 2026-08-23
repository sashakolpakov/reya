#include "reya/rivin.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition,const char* message) {
    if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main() {
    using namespace reya::rivin;
    Mesh tetrahedron;
    const double inverse=1.0/std::sqrt(3.0);
    tetrahedron.vertices={
        {inverse,inverse,inverse},
        {inverse,-inverse,-inverse},
        {-inverse,inverse,-inverse},
        {-inverse,-inverse,inverse}};
    tetrahedron.faces={{0,2,1},{0,1,3},{0,3,2},{1,2,3}};
    Options options;
    options.fast_uncertified=true;
    options.gradient_tolerance=1e-5;
    options.pole=0;
    const Result result=uniformize(tetrahedron,options);
    const Certificate& receipt=result.certificate;
    require(receipt.experimental_fast_uncertified,
            "fast result lost its experimental marker");
    require(receipt.experimental_fast_output_usable &&
                receipt.optimizer_converged,
            "fast tetrahedron did not produce a finite optimizer output");
    require(receipt.experimental_fast_development_calls==1,
            "fast path did not call the Twofold development exactly once");
    require(receipt.experimental_fast_uniformizer_tolerance==1e-5,
            "fast path lost its requested tolerance");
    require(receipt.maximum_kkt_residual<=1e-5,
            "fast optimizer stopped above its requested tolerance");
    require(receipt.experimental_fast_optimizer_wall_seconds>=0.0 &&
                receipt.experimental_fast_development_wall_seconds>=0.0,
            "fast timing receipt is invalid");
    require(receipt.experimental_fast_invalid_sphere_vertices==0 &&
                receipt.experimental_fast_finite_unit_vertices==4 &&
                receipt.experimental_fast_maximum_unit_norm_error<=1e-10,
            "fast sphere has a non-finite or non-unit vertex");
    require(result.spherical_mesh.vertices.size()==4 &&
                result.scale_factors.size()==4,
            "fast path lost its vertex or scale output");
    require(!receipt.factorized_map_available &&
                !receipt.intrinsic_map_injective &&
                !receipt.common_refinement_available &&
                !receipt.projective_radialization_certified &&
                !receipt.universal_projective_carrier_certified &&
                !receipt.continuous_charge_certified &&
                result.map.common_refinement.empty() &&
                result.map.universal_carrier.payload_base64.empty(),
            "fast experiment accidentally retained a certification product");
    const std::string json=certificate_json(receipt);
    require(json.find("\"experimental_fast_uncertified\": true")!=
                std::string::npos &&
                json.find("\"experimental_fast_development_calls\": 1")!=
                    std::string::npos,
            "fast certificate JSON omitted its experimental provenance");
    return 0;
}
