#include "reya/rivin.hpp"

#include <fstream>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "usage: reya-rivin INPUT.off [--output MAP.off] [--certificate RUN.json] "
                         "[--factorized-map MAP.json] "
                         "[--evaluation-samples SAMPLES.json] "
                         "[--scale-factors SCALE.json] "
                         "[--scale-factor-corrections CORRECTION.json] "
                         "[--pole INDEX] [--normalize-vertex-links] [--cap-boundaries] "
                         "[--compress-handles] [--fast-uncertified] "
                         "[--uniformizer-tolerance X]\n";
            return 2;
        }
        std::string input = argv[1], output, certificate, factorized_map,
                    evaluation_samples,
                    scale_factors, scale_factor_corrections;
        reya::rivin::Options options;
        for (int i = 2; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--output" && i + 1 < argc) output = argv[++i];
            else if (argument == "--certificate" && i + 1 < argc) certificate = argv[++i];
            else if (argument == "--factorized-map" && i + 1 < argc)
                factorized_map = argv[++i];
            else if (argument == "--evaluation-samples" && i + 1 < argc)
                evaluation_samples = argv[++i];
            else if (argument == "--scale-factors" && i + 1 < argc)
                scale_factors = argv[++i];
            else if (argument == "--scale-factor-corrections" && i + 1 < argc)
                scale_factor_corrections = argv[++i];
            else if (argument == "--pole" && i + 1 < argc) options.pole = std::stoi(argv[++i]);
            else if (argument == "--normalize-vertex-links")
                options.normalize_vertex_links = true;
            else if (argument == "--cap-boundaries")
                options.cap_boundary_loops = true;
            else if (argument == "--compress-handles")
                options.compress_handles = true;
            else if (argument == "--fast-uncertified")
                options.fast_uncertified = true;
            else if (argument == "--uniformizer-tolerance" && i + 1 < argc)
                options.gradient_tolerance = std::stod(argv[++i]);
            else if (argument == "--maximum-steps" && i + 1 < argc)
                options.maximum_newton_steps = std::stoi(argv[++i]);
            else throw std::runtime_error("unknown or incomplete option: " + argument);
        }
        if (!(options.gradient_tolerance > 0.0) ||
            !std::isfinite(options.gradient_tolerance))
            throw std::runtime_error(
                "uniformizer tolerance must be finite and positive");
        const auto result = reya::rivin::uniformize(reya::rivin::read_off(input), options);
        const std::string json = reya::rivin::certificate_json(result.certificate);
        if (!certificate.empty()) {
            std::ofstream stream(certificate);
            if (!stream) throw std::runtime_error("cannot open certificate output");
            stream << json;
        }
        if (!factorized_map.empty()) {
            std::ofstream stream(factorized_map);
            if (!stream) throw std::runtime_error("cannot open factorized-map output");
            stream << reya::rivin::factorized_map_json(result.map);
        }
        if (!evaluation_samples.empty()) {
            if (!result.certificate.factorized_map_available ||
                !result.certificate.common_refinement_available ||
                !result.certificate.intrinsic_map_injective)
                throw std::runtime_error(
                    "evaluation samples require a certified factorized map");
            std::ofstream stream(evaluation_samples);
            if (!stream)
                throw std::runtime_error("cannot open evaluation-sample output");
            stream << reya::rivin::evaluation_samples_json(result.map);
        }
        if (!scale_factors.empty()) {
            std::ofstream stream(scale_factors);
            if (!stream) throw std::runtime_error("cannot open scale-factor output");
            stream.precision(17);
            stream << '[';
            for (std::size_t index = 0; index < result.scale_factors.size(); ++index) {
                if (index) stream << ',';
                if (std::isfinite(result.scale_factors[index]))
                    stream << result.scale_factors[index];
                else
                    stream << "null";
            }
            stream << "]\n";
        }
        if (!scale_factor_corrections.empty()) {
            std::ofstream stream(scale_factor_corrections);
            if (!stream)
                throw std::runtime_error("cannot open scale-correction output");
            stream.precision(17);
            stream << '[';
            for (std::size_t index = 0;
                 index < result.scale_factor_corrections.size(); ++index) {
                if (index) stream << ',';
                const double value = result.scale_factor_corrections[index];
                if (std::isfinite(value)) stream << value;
                else stream << "null";
            }
            stream << "]\n";
        }
        std::cout << json;
        const bool accepted = options.fast_uncertified
            ? result.certificate.experimental_fast_uncertified &&
                  result.certificate.optimizer_converged &&
                  result.certificate.experimental_fast_output_usable
            : result.certificate.optimizer_converged &&
                  result.certificate.factorized_map_available &&
                  result.certificate.intrinsic_map_injective &&
                  result.certificate.spherical_coordinates_usable &&
                  result.certificate.failure_stage.empty();
        if (!output.empty() && !result.spherical_mesh.vertices.empty())
            reya::rivin::write_off(result.spherical_mesh, output);
        return accepted ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "reya-rivin: " << error.what() << '\n';
        return 2;
    }
}
