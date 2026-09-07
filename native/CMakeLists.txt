cmake_minimum_required(VERSION 3.18)
project(reya_rivin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(Boost REQUIRED)

add_library(reya_rivin_core src/rivin.cpp)
target_include_directories(reya_rivin_core PUBLIC include)
target_link_libraries(reya_rivin_core PUBLIC Eigen3::Eigen Boost::headers)
target_compile_options(reya_rivin_core PRIVATE -Wall -Wextra -Wpedantic)

add_executable(reya-rivin src/main.cpp)
target_link_libraries(reya-rivin PRIVATE reya_rivin_core)

enable_testing()
add_executable(reya-rivin-test tests/test_rivin.cpp)
target_link_libraries(reya-rivin-test PRIVATE reya_rivin_core)
add_test(NAME reya-rivin-native COMMAND reya-rivin-test)
set_tests_properties(reya-rivin-native PROPERTIES LABELS "certified")

add_executable(reya-rivin-fast-test tests/test_rivin_fast.cpp)
target_link_libraries(reya-rivin-fast-test PRIVATE reya_rivin_core)
add_test(NAME reya-rivin-fast-native COMMAND reya-rivin-fast-test)
set_tests_properties(reya-rivin-fast-native PROPERTIES LABELS "experimental-fast")
