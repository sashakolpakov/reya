cmake_minimum_required(VERSION 3.18)
project(reya_rivin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(Boost REQUIRED)
find_package(Threads REQUIRED)

add_library(reya_rivin_core src/rivin.cpp)
target_include_directories(reya_rivin_core PUBLIC include)
target_link_libraries(reya_rivin_core PUBLIC Eigen3::Eigen Boost::headers)
target_compile_options(reya_rivin_core PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(reya_rivin_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

option(REYA_BUILD_PYTHON "Build the private Python extension" OFF)
if(REYA_BUILD_PYTHON)
    set(PYBIND11_FINDPYTHON ON)
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_rivin src/pybind.cpp)
    target_link_libraries(_rivin PRIVATE reya_rivin_core)
    install(TARGETS _rivin LIBRARY DESTINATION reya RUNTIME DESTINATION reya)
endif()

add_executable(reya-rivin src/main.cpp)
target_link_libraries(reya-rivin PRIVATE reya_rivin_core)

enable_testing()
add_executable(reya-rivin-test tests/test_rivin.cpp)
target_link_libraries(reya-rivin-test PRIVATE reya_rivin_core Threads::Threads)
add_test(NAME reya-rivin-native COMMAND reya-rivin-test)
