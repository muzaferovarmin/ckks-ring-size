cmake_minimum_required(VERSION 3.25)
project(heferl_trusted LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(OpenFHE 1.5.1 CONFIG EXACT REQUIRED)
find_package(OpenMP REQUIRED)
add_executable(heferl-trusted-reset reset.cpp)
target_include_directories(heferl-trusted-reset PRIVATE ${OpenFHE_INCLUDE}
    ${OpenFHE_INCLUDE}/core ${OpenFHE_INCLUDE}/pke ${OpenFHE_INCLUDE}/binfhe
    ${OpenFHE_INCLUDE}/third-party/include)
target_link_directories(heferl-trusted-reset PRIVATE ${OpenFHE_LIBDIR})
target_link_libraries(heferl-trusted-reset PRIVATE ${OpenFHE_SHARED_LIBRARIES} OpenMP::OpenMP_CXX)
set_target_properties(heferl-trusted-reset PROPERTIES BUILD_RPATH "${OpenFHE_LIBDIR}")
# OpenFHE shared libraries have sibling dependencies; retain a transitive RPATH.
target_link_options(heferl-trusted-reset PRIVATE -Wl,--disable-new-dtags)
