cmake_minimum_required(VERSION 3.10)
project(CSRConverter CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenMP REQUIRED)

include_directories(include)

file(GLOB SOURCES
    "src/*.cpp"
    "*.cpp"
)

add_executable(spmm ${SOURCES})

target_link_libraries(spmm PRIVATE OpenMP::OpenMP_CXX)

target_compile_options(spmm PRIVATE -O3 -Wall)