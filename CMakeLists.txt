cmake_minimum_required(VERSION 3.10)
project(NLoptMMACCSA C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(mmaccsa SHARED
    src/mma.c
    src/ccsa_quadratic.c
    src/mma_state.c
    src/nlopt_stub.c
    src/luksan/plis.c
    src/luksan/mssubs.c
    src/luksan/pssubs.c
)

target_include_directories(mmaccsa PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/luksan
)
target_link_libraries(mmaccsa m)

# Same as upstream NLopt: for consistent floating-point operations across
# architectures, do not let the compiler fuse multiply-adds.
option(DISABLE_FP_CONTRACT "Disable floating-point contractions" ON)
if (DISABLE_FP_CONTRACT AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(mmaccsa PRIVATE -ffp-contract=off)
endif ()
