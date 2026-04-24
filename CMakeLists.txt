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
