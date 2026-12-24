cmake_minimum_required(VERSION 3.20)
project(utpu_engine CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)   # GNU mode: the code uses __int128
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(Threads REQUIRED)
option(UTPU_SANITIZE "Build with address and undefined behaviour sanitizers" OFF)

add_library(utpu STATIC src/kernels.cpp src/model.cpp src/thread_pool.cpp src/engine.cpp)
target_include_directories(utpu PUBLIC include src)
target_compile_options(utpu PUBLIC -Wall -Wextra -Wno-pedantic)
target_link_libraries(utpu PUBLIC Threads::Threads)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  # Only these two files may use AVX instructions; the choice between them is made at run time.
  target_sources(utpu PRIVATE src/kernels_avx2.cpp src/kernels_avxvnni.cpp)
  set_source_files_properties(src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
  set_source_files_properties(src/kernels_avxvnni.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mavxvnni")
  target_compile_definitions(utpu PRIVATE UTPU_X86)
endif()
if(UTPU_SANITIZE)
  target_compile_options(utpu PUBLIC -fsanitize=address,undefined -fno-sanitize-recover=all)
  target_link_options(utpu PUBLIC -fsanitize=address,undefined)
endif()

# The PC side of the board: guessing, the serial protocol and a simulated board.
add_library(utpu_host STATIC src/drafter.cpp src/vocabulary.cpp src/serial_port.cpp src/board_client.cpp src/speculative.cpp src/sim_board.cpp)
target_link_libraries(utpu_host PUBLIC utpu)

add_library(utpu_c SHARED src/capi.cpp)
target_link_libraries(utpu_c PRIVATE utpu_host)
if(WIN32)
  set_target_properties(utpu_c PROPERTIES PREFIX "" OUTPUT_NAME utpu)
  # self-contained binaries: Python and Explorer do not have the compiler's runtime DLLs on their search path
  target_link_options(utpu PUBLIC -static)
else()
  set_target_properties(utpu_c PROPERTIES OUTPUT_NAME utpu_c)
endif()

add_executable(utpu-bench apps/bench.cpp)
target_link_libraries(utpu-bench PRIVATE utpu)

add_executable(utpu-chat apps/chat.cpp)
target_link_libraries(utpu-chat PRIVATE utpu_host)
add_executable(utpu-check apps/check.cpp)
target_link_libraries(utpu-check PRIVATE utpu_host)

enable_testing()
add_executable(kernel-test tests/kernel_test.cpp)
target_link_libraries(kernel-test PRIVATE utpu)
add_test(NAME kernels COMMAND kernel-test)
add_executable(host-test tests/host_test.cpp)
target_link_libraries(host-test PRIVATE utpu_host)
add_test(NAME host COMMAND host-test ${CMAKE_CURRENT_SOURCE_DIR}/../docs/SERIAL_BATCH_PROTOCOL.md)
add_executable(serial-port-test tests/serial_port_test.cpp)
target_link_libraries(serial-port-test PRIVATE utpu_host)
if(NOT WIN32)
  target_link_libraries(serial-port-test PRIVATE util)   # openpty
endif()
add_test(NAME serial_port COMMAND serial-port-test)
