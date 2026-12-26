# Strata tablet engine: Inkling-2-Mini on the CPU of an Android tablet, experts read from storage.
# Built three ways: into the Android app (arm64-v8a), as an ARM command line tool, and on an x86 development machine for tests.
cmake_minimum_required(VERSION 3.22)
project(strata_tablet C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
option(STRATA_TABLET_TOOLS "Build the command line tool and the tests" ON)
option(STRATA_TABLET_JNI "Build the library for the Android app" OFF)

find_package(Threads REQUIRED)

# -ffp-contract=off: every fused multiply-add is written in the source, so the x86 and ARM builds compute the same numbers
set(TABLET_FLAGS -O3 -ffp-contract=off -fno-math-errno -Wall -Wextra)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(TABLET_SIMD "")
  set(TABLET_INT_FLAGS -march=armv8.2-a+dotprod)
else()
  set(TABLET_SIMD -mavx2 -mfma -mf16c)
  set(TABLET_INT_FLAGS -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi)
endif()

add_library(strata_kernels STATIC
  src/tablet/kernels.cpp
  src/tablet/kernels_generic.cpp
  src/tablet/kernels_neon.cpp
  src/tablet/kernels_x86.cpp)
target_compile_options(strata_kernels PRIVATE ${TABLET_FLAGS} ${TABLET_SIMD})
set_source_files_properties(src/tablet/kernels_neon.cpp src/tablet/kernels_x86.cpp PROPERTIES COMPILE_OPTIONS "${TABLET_INT_FLAGS}")

add_library(strata_pool STATIC src/tablet/thread_pool.cpp)
target_compile_options(strata_pool PRIVATE ${TABLET_FLAGS})
target_link_libraries(strata_pool PUBLIC Threads::Threads)

file(GLOB ZSTD_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/third_party/zstd-dec/common/*.c ${CMAKE_CURRENT_SOURCE_DIR}/third_party/zstd-dec/decompress/*.c)
add_library(strata_zstd STATIC ${ZSTD_SOURCES})
target_include_directories(strata_zstd PUBLIC third_party/zstd-dec)
target_compile_options(strata_zstd PRIVATE -O2 -w)
target_compile_definitions(strata_zstd PRIVATE ZSTD_DISABLE_ASM=1)

add_library(strata_engine STATIC
  src/artifact/strata_reader.cpp
  src/tablet/expert_cache.cpp
  src/tablet/model.cpp)
target_include_directories(strata_engine PUBLIC include src/inkling2 src/tablet)
target_compile_options(strata_engine PRIVATE ${TABLET_FLAGS})
target_link_libraries(strata_engine PUBLIC strata_kernels strata_pool strata_zstd)

add_library(strata_chat STATIC src/tablet/tokenizer.cpp src/tablet/chat.cpp)
target_include_directories(strata_chat PUBLIC src/tablet)
target_compile_options(strata_chat PRIVATE ${TABLET_FLAGS})

add_library(strata_session STATIC src/tablet/session.cpp)
target_compile_options(strata_session PRIVATE ${TABLET_FLAGS})
target_link_libraries(strata_session PUBLIC strata_engine strata_chat)

if(STRATA_TABLET_JNI)
  if(ANDROID)
    add_library(strata_tablet SHARED src/android/jni.cpp)
  else()                                                      # for tests of the bridge on a development machine
    find_package(JNI REQUIRED)
    add_library(strata_tablet SHARED src/android/jni.cpp)
    target_include_directories(strata_tablet PRIVATE ${JNI_INCLUDE_DIRS})
  endif()
  target_compile_options(strata_tablet PRIVATE -O2 -Wall -Wextra -fvisibility=hidden)
  target_link_libraries(strata_tablet PRIVATE strata_session)
  target_link_options(strata_tablet PRIVATE -Wl,--gc-sections -Wl,--exclude-libs,ALL -Wl,--no-undefined)
endif()

if(STRATA_TABLET_TOOLS)
  add_executable(tokenizer_test tests/tokenizer_test.cpp)
  target_link_libraries(tokenizer_test PRIVATE strata_chat)
  add_executable(chat_test tests/chat_test.cpp)
  target_link_libraries(chat_test PRIVATE strata_chat)
  add_executable(strata-tablet tools/cli.cpp)
  target_compile_options(strata-tablet PRIVATE -O2 -Wall -Wextra)
  target_link_libraries(strata-tablet PRIVATE strata_session)
  add_executable(pool_test tests/pool_test.cpp)
  target_link_libraries(pool_test PRIVATE strata_pool)
  add_executable(kernels_test tests/kernels_test.cpp src/quant/sk_codecs.cpp)
  target_include_directories(kernels_test PRIVATE include)
  target_compile_options(kernels_test PRIVATE -O2)
  target_link_libraries(kernels_test PRIVATE strata_kernels)
endif()
