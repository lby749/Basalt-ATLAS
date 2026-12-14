# cmake/target_arch.cmake - the two things a build is for: a CPU architecture and GPU compute capabilities.
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   BASALT_ARM64          ON when the target is Arm64: the CPU kernels are NEON. OFF on x86-64 (AVX2 / AVX-512).
#   BASALT_CUDA_CC        Highest compiled compute capability (e.g. 120, 89, 86).
#   BASALT_CUDA_MIN_CC    Lowest compiled compute capability (e.g. 86).
#   BASALT_CUDA_ARCH_A    Per-target list promoting sm_90/120/121 to their arch-specific 'a' variant while keeping
#                         Ampere/Ada (80/86/87/89) entries intact so one fatbin runs on RTX 30/40/50 series cards.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" OR "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" MATCHES "^ARM64")
  set(BASALT_ARM64 ON)
else()
  set(BASALT_ARM64 OFF)
endif()

# _basalt_cuda_arch_default is set before project() when the caller named no architecture; compiler detection then
# fills in the default of nvcc itself, which is replaced here.
if(_basalt_cuda_arch_default)
  if(BASALT_ARM64)
    set(CMAKE_CUDA_ARCHITECTURES 121 CACHE STRING "CUDA architectures" FORCE)
  else()
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures" FORCE)
  endif()
endif()

set(BASALT_CUDA_CC "")
set(BASALT_CUDA_MIN_CC 9999)
set(BASALT_CUDA_MAX_CC 0)
set(BASALT_CUDA_HAS_PTX 0)
set(_basalt_cc_unique "")
set(BASALT_CUDA_ARCH_A "")
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX REPLACE "[-a].*$" "" _base "${_a}")     # 86-virtual / 120-real / 121a are still 86 / 120 / 121
  if(NOT _base MATCHES "^(75|80|86|87|89|90|120|121)$")
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': basalt supports compute capabilities 7.5, 8.0, 8.6, 8.7, 8.9, 9.0, 12.0, 12.1")
  endif()
  if(_base LESS BASALT_CUDA_MIN_CC)
    set(BASALT_CUDA_MIN_CC ${_base})
  endif()
  if(_base GREATER BASALT_CUDA_MAX_CC)
    set(BASALT_CUDA_MAX_CC ${_base})
  endif()
  if(NOT _a MATCHES "-real$")
    set(BASALT_CUDA_HAS_PTX 1)
  endif()
  list(APPEND _basalt_cc_unique ${_base})
  if(_base MATCHES "^(90|120|121)$" AND NOT _a MATCHES "a")
    if(_a MATCHES "-virtual$")
      list(APPEND BASALT_CUDA_ARCH_A "${_base}a-virtual")
    else()
      list(APPEND BASALT_CUDA_ARCH_A "${_base}a-real")
    endif()
  else()
    list(APPEND BASALT_CUDA_ARCH_A "${_a}")
  endif()
endforeach()
if(NOT _basalt_cc_unique)
  message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is empty")
endif()
list(REMOVE_DUPLICATES _basalt_cc_unique)
list(SORT _basalt_cc_unique COMPARE NATURAL)
string(REPLACE ";" "," _basalt_cc_csv "${_basalt_cc_unique}")
set(BASALT_CUDA_CC ${BASALT_CUDA_MAX_CC})
add_compile_definitions(
  BASALT_CUDA_CC=${BASALT_CUDA_CC}
  BASALT_CUDA_MIN_CC=${BASALT_CUDA_MIN_CC}
  BASALT_CUDA_MAX_CC=${BASALT_CUDA_MAX_CC}
  BASALT_CUDA_HAS_PTX=${BASALT_CUDA_HAS_PTX}
  BASALT_CUDA_ARCH_LIST="${_basalt_cc_csv}"
)
if(BASALT_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  basalt_arm64_global_flags()
  message(STATUS "basalt: Arm64, NEON CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES} (arch-a: ${BASALT_CUDA_ARCH_A})")
else()
  message(STATUS "basalt: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES} (arch-a: ${BASALT_CUDA_ARCH_A})")
endif()
