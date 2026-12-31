#
# Copyright 2020 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set(TFLITE_REGENERATE_FLATBUFFERS_SCHEMAS FALSE CACHE BOOL
  "Regenerate FlatBuffers *_generated.h headers with system flatc" FORCE)
set(TFLITE_USING_SYSTEM_FLATBUFFERS FALSE CACHE BOOL
  "Whether system FlatBuffers was selected via find_package(CONFIG)" FORCE)

if(TFLITE_USE_SYSTEM_PACKAGES)
  # Resolve host flatc BEFORE probing FlatBuffers CONFIG so we never create
  # an imported flatbuffers::flatbuffers target and then fall through to
  # include(flatbuffers) (which would collide on the ALIAS target).
  set(_tflite_flatc_bin "")
  if(CMAKE_CROSSCOMPILING AND FLATBUFFERS_FLATC_EXECUTABLE AND EXISTS "${FLATBUFFERS_FLATC_EXECUTABLE}")
    set(_tflite_flatc_bin "${FLATBUFFERS_FLATC_EXECUTABLE}")
  else()
    find_program(TFLITE_FLATC_EXECUTABLE flatc NO_CMAKE_FIND_ROOT_PATH)
    if(TFLITE_FLATC_EXECUTABLE)
      set(_tflite_flatc_bin "${TFLITE_FLATC_EXECUTABLE}")
    endif()
  endif()

  # LiteRT uses flatbuffers::Vector::empty() (introduced in 24.3.25).
  # - When flatc is available, accept any system FlatBuffers >= 24.3.25 and
  #   regenerate schemas out-of-tree if version != 25.9.23.
  # - When flatc is unavailable and no target requires flatc (XNNPACK/Metal
  #   disabled), only accept exact 25.9.23 matching checked-in headers.
  set(_tflite_fb_probe_args "")
  if(_tflite_flatc_bin)
    set(_tflite_fb_probe_args 24.3.25 CONFIG QUIET)
  elseif(NOT TFLITE_ENABLE_XNNPACK AND NOT TFLITE_ENABLE_METAL)
    set(_tflite_fb_probe_args 25.9.23 EXACT CONFIG QUIET)
  else()
    message(STATUS "System flatc not found (required for XNNPACK/Metal); falling back to FetchContent")
  endif()

  if(_tflite_fb_probe_args)
    find_package(flatbuffers ${_tflite_fb_probe_args})
    if(NOT flatbuffers_FOUND)
      find_package(Flatbuffers ${_tflite_fb_probe_args})
    endif()
    if(NOT flatbuffers_FOUND AND NOT Flatbuffers_FOUND)
      find_package(FlatBuffers ${_tflite_fb_probe_args})
    endif()
    if(flatbuffers_FOUND OR Flatbuffers_FOUND OR FlatBuffers_FOUND)
      set(_tflite_fb_ver "${flatbuffers_VERSION}")
      if(NOT _tflite_fb_ver)
        set(_tflite_fb_ver "${Flatbuffers_VERSION}")
      endif()
      if(NOT _tflite_fb_ver)
        set(_tflite_fb_ver "${FlatBuffers_VERSION}")
      endif()
      if(NOT _tflite_fb_ver VERSION_EQUAL "25.9.23")
        set(TFLITE_REGENERATE_FLATBUFFERS_SCHEMAS TRUE CACHE BOOL
          "Regenerate FlatBuffers *_generated.h headers with system flatc" FORCE)
      endif()
      set(TFLITE_USING_SYSTEM_FLATBUFFERS TRUE CACHE BOOL
        "Whether system FlatBuffers was selected via find_package(CONFIG)" FORCE)
      if(_tflite_flatc_bin)
        set(TFLITE_FLATC_EXECUTABLE "${_tflite_flatc_bin}" CACHE FILEPATH
          "Host flatc executable for system FlatBuffers" FORCE)
      endif()
      set(FLATBUFFERS_FOUND TRUE)
      if(TARGET flatbuffers::flatbuffers_shared AND NOT TARGET flatbuffers::flatbuffers)
        add_library(flatbuffers::flatbuffers ALIAS flatbuffers::flatbuffers_shared)
      endif()
      set(FLATBUFFERS_LIBRARIES flatbuffers::flatbuffers)
      message(STATUS "Using system FlatBuffers ${_tflite_fb_ver} via find_package(CONFIG)")
      return()
    else()
      message(STATUS "Compatible system FlatBuffers not found; falling back to FetchContent")
    endif()
  endif()
endif()

# tensorflow-lite uses find_package for this package, so override the system
# installation and build from source instead.
include(flatbuffers)
if(flatbuffers_POPULATED)
  set(FLATBUFFERS_FOUND TRUE)
  get_target_property(FLATBUFFERS_INCLUDE_DIRS flatbuffers INCLUDE_DIRECTORIES)
  add_library(flatbuffers::flatbuffers ALIAS flatbuffers)
  set(FLATBUFFERS_LIBRARIES flatbuffers)
  set(FLATBUFFERS_PROJECT_DIR "${flatbuffers_SOURCE_DIR}" CACHE STRING
    "Flatbuffers project dir"
  )
endif()

