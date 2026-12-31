#
# Copyright 2024 The TensorFlow Authors. All Rights Reserved.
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

if(TFLITE_USE_SYSTEM_PACKAGES)
  set(_tflite_saved_pb_compat "${protobuf_MODULE_COMPATIBLE}")
  set(protobuf_MODULE_COMPATIBLE TRUE)
  find_package(Protobuf CONFIG QUIET)
  if(NOT Protobuf_FOUND)
    set(protobuf_MODULE_COMPATIBLE "${_tflite_saved_pb_compat}")
    set(_tflite_saved_protobuf_required "${Protobuf_FIND_REQUIRED}")
    set(_tflite_saved_protobuf_quietly "${Protobuf_FIND_QUIETLY}")
    set(Protobuf_FIND_REQUIRED FALSE)
    set(Protobuf_FIND_QUIETLY TRUE)
    include("${CMAKE_ROOT}/Modules/FindProtobuf.cmake")
    set(Protobuf_FIND_REQUIRED "${_tflite_saved_protobuf_required}")
    set(Protobuf_FIND_QUIETLY "${_tflite_saved_protobuf_quietly}")
  endif()
  if(Protobuf_FOUND AND TARGET protobuf::libprotobuf AND (Protobuf_PROTOC_EXECUTABLE OR TARGET protobuf::protoc))
    if(NOT Protobuf_PROTOC_EXECUTABLE AND TARGET protobuf::protoc)
      set(Protobuf_PROTOC_EXECUTABLE "$<TARGET_FILE:protobuf::protoc>")
    endif()
    foreach(_pb_tgt protobuf::libprotobuf protobuf::libprotobuf-lite protobuf::protoc)
      if(TARGET ${_pb_tgt})
        get_target_property(_pb_imported ${_pb_tgt} IMPORTED)
        get_target_property(_pb_global ${_pb_tgt} IMPORTED_GLOBAL)
        if(_pb_imported AND NOT _pb_global)
          set_target_properties(${_pb_tgt} PROPERTIES IMPORTED_GLOBAL TRUE)
        endif()
      endif()
    endforeach()
    message(STATUS "Using system Protobuf via find_package")
    return()
  endif()
endif()

include(protobuf)