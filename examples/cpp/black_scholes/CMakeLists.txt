#=============================================================================
# Copyright 2024 NVIDIA Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#=============================================================================

cmake_minimum_required(VERSION 3.30 FATAL_ERROR)

project(black_scholes VERSION 1.0 LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release")
endif()


set(CMAKE_CXX_STANDARD 17)
option(CMAKE_CXX_STANDARD_REQUIRED "asdasd" ON)

set(CMAKE_CUDA_STANDARD 17)
option(CMAKE_CUDA_STANDARD_REQUIRED "asdasd" ON)

option(CMAKE_EXPORT_COMPILE_COMMANDS "asdasd" ON)

find_package(legate REQUIRED)
find_package(cupynumeric REQUIRED)

add_executable(black_scholes black_scholes.cu)

target_link_libraries(black_scholes PRIVATE legate::legate cupynumeric::cupynumeric)
