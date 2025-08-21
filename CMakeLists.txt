cmake_minimum_required(VERSION 3.16)
project(neural_cpp LANGUAGES CXX)

# setting defaults
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# adding some sensible warnings
if(MSVC)
  add_compile_options(/W4 /permissive-)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# libraries
add_library(neural
  src/dense.cpp
  src/model.cpp
  src/sgd.cpp
  src/utils.cpp
)

target_include_directories(neural PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# some examples...
add_executable(xor examples/xor.cpp)
target_link_libraries(xor PRIVATE neural)
add_executable(mnist examples/mnist.cpp)
target_link_libraries(mnist PRIVATE neural)
