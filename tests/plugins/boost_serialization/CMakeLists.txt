# The way BMI models such as UEB find and link compiled Boost
cmake_minimum_required(VERSION 3.10)
project(boost_serialization_check CXX)
set(Boost_USE_STATIC_LIBS OFF)
find_package(Boost 1.79.0 REQUIRED COMPONENTS serialization)
add_executable(check main.cpp)
target_link_libraries(check Boost::serialization)
