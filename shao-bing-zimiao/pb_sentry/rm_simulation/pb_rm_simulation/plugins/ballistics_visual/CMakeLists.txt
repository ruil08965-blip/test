cmake_minimum_required(VERSION 3.10)

find_package(gazebo REQUIRED)

link_directories(${GAZEBO_LIBRARY_DIRS})
include_directories(${GAZEBO_INCLUDE_DIRS})
list(APPEND CMAKE_CXX_FLAGS "${GAZEBO_CXX_FLAGS}")

add_library(sim_ballistics_visual SHARED sim_ballistics_visual.cc)
target_link_libraries(sim_ballistics_visual ${GAZEBO_LIBRARIES})

install(TARGETS sim_ballistics_visual
  LIBRARY DESTINATION lib)
