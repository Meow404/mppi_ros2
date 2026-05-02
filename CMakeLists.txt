cmake_minimum_required(VERSION 3.8)
project(mppi_ros2)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ── Find dependencies ────────────────────────────────────────────────────────
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclpy REQUIRED)
find_package(ackermann_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)

# ── Python package install ───────────────────────────────────────────────────
# Installs the mppi_ros2/ Python package (makes `import mppi_ros2` work)
# AND runs setup.py which registers the console_scripts entry point so that
# the `mppi_node` executable lands in lib/mppi_ros2/ where ros2 run/launch
# can find it.
ament_python_install_package(${PROJECT_NAME})

# ── Executable entry point ───────────────────────────────────────────────────
# install(PROGRAMS) puts a wrapper script into lib/mppi_ros2/ that calls the
# Python entry point.  The name here MUST match the executable= field in the
# Node() call inside mppi_launch.py.
install(PROGRAMS
  scripts/mppi_node
  scripts/global_path_publisher
  scripts/lidar_processor
  DESTINATION lib/${PROJECT_NAME}
)

# ── Install shared resources ─────────────────────────────────────────────────
install(DIRECTORY
  launch
  config
  DESTINATION share/${PROJECT_NAME}
)

# ── Tests ────────────────────────────────────────────────────────────────────
if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()

  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_mppi_jax test/test_mppi_jax.py
    TIMEOUT 120
  )
endif()

ament_package()
