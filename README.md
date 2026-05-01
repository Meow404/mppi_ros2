# mppi_ros2 — JAX-accelerated MPPI for F1TENTH

A ROS 2 package that runs **Model Predictive Path Integral (MPPI)** control
entirely in [JAX](https://github.com/google/jax), giving you GPU/TPU-ready
parallel trajectory optimisation out of the box.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     mppi_node.py                        │
│                                                         │
│  /ego_racecar/odom ──► state [x,y,yaw,v]               │
│  /scan             ──► occupancy grid (numpy, CPU)      │
│  /global_path      ──► reference waypoints              │
│                         │                               │
│                    MPPIController.compute()             │
│                         │                               │
│                    ┌────▼────────────────────────────┐  │
│                    │      mppi_jax.py  (JAX)         │  │
│                    │                                  │  │
│                    │  sample K=1024 perturbations     │  │
│                    │  rollout T=50 steps in parallel  │  │
│                    │  evaluate costs (track + lidar)  │  │
│                    │  compute soft-min weights        │  │
│                    │  update U_nom (receding horizon) │  │
│                    └────────────────┬────────────────┘  │
│                                     │                   │
│  /drive            ◄── AckermannDriveStamped            │
│  /mppi/trajectory  ◄── nav_msgs/Path  (viz)             │
└─────────────────────────────────────────────────────────┘
```

## Dependencies

| Dependency | Install |
|---|---|
| ROS 2 (Humble / Iron / Jazzy) | [docs.ros.org](https://docs.ros.org) |
| `ackermann_msgs` | `sudo apt install ros-$ROS_DISTRO-ackermann-msgs` |
| `tf_transformations` | `sudo apt install ros-$ROS_DISTRO-tf-transformations` |
| JAX | `pip install jax` (CPU) or `pip install jax[cuda12]` (GPU) |
| NumPy | `pip install numpy` |

## Build

```bash
cd ~/ros2_ws/src
cp -r /path/to/mppi_ros2 .
cd ~/ros2_ws
colcon build --packages-select mppi_ros2
source install/setup.bash
```

## Run

```bash
# With default params
ros2 launch mppi_ros2 mppi_launch.py

# With custom params
ros2 launch mppi_ros2 mppi_launch.py \
    params_file:=/path/to/my_mppi.yaml

# With sim time (F1TENTH gym / Gazebo)
ros2 launch mppi_ros2 mppi_launch.py use_sim_time:=true
```

## Topics

| Topic | Type | Direction | Description |
|---|---|---|---|
| `/ego_racecar/odom` | `nav_msgs/Odometry` | sub | Vehicle pose + velocity |
| `/scan` | `sensor_msgs/LaserScan` | sub | LiDAR (for obstacle grid) |
| `/global_path` | `nav_msgs/Path` | sub | Reference racing line |
| `/drive` | `ackermann_msgs/AckermannDriveStamped` | pub | Steering + speed command |
| `/mppi/trajectory` | `nav_msgs/Path` | pub | Predicted trajectory (RViz) |

## Key Parameters (`config/mppi_params.yaml`)

| Parameter | Default | Description |
|---|---|---|
| `num_samples` | 1024 | Parallel trajectories (K) |
| `horizon` | 50 | Steps per trajectory (T) |
| `dt` | 0.05 | Time step [s] (horizon = 2.5 s) |
| `sigma_delta` | 0.15 | Steering noise std [rad] |
| `sigma_accel` | 1.0 | Acceleration noise std [m/s²] |
| `temperature` | 0.01 | λ — lower = greedier |
| `wheelbase` | 0.33 | F1TENTH wheelbase [m] |
| `v_max` | 8.0 | Max speed [m/s] |
| `delta_max` | 0.35 | Max steering [rad] |
| `w_track` | 10.0 | Cross-track error weight |
| `w_heading` | 1.0 | Heading alignment weight |
| `w_progress` | −5.0 | Progress reward (negative = reward) |
| `w_obstacle` | 100.0 | Collision penalty |
| `control_frequency` | 20.0 | Control loop rate [Hz] |

## Tests (no ROS required)

```bash
pip install jax numpy pytest
pytest test/test_mppi_jax.py -v
```

## How MPPI works

1. **Sample** K random perturbation sequences `ε ~ N(0, Σ)` of shape `(K, T, 2)`
2. **Rollout** all K trajectories in parallel using the kinematic bicycle model
3. **Evaluate** a cost function for each trajectory (cross-track error, heading, obstacle, progress)
4. **Weight** trajectories: `w_k = exp(-(S_k − β) / λ)` where β = min cost
5. **Update** nominal controls: `U ← U + Σ_k w_k ε_k`
6. **Apply** first action, shift the sequence (receding horizon MPC)

## Tuning tips

- **Too wobbly?** Reduce `sigma_delta` and `sigma_accel`, or lower `temperature`.  
- **Too slow?** Increase `w_progress` magnitude or `v_max`.  
- **Cuts corners?** Increase `w_track`.  
- **Obstacle avoidance poor?** Increase `w_obstacle` or improve grid resolution.  
- **Speed vs quality?** Increase `num_samples` for a GPU; reduce for CPU-only.
