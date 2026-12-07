# Phase 3: Basic Trajectory Tracking Controller
# Purpose: Move a two-link robotic manipulator from
# point A to point B using Jacobian-based control.
# This controller does not consider obstacles.

import numpy as np
import matplotlib.pyplot as plt

from robot_kinematics import forward_kinematics, jacobian

# --------------------------------------------------
# 1. Simulation parameters
# --------------------------------------------------

dt = 0.01                # Time step in seconds
T = 10.0                 # Total simulation time
Kp = 5.0                 # Proportional controller gain

time = np.linspace(0, T, int(T / dt) + 1)

# Initial joint angles in radians
q = np.radians([30, 60])

# Calculate the initial end-effector position
base, elbow, end = forward_kinematics(q)

# Starting point and destination
A = end.copy()
B = np.array([-np.sqrt(3) / 2, 1.5])

# --------------------------------------------------
# 2. Storage arrays
# --------------------------------------------------

# Store desired and actual end-effector positions
desired_path = []
actual_path = []

# Store tracking error and joint angles
error_history = []
joint_history = []

# Store robot configurations for visualization
robot_history = []

# --------------------------------------------------
# 3. Main simulation loop
# --------------------------------------------------

for i, t in enumerate(time):

    # Normalized simulation time
    s = t / T

    # Smooth trajectory interpolation.
    # This produces zero velocity at the start and end.
    alpha = 3 * s**2 - 2 * s**3

    # Time derivative of the interpolation function
    alpha_dot = (6 * s - 6 * s**2) / T

    # Calculate the desired end-effector position
    desired = A + alpha * (B - A)

    # Calculate the desired end-effector velocity
    desired_velocity = alpha_dot * (B - A)

    # Calculate the current robot configuration
    base, elbow, end = forward_kinematics(q)

    # Calculate the Cartesian position error
    error = desired - end

    # Calculate the robot Jacobian
    J = jacobian(q)

    # Proportional feedback plus desired velocity
    velocity = desired_velocity + Kp * error

    # Convert Cartesian velocity into joint velocities
    q_dot = np.linalg.pinv(J) @ velocity

    # Store the results before updating joint angles
    desired_path.append(desired.copy())
    actual_path.append(end.copy())
    error_history.append(np.linalg.norm(error))
    joint_history.append(q.copy())

    robot_history.append(
        np.array([base, elbow, end])
    )

    # Update the joint angles using Euler integration
    if i < len(time) - 1:
        q = q + q_dot * dt

# --------------------------------------------------
# 4. Convert stored results into NumPy arrays
# --------------------------------------------------

desired_path = np.array(desired_path)
actual_path = np.array(actual_path)
error_history = np.array(error_history)
joint_history = np.array(joint_history)
robot_history = np.array(robot_history)

# --------------------------------------------------
# 5. Display numerical results
# --------------------------------------------------

print("\nBASIC CONTROLLER RESULTS")
print("------------------------")

print("Starting point:", A)
print("Desired final position:", B)
print("Actual final position:", actual_path[-1])

print("Final tracking error:",
      error_history[-1], "m")

print("Maximum tracking error:",
      np.max(error_history), "m")

# --------------------------------------------------
# 6. Plot the desired and actual trajectories
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 8))

# Display intermediate robot configurations
indices = np.linspace(
    0, len(time) - 1, 8, dtype=int
)

for index in indices:

    robot = robot_history[index]

    ax.plot(robot[:, 0], robot[:, 1],
            'o-', color='gray', alpha=0.35)

# Display the desired trajectory
ax.plot(desired_path[:, 0], desired_path[:, 1],
        'k--', linewidth=3, label="Desired trajectory")

# Display the actual trajectory
ax.plot(actual_path[:, 0], actual_path[:, 1],
        'r-', linewidth=1.5, label="Actual trajectory")

# Starting and final points
ax.plot(A[0], A[1], 'go',
        markersize=10, label="Point A")

ax.plot(B[0], B[1], 'bo',
        markersize=10, label="Point B")

ax.set_title("Basic Trajectory Tracking Controller")
ax.set_xlabel("X Position (m)")
ax.set_ylabel("Y Position (m)")
ax.set_aspect("equal")
ax.set_xlim(-2.1, 2.1)
ax.set_ylim(-0.5, 2.1)
ax.grid(True)
ax.legend()

fig.savefig("basic_trajectory.png", dpi=200)

plt.close(fig)

# --------------------------------------------------
# 7. Plot tracking error
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(time, error_history, color="red")

ax.set_title("Basic Controller Tracking Error")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Position Error (m)")
ax.grid(True)

fig.savefig("basic_tracking_error.png", dpi=200)

plt.close(fig)

# --------------------------------------------------
# 8. Plot joint angles
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(time, np.degrees(joint_history[:, 0]),
        label="Joint 1")

ax.plot(time, np.degrees(joint_history[:, 1]),
        label="Joint 2")

ax.set_title("Joint Angles vs. Time")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Joint Angle (degrees)")
ax.grid(True)
ax.legend()

fig.savefig("basic_joint_angles.png", dpi=200)

plt.close(fig)

print("\nAll figures saved successfully.")
