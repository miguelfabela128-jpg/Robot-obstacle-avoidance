# Phase 5: Obstacle Avoidance Controller
# Purpose: Track a desired trajectory while avoiding
# a stationary circular obstacle using a modified reference.

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from robot_kinematics import forward_kinematics, jacobian

# --------------------------------------------------
# 1. Simulation parameters
# --------------------------------------------------

dt = 0.01
T = 10.0
Kp = 5.0

time = np.linspace(0, T, int(T / dt) + 1)

# Initial joint configuration in radians
q = np.radians([30, 60])

# Starting and destination points
_, _, A = forward_kinematics(q)

B = np.array([-np.sqrt(3) / 2, 1.5])

# --------------------------------------------------
# 2. Obstacle and avoidance parameters
# --------------------------------------------------

obstacle_center = np.array([0.0, 1.5])
obstacle_radius = 0.15

# Define the region where avoidance is activated.
# Additional distance provides room for the detour.
w = obstacle_radius + 0.45

# Maximum downward displacement
H = obstacle_radius + 0.20

# --------------------------------------------------
# 3. Obstacle-aware reference function
# --------------------------------------------------

def modify_reference(desired, desired_velocity):
    """
    Modify the nominal trajectory near the obstacle.

    A cosine function creates a smooth downward detour.
    Outside the avoidance region, the original
    trajectory is preserved.
    """

    safe_position = desired.copy()
    safe_velocity = desired_velocity.copy()

    # Horizontal distance from the obstacle center
    dx = desired[0] - obstacle_center[0]

    # Activate avoidance when inside the selected region
    if abs(dx) < w:

        # Calculate downward displacement
        h = (H / 2) * (
            1 + np.cos(np.pi * dx / w)
        )

        # Calculate derivative of displacement with
        # respect to the horizontal position
        dh_dx = -(H * np.pi / (2 * w)) * (
            np.sin(np.pi * dx / w)
        )

        # Modify the desired vertical position
        safe_position[1] -= h

        # Modify vertical velocity using chain rule
        safe_velocity[1] -= (
            dh_dx * desired_velocity[0]
        )

    return safe_position, safe_velocity

# --------------------------------------------------
# 4. Point-to-segment distance function
# --------------------------------------------------

def segment_distance(point, start, end):
    """
    Calculate the shortest distance between
    the obstacle center and a robotic link.
    """

    link = end - start

    # Projection of the point onto the link
    t = np.dot(point - start, link) / np.dot(link, link)

    # Keep the closest point within the physical link
    t = np.clip(t, 0.0, 1.0)

    closest = start + t * link

    return np.linalg.norm(point - closest)

# --------------------------------------------------
# 5. Storage arrays
# --------------------------------------------------

desired_path = []
safe_path = []
actual_path = []

error_history = []
nominal_error_history = []

joint_history = []
robot_history = []

end_clearance = []
link1_clearance = []
link2_clearance = []

# --------------------------------------------------
# 6. Main simulation loop
# --------------------------------------------------

for i, t in enumerate(time):

    # Smooth interpolation from point A to point B
    s = t / T

    alpha = 3 * s**2 - 2 * s**3
    alpha_dot = (6 * s - 6 * s**2) / T

    # Original desired position and velocity
    desired = A + alpha * (B - A)

    desired_velocity = alpha_dot * (B - A)

    # Generate the obstacle-aware reference
    safe_position, safe_velocity = modify_reference(
        desired, desired_velocity
    )

    # Calculate current robot positions
    base, elbow, end = forward_kinematics(q)

    # Tracking error relative to the safe trajectory
    error = safe_position - end

    # Calculate the Jacobian matrix
    J = jacobian(q)

    # Calculate desired Cartesian velocity
    velocity = safe_velocity + Kp * error

    # Convert Cartesian velocity into joint velocities
    q_dot = np.linalg.pinv(J) @ velocity

    # Store trajectories
    desired_path.append(desired.copy())
    safe_path.append(safe_position.copy())
    actual_path.append(end.copy())

    # Store tracking errors
    error_history.append(np.linalg.norm(error))

    nominal_error_history.append(
        np.linalg.norm(desired - end)
    )

    # Store joint angles and robot configuration
    joint_history.append(q.copy())

    robot_history.append(
        np.array([base, elbow, end])
    )

    # Calculate end-effector clearance
    end_clearance.append(
        np.linalg.norm(end - obstacle_center)
        - obstacle_radius
    )

    # Calculate first link clearance
    link1_clearance.append(
        segment_distance(
            obstacle_center, base, elbow
        ) - obstacle_radius
    )

    # Calculate second link clearance
    link2_clearance.append(
        segment_distance(
            obstacle_center, elbow, end
        ) - obstacle_radius
    )

    # Update joint angles using Euler integration
    if i < len(time) - 1:
        q = q + q_dot * dt

# --------------------------------------------------
# 7. Convert results into NumPy arrays
# --------------------------------------------------

desired_path = np.array(desired_path)
safe_path = np.array(safe_path)
actual_path = np.array(actual_path)

error_history = np.array(error_history)
nominal_error_history = np.array(nominal_error_history)

joint_history = np.array(joint_history)
robot_history = np.array(robot_history)

end_clearance = np.array(end_clearance)
link1_clearance = np.array(link1_clearance)
link2_clearance = np.array(link2_clearance)

# Minimum clearance for the entire manipulator
minimum_clearance = np.minimum.reduce([
    end_clearance,
    link1_clearance,
    link2_clearance
])

# Detect collisions
collision_indices = np.where(
    minimum_clearance <= 0
)[0]

# --------------------------------------------------
# 8. Display numerical results
# --------------------------------------------------

print("\nOBSTACLE AVOIDANCE CONTROLLER RESULTS")
print("------------------------------------")

print("Desired final position:", B)
print("Actual final position:", actual_path[-1])

print("Final tracking error:",
      np.linalg.norm(B - actual_path[-1]), "m")

print("Maximum safe trajectory tracking error:",
      np.max(error_history), "m")

print("Maximum original trajectory deviation:",
      np.max(nominal_error_history), "m")

print("Minimum end-effector clearance:",
      np.min(end_clearance), "m")

print("Minimum Link 1 clearance:",
      np.min(link1_clearance), "m")

print("Minimum Link 2 clearance:",
      np.min(link2_clearance), "m")

print("Minimum robot clearance:",
      np.min(minimum_clearance), "m")

if len(collision_indices) == 0:
    print("Collision detected: NO")
else:
    print("Collision detected: YES")

# --------------------------------------------------
# 9. Plot robot trajectories
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 8))

# Draw the obstacle
ax.add_patch(Circle(
    obstacle_center,
    obstacle_radius,
    color="orange",
    alpha=0.7,
    label="Obstacle"
))

# Display intermediate robot configurations
indices = np.linspace(
    0, len(time) - 1, 12, dtype=int
)

for index in indices:

    robot = robot_history[index]

    ax.plot(
        robot[:, 0],
        robot[:, 1],
        'o-',
        color="gray",
        alpha=0.3
    )

# Original desired trajectory
ax.plot(
    desired_path[:, 0],
    desired_path[:, 1],
    'k--',
    label="Original desired trajectory"
)

# Obstacle-aware reference trajectory
ax.plot(
    safe_path[:, 0],
    safe_path[:, 1],
    'g--',
    linewidth=3,
    label="Modified reference"
)

# Actual end-effector trajectory
ax.plot(
    actual_path[:, 0],
    actual_path[:, 1],
    'b-',
    linewidth=1.5,
    label="Actual trajectory"
)

ax.plot(A[0], A[1], 'go', label="Point A")
ax.plot(B[0], B[1], 'mo', label="Point B")

ax.set_title("Obstacle Avoidance Controller")
ax.set_xlabel("X Position (m)")
ax.set_ylabel("Y Position (m)")
ax.set_aspect("equal")
ax.set_xlim(-2.1, 2.1)
ax.set_ylim(-0.5, 2.1)
ax.grid(True)
ax.legend(loc="lower right")

fig.savefig("avoidance_trajectory.png", dpi=200)

plt.close(fig)

# --------------------------------------------------
# 10. Plot obstacle clearance
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(time, end_clearance,
        label="End-effector")

ax.plot(time, link1_clearance,
        label="Link 1")

ax.plot(time, link2_clearance,
        label="Link 2")

ax.axhline(
    0,
    color="red",
    linestyle="--",
    label="Collision boundary"
)

ax.set_title("Improved Controller Obstacle Clearance")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Clearance (m)")
ax.grid(True)
ax.legend()

fig.savefig("avoidance_clearance.png", dpi=200)

plt.close(fig)

# --------------------------------------------------
# 11. Plot both tracking errors
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(time, error_history,
        label="Modified reference error")

ax.plot(time, nominal_error_history,
        label="Original trajectory deviation")

ax.set_title("Obstacle Avoidance Tracking Error")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Position Error (m)")
ax.grid(True)
ax.legend()

fig.savefig("avoidance_tracking_error.png", dpi=200)

plt.close(fig)

print("\nAll obstacle avoidance figures saved.")
