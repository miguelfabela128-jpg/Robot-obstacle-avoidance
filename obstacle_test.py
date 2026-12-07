# Phase 4: Obstacle Introduction and Collision Detection
# Purpose: Demonstrate the failure of the basic controller
# when an obstacle is located along the desired trajectory.

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# Import simulation results from Phase 3.
# This runs the existing basic controller without modifying it.
from basic_controller import (
    time, A, B, desired_path,
    actual_path, robot_history
)

# --------------------------------------------------
# 1. Obstacle parameters
# --------------------------------------------------

# Obstacle center in Cartesian coordinates (meters)
obstacle_center = np.array([0.0, 1.5])

# Circular obstacle radius (meters)
obstacle_radius = 0.15

# --------------------------------------------------
# 2. Point-to-line-segment distance
# --------------------------------------------------

def segment_distance(point, start, end):
    """
    Calculate the shortest distance between a point
    and a robot link represented by a line segment.

    The projection is restricted to the segment
    using np.clip().
    """

    # Vector representing the robot link
    link = end - start

    # Calculate the projection factor
    t = np.dot(point - start, link) / np.dot(link, link)

    # Restrict the projection to the physical link
    t = np.clip(t, 0.0, 1.0)

    # Closest point on the robot link
    closest = start + t * link

    # Return Euclidean distance
    return np.linalg.norm(point - closest)

# --------------------------------------------------
# 3. Collision detection
# --------------------------------------------------

end_clearance = []
link1_clearance = []
link2_clearance = []

for robot in robot_history:

    # Extract robot joint positions
    base, elbow, end = robot

    # End-effector clearance
    d_end = np.linalg.norm(end - obstacle_center)
    end_clearance.append(d_end - obstacle_radius)

    # Clearance between obstacle and first link
    d_link1 = segment_distance(
        obstacle_center, base, elbow
    )
    link1_clearance.append(d_link1 - obstacle_radius)

    # Clearance between obstacle and second link
    d_link2 = segment_distance(
        obstacle_center, elbow, end
    )
    link2_clearance.append(d_link2 - obstacle_radius)

# Convert lists to NumPy arrays
end_clearance = np.array(end_clearance)
link1_clearance = np.array(link1_clearance)
link2_clearance = np.array(link2_clearance)

# Minimum clearance of the complete robot at each time
minimum_clearance = np.minimum.reduce([
    end_clearance,
    link1_clearance,
    link2_clearance
])

# Identify time steps involving collisions
collision_indices = np.where(minimum_clearance <= 0)[0]

# --------------------------------------------------
# 4. Display numerical results
# --------------------------------------------------

print("\nOBSTACLE COLLISION TEST")
print("---------------------------")

print("Obstacle center:", obstacle_center)
print("Obstacle radius:", obstacle_radius, "m")

print("Minimum end-effector clearance:",
      np.min(end_clearance), "m")

print("Minimum Link 1 clearance:",
      np.min(link1_clearance), "m")

print("Minimum Link 2 clearance:",
      np.min(link2_clearance), "m")

print("Minimum robot clearance:",
      np.min(minimum_clearance), "m")

if len(collision_indices) > 0:

    print("Collision detected: YES")

    print("First collision at:",
          time[collision_indices[0]], "s")

    print("Last collision at:",
          time[collision_indices[-1]], "s")

else:

    print("Collision detected: NO")

# --------------------------------------------------
# 5. Visualize robot trajectory and obstacle
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 8))

# Draw the circular obstacle
obstacle = Circle(
    obstacle_center,
    obstacle_radius,
    color="orange",
    alpha=0.7,
    label="Obstacle"
)

ax.add_patch(obstacle)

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

# Highlight the robot configuration with minimum clearance
worst_index = np.argmin(minimum_clearance)
worst_robot = robot_history[worst_index]

ax.plot(
    worst_robot[:, 0],
    worst_robot[:, 1],
    'o-',
    color="red",
    linewidth=3,
    label="Minimum clearance configuration"
)

# Desired trajectory
ax.plot(
    desired_path[:, 0],
    desired_path[:, 1],
    'k--',
    linewidth=2,
    label="Desired trajectory"
)

# Actual trajectory
ax.plot(
    actual_path[:, 0],
    actual_path[:, 1],
    'b-',
    linewidth=1.5,
    label="Actual trajectory"
)

# Starting and destination points
ax.plot(A[0], A[1], 'go', label="Point A")
ax.plot(B[0], B[1], 'mo', label="Point B")

ax.set_title("Basic Controller with Obstacle")
ax.set_xlabel("X Position (m)")
ax.set_ylabel("Y Position (m)")
ax.set_aspect("equal")
ax.set_xlim(-2.1, 2.1)
ax.set_ylim(-0.5, 2.1)
ax.grid(True)
ax.legend(loc="lower right")

fig.savefig("basic_obstacle_collision.png", dpi=200)

plt.close(fig)

# --------------------------------------------------
# 6. Plot obstacle clearance over time
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(time, end_clearance,
        label="End-effector")

ax.plot(time, link1_clearance,
        label="Link 1")

ax.plot(time, link2_clearance,
        label="Link 2")

# Zero clearance represents the collision boundary
ax.axhline(
    0,
    color="red",
    linestyle="--",
    label="Collision boundary"
)

# Highlight periods when the robot collides
ax.fill_between(
    time,
    minimum_clearance,
    0,
    where=(minimum_clearance < 0),
    color="red",
    alpha=0.2,
    label="Collision region"
)

ax.set_title("Obstacle Clearance vs. Time")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Clearance (m)")
ax.grid(True)
ax.legend()

fig.savefig("basic_obstacle_clearance.png", dpi=200)

plt.close(fig)

print("\nObstacle test figures saved successfully.")
