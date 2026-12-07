# Phase 6: Controller Performance Comparison
# Purpose: Compare the basic and obstacle avoidance
# controllers under identical simulation conditions.

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import csv

# Import results from previous simulations.
import basic_controller as basic
import obstacle_test as collision
import avoidance_controller as improved

# --------------------------------------------------
# 1. Performance calculation
# --------------------------------------------------

def path_length(path):
    """
    Calculate the total distance traveled by the
    end-effector by adding consecutive displacements.
    """

    displacement = np.diff(path, axis=0)

    return np.sum(
        np.linalg.norm(displacement, axis=1)
    )


def rmse(error):
    """
    Calculate the root mean square tracking error.
    """

    return np.sqrt(np.mean(error**2))


# Calculate collision duration using the time intervals
# between samples. A collision is counted when either
# endpoint of an interval indicates contact.
def collision_duration(clearance, dt):

    contact = clearance <= 0

    return np.sum(
        contact[:-1] | contact[1:]
    ) * dt


# --------------------------------------------------
# 2. Calculate performance metrics
# --------------------------------------------------

basic_duration = collision_duration(
    collision.minimum_clearance, basic.dt
)

improved_duration = collision_duration(
    improved.minimum_clearance, improved.dt
)

metrics = [
    [
        "Simulation time (s)",
        basic.T,
        improved.T
    ],
    [
        "Final position error (m)",
        basic.error_history[-1],
        improved.error_history[-1]
    ],
    [
        "Maximum reference tracking error (m)",
        np.max(basic.error_history),
        np.max(improved.error_history)
    ],
    [
        "Reference tracking RMSE (m)",
        rmse(basic.error_history),
        rmse(improved.error_history)
    ],
    [
        "Maximum original trajectory deviation (m)",
        np.max(basic.error_history),
        np.max(improved.nominal_error_history)
    ],
    [
        "Minimum robot clearance (m)",
        np.min(collision.minimum_clearance),
        np.min(improved.minimum_clearance)
    ],
    [
        "Collision duration (s)",
        basic_duration,
        improved_duration
    ],
    [
        "Total path length (m)",
        path_length(basic.actual_path),
        path_length(improved.actual_path)
    ],
    [
        "Collision detected",
        "Yes" if np.any(
            collision.minimum_clearance <= 0
        ) else "No",
        "Yes" if np.any(
            improved.minimum_clearance <= 0
        ) else "No"
    ]
]

# --------------------------------------------------
# 3. Print and export performance results
# --------------------------------------------------

print("\nCONTROLLER PERFORMANCE COMPARISON")
print("-" * 85)

print(f"{'Parameter':<43} {'Basic':>16} {'Improved':>16}")

for name, basic_value, improved_value in metrics:

    # Format numerical values for readability
    if isinstance(basic_value, str):

        print(
            f"{name:<43} "
            f"{basic_value:>16} "
            f"{improved_value:>16}"
        )

    else:

        print(
            f"{name:<43} "
            f"{basic_value:>16.6f} "
            f"{improved_value:>16.6f}"
        )

# Save numerical results to a CSV file
with open(
    "comparison_results.csv", "w", newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Parameter",
        "Basic Controller",
        "Improved Controller"
    ])

    writer.writerows(metrics)

# --------------------------------------------------
# 4. Side-by-side trajectory comparison
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 2, figsize=(14, 6)
)

controllers = [
    (basic, "Basic Controller"),
    (improved, "Obstacle Avoidance Controller")
]

for ax, (data, title) in zip(axes, controllers):

    # Draw identical obstacle in both simulations
    ax.add_patch(Circle(
        collision.obstacle_center,
        collision.obstacle_radius,
        color="orange",
        alpha=0.7,
        label="Obstacle"
    ))

    # Display selected robot configurations
    indices = np.linspace(
        0, len(data.time) - 1, 12, dtype=int
    )

    for index in indices:

        robot = data.robot_history[index]

        ax.plot(
            robot[:, 0],
            robot[:, 1],
            "o-",
            color="gray",
            alpha=0.3
        )

    # Original desired trajectory
    ax.plot(
        data.desired_path[:, 0],
        data.desired_path[:, 1],
        "k--",
        label="Original desired path"
    )

    # Modified reference for improved controller
    if data is improved:

        ax.plot(
            data.safe_path[:, 0],
            data.safe_path[:, 1],
            "g--",
            linewidth=3,
            label="Modified reference"
        )

    # Actual end-effector trajectory
    ax.plot(
        data.actual_path[:, 0],
        data.actual_path[:, 1],
        color="red" if data is basic else "blue",
        linewidth=2,
        label="Actual path"
    )

    ax.plot(data.A[0], data.A[1], "go",
            label="Point A")

    ax.plot(data.B[0], data.B[1], "mo",
            label="Point B")

    ax.set_title(title)
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_aspect("equal")
    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(-0.5, 2.1)
    ax.grid(True)
    ax.legend(loc="lower right")

fig.suptitle("Trajectory Tracking Comparison")

fig.tight_layout()

fig.savefig("comparison_trajectories.png", dpi=200)

plt.close(fig)

# --------------------------------------------------
# 5. Minimum obstacle clearance comparison
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    basic.time,
    collision.minimum_clearance,
    color="red",
    linewidth=2,
    label="Basic controller"
)

ax.plot(
    improved.time,
    improved.minimum_clearance,
    color="blue",
    linewidth=2,
    label="Improved controller"
)

# Collision boundary
ax.axhline(
    0,
    color="black",
    linestyle="--",
    label="Collision boundary"
)

# Highlight the basic controller collision
ax.fill_between(
    basic.time,
    collision.minimum_clearance,
    0,
    where=collision.minimum_clearance < 0,
    color="red",
    alpha=0.2
)

ax.set_title("Minimum Robot Clearance Comparison")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Minimum Clearance (m)")
ax.grid(True)
ax.legend()

fig.savefig("comparison_clearance.png", dpi=200)

plt.close(fig)

# --------------------------------------------------
# 6. Reference tracking error comparison
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

# Convert errors from meters to millimeters
ax.plot(
    basic.time,
    basic.error_history * 1000,
    color="red",
    label="Basic controller"
)

ax.plot(
    improved.time,
    improved.error_history * 1000,
    color="blue",
    label="Improved controller"
)

ax.set_title("Reference Tracking Error Comparison")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Tracking Error (mm)")
ax.grid(True)
ax.legend()

fig.savefig("comparison_tracking_error.png", dpi=200)

plt.close(fig)

# --------------------------------------------------
# 7. Joint angle comparison
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 2, figsize=(12, 5)
)

for joint in range(2):

    axes[joint].plot(
        basic.time,
        np.degrees(basic.joint_history[:, joint]),
        color="red",
        label="Basic controller"
    )

    axes[joint].plot(
        improved.time,
        np.degrees(improved.joint_history[:, joint]),
        color="blue",
        label="Improved controller"
    )

    axes[joint].set_title(f"Joint {joint + 1}")
    axes[joint].set_xlabel("Time (s)")
    axes[joint].set_ylabel("Joint Angle (degrees)")
    axes[joint].grid(True)
    axes[joint].legend()

fig.tight_layout()

fig.savefig("comparison_joint_angles.png", dpi=200)

plt.close(fig)

print("\nAll comparison results saved successfully.")

