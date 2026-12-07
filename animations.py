# Phase 7: Robot Simulation Animations
# Purpose: Generate MP4 videos demonstrating the basic
# controller and the obstacle avoidance controller.

import numpy as np
import matplotlib

# Use a non-interactive backend compatible with WSL2
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Circle

import basic_controller as basic
import obstacle_test as collision
import avoidance_controller as improved

# --------------------------------------------------
# 1. Animation parameters
# --------------------------------------------------

fps = 25

# The simulation time step is 0.01 seconds.
# Display every fourth sample to obtain 25 frames
# per second and approximately 10 seconds of video.

frame_step = 4

frames = np.arange(
    0, len(basic.time), frame_step
)

# --------------------------------------------------
# 2. Function to prepare the animation environment
# --------------------------------------------------

def setup_animation(ax, data, title):

    # Configure the robot workspace
    ax.set_title(title)
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")

    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(-0.5, 2.1)

    ax.set_aspect("equal")
    ax.grid(True)

    # Draw the stationary circular obstacle
    obstacle = Circle(
        collision.obstacle_center,
        collision.obstacle_radius,
        color="orange",
        alpha=0.7,
        label="Obstacle"
    )

    ax.add_patch(obstacle)

    # Plot the original desired trajectory
    ax.plot(
        data.desired_path[:, 0],
        data.desired_path[:, 1],
        "k--",
        linewidth=2,
        label="Desired trajectory"
    )

    # Display the modified reference trajectory
    # only for the obstacle avoidance controller.
    if data is improved:

        ax.plot(
            data.safe_path[:, 0],
            data.safe_path[:, 1],
            "g--",
            linewidth=2,
            label="Modified reference"
        )

    # Starting point and destination
    ax.plot(
        data.A[0], data.A[1],
        "go", markersize=8,
        label="Point A"
    )

    ax.plot(
        data.B[0], data.B[1],
        "mo", markersize=8,
        label="Point B"
    )

    # Animated robotic arm
    robot_line, = ax.plot(
        [], [], "o-",
        linewidth=4,
        markersize=8,
        color="blue",
        label="Robot"
    )

    # Animated actual end-effector trajectory
    actual_line, = ax.plot(
        [], [],
        color="purple",
        linewidth=2,
        label="Actual trajectory"
    )

    # Display the current simulation time
    time_text = ax.text(
        0.03, 0.95, "",
        transform=ax.transAxes
    )

    # Display the instantaneous obstacle clearance
    clearance_text = ax.text(
        0.03, 0.90, "",
        transform=ax.transAxes
    )

    # Display collision status
    status_text = ax.text(
        0.03, 0.85, "",
        transform=ax.transAxes,
        fontweight="bold"
    )

    ax.legend(
        loc="lower right",
        fontsize=8
    )

    return (
        robot_line,
        actual_line,
        time_text,
        clearance_text,
        status_text
    )

# --------------------------------------------------
# 3. Function to update the robot animation
# --------------------------------------------------

def update_animation(index, data, clearance, artists):

    # Extract the animated plot elements
    (
        robot_line,
        actual_line,
        time_text,
        clearance_text,
        status_text
    ) = artists

    # Extract robot configuration at the current time
    robot = data.robot_history[index]

    # Update base, elbow, and end-effector positions
    robot_line.set_data(
        robot[:, 0],
        robot[:, 1]
    )

    # Display the end-effector trajectory traveled
    # from the beginning to the current time.
    actual_line.set_data(
        data.actual_path[:index + 1, 0],
        data.actual_path[:index + 1, 1]
    )

    # Update simulation time
    time_text.set_text(
        f"Time: {data.time[index]:.2f} s"
    )

    # Obtain current minimum robot clearance
    current_clearance = clearance[index]

    clearance_text.set_text(
        f"Clearance: {current_clearance:.3f} m"
    )

    # Change the robot color depending on whether
    # a collision is detected.
    if current_clearance <= 0:

        robot_line.set_color("red")
        status_text.set_text("Status: COLLISION")
        status_text.set_color("red")

    else:

        robot_line.set_color("blue")
        status_text.set_text("Status: SAFE")
        status_text.set_color("green")

    return artists

# --------------------------------------------------
# 4. Function to generate an individual video
# --------------------------------------------------

def create_video(data, clearance, title, filename):

    fig, ax = plt.subplots(figsize=(8, 6))

    # Prepare the animation environment
    artists = setup_animation(ax, data, title)

    # Update the animation for every selected time step
    def animate(index):

        return update_animation(
            index, data, clearance, artists
        )

    animation = FuncAnimation(
        fig,
        animate,
        frames=frames,
        interval=1000 / fps,
        blit=False
    )

    # Export the animation as an MP4 file
    writer = FFMpegWriter(
        fps=fps,
        bitrate=2000
    )

    animation.save(
        filename,
        writer=writer,
        dpi=120
    )

    plt.close(fig)

    print(f"Video saved: {filename}")

# --------------------------------------------------
# 5. Generate the basic controller video
# --------------------------------------------------

create_video(
    basic,
    collision.minimum_clearance,
    "Basic Controller - Obstacle Collision",
    "basic_controller.mp4"
)

# --------------------------------------------------
# 6. Generate the improved controller video
# --------------------------------------------------

create_video(
    improved,
    improved.minimum_clearance,
    "Improved Controller - Obstacle Avoidance",
    "avoidance_controller.mp4"
)

# --------------------------------------------------
# 7. Create side-by-side controller comparison
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 2, figsize=(14, 6)
)

# Prepare both animation environments
basic_artists = setup_animation(
    axes[0],
    basic,
    "Basic Controller"
)

improved_artists = setup_animation(
    axes[1],
    improved,
    "Obstacle Avoidance Controller"
)

# Update both robots simultaneously
def animate_comparison(index):

    update_animation(
        index,
        basic,
        collision.minimum_clearance,
        basic_artists
    )

    update_animation(
        index,
        improved,
        improved.minimum_clearance,
        improved_artists
    )

    return basic_artists + improved_artists

fig.suptitle(
    "Trajectory Tracking and Obstacle Avoidance",
    fontsize=16
)

fig.tight_layout(rect=[0, 0, 1, 0.95])

comparison_animation = FuncAnimation(
    fig,
    animate_comparison,
    frames=frames,
    interval=1000 / fps,
    blit=False
)

# Export the side-by-side comparison video
writer = FFMpegWriter(
    fps=fps,
    bitrate=3000
)

comparison_animation.save(
    "controller_comparison.mp4",
    writer=writer,
    dpi=120
)

plt.close(fig)

print("Video saved: controller_comparison.mp4")
print("\nAll animations generated successfully.")
