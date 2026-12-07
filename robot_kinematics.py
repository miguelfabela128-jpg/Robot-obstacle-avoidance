# Phase 2: T-Link Robot Kinematics
# Purpose: Calculate and visualize the position of a
# two-degree-of-freedom planar robotic manipulator.

import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Robot parameters
# --------------------------------------------------

# Link lengths in meters
L1 = 1.0
L2 = 1.0

# --------------------------------------------------
# 2. Forward kinematics
# --------------------------------------------------

def forward_kinematics(q):
    """
    Calculate the base, elbow, and end-effector positions
    using the two joint angles in radians.
    """

    theta1, theta2 = q

    # Fixed base position
    base = np.array([0.0, 0.0])

    # Position of the first joint endpoint (elbow)
    elbow = np.array([
        L1 * np.cos(theta1),
        L1 * np.sin(theta1)
    ])

    # Position of the end-effector
    end = elbow + np.array([
        L2 * np.cos(theta1 + theta2),
        L2 * np.sin(theta1 + theta2)
    ])

    return base, elbow, end

# --------------------------------------------------
# 3. Jacobian matrix
# --------------------------------------------------

def jacobian(q):
    """
    Calculate the Jacobian analytically by differentiating
    the forward kinematics equations.
    """

    theta1, theta2 = q

    J = np.array([
        [
            -L1 * np.sin(theta1)
            - L2 * np.sin(theta1 + theta2),

            -L2 * np.sin(theta1 + theta2)
        ],
        [
            L1 * np.cos(theta1)
            + L2 * np.cos(theta1 + theta2),

            L2 * np.cos(theta1 + theta2)
        ]
    ])

    return J

# --------------------------------------------------
# 4. Test and visualize the robot
# --------------------------------------------------

if __name__ == "__main__":

    # Initial joint angles converted from degrees to radians
    q = np.radians([30, 60])

    # Calculate the robot joint positions
    base, elbow, end = forward_kinematics(q)

    # Calculate the Jacobian
    J = jacobian(q)

    # Display numerical results
    print("End-effector position:")
    print(end)

    print("\nJacobian matrix:")
    print(J)

    # Collect the coordinates of the robot links
    x = [base[0], elbow[0], end[0]]
    y = [base[1], elbow[1], end[1]]

    # Create the robot visualization
    plt.figure(figsize=(7, 7))

    plt.plot(x, y, 'o-b', linewidth=4,
             markersize=10, label="Robot arm")

    plt.plot(end[0], end[1], 'ro',
             markersize=10, label="End-effector")

    plt.title("Two-Link Robot Manipulator")
    plt.xlabel("X Position (m)")
    plt.ylabel("Y Position (m)")
    plt.xlim(-2.2, 2.2)
    plt.ylim(-2.2, 2.2)
    plt.axis("equal")
    plt.grid(True)
    plt.legend()

    # Save the visualization as an image
    plt.savefig("robot_initial_position.png", dpi=200)

    # Display the visualization if supported
    plt.show()
