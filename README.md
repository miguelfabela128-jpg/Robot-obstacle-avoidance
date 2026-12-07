# Trajectory Tracking and Obstacle Avoidance of a Two-Link Robotic Manipulator

## 1. Introduction

This project demonstrates trajectory tracking and obstacle
avoidance using a two-degree-of-freedom planar robotic
manipulator. Two controllers were developed and compared
under identical simulation conditions.

The basic controller follows a predefined straight-line
trajectory without considering obstacles. The improved
controller modifies the reference trajectory to avoid a
stationary circular obstacle while reaching the same
destination.

Both controllers were implemented using NumPy and basic
linear algebra.

## 2. Project Objectives

- Develop the forward kinematics and Jacobian matrix.
- Implement a basic trajectory tracking controller.
- Demonstrate the limitations of the basic controller.
- Develop an obstacle avoidance strategy.
- Compare tracking accuracy, obstacle clearance, and joint motion.
- Visualize both controllers through graphs and animations.

## 3. Robot and Simulation Parameters

| Parameter | Value |
|---|---|
| Degrees of freedom | 2 |
| Link 1 length | 1.0 m |
| Link 2 length | 1.0 m |
| Initial joint angles | 30°, 60° |
| Starting point A | (0.866, 1.5) m |
| Destination point B | (-0.866, 1.5) m |
| Obstacle center | (0, 1.5) m |
| Obstacle radius | 0.15 m |
| Proportional gain | 5 |
| Simulation time | 10 s |
| Time step | 0.01 s |

![Robot initial position](robot_initial_position.png)

## 4. Mathematical Model

The forward kinematics equations determine the position
of the end-effector from the joint angles.

$$
x=L_1\cos(\theta_1)+L_2\cos(\theta_1+\theta_2)
$$

$$
y=L_1\sin(\theta_1)+L_2\sin(\theta_1+\theta_2)
$$

The Jacobian matrix relates joint angular velocities
to Cartesian end-effector velocities.

$$
\dot{x}=J(q)\dot{q}
$$

The joint angles are updated using Euler integration.

$$
q_{k+1}=q_k+\dot{q}_k\Delta t
$$

## 5. Basic Controller

The basic controller calculates joint velocities using
the Jacobian pseudoinverse and proportional feedback.

$$
\dot{q}=J^\dagger[\dot{x}_d+K_p(x_d-x)]
$$

Although this controller provides accurate trajectory
tracking, it does not consider obstacles. Therefore,
the robot collides with an obstacle located along
the desired trajectory.

![Basic controller collision](basic_obstacle_collision.png)

## 6. Obstacle Avoidance Controller

The improved controller modifies the desired reference
trajectory using a smooth cosine function.

$$
h(x_d)=\frac{H}{2}
\left[1+\cos\left(\frac{\pi(x_d-x_o)}{w}\right)\right]
$$

The modified vertical reference is:

$$
y_s=y_d-h(x_d)
$$

The modification is applied only inside the avoidance
region. The original trajectory is preserved elsewhere.

The improved controller uses:

$$
\dot{q}=J^\dagger[\dot{x}_s+K_p(x_s-x)]
$$

The robot temporarily deviates from the original
trajectory, passes below the obstacle, and returns
to the original reference.

![Obstacle avoidance](avoidance_trajectory.png)

