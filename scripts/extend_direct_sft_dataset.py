"""Author the within-task Direct SFT recipes from Isaac Lab state contracts."""

import argparse
import ast
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent, indent

from scripts.build_direct_sft_dataset import AGENT_KEYS, DATA_DIR, ROOT, attribute_path


@dataclass(frozen=True)
class State:
    description: str
    value: object
    shared: bool = False


@dataclass(frozen=True)
class Comparison:
    name: str
    other: dict
    preferred: dict | None = None
    exact: float | None = None


@dataclass(frozen=True)
class Component:
    name: str
    expression: str
    requirement: str
    comparisons: tuple[Comparison, ...]
    setup: str = ""


@dataclass(frozen=True)
class Profile:
    name: str
    task_ids: tuple[str, ...]
    goal: str
    state: dict[str, State]
    base: Component
    options: tuple[Component, ...]
    setup: str = ""
    helpers: str = ""
    finish: str = ""
    finishing_requirement: str = ""
    finishing_check: Comparison | None = None
    mandatory: tuple[Component, ...] = ()
    integration_note: str = ""


# Both validation and test introduce new combinations of requirements for familiar tasks.
COMBINATIONS = {
    "train": ((), (0,), (1,), (2,), (3,), (0, 1)),
    "validation": ((0, 2), (1, 3)),
    "test": ((0, 3), (1, 2, 3)),
}
ZERO3 = [0.0, 0.0, 0.0]
IDENTITY = [1.0, 0.0, 0.0, 0.0]
TILT_X = [0.7071068, 0.7071068, 0.0, 0.0]
FALL_FINISH = "score = torch.where(self.reset_terminated, torch.full_like(score, -2.0), score)"
FALL_REQUIREMENT = "Use exactly -2.0 whenever the termination flag marks a fall."


def component(name, expression, requirement, *comparisons, setup=""):
    return Component(name, expression, requirement, comparisons, setup)


def failed_states(path, first, second):
    return Comparison(
        "Different fallen states receive the same fixed penalty",
        {"reset_terminated": True, path: second},
        {"reset_terminated": True, path: first},
        exact=-2.0,
    )


def cartpole(task_ids):
    state = {
        "joint_pos": State("Joint positions, shape (N, J). The cart uses meters and the pole radians.", [0.0, 0.0]),
        "joint_vel": State("Joint velocities, shape (N, J), in m/s or rad/s.", [0.0, 0.0]),
        "_pole_dof_idx": State("One-element list of pole indices. Index the list at [0] to select a single joint.", [1], True),
        "_cart_dof_idx": State("One-element list of cart indices. Index the list at [0] to select a single joint.", [0], True),
        "reset_terminated": State("Boolean fall flag per environment, shape (N,).", False),
    }
    return Profile(
        "cartpole", task_ids, "balance the pole on the moving cart", state,
        component("upright", "0.5 * (1.0 + torch.cos(angle))",
                  "Increase the balance reward as the pole approaches upright.",
                  Comparison("Upright beats tilted", {"joint_pos": [0.0, 0.6]})),
        (
            component("cart_speed_cost", "-0.12 * self.joint_vel[:, self._cart_dof_idx[0]].square()",
                      "Penalize rapid cart motion in either direction.",
                      Comparison("Fast cart is penalized", {"joint_vel": [-1.4, 0.0]})),
            component("pole_speed_cost", "-0.08 * self.joint_vel[:, self._pole_dof_idx[0]].square()",
                      "Penalize rapid pole rotation in either direction.",
                      Comparison("Rapid pole rotation is penalized", {"joint_vel": [0.0, 1.8]})),
            component("center_cost", "-0.25 * (self.joint_pos[:, self._cart_dof_idx[0]].abs() - 0.15).clamp_min(0.0).square()",
                      "Penalize cart displacement outside the centered interval of -0.15 m to 0.15 m.",
                      Comparison("Centered cart beats off-center cart", {"joint_pos": [-0.5, 0.0]})),
            component("settled_bonus",
                      "0.35 * ((angle.abs() <= 0.12) & (self.joint_vel[:, self._pole_dof_idx[0]].abs() <= 0.25)).to(angle.dtype)",
                      "Add a 0.35 bonus only when the pole is within 0.12 rad of upright and rotates at no more than 0.25 rad/s.",
                      Comparison("Only a still upright pole receives the bonus", {"joint_vel": [0.0, -0.7]})),
        ),
        setup="angle = self.joint_pos[:, self._pole_dof_idx[0]]",
        finish=FALL_FINISH, finishing_requirement=FALL_REQUIREMENT,
        finishing_check=failed_states("joint_pos", [0.0, 0.0], [0.35, 0.6]),
        integration_note="State and camera variants expose the same joint tensors at reward time.",
    )


def locomotion(task_ids):
    state = {
        "potentials": State("Current target-progress potential, shape (N,). Higher is closer to the target.", 0.4),
        "prev_potentials": State("Previous target-progress potential, shape (N,).", 0.0),
        "heading_proj": State("Body heading projected toward the target, shape (N,).", 1.0),
        "up_proj": State("Body up axis projected onto world up, shape (N,).", 1.0),
        "dof_pos_scaled": State("Joint positions normalized to [-1, 1], shape (N, J).", [0.0, 0.1]),
        "angvel_loc": State("Torso angular velocity in body axes in rad/s, shape (N, 3).", ZERO3),
        "reset_terminated": State("Boolean fall flag per environment, shape (N,).", False),
    }
    return Profile(
        "locomotion", task_ids, "walk toward the target", state,
        component("progress", "1.2 * torch.tanh(self.potentials - self.prev_potentials)",
                  "Reward increases in target potential and penalize moving away with a bounded term.",
                  Comparison("Progress beats retreat", {"potentials": -0.4})),
        (
            component("heading", "0.3 * (self.heading_proj.clamp(-1.0, 1.0) + 1.0) * 0.5",
                      "Give a bonus for facing toward the target.",
                      Comparison("Aligned heading beats facing away", {"heading_proj": -0.3})),
            component("upright", "0.4 * self.up_proj.clamp(0.0, 1.0)",
                      "Give a larger bonus for a more upright torso.",
                      Comparison("Upright torso beats leaning", {"up_proj": 0.55})),
            component("limit_cost", "-0.5 * (self.dof_pos_scaled.abs() - 0.85).clamp_min(0.0).mean(dim=-1)",
                      "Penalize either end of joint travel once absolute normalized joint position exceeds 0.85.",
                      Comparison("Central joints beat end stops", {"dof_pos_scaled": [-0.99, 0.98]})),
            component("turning_cost", "-0.18 * (self.angvel_loc[:, 2].abs() - 0.7).clamp_min(0.0).square()",
                      "Penalize turns faster than 0.7 rad/s in either yaw direction.",
                      Comparison("Gentle heading correction beats spinning", {"angvel_loc": [0.0, 0.0, -2.0]},
                                 {"angvel_loc": [0.0, 0.0, 0.4]})),
        ),
        finish=FALL_FINISH, finishing_requirement=FALL_REQUIREMENT,
        finishing_check=failed_states("potentials", 0.5, -0.5),
        integration_note="Ant and Humanoid inherit these scoring-time tensors from LocomotionEnv.",
    )


def anymal(task_ids):
    state = {
        "_commands": State("Commanded body-frame x/y speed and yaw rate, shape (N, 3).", [0.5, 0.0, 0.2]),
        "_robot.data.root_lin_vel_b": State("Body-frame linear velocity in m/s, shape (N, 3).", [0.5, 0.0, 0.0]),
        "_robot.data.root_ang_vel_b": State("Body-frame angular velocity in rad/s, shape (N, 3).", [0.0, 0.0, 0.2]),
        "_robot.data.projected_gravity_b": State("Body-frame unit gravity direction. Upright gives a z component of -1.", [0.0, 0.0, -1.0]),
        "_actions": State("Current joint commands, shape (N, J).", [0.1, 0.1]),
        "_previous_actions": State("Previous joint commands, shape (N, J).", [0.1, 0.1]),
        "step_dt": State("Control step time in seconds, a shared scalar.", 0.02, True),
    }
    return Profile(
        "anymal", task_ids, "track commanded walking velocity", state,
        component("tracking", "torch.exp(-3.0 * planar_error)",
                  "Increase the bounded tracking score as body-frame planar velocity approaches the commanded velocity.",
                  Comparison("Matched planar speed wins", {"_robot.data.root_lin_vel_b": [0.0, 0.35, 0.0]})),
        (
            component("yaw_tracking", "0.5 * torch.exp(-2.0 * (self._robot.data.root_ang_vel_b[:, 2] - self._commands[:, 2]).square())",
                      "Reward matching the commanded yaw rate.",
                      Comparison("Matched yaw rate wins", {"_robot.data.root_ang_vel_b": [0.0, 0.0, -0.8]})),
            component("tilt_cost", "-0.4 * (1.0 + self._robot.data.projected_gravity_b[:, 2]).clamp(0.0, 2.0)",
                      "Reduce reward for leaning or inversion using the signed vertical gravity component.",
                      Comparison("Upright beats leaning", {"_robot.data.projected_gravity_b": [0.8, 0.0, -0.6]})),
            component("command_change_cost", "-0.1 * (self._actions - self._previous_actions).square().mean(dim=-1)",
                      "Penalize sudden changes in joint commands.",
                      Comparison("Smooth commands win", {"_actions": [0.9, -0.8]})),
            component("bounce_cost", "-0.2 * self._robot.data.root_lin_vel_b[:, 2].square()",
                      "Penalize vertical body motion in either direction.",
                      Comparison("Level motion beats bouncing", {"_robot.data.root_lin_vel_b": [0.5, 0.0, -0.7]})),
        ),
        setup="planar_error = (self._robot.data.root_lin_vel_b[:, :2] - self._commands[:, :2]).square().sum(dim=-1)",
        finish="score = self.step_dt * score", finishing_requirement="Scale the complete score by the control step time.",
        integration_note="The environment owns action history and reward-term logging.",
    )


def crazyflie(task_ids):
    state = {
        "_desired_pos_w": State("Goal position in world coordinates, shape (N, 3).", [0.0, 0.0, 1.0]),
        "_robot.data.root_pos_w": State("Drone position in world coordinates, shape (N, 3).", [0.1, 0.0, 1.0]),
        "_robot.data.root_lin_vel_b": State("Body-frame linear velocity in m/s, shape (N, 3).", ZERO3),
        "_robot.data.root_ang_vel_b": State("Body-frame angular velocity in rad/s, shape (N, 3).", ZERO3),
        "_robot.data.projected_gravity_b": State("Body-frame unit gravity direction. Upright gives z = -1.", [0.0, 0.0, -1.0]),
        "step_dt": State("Control step time in seconds, a shared scalar.", 0.02, True),
    }
    return Profile(
        "crazyflie", task_ids, "fly to a 3D point and hold position", state,
        component("tracking", "2.0 * torch.exp(-2.0 * distance.square())",
                  "Use a bounded positive position score that grows as the drone approaches the 3D target.",
                  Comparison("Nearer to target wins", {"_robot.data.root_pos_w": [0.7, 0.0, 1.0]})),
        (
            component("speed_cost", "-0.12 * self._robot.data.root_lin_vel_b.square().sum(dim=-1)",
                      "Penalize large translational speed in all directions.",
                      Comparison("A slower drone wins at the same position", {"_robot.data.root_lin_vel_b": [0.9, 0.0, 0.0]})),
            component("spin_cost", "-0.06 * self._robot.data.root_ang_vel_b.square().sum(dim=-1)",
                      "Penalize body rotation even when position is unchanged.",
                      Comparison("A steady orientation wins", {"_robot.data.root_ang_vel_b": [1.5, 0.0, 0.0]})),
            component("upright", "0.25 * (-self._robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)",
                      "Reward an upright attitude using the signed vertical gravity component.",
                      Comparison("Upright beats inverted", {"_robot.data.projected_gravity_b": [0.0, 0.0, 1.0]})),
            component("altitude_cost", "-0.6 * (self._robot.data.root_pos_w[:, 2] - self._desired_pos_w[:, 2]).square()",
                      "Penalize height error separately from distance, with equal costs for overshooting and undershooting.",
                      Comparison("Horizontal displacement beats the same altitude error",
                                 {"_robot.data.root_pos_w": [0.0, 0.0, 1.2]}, {"_robot.data.root_pos_w": [0.2, 0.0, 1.0]})),
        ),
        setup="distance = torch.linalg.vector_norm(self._robot.data.root_pos_w - self._desired_pos_w, dim=-1)",
        finish="score = self.step_dt * score", finishing_requirement="Scale the complete score by the control step time.",
        integration_note="The native scorer also accumulates component totals for logging.",
    )


def drawer(task_ids):
    grasp_gap = "grasp_gap = torch.linalg.vector_norm(self.robot_grasp_pos - self.drawer_grasp_pos, dim=-1)"
    state = {
        "robot_grasp_pos": State("Gripper grasp point in world coordinates, shape (N, 3).", [0.01, 0.0, 0.0]),
        "drawer_grasp_pos": State("Drawer handle grasp point in the same frame, shape (N, 3).", ZERO3),
        "_cabinet.data.joint_pos": State("Cabinet joint positions, shape (N, J). The drawer position is in meters.", [0.35]),
        "_cabinet.data.joint_vel": State("Cabinet joint velocities, shape (N, J). Drawer velocity is in m/s.", [0.0]),
        "drawer_joint_idx": State("Integer index of the top drawer joint.", 0, True),
        "actions": State("Robot joint commands, shape (N, action_dim).", [0.1] * 9),
    }
    return Profile(
        "drawer", task_ids, "open the Franka cabinet drawer", state,
        component("extension", "2.0 * opening.clamp(0.0, 0.39)",
                  "Increase reward as the drawer opens, with the extension score capped at 0.39 m.",
                  Comparison("More open beats less open", {"_cabinet.data.joint_pos": [0.08]})),
        (
            component("grasp", "0.7 * torch.exp(-12.0 * grasp_gap)",
                      "Give a higher score when the gripper is closer to the handle at the same opening.",
                      Comparison("The closer gripper wins", {"robot_grasp_pos": [0.12, 0.0, 0.0]}), setup=grasp_gap),
            component("pull_speed_cost", "-0.8 * (self._cabinet.data.joint_vel[:, self.drawer_joint_idx].abs() - 0.25).clamp_min(0.0).square()",
                      "Penalize drawer speed above 0.25 m/s in either direction.",
                      Comparison("Slow pull beats fast pull", {"_cabinet.data.joint_vel": [-0.8]},
                                 {"_cabinet.data.joint_vel": [0.15]})),
            component("effort_cost", "-0.18 * self.actions.square().mean(dim=-1)",
                      "Penalize large joint commands in otherwise identical states.",
                      Comparison("Lower actuation wins", {"actions": [0.9] * 9})),
            component("completion", "0.6 * ((opening >= 0.32) & (grasp_gap <= 0.06)).to(opening.dtype)",
                      "Give a 0.6 completion bonus only if the drawer is open at least 0.32 m and the gripper is within 0.06 m of the handle.",
                      Comparison("A wide opening is credited when holding the handle", {"robot_grasp_pos": [0.1, 0.0, 0.0]}),
                      setup=grasp_gap),
        ),
        # The grasp distance is only computed for designs that request it.
        setup="opening = self._cabinet.data.joint_pos[:, self.drawer_joint_idx]",
        integration_note="Preserve the native refresh of grasp transforms before running this pure scorer.",
    )


def inhand(task_ids):
    hand_gap = "hand_gap = torch.linalg.vector_norm(self.object_pos - self.in_hand_pos, dim=-1)"
    state = {
        "object_rot": State("Cube orientation as scalar-first unit quaternions, shape (N, 4).", IDENTITY),
        "goal_rot": State("Target orientation in the same quaternion convention, shape (N, 4).", IDENTITY),
        "object_pos": State("Cube position in environment coordinates, shape (N, 3).", [0.015, 0.0, 0.0]),
        "in_hand_pos": State("In-hand reference position in the same frame, shape (N, 3).", ZERO3),
        "object_angvel": State("Cube angular velocity in world axes, shape (N, 3).", ZERO3),
        "actions": State("Normalized joint commands, shape (N, action_dim).", [0.1, 0.1]),
    }
    return Profile(
        "inhand", task_ids, "rotate the grasped cube to its target orientation", state,
        component("alignment", "1.5 * rotation_match.square()",
                  "Reward greater orientation agreement using the absolute quaternion dot product. Opposite signs of the same quaternion represent the same orientation.",
                  Comparison("Target orientation beats a quarter turn", {"object_rot": TILT_X})),
        (
            component("retention", "0.7 * torch.exp(-12.0 * hand_gap)",
                      "Reward keeping the cube near the in-hand reference point.",
                      Comparison("Cube near the hand wins", {"object_pos": [0.12, 0.0, 0.0]}), setup=hand_gap),
            component("settling_cost", "-0.07 * self.object_angvel.square().sum(dim=-1)",
                      "Penalize cube angular velocity at the same orientation.",
                      Comparison("A settled cube wins", {"object_angvel": [0.0, 0.0, 2.0]})),
            component("effort_cost", "-0.14 * self.actions.square().mean(dim=-1)",
                      "Penalize larger joint commands.",
                      Comparison("Smaller commands win", {"actions": [0.9, -0.8]})),
            component("completion", "0.5 * ((rotation_match >= 0.99) & (hand_gap <= 0.08)).to(rotation_match.dtype)",
                      "Add a 0.5 bonus only when quaternion agreement is at least 0.99 and the cube is within 0.08 m of the hand reference.",
                      Comparison("Aligned cube must remain in hand for the bonus", {"object_pos": [0.09, 0.0, 0.0]}),
                      setup=hand_gap),
        ),
        setup="rotation_match = (self.object_rot * self.goal_rot).sum(dim=-1).abs().clamp(max=1.0)",
        integration_note="Preserve native goal-reset flags, success counters, and logging when using this score in Isaac Lab.",
    )


def handover(task_ids):
    state = {
        "object_pos": State("Object position relative to the environment origin, shape (N, 3).", [0.02, 0.0, 0.0]),
        "goal_pos": State("Handover target in the same frame, shape (N, 3).", ZERO3),
        "object_linvel": State("Object linear velocity in world axes, shape (N, 3).", ZERO3),
        "object_angvel": State("Object angular velocity in world axes, shape (N, 3).", ZERO3),
        "actions": State(
            "Dictionary of batched command tensors keyed by right_hand and left_hand.",
            {"right_hand": [0.1, 0.1], "left_hand": [0.1, 0.1]},
        ),
    }
    return Profile(
        "handover", task_ids, "pass the object toward the handover target", state,
        component("placement", "1.5 / (1.0 + 25.0 * distance.square())",
                  "Give both hands a higher score as the object approaches the target.",
                  Comparison("The nearer object wins", {"object_pos": [0.18, 0.0, 0.0]})),
        (
            component("speed_cost", "-0.2 * self.object_linvel.square().sum(dim=-1)",
                      "Penalize fast motion of the object in the shared score.",
                      Comparison("A gently moving object wins", {"object_linvel": [0.8, 0.0, 0.0]})),
            component("spin_cost", "-0.07 * self.object_angvel.square().sum(dim=-1)",
                      "Penalize fast spinning of the object.",
                      Comparison("A still object beats a spinning object", {"object_angvel": [0.0, 0.0, 2.0]})),
            component("effort_cost", "-0.08 * (self.actions['right_hand'].square().mean(dim=-1) + self.actions['left_hand'].square().mean(dim=-1))",
                      "Apply a shared cost for large commands from either hand.",
                      Comparison("Right-hand effort lowers the shared score",
                                 {"actions": {"right_hand": [0.9, 0.8], "left_hand": [0.1, 0.1]}}),
                      Comparison("Left-hand effort lowers the shared score",
                                 {"actions": {"right_hand": [0.1, 0.1], "left_hand": [0.9, 0.8]}})),
            component("arrival", "0.45 * (distance <= 0.06).to(distance.dtype)",
                      "Add a shared 0.45 arrival bonus inside a 0.06 m radius.",
                      Comparison("Inside the arrival radius wins", {"object_pos": [0.07, 0.0, 0.0]})),
        ),
        setup="distance = torch.linalg.vector_norm(self.object_pos - self.goal_pos, dim=-1)",
        finishing_requirement="Give both agents the same team reward for this design.",
        integration_note="The environment computes target metrics separately from this per-agent score.",
    )


def double_pendulum(task_ids):
    state = {
        "joint_pos": State("Cart, lower pole, and upper joint positions, shape (N, J). Upper-joint angle is relative to the pole.", ZERO3),
        "joint_vel": State("Corresponding joint velocities, shape (N, J).", ZERO3),
        "_cart_dof_idx": State("One-element list giving the cart joint index.", [0], True),
        "_pole_dof_idx": State("One-element list giving the lower pole joint index.", [1], True),
        "_pendulum_dof_idx": State("One-element list giving the upper pendulum joint index.", [2], True),
        "terminated_dict": State("Boolean termination flags keyed by cart and pendulum, each of shape (N,).", {"cart": False, "pendulum": False}),
        "actions": State("Actuator commands keyed by cart and pendulum, each of shape (N, action_dim).", {"cart": [0.1], "pendulum": [0.1]}),
    }
    return Profile(
        "double_pendulum", task_ids, "balance both links with coordinated cart and pendulum control", state,
        component("balance", "0.5 + 0.25 * (torch.cos(lower) + torch.cos(upper))",
                  "Reward both links for staying upright. Compute the upper link's absolute angle as the lower angle plus its relative joint angle.",
                  Comparison("Lower link should stay upright", {"joint_pos": [0.0, 0.65, -0.65]}),
                  Comparison("Upper link should stay upright", {"joint_pos": [0.0, 0.0, 0.65]})),
        (
            component("center_cost", "-0.25 * (self.joint_pos[:, self._cart_dof_idx[0]].abs() - 0.18).clamp_min(0.0).square()",
                      "Penalize cart displacement only outside the centered interval of -0.18 m to 0.18 m.",
                      Comparison("A centered cart wins", {"joint_pos": [-0.55, 0.0, 0.0]})),
            component("rotation_cost", "-0.05 * (self.joint_vel[:, self._pole_dof_idx[0]].square() + (self.joint_vel[:, self._pole_dof_idx[0]] + self.joint_vel[:, self._pendulum_dof_idx[0]]).square())",
                      "Penalize angular speed of both links, using the sum of rates for the upper link.",
                      Comparison("Slower links win", {"joint_vel": [0.0, -0.8, -0.7]})),
            component("effort_cost", "-0.07 * (self.actions['cart'].square().mean(dim=-1) + self.actions['pendulum'].square().mean(dim=-1))",
                      "Apply a shared cost for larger actuator commands from either agent.",
                      Comparison("Smaller commands win", {"actions": {"cart": [0.8], "pendulum": [0.7]}})),
            component("balance_bonus", "0.35 * ((torch.cos(lower) >= 0.99) & (torch.cos(upper) >= 0.99)).to(lower.dtype)",
                      "Add a 0.35 bonus only when both links have upright alignment of at least 0.99.",
                      Comparison("Both links must be near upright for the bonus", {"joint_pos": [0.0, 0.0, 0.18]})),
        ),
        setup="""lower = self.joint_pos[:, self._pole_dof_idx[0]]
upper = lower + self.joint_pos[:, self._pendulum_dof_idx[0]]""",
        finish="""failed = self.terminated_dict['cart'] & self.terminated_dict['pendulum']
score = torch.where(failed, torch.full_like(score, -2.0), score)""",
        finishing_requirement="Return the same team score for both agents, with exactly -2.0 on shared failure.",
        finishing_check=Comparison(
            "Shared failure scores exactly -2 regardless of pose",
            {"terminated_dict": {"cart": True, "pendulum": True}, "joint_pos": [0.0, 0.6, 0.0]},
            {"terminated_dict": {"cart": True, "pendulum": True}}, exact=-2.0,
        ),
        integration_note="The task supplies joint state and termination flags before its reward hook.",
    )


def automate(task_ids):
    state = {
        "keypoints_fixed": State("Mating-part keypoints, shape (N, K, 3), in meters.", [[-0.015, 0.0, 0.0], [0.015, 0.0, 0.0]]),
        "keypoints_held": State("Corresponding held-part keypoints in the same frame, shape (N, K, 3).", [[-0.014, 0.0, 0.0], [0.016, 0.0, 0.0]]),
        "cfg_task.close_error_thresh": State("Threshold for summed keypoint distance in meters.", 0.012, True),
        "fingertip_midpoint_pos": State("Gripper midpoint position in meters, shape (N, 3).", [0.02, 0.0, 0.0]),
        "gripper_goal_pos": State("Gripper goal in the same frame, shape (N, 3).", ZERO3),
        "ee_linvel_fd": State("Finite-difference gripper velocity in m/s, shape (N, 3).", ZERO3),
    }
    return Profile(
        "automate", task_ids, "align and insert the held part into its mating component", state,
        component("alignment", "1.4 * torch.exp(-22.0 * point_errors.sum(dim=-1))",
                  "Reward reducing the sum of distances between corresponding keypoints. Each environment gets one alignment score.",
                  Comparison("Match corresponding points, even at the same centroid",
                             {"keypoints_held": [[0.0, -0.015, 0.0], [0.0, 0.015, 0.0]]})),
        (
            component("approach", "0.55 * torch.exp(-20.0 * torch.linalg.vector_norm(self.fingertip_midpoint_pos - self.gripper_goal_pos, dim=-1))",
                      "Reward moving the gripper toward its goal at a fixed part pose.",
                      Comparison("Closer gripper wins", {"fingertip_midpoint_pos": [0.14, 0.0, 0.0]})),
            component("approach_speed_cost", "-0.16 * self.ee_linvel_fd.square().sum(dim=-1)",
                      "Penalize high gripper speed at the same part and gripper positions.",
                      Comparison("Slower gripper wins", {"ee_linvel_fd": [0.8, 0.0, 0.0]})),
            component("completion", "0.5 * (point_errors.sum(dim=-1) <= self.cfg_task.close_error_thresh).to(point_errors.dtype)",
                      "Give a 0.5 bonus only when the sum of raw keypoint distances is at or below the configured close threshold.",
                      Comparison("Only close-aligned points receive the bonus", {"keypoints_held": [[-0.008, 0.0, 0.0], [0.022, 0.0, 0.0]]})),
            component("worst_point_cost", "-8.0 * (point_errors.max(dim=-1)[0] - 0.02).clamp_min(0.0)",
                      "Penalize any worst-point error beyond 0.02 m, even when total keypoint error is unchanged.",
                      Comparison("Spread error beats one misaligned keypoint",
                                 {"keypoints_held": [[-0.015, 0.0, 0.0], [0.015, 0.024, 0.0]]},
                                 {"keypoints_held": [[-0.015, 0.012, 0.0], [0.015, 0.012, 0.0]]})),
        ),
        setup="point_errors = torch.linalg.vector_norm(self.keypoints_held - self.keypoints_fixed, dim=-1)",
        integration_note="Retain native state preparation, resets, trajectory history, and curriculum bookkeeping.",
    )


ROTATE = """def rotate_vector(quaternion, local_vector):
    axis = quaternion[:, 1:]
    twice_cross = 2.0 * torch.cross(axis, local_vector, dim=-1)
    return local_vector + quaternion[:, :1] * twice_cross + torch.cross(axis, twice_cross, dim=-1)
"""


def factory(task_id, part, force_limit):
    axis = """local_up = torch.tensor([0.0, 0.0, 1.0], dtype=self.held_pos.dtype, device=self.held_pos.device).expand_as(self.held_pos)
held_axis = rotate_vector(self.held_quat, local_up)
fixed_axis = rotate_vector(self.fixed_quat, local_up)"""
    alignment = "axis_match = (held_axis * fixed_axis).sum(dim=-1).clamp(-1.0, 1.0)"
    goal = {"peg": "insert the peg into the socket", "gear": "mesh the medium gear", "nut": "seat the nut on the bolt"}[part]
    center = [0.0, 0.0, 0.0]
    turned = {"held_quat": TILT_X}
    offset_fields = {}
    if part == "peg":
        geometry = "relative = self.held_pos - self.fixed_pos"
    elif part == "gear":
        offset_fields = {
            "cfg_task.fixed_asset_cfg.medium_gear_base_offset": State("Gear datum offset in local coordinates, in meters.", [0.02025, 0.0, 0.0], True),
        }
        geometry = """offset = self.cfg_task.fixed_asset_cfg.medium_gear_base_offset
local_datum = torch.tensor([offset[0], 0.0, offset[2]], dtype=self.held_pos.dtype, device=self.held_pos.device).expand_as(self.held_pos)
held_datum = self.held_pos + rotate_vector(self.held_quat, local_datum)
fixed_datum = self.fixed_pos + rotate_vector(self.fixed_quat, local_datum)
relative = held_datum - fixed_datum"""
    else:
        offset_fields = {
            "cfg_task.fixed_asset_cfg.base_height": State("Bolt base height in meters.", 0.01, True),
            "cfg_task.fixed_asset_cfg.height": State("Bolt shank height in meters.", 0.035, True),
            "cfg_task.fixed_asset_cfg.thread_pitch": State("Bolt thread pitch in meters.", 0.002, True),
        }
        center = [0.0, 0.0, 0.032]
        turned["held_pos"] = [0.0, 0.01, 0.042]
        geometry = axis + """
b = self.cfg_task.fixed_asset_cfg.base_height
seat_height = b + self.cfg_task.fixed_asset_cfg.height - 1.5 * self.cfg_task.fixed_asset_cfg.thread_pitch
relative = (self.held_pos + b * held_axis) - (self.fixed_pos + seat_height * fixed_axis)"""

    state = {
        "held_pos": State("Held-part position relative to the environment origin in meters, shape (N, 3).", center),
        "fixed_pos": State("Fixed-part position in the same frame, shape (N, 3).", ZERO3),
        "held_quat": State("Held-part scalar-first unit quaternion, shape (N, 4).", IDENTITY),
        "fixed_quat": State("Fixed-part scalar-first unit quaternion, shape (N, 4).", IDENTITY),
        "actions": State("Current actuator commands, shape (N, action_dim).", [0.0] * (7 if force_limit else 6)),
        "prev_actions": State("Commands from the preceding step, shape (N, action_dim).", [0.0] * (7 if force_limit else 6)),
        "fingertip_midpoint_linvel": State("Gripper midpoint linear velocity, shape (N, 3).", ZERO3),
        **offset_fields,
    }
    safety = ()
    if force_limit:
        state["force_sensor_smooth"] = State("Filtered wrist wrench, shape (N, 6). The first three entries are force in newtons.", [3.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        state["contact_penalty_thresholds"] = State("Positive contact-force limit in newtons, shape (N,).", 10.0)
        safety = (component(
            "contact_cost",
            "-0.4 * (torch.linalg.vector_norm(self.force_sensor_smooth[:, :3], dim=-1) / self.contact_penalty_thresholds.clamp_min(1e-6) - 1.0).clamp_min(0.0)",
            "Penalize force in excess of the configured contact limit with all pose inputs held fixed.",
            Comparison("Force above the limit loses", {"force_sensor_smooth": [18.0, 0.0, 0.0, 0.0, 0.0, 0.0]}),
        ),)
    return Profile(
        f"{'forge' if force_limit else 'factory'}_{part}", (task_id,), goal, state,
        component("placement", "1.4 * torch.exp(-(distance / 0.025).square())",
                  "Increase a bounded placement score as the held-part attachment point approaches its target.",
                  Comparison("Aligned attachment points beat lateral offset", {"held_pos": [0.035, center[1], center[2]]})),
        (
            component("axis_score", "0.35 * axis_match",
                      "Reward aligning the positive local Z axes of the two parts in the shared frame.",
                      Comparison("Matched part axes win", turned), setup=axis + "\n" + alignment),
            component("motion_cost", "-0.22 * self.fingertip_midpoint_linvel.square().sum(dim=-1)",
                      "Penalize fast gripper motion at a matched part pose.",
                      Comparison("Slow approach wins", {"fingertip_midpoint_linvel": [0.65, 0.0, 0.0]})),
            component("command_change_cost", "-0.12 * (self.actions - self.prev_actions).square().mean(dim=-1)",
                      "Penalize sudden changes to the actuator commands.",
                      Comparison("Steadier commands win", {"actions": [0.7] * (7 if force_limit else 6)})),
            component("placement_bonus", "0.55 * ((distance <= 0.012) & (axis_match >= 0.96)).to(distance.dtype)",
                      "Give a 0.55 placement bonus only when the attachment points are within 0.012 m and axis agreement is at least 0.96.",
                      Comparison("Both position and orientation are required", turned), setup=axis + "\n" + alignment),
        ),
        setup=geometry + "\ndistance = torch.linalg.vector_norm(relative, dim=-1)",
        helpers=ROTATE,
        mandatory=safety,
        integration_note="Keep the native pose refresh, action history, and success accounting separate from reward scoring. FORGE also maintains force and adaptive-weight state.",
    )


def make_fixture(state, comparison):
    preferred = comparison.preferred or {}
    if (preferred.keys() | comparison.other.keys()) - state.keys():
        raise ValueError(f"Fixture varies undeclared state: {comparison.name}")
    values = {}
    for path, field in state.items():
        left = preferred.get(path, field.value)
        right = comparison.other.get(path, field.value)
        if field.shared:
            if left != right:
                raise ValueError(f"Fixture varies shared field {path}")
            values[path] = left
        elif isinstance(field.value, dict):
            values[path] = {key: {"tensor": [left[key], right[key]]} for key in field.value}
        else:
            values[path] = {"tensor": [left, right]}
    comparison_rule = (
        {"greater": [[0, 1]]} if comparison.exact is None
        else {"expected": [[0, comparison.exact], [1, comparison.exact]]}
    )
    return {"name": comparison.name, "state": values, **comparison_rule}


def make_recipe(profile, split, indices, *, benchmark):
    chosen = tuple(profile.options[index] for index in indices)
    parts = (profile.base, *profile.mandatory, *chosen)
    variant = "_".join(part.name for part in chosen) or "core"
    recipe_id = f"{profile.name}_{variant}"
    # Keep related Factory and FORGE scoring designs in the same split.
    design_id = recipe_id.removeprefix("factory_").removeprefix("forge_")
    if profile.name.startswith(("factory_", "forge_")):
        design_id = f"assembly_{design_id}"

    setup_lines = dict.fromkeys(
        line for snippet in (profile.setup, *(part.setup for part in parts))
        for line in snippet.splitlines() if line.strip()
    )
    parts_code = [f"{part.name} = {part.expression}" for part in parts]
    body = [*setup_lines, *parts_code, "score = " + " + ".join(part.name for part in parts)]
    body.extend(profile.finish.splitlines())
    agents = AGENT_KEYS.get(profile.task_ids[0])
    result = "score"
    annotation = "torch.Tensor"
    if agents:
        result = "{" + ", ".join(f"{agent!r}: score" for agent in agents) + "}"
        annotation = "dict[str, torch.Tensor]"
    body.append(f"return {result}")
    definition = f"def _get_rewards(self) -> {annotation}:\n" + indent("\n".join(body), "    ")
    nodes = list(ast.walk(ast.parse(definition)))
    names = {node.id for node in nodes if isinstance(node, ast.Name)}
    helpers = [
        ast.get_source_segment(profile.helpers, helper)
        for helper in ast.parse(profile.helpers).body if helper.name in names
    ]
    answer = "\n\n\n".join([*helpers, definition])

    paths = {attribute_path(node) for node in nodes if isinstance(node, ast.Attribute)}
    state = {path: field for path, field in profile.state.items() if path in paths}
    comparisons = [comparison for part in parts for comparison in part.comparisons]
    if profile.finishing_check:
        comparisons.append(profile.finishing_check)

    requirements = [part.requirement for part in parts]
    if profile.finishing_requirement:
        requirements.append(profile.finishing_requirement)
    objectives = [f"Write the per-step score for a policy that should {profile.goal}."]
    if split == "train":
        objectives.append(f"The goal is to {profile.goal}. Implement a reward that follows the scoring requirements below.")
    return {
        "id": recipe_id,
        "design_id": design_id,
        "group": profile.name,
        "split": split,
        "benchmark": benchmark,
        "task_id": profile.task_ids[0],
        "aliases": list(profile.task_ids[1:]),
        "state": {f"self.{path}": field.description for path, field in state.items()},
        "objectives": objectives,
        "requirements": requirements,
        "answer": answer,
        "checks": [make_fixture(state, comparison) for comparison in comparisons],
        "shared_agent_reward": bool(agents),
        "integration_note": profile.integration_note,
    }


def constant_recipe(task_ids, split, *, amp):
    value = 1.0 if amp else 0.0
    name = "amp_environment" if amp else "scripted_disassembly"
    group = "humanoid_amp" if amp else "automate_disassembly"
    context = (
        "The AMP trainer computes the style reward using the reference motion."
        if amp else "The disassembly runs scripted actions and records demonstrations."
    )
    descriptions = {
        "train": "Implement the constant environment reward.",
        "validation": "Supply the per-environment score used by this workflow.",
        "test": "Write the environment reward hook for this task configuration.",
    }
    return {
        "id": f"{name}_{split}",
        "design_id": name,
        "group": group,
        "split": split,
        "benchmark": split == "test",
        "task_id": task_ids[0],
        "aliases": list(task_ids[1:]),
        "state": {
            "self.num_envs": "Number of parallel simulator environments, an integer.",
            "self.device": "Device on which to allocate the reward tensor.",
        },
        "objectives": [f"{context} {descriptions[split]}"],
        "requirements": [f"Return exactly {value} for every environment, allocated on self.device."],
        "answer": dedent(f"""\
            def _get_rewards(self) -> torch.Tensor:
                return torch.full((self.num_envs,), {value}, dtype=torch.float32, device=self.device)
        """).strip(),
        "checks": [{
            "name": "Every environment gets the documented constant score",
            "state": {"num_envs": 2, "device": "cpu"},
            "expected": [[0, value], [1, value]],
        }],
        "integration_note": context + " This example checks the environment reward contract.",
    }


def build_recipes():
    with (ROOT / "Direct" / "tasks.csv").open(newline="", encoding="utf-8") as file:
        catalog = [row for row in csv.DictReader(file) if row["source_scope"] == "Isaac Lab commit"]
    families = defaultdict(list)
    for row in catalog:
        families[row["reward_family"]].append(row["task_id"])

    cartpoles = families["Cartpole balance"]
    cartpoles.remove("Isaac-Cartpole-Direct-v0")
    profiles = [
        cartpole(("Isaac-Cartpole-Direct-v0", *cartpoles)),
        locomotion(tuple(families["Shared locomotion"])),
        anymal(tuple(families["ANYmal velocity tracking"])),
        crazyflie(tuple(families["Crazyflie target tracking"])),
        drawer(tuple(families["Franka drawer opening"])),
        inhand(tuple(families["In-hand orientation"])),
        handover(tuple(families["Shadow Hand handover"])),
        double_pendulum(tuple(families["Cart double pendulum balance"])),
        automate(tuple(families["AutoMate assembly"])),
    ]
    for backend in ("Factory", "Forge"):
        for part, task_name in (("peg", "PegInsert"), ("gear", "GearMesh"), ("nut", "NutThread")):
            profiles.append(factory(f"Isaac-{backend}-{task_name}-Direct-v0", part, backend == "Forge"))

    recipes = []
    for split, designs in COMBINATIONS.items():
        for profile in profiles:
            for index, selection in enumerate(designs):
                recipes.append(make_recipe(profile, split, selection, benchmark=split == "test" and index == 0))
        recipes.extend((
            constant_recipe(tuple(families["Humanoid AMP constant environment reward"]), split, amp=True),
            constant_recipe(tuple(families["AutoMate disassembly zero reward"]), split, amp=False),
        ))
    return recipes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "recipes.json")
    args = parser.parse_args()
    recipes = build_recipes()
    package = {"split_strategy": "within_task", "recipes": recipes}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(package, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Authored {len(recipes)} recipe records in {args.output}")


if __name__ == "__main__":
    main()
