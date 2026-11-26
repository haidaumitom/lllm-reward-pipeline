def _get_rewards(self) -> torch.Tensor:
    distance_to_goal_reward_scale = 15.0
    height_reward_scale = -0.1
    tilt_reward_scale = -0.05
    linear_velocity_reward_scale = -0.05

    distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
    height = self._robot.data.root_pos_w[:, 2] - self._desired_pos_w[:, 2]
    tilt = torch.sum(torch.square(self._robot.data.projected_gravity_b[:, :2]), dim=1)
    linear_velocity = torch.linalg.norm(self._robot.data.root_lin_vel_b, dim=1)

    distance_to_goal_mapped = 1 - torch.tanh(distance_to_goal / 0.8)
    height_mapped = torch.tanh(height / 0.6)
    tilt_mapped = torch.tanh(tilt / 0.1)
    linear_velocity_mapped = torch.tanh(linear_velocity / 0.8)

    rewards = {'distance_to_goal': distance_to_goal_reward_scale * distance_to_goal_mapped * self.step_dt, 'height': height_reward_scale * height_mapped * self.step_dt, 'tilt': tilt_reward_scale * tilt_mapped * self.step_dt, 'linear_velocity': linear_velocity_reward_scale * linear_velocity_mapped * self.step_dt}

    return torch.sum(torch.stack(list(rewards.values())), dim=0)