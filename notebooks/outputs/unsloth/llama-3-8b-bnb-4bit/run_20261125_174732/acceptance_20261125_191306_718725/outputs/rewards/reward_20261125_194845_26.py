def _get_rewards(self) -> torch.Tensor:
    ang_vel_reward_scale = -0.01
    distance_to_goal_reward_scale = 15.0
    height_reward_scale = -0.1
    tilt_reward_scale = -0.05
    distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
    height = self._robot.data.root_pos_w[:, 2]
    tilt = torch.sum(torch.square(self._robot.data.root_ang_vel_b), dim=1)
    distance_to_goal_mapped = 1 - torch.tanh(distance_to_goal / 0.8)
    height_mapped = 1 - torch.tanh(height / 0.8)
    tilt_mapped = 1 - torch.tanh(tilt / 0.1)
    rewards = {'ang_vel': ang_vel_reward_scale * tilt_mapped * tilt * self.step_dt, 'distance_to_goal': distance_to_goal_reward_scale * distance_to_goal_mapped * (1 - torch.tanh(distance_to_goal / 0.8)) * self.step_dt, 'height': height_reward_scale * height_mapped * height * self.step_dt}
    return torch.sum(torch.stack(list(rewards.values())), dim=0)