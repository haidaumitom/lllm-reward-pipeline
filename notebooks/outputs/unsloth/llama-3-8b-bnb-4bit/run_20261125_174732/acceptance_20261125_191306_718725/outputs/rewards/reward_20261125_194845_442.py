def _get_rewards(self) -> torch.Tensor:
    distance_to_goal_reward_scale = 15.0
    orientation_reward_scale = -0.05
    height_reward_scale = -0.1
    distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
    orientation = torch.sum(torch.square(self._robot.data.root_ang_vel_b), dim=1)
    height = self._robot.data.root_pos_w[:, 2] - self._desired_pos_w[:, 2]
    distance_to_goal_mapped = 1 - torch.tanh(distance_to_goal / 0.8)
    orientation_reward = orientation * orientation_reward_scale * self.step_dt
    height_reward = height * height_reward_scale * self.step_dt
    rewards = {'distance_to_goal': distance_to_goal_mapped * distance_to_goal_reward_scale * self.step_dt, 'orientation': orientation_reward, 'height': height_reward}
    return torch.sum(torch.stack(list(rewards.values())), dim=0)