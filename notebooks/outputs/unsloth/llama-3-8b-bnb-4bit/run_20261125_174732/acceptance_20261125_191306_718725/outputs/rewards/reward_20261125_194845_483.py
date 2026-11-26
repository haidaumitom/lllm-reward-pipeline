def _get_rewards(self) -> torch.Tensor:
    distance_to_goal_reward_scale = 15.0
    height_reward_scale = -0.1
    distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
    height_error = torch.abs(self._robot.data.root_pos_w[:, 2] - self._desired_pos_w[:, 2])
    distance_to_goal_mapped = 1 - torch.tanh(distance_to_goal / 0.8)
    height_error_mapped = 1 - torch.tanh(height_error / 0.1)
    rewards = {'distance_to_goal': distance_to_goal_mapped * distance_to_goal_reward_scale * self.step_dt, 'height_error': height_error_mapped * height_reward_scale * self.step_dt}
    return torch.sum(torch.stack(list(rewards.values())), dim=0)