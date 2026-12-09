def _get_rewards(self) -> torch.Tensor:
    distance_to_goal_reward_scale = 15.0
    distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
    distance_to_goal_mapped = 1 - torch.tanh(distance_to_goal / 0.8)
    height_reward_scale = -0.05
    height = self._robot.data.root_pos_w[:, 2] - self._desired_pos_w[:, 2]
    distance_to_goal_mapped = torch.sum(distance_to_goal_mapped * height_reward_scale * height * self.step_dt, dim=0)
    return {'distance_to_goal': distance_to_goal_mapped}