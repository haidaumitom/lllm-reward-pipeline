def _get_rewards(self) -> torch.Tensor:
    lin_vel_reward_scale = -0.05
    distance_to_goal_reward_scale = 15.0
    orientation_reward_scale = -0.01
    lin_vel = torch.sum(torch.square(self._robot.data.root_lin_vel_b), dim=1)
    distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
    orientation_error = torch.sum(torch.square(self._robot.data.root_pos_w - self._desired_pos_w), dim=1)
    rewards = {'lin_vel': lin_vel * lin_vel_reward_scale * self.step_dt, 'distance_to_goal': (1 - torch.tanh(distance_to_goal / 0.8)) * distance_to_goal_reward_scale * self.step_dt, 'orientation_error': orientation_error * orientation_reward_scale * self.step_dt}
    return torch.sum(torch.stack(list(rewards.values())), dim=0)