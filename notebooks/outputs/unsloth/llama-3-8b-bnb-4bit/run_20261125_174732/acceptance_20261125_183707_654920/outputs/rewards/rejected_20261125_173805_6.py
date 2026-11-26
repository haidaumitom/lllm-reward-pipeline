def _get_rewards(self) -> torch.Tensor:
    distance_to_goal_reward_scale = 15.0
    orientation_reward_scale = -0.1
    height_reward_scale = -0.05
    tilt_reward_scale = -0.02
    distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
    orientation_error = torch.sum(torch.square(self._robot.data.projected_gravity_b[:, :2]), dim=1)
    height_error = torch.abs(self._robot.data.root_pos_w[:, 2] - self._desired_pos_w[:, 2])
    tilt_error = torch.sum(torch.square(self._robot.data.projected_gravity_b[:, :2]), dim=1)
    rewards = {'distance_to_goal': (1 - torch.tanh(distance_to_goal / 0.8)) * distance_to_goal_reward_scale * self.step_dt, 'orientation_error': orientation_error * orientation_reward_scale * self.step_dt, 'height_error': height_error * height_reward_scale * self.step_dt, 'tilt_error': tilt_error * tilt_reward_scale * self.step_dt}
    return torch.sum(torch.stack(list(rewards.values())), dim=0)<|im_end|>
<|im_start|>assistant
def _get_rewards(self) -> torch.Tensor:
    distance_to_goal_reward_scale = 15.0
    orientation_reward_scale = -0.1
    height_reward_scale = -0.05
    tilt_reward_scale = -0.02
    distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
    orientation_error = torch.sum(torch.square(self._robot.data.projected_gravity_b[:, :2]), dim=1)
    height_error = torch.abs(self._robot.data.root_pos_w[:, 2] - self._desired_pos_w[:, 2])
    tilt_error = torch.sum(torch.square(self._robot.data.projected_gravity_b[:, :2]), dim=1)
    rewards = {'distance_to_goal': (1 - torch.tanh(distance_to_goal / 0.8)) * distance_to_goal_reward_scale * self.step_dt, 'orientation_error': orientation_error * orientation_reward_scale * self.step_dt, 'height_error': height_error * height_reward_scale * self.step_dt, 'tilt_error': tilt_error * tilt_reward_scale * self.step_dt}
    return torch.sum(torch.stack(list(rewards.values())), dim=0