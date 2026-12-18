import logging
import numpy as np
import gymnasium as gym
from numpy.linalg import norm
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.patches import Circle
from matplotlib import patches, animation
from typing import Union, Optional

from crowd_sim.agent import Human, Robot
from crowd_sim.common.types import ActionRot, ActionXY
from crowd_sim.utils.utils import point_to_segment_dist


class CrowdSim(gym.Env):
    metadata = {"render_modes": ["human", "train"]}

    def __init__(self, config: dict, render_mode: str = "human", render_file: Optional[str] = None):
        super().__init__()
        self.config = config.copy()

        """ Simulation configuration """
        sim_config = config["Sim"]
        self.time_limit = sim_config.get("time_limit")
        self.time_step = sim_config.get("time_step")
        self.case_capacity = {
            "train": np.iinfo(np.uint32).max - 2000,
            "val": 1000,
            "test": 1000,
        }
        self.case_size = {
            "train": np.iinfo(np.uint32).max - 2000,
            "val": sim_config.get("val_size"),
            "test": sim_config.get("test_size"),
        }
        self.case_counter = {"train": 0, "test": 0, "val": 0}
        self.randomize_attributes = sim_config.get("randomize_attributes")
        self.max_human_num = sim_config.get("max_human_num")
        self.human_range = np.array(sim_config.get("human_range"))
        self.human_num = int(np.median(self.human_range))
        assert self.max_human_num >= max(self.human_range)
        # indicator for padding in observations
        self.should_pad_obs = len(self.human_range) != 1 or self.max_human_num > max(self.human_range)
        # probability distribution over number of humans
        mean = self.human_num
        std = 1.0
        probs = np.exp((-((self.human_range - mean) ** 2)) / (2 * std**2)) / (std * np.sqrt(2 * np.pi))
        self.probs = probs / np.sum(probs)
        # square and circle area for simulation
        self.square_width = sim_config.get("square_width")
        self.circle_radius = sim_config.get("circle_radius")
        self.fixed_goal = sim_config.get("fixed_goal", False)

        """ Reward configuration """
        reward_config = config["Reward"]
        self.success_reward = reward_config.get("success_reward")
        self.collision_penalty = reward_config.get("collision_penalty")
        self.discomfort_dist = reward_config.get("discomfort_dist")
        self.discomfort_penalty_factor = reward_config.get("discomfort_penalty_factor")
        self.time_penalty = reward_config.get("time_penalty")

        """ Human and robot initialization """
        self.robot = Robot(config["Robot"])
        self.robot_order = self.robot.order
        self.humans = None
        self.global_time = None

        self.human_state_dims = len(self.robot.get_observable_state())
        self.robot_state_dims = len(self.robot.get_full_state())

        """ Internal initialization """
        self.render_info = None
        self.prev_humans = None
        self.render_sensor_mask = None
        self.last_goal = None
        self.states = None
        self.sensor_mask = None
        self.action_space = self._make_action_space()
        self.observation_space = self._make_observation_space()
        # logging info for initial configuration
        self.info = {
            "timeout": 0,
            "collision": 0,
            "reachgoal": 0,
            "danger": 0,
            "timestep": 0,
            "dmin": self.discomfort_dist,
        }
        # mapping from rule to generator functions
        self.rules = ["square_crossing", "circle_crossing", "mixed"]

        # domain randomization
        # 1. human (px, py, vx, vy)
        self.human_noise_scales = np.array([0.1, 0.1, 0.2, 0.2])
        # 2. robot (px, py, vx, vy, theta)
        self.robot_noise_scales = np.array([0.05, 0.05, 0.1, 0.1, 0.02])

        # rendering info
        self.scan_range = self.robot.sensor.scan_range
        self.scan_fov = self.robot.sensor.fov
        self.render_mode = render_mode
        self.render_file = render_file

    def _make_action_space(self) -> Union[gym.spaces.Box, gym.spaces.Discrete]:
        assert self.robot is not None, "Robot need to be set before building action space!"
        if self.robot.kinematics == "holonomic":
            vx_max, vy_max = self.robot.vx_max, self.robot.vy_max
            return gym.spaces.Box(
                low=np.array([-vx_max, -vy_max]).astype(np.float32), high=np.array([vx_max, vy_max]).astype(np.float32)
            )
        elif self.robot.kinematics == "nonholonomic":
            if 1 == self.robot_order:
                v_max, w_max = self.robot.v_max, self.robot.w_max
                return gym.spaces.Box(
                    low=np.array([-v_max, -w_max]).astype(np.float32), high=np.array([v_max, w_max]).astype(np.float32)
                )
            else:
                a_max, alpha_max = self.robot.a_max, self.robot.alpha_max
                return gym.spaces.Box(
                    low=np.array([-a_max, -alpha_max]).astype(np.float32),
                    high=np.array([a_max, alpha_max]).astype(np.float32),
                )

    def _make_observation_space(self) -> gym.spaces.Box:
        """Specify the bound for observation spaces, using max human number
        To simplify syntax or to generalize, use `np.inf` as general bound
        """
        length = self.robot_state_dims + self.max_human_num * self.human_state_dims
        return gym.spaces.Box(low=-np.inf, high=np.inf, shape=(length,), dtype=np.float32)

    def _get_obs_and_mask(self, include_robot=True, add_noise: bool = False, pad_value: float = -1e2):
        """
        :param pad_value: pad entries where no humans exist, should be zero for transformers,
            and a large positive / negative value for ilqr (so humans are outside the safety buffer)
        :return: [robot_state (if `include_robot`), human_states], along with sensor mask indicating valid humans
        """
        obs = np.zeros(self.observation_space.shape[0] - self.robot_state_dims)
        obs_human = np.concatenate([human.get_observable_state().to_numpy() for human in self.humans]).reshape(
            (-1, self.human_state_dims)
        )
        # masking based on sensing range, shape (#humans, )
        sensor_mask = self.robot.sensor.scan(
            self_pos=self.robot.get_position(), self_theta=self.robot.get_theta(), human_pos=obs_human[:, :2]
        )

        should_pad_obs = self.should_pad_obs or (~sensor_mask).any()
        visible_humans = obs_human[sensor_mask]

        # apply domain randomization
        if add_noise:
            num_visible = len(visible_humans)
            if num_visible > 0:
                visible_humans[:, :4] += np.random.standard_normal((num_visible, 4)) * self.human_noise_scales

        obs_human_flat = visible_humans.flatten()
        valid_idx = len(obs_human_flat)
        obs[:valid_idx] = obs_human_flat

        if should_pad_obs:
            # only pad px, py, set v to be 0
            pad_indices = np.arange(valid_idx, len(obs) - self.human_state_dims + 1, self.human_state_dims)
            obs[pad_indices] = pad_value
            obs[pad_indices + 1] = pad_value

        if include_robot:
            self_state = self.robot.get_full_state().to_numpy()
            if add_noise:
                self_state[[0, 1, 3, 4, 2]] += np.random.standard_normal(5) * self.robot_noise_scales

            return np.concatenate((self_state, obs)).astype(np.float32), sensor_mask
        else:  # pure observation of humans for iLQR
            return obs, sensor_mask

    def _generate_circle_crossing_human(self):
        human = Human(self.config["Human"])
        if self.randomize_attributes:
            human.sample_random_attributes()
        while True:
            angle = np.random.random() * np.pi * 2
            # add some noise to simulate all the possible cases robot could meet with human
            px_noise = (np.random.random() - 0.5) * human.v_pref
            py_noise = (np.random.random() - 0.5) * human.v_pref
            px = self.circle_radius * np.cos(angle) + px_noise
            py = self.circle_radius * np.sin(angle) + py_noise
            collide = False
            for agent in [self.robot] + self.humans:
                min_dist = human.radius + agent.radius + self.discomfort_dist
                if norm((px - agent.px, py - agent.py)) < min_dist or norm((px - agent.gx, py - agent.gy)) < min_dist:
                    collide = True
                    break
            if not collide:
                break
        human.set(px, py, -px, -py, 0, 0, 0)
        return human

    def _generate_square_crossing_human(self):
        human = Human(self.config["Human"])
        if self.randomize_attributes:
            human.sample_random_attributes()
        if np.random.random() > 0.5:
            sign = -1
        else:
            sign = 1
        while True:
            px = np.random.random() * self.square_width * 0.5 * sign
            py = (np.random.random() - 0.5) * self.square_width
            collide = False
            for agent in [self.robot] + self.humans:
                if norm((px - agent.px, py - agent.py)) < human.radius + agent.radius + self.discomfort_dist:
                    collide = True
                    break
            if not collide:
                break
        while True:
            gx = np.random.random() * self.square_width * 0.5 * -sign
            gy = (np.random.random() - 0.5) * self.square_width
            collide = False
            for agent in [self.robot] + self.humans:
                if norm((gx - agent.gx, gy - agent.gy)) < human.radius + agent.radius + self.discomfort_dist:
                    collide = True
                    break
            if not collide:
                break
        human.set(px, py, gx, gy, 0, 0, 0)
        return human

    def human_setter(self, human_num=None):
        """This method is supposed to be called with a wrapper, provide `human_num`
        if doing curriculum learing, letting `human_num` to be None will randomize
        number of humans for every reset
        """
        if human_num:
            self.human_num = min(human_num, self.max_human_num)
        else:
            self.human_num = np.random.choice(self.human_range, p=self.probs)

    def _generate_random_humans(self, human_num, rule):
        """
        Generate fixed number of humans according to certain rule
        Rule square_crossing: generate start/goal position at two sides of y-axis
        Rule circle_crossing: generate start position on a circle, goal position is at the opposite side
        """
        # initial min separation distance to avoid danger penalty at beginning
        if rule == "square_crossing":
            self.humans = []
            for i in range(human_num):
                self.humans.append(self._generate_square_crossing_human())
        elif rule == "circle_crossing":
            self.humans = []
            for i in range(human_num):
                self.humans.append(self._generate_circle_crossing_human())
        elif rule == "mixed":
            # mix different training simulation with certain distribution
            dynamic_humans = {k: v for k, v in zip(self.human_range, self.probs)}
            static = True if np.random.random() < 0.2 else False
            dynamic_human_prob = np.random.random()
            static_human_num, dynamic_human_num = 0, 0
            self.humans = []
            # generate dynamic humans first
            if not static:
                # all dynamic humans
                dynamic_human_num = human_num
                for i in range(dynamic_human_num):
                    if i < 3:  # first 3 humans generated using circle crossing
                        human = self._generate_circle_crossing_human()
                    else:  # rest of humans having random position
                        human = self._generate_square_crossing_human()
                    self.humans.append(human)
            else:
                for key, value in sorted(dynamic_humans.items()):
                    if dynamic_human_prob <= value:
                        dynamic_human_num = key
                        break
                    else:
                        dynamic_human_prob -= value
                dynamic_human_num = min(dynamic_human_num, human_num)
                static_human_num = max(human_num - dynamic_human_num, 0)
                for i in range(dynamic_human_num):
                    if i < self.human_num:  # comparing with random number
                        human = self._generate_circle_crossing_human()
                    else:  # rest of humans having random position
                        human = self._generate_square_crossing_human()
                    self.humans.append(human)
                if static_human_num > 0:
                    # randomly initialize static objects in a square of (width, height)
                    width = 4
                    height = 8
                    for i in range(static_human_num):
                        human = Human(self.config["Human"])
                        if np.random.random() > 0.5:
                            sign = -1
                        else:
                            sign = 1
                        while True:
                            px = np.random.random() * width * 0.5 * sign
                            py = (np.random.random() - 0.5) * height
                            collide = False
                            for agent in [self.robot] + self.humans:
                                if (
                                    norm((px - agent.px, py - agent.py))
                                    < human.radius + agent.radius + self.discomfort_dist
                                ):
                                    collide = True
                                    break
                            if not collide:
                                break
                        human.set(px, py, px, py, 0, 0, 0)
                        self.humans.append(human)
        else:
            raise ValueError(f"Rule doesn't exist, possible rules are: {self.rules}")

    def _reset_robot(self):
        if self.fixed_goal:
            self.robot.set(
                px=0.0,
                py=-4.0,
                gx=0.0,
                gy=4.0,
                vx=0.0,
                vy=0.0,
                theta=np.pi / 2,
            )
            return

        # perturb x coordinates horizontally, perturb y coordinates vertically
        start_y = -self.circle_radius + np.random.uniform(-0.5, 0.5)
        end_y = self.circle_radius + np.random.uniform(-0.5, 0.5)
        start_x = np.random.uniform(-self.circle_radius, self.circle_radius)
        end_x = np.random.uniform(-self.circle_radius, self.circle_radius)
        desired_theta = np.arctan2(end_y - start_y, end_x - start_x)
        # perturb a little
        start_theta = np.random.uniform(desired_theta - np.pi / 2, desired_theta + np.pi / 2)

        self.robot.set(
            px=start_x,
            py=start_y,
            gx=end_x,
            gy=end_y,
            vx=0.0,
            vy=0.0,
            theta=start_theta,
        )

    def reset(self, seed=None, options={"phase": "train", "test_case": None, "rule": "mixed"}):
        """
        :param options: consists of 'phase' and 'test_case', when training, set 'phase' to be
            'train'. If 'test_case' is set to a specific number, then test on a specific test case. Else
            when test_case is None, test for given number of episodes.
        :param seed: passed to np.random.seed() for the generation of human positions,
            should be bigger than zero
        """
        super().reset(seed=seed, options=options)
        # record the last state information for render querying, this is tailored for vectorized environment
        # where reset() is automatic
        if self.states is not None:
            self.render_info = self.states.copy()
            self.render_sensor_mask = self.sensor_mask.copy()
            self.prev_humans = self.humans.copy()
            self.last_goal = np.array(self.robot.get_goal_position())
        phase, test_case = options.pop("phase", "train"), options.pop("test_case", None)
        if self.robot is None:
            raise AttributeError("robot has to be set!")
        assert phase in ["train", "val", "test"]
        if test_case is not None:
            self.case_counter[phase] = test_case
        self.global_time = 0

        # train (2000, inf), val (0, 999), test (1000, 1999)
        counter_offset = {
            "train": self.case_capacity["val"] + self.case_capacity["test"],
            "val": 0,
            "test": self.case_capacity["val"],
        }
        if seed is not None and seed >= 0:
            # manually set the case seed
            self.case_counter[phase] = seed
        np.random.seed(counter_offset[phase] + self.case_counter[phase])
        self.case_counter[phase] = (self.case_counter[phase] + 1) % self.case_size[phase]
        self._reset_robot()
        self._generate_random_humans(human_num=self.human_num, rule=options.pop("rule", "mixed"))
        self.states = []
        self.sensor_mask = []
        self.info = {
            "timeout": 0,
            "collision": 0,
            "reachgoal": 0,
            "danger": 0,
            "timestep": 0,
            "dmin": self.discomfort_dist,
        }
        # record initial mask
        obs, curr_sensor_mask = self._get_obs_and_mask()
        self.sensor_mask.append(curr_sensor_mask)
        return obs, self.info

    def step(self, action: np.ndarray):
        """
        Compute actions for all agents, detect collision, update environment and return (ob, reward, done, info)

        :param action: (v,w) if first order drive, else (a,alpha)
        """
        # clip actions right away
        first_order_actions = None
        if 1 == self.robot_order:
            action = np.clip(action, -np.array(self.robot.constraint[:2]), np.array(self.robot.constraint[:2]))
            first_order_actions = action
        else:
            action = np.clip(action, -np.array(self.robot.constraint[2:]), np.array(self.robot.constraint[2:]))
            first_order_actions = self.robot.convert_to_first_order(action, self.time_step)
            first_order_actions = np.clip(
                first_order_actions, -np.array(self.robot.constraint[:2]), np.array(self.robot.constraint[:2])
            )
        first_order_actions = (
            ActionRot(*first_order_actions)
            if "nonholonomic" == self.robot.kinematics
            else ActionXY(*first_order_actions)
        )
        human_actions = []
        for human in self.humans:
            # observation for humans is always coordinates
            ob = [other_human.get_observable_state() for other_human in self.humans if other_human != human]
            if self.robot.visible:
                ob += [self.robot.get_observable_state()]
            human_actions.append(human.act(ob))
        # collision detection
        dmin = float("inf")
        collision = False
        for i, human in enumerate(self.humans):
            px = human.px - self.robot.px
            py = human.py - self.robot.py
            if self.robot.kinematics == "holonomic":
                vx = human.vx - first_order_actions.vx
                vy = human.vy - first_order_actions.vy
            else:
                vx = human.vx - first_order_actions.v * np.cos(
                    first_order_actions.w * self.time_step + self.robot.theta
                )
                vy = human.vy - first_order_actions.v * np.sin(
                    first_order_actions.w * self.time_step + self.robot.theta
                )
            ex = px + vx * self.time_step
            ey = py + vy * self.time_step
            # closest distance between boundaries of two agents
            closest_dist = point_to_segment_dist(px, py, ex, ey, 0, 0) - human.radius - self.robot.radius
            if closest_dist < 0:
                collision = True
                logging.debug("Collision: distance between robot and p{} is {:.2E}".format(i, closest_dist))
                break
            elif closest_dist < dmin:
                dmin = closest_dist

        # collision detection between humans
        human_num = len(self.humans)
        for i in range(human_num):
            for j in range(i + 1, human_num):
                dx = self.humans[i].px - self.humans[j].px
                dy = self.humans[i].py - self.humans[j].py
                dist = (dx**2 + dy**2) ** 0.5 - self.humans[i].radius - self.humans[j].radius
                if dist < 0:
                    # detect collision but don't take humans' collision into account
                    logging.debug("Collision happens between humans in step()")

        # check if reaching the goal
        end_position = np.array(self.robot.compute_position(first_order_actions, self.time_step))
        dist_to_goal = norm(end_position - np.array(self.robot.get_goal_position()))
        reaching_goal = dist_to_goal < self.robot.radius
        terminated, truncated = False, False
        reward = 0.0
        if self.global_time >= self.time_limit - self.time_step:
            truncated = True
            terminated = False
            self.info["timeout"] += 1
            reward = self.time_penalty
        elif collision:
            reward = self.collision_penalty
            truncated = False
            terminated = True
            self.info["collision"] += 1
        elif reaching_goal:
            reward = self.success_reward
            truncated = False
            terminated = True
            self.info["reachgoal"] += 1
        elif dmin < self.discomfort_dist:
            reward = self.discomfort_penalty_factor * (dmin - self.discomfort_dist) * self.time_step
            self.info["danger"] += 1
            self.info["dmin"] = min(self.info["dmin"], dmin)
        else:
            reward = self.time_penalty

        # record un-updated state (sync with mask)
        self.states.append([self.robot.get_full_state(), [human.get_full_state() for human in self.humans]])

        # update all agents
        self.robot.step(action, self.time_step)
        for i, human_action in enumerate(human_actions):
            self.humans[i].step(human_action, dt=self.time_step)
        self.global_time += self.time_step
        self.info["timestep"] += 1

        # record updated sensor mask
        obs, curr_sensor_mask = self._get_obs_and_mask()
        self.sensor_mask.append(curr_sensor_mask)
        return obs, reward, terminated, truncated, self.info

    def get_states(self):
        return self.render_info if len(self.states) == 0 else self.states

    def render(self):
        render_states = None
        if self.render_mode == "train":
            return
        if 0 == self.global_time:
            render_states = self.render_info.copy()  # calling render after reset
            render_sensor_mask = self.render_sensor_mask.copy()
            render_humans = self.prev_humans.copy()
            goal_pos = self.last_goal.copy()
        else:
            render_states = self.states.copy()
            render_sensor_mask = self.sensor_mask.copy()
            render_humans = self.humans.copy()
            goal_pos = self.robot.get_goal_position()

        x_offset = 0.11
        y_offset = 0.11
        robot_color = "red"
        human_color = "#4285F4"
        laser_color = "#4CAF50"
        goal_color = "red"
        arrow_style = patches.ArrowStyle("->", head_length=4, head_width=3)
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.tick_params(labelsize=16)
        ax.set_xlim(-6, 6)
        ax.set_ylim(-6, 6)
        ax.set_xlabel("x(m)", fontsize=16)
        ax.set_ylabel("y(m)", fontsize=16)

        # add robot and its goal
        robot_headings_deg = np.array([state[0].theta for state in render_states]) * 180 / np.pi
        robot_positions = [state[0].position for state in render_states]
        goal = mlines.Line2D(
            goal_pos[0:1], goal_pos[1:2], color=goal_color, marker="*", linestyle="None", markersize=15, label="Goal"
        )
        robot = Circle(robot_positions[0], self.robot.radius, fill=False, color=robot_color)
        # add laser range indicator
        laser_scan = patches.Wedge(
            robot_positions[0],
            self.scan_range,
            theta1=robot_headings_deg[0].item() - (self.scan_fov / 2),
            theta2=robot_headings_deg[0].item() + (self.scan_fov / 2),
            fill=False,
            color=laser_color,
            linestyle="--",
            linewidth=1,
        )
        ax.add_artist(goal)
        ax.add_artist(robot)
        ax.add_artist(laser_scan)

        # add humans and their numbers
        human_positions = [[state[1][j].position for j in range(len(render_humans))] for state in render_states]
        humans = [
            Circle(human_positions[0][i], render_humans[i].radius, fill=False, edgecolor=human_color)
            for i in range(len(render_humans))
        ]
        human_numbers = [
            plt.text(humans[i].center[0] - x_offset, humans[i].center[1] - y_offset, str(i), color="black", fontsize=10)
            for i in range(len(render_humans))
        ]
        for i, human in enumerate(humans):
            is_visible = render_sensor_mask[0][i]
            alpha_val = 1.0 if is_visible else 0.2
            human.set_alpha(alpha_val)
            human_numbers[i].set_alpha(alpha_val)
            ax.add_artist(human)
            ax.add_artist(human_numbers[i])
        # We use a dummy Circle patch fixed at alpha=1.0 so the legend always looks solid,
        # regardless of what happens to the actual human patches on the plot.
        legend_human = patches.Circle((0, 0), radius=1, fill=False, edgecolor=human_color, alpha=1.0)
        plt.legend([goal, robot, legend_human], ["Goal", "Robot", "Human"], fontsize=12)

        # compute orientation in each step and use arrow to show the direction
        orientations = []
        for i in range(len(render_humans) + 1):
            orientation = []
            for state in render_states:
                if i == 0:
                    agent_state = state[0]
                    if self.robot.kinematics == "nonholonomic":
                        theta = agent_state.theta
                    else:
                        theta = np.arctan2(agent_state.vy, agent_state.vx)
                else:
                    agent_state = state[1][i - 1]
                    theta = np.arctan2(agent_state.vy, agent_state.vx)
                radius = agent_state.radius
                orientation.append(
                    (
                        (agent_state.px, agent_state.py),
                        (agent_state.px + radius * np.cos(theta), agent_state.py + radius * np.sin(theta)),
                    )
                )
            orientations.append(orientation)
        arrows = []
        for i, orientation in enumerate(orientations):
            if i == 0:
                # Robot arrow is always fully visible
                color = robot_color
                alpha_val = 1.0
            else:
                # Human arrows depend on the initial sensor mask
                color = human_color
                is_visible = render_sensor_mask[0][i - 1]
                alpha_val = 1.0 if is_visible else 0.2

            arrow = patches.FancyArrowPatch(*orientation[0], color=color, arrowstyle=arrow_style, alpha=alpha_val)
            arrows.append(arrow)
        for arrow in arrows:
            ax.add_artist(arrow)

        # add time annotation
        time = plt.text(-1, 6.5, "Time: {}".format(0), fontsize=16)
        ax.add_artist(time)

        def update(frame_num):
            nonlocal arrows
            robot.center = robot_positions[frame_num]
            laser_scan.set_center(robot_positions[frame_num])
            current_heading = robot_headings_deg[frame_num]
            laser_scan.set_theta1(current_heading - (self.scan_fov / 2))
            laser_scan.set_theta2(current_heading + (self.scan_fov / 2))
            for i, human in enumerate(humans):
                is_visible = render_sensor_mask[frame_num][i]
                alpha_val = 1.0 if is_visible else 0.2
                human.center = human_positions[frame_num][i]
                human_numbers[i].set_position((human.center[0] - x_offset, human.center[1] - y_offset))
                human.set_alpha(alpha_val)
                human_numbers[i].set_alpha(alpha_val)
                for arrow in arrows:
                    arrow.remove()

                arrows = []
                for i, orientation in enumerate(orientations):
                    if i == 0:
                        color = robot_color
                        alpha_val = 1.0
                    else:
                        color = human_color
                        is_visible = render_sensor_mask[frame_num][i - 1]
                        alpha_val = 1.0 if is_visible else 0.2

                    arrow = patches.FancyArrowPatch(
                        *orientation[frame_num], color=color, arrowstyle=arrow_style, alpha=alpha_val
                    )
                    arrows.append(arrow)

                for arrow in arrows:
                    ax.add_artist(arrow)

            time.set_text("Time: {:.2f}".format(frame_num * self.time_step))

        anim = animation.FuncAnimation(fig, update, frames=len(render_states), interval=self.time_step * 1000)
        anim.running = True
        if self.render_file is not None:
            ffmpeg_writer = animation.FFMpegWriter
            writer = ffmpeg_writer(fps=8, metadata=dict(artist="Me"), bitrate=1800)
            anim.save(self.render_file, writer=writer)
        else:
            plt.show()

    # * helper methods for ilqr: 1. human state propagation
    def predict_human_traj_constant(self, pred_len, time_step):
        human_state, _ = self._get_obs_and_mask(include_robot=False, pad_value=-1e2)
        human_pos_vs = human_state.reshape(-1, self.human_state_dims)
        pred_human_pos = human_pos_vs[..., :2].reshape(1, -1)  # get current position
        curr_human_pos, curr_human_vs = human_pos_vs[..., :2], human_pos_vs[..., 2:4]
        for _ in range(pred_len):
            curr_human_pos += curr_human_vs * time_step
            pred_human_pos = np.concatenate((pred_human_pos, curr_human_pos.reshape(1, -1)), axis=0)
        return pred_human_pos

    # * helper methods for ilqr: 2. robot state propagation
    def get_robot_state(self, predict: bool = False, time: float = 0.5) -> list:
        """
        Get current or predicted robot state, if order = 1, returns [x,y,theta], else if order = 2, returns [x,y,theta,v,w]

        :param (bool) predict: whether to propagate the robot
        :param (float) time: the lookahead time for robot
        """
        if not predict:
            state = [self.robot.px, self.robot.py, self.robot.theta]
            if self.robot_order == 1:
                return state
            return state + [self.robot.vx, self.robot.vy]
        else:
            assert self.robot_order == 2, f"Only higher order models needs predictive control!"
            # in absolute frame, predict robot position assuming second order dynamics
            px, py, theta, v, w = self.robot.px, self.robot.py, self.robot.theta, self.robot.vx, self.robot.vy
            a, alpha = self.robot.a, self.robot.alpha
            if self.robot.goal_dist() > 1.0:
                new_theta = theta + w * time + 0.5 * alpha * time**2
                ret_theta = np.arctan2(np.sin(new_theta), np.cos(new_theta))
                delta_x = v * time + 0.5 * a * time**2
                ret_px = px + delta_x * np.cos(theta)
                ret_py = py + delta_x * np.sin(theta)
                ret_v = v + a * time
                ret_w = w + alpha * time
                ret_v, ret_w = np.clip(
                    [ret_v, ret_w], -np.array(self.robot.constraint[:2]), np.array(self.robot.constraint[:2])
                )
                return [ret_px, ret_py, ret_theta, ret_v, ret_w]
            else:
                return [px, py, theta, v, w]

    # * helper methods for ilqr: 3. obtain goal state
    def get_robot_goal(self) -> list:
        gx, gy = self.robot.get_goal_position()
        px, py = self.robot.get_position()
        theta = np.arctan2(gy - py, gx - px)
        ret = [gx, gy, theta]
        if 1 == self.robot_order:
            return ret
        return ret + [0.0, 0.0]  # (v=0, w=0) at the goal position
