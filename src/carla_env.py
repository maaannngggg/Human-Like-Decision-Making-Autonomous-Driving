"""
CARLA Environment for RL Training
Complete version with all fixes integrated
"""

import carla
import random
import numpy as np
import math
from collections import deque


class CarlaEnv:
    def __init__(self, mode='normal', max_episode_steps=500, sync_delta_seconds=0.1, 
                 spawn_traffic=True, frame_skip=1, training_phase='basic'):
        self.mode = mode
        self.training_phase = training_phase
        self.max_steps = max_episode_steps
        self.current_step = 0
        self.spawn_traffic = spawn_traffic
        self.frame_skip = frame_skip
        
        # Collision and stuck tracking - FIXED VERSION
        self.collision_history = []
        self.collision_count_at_step_start = 0  # Track collisions at step start
        self.stuck_step_counter = 0
        self.last_stuck_step = -100

        # Connect to CARLA
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        self.map = self.world.get_map()
        self.blueprint_library = self.world.get_blueprint_library()

        # Vehicle blueprint
        self.vehicle_bp = self.blueprint_library.filter('vehicle.tesla.model3')[0]
        self.vehicle_bp.set_attribute('role_name', 'ego')

        self.spawn_points = self.map.get_spawn_points()
        self._ensure_synchronous_mode(sync_delta_seconds)

        # Traffic manager
        self.tm_port = 8000 if mode == 'normal' else 8001
        self.traffic_manager = self.client.get_trafficmanager(self.tm_port)
        self.traffic_manager.set_synchronous_mode(True)

        # Configure based on training phase
        if training_phase == 'basic':
            self.num_vehicles = 0
            self.target_speed = 2
        elif mode == "normal":
            self.traffic_manager.set_global_distance_to_leading_vehicle(3.5)
            self.traffic_manager.set_random_device_seed(42)
            self.num_vehicles = 15
            self.target_speed = 2
        elif mode == "native":
            self.traffic_manager.set_global_distance_to_leading_vehicle(1.2)
            self.traffic_manager.set_random_device_seed(random.randint(0, 10000))
            self.num_vehicles = 25
            self.target_speed = 2

        # State variables
        self.vehicle = None
        self.collision_sensor = None
        self.lane_invasion_sensor = None
        self.traffic_actors = []
        
        # Tracking
        self.total_distance = 0.0
        self.prev_steer = 0.0
        self.prev_location = None
        self.speed_history = deque(maxlen=100)
        self.progress_history = deque(maxlen=100)
        
        self.debug = self.world.debug

    def _ensure_synchronous_mode(self, delta_seconds):
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = delta_seconds
        self.world.apply_settings(settings)

    def _reset_world_actors(self):
        """Clean up all actors"""
        if self.lane_invasion_sensor:
            try:
                self.lane_invasion_sensor.stop()
                self.lane_invasion_sensor.destroy()
            except:
                pass
            self.lane_invasion_sensor = None

        if self.collision_sensor:
            try:
                self.collision_sensor.stop()
                self.collision_sensor.destroy()
            except:
                pass
            self.collision_sensor = None

        if self.vehicle:
            try:
                self.vehicle.destroy()
            except:
                pass
            self.vehicle = None
        
        for actor in self.traffic_actors:
            try:
                actor.destroy()
            except:
                pass
        self.traffic_actors = []

    def reset(self):
        """Reset environment"""
        self.current_step = 0
        self.total_distance = 0.0
        self.prev_location = None
        self.prev_steer = 0.0
        
        # Reset collision/stuck tracking
        self.collision_history = []
        self.collision_count_at_step_start = 0
        self.stuck_step_counter = 0
        self.last_stuck_step = -100
        
        self.speed_history.clear()
        self.progress_history.clear()
        
        self._reset_world_actors()
        
        # Spawn ego vehicle
        spawn_success = False
        attempts = 0
        while not spawn_success and attempts < 30:
            spawn_point = random.choice(self.spawn_points)
            self.vehicle = self.world.try_spawn_actor(self.vehicle_bp, spawn_point)
            if self.vehicle is not None:
                spawn_success = True
                self.prev_location = spawn_point.location
            else:
                attempts += 1
        
        if not spawn_success:
            raise RuntimeError("Failed to spawn ego vehicle")

        # Collision sensor
        collision_bp = self.blueprint_library.find('sensor.other.collision')
        self.collision_sensor = self.world.spawn_actor(
            collision_bp, carla.Transform(), attach_to=self.vehicle
        )
        
        def collision_callback(event):
            self.collision_history.append({
                'frame': self.current_step,
                'intensity': event.normal_impulse.length()
            })
        
        self.collision_sensor.listen(collision_callback)

        # Lane invasion sensor
        lane_inv_bp = self.blueprint_library.find('sensor.other.lane_invasion')
        self.lane_invasion_sensor = self.world.spawn_actor(
            lane_inv_bp, carla.Transform(), attach_to=self.vehicle
        )
        self.lane_invasion_sensor.listen(lambda event: None)

        # Spawn traffic
        if self.spawn_traffic and self.training_phase != 'basic':
            self._spawn_traffic_vehicles()

        # Stabilize
        for _ in range(10):
            self.world.tick()

        return self._get_obs()

    def _spawn_traffic_vehicles(self):
        """Spawn traffic vehicles"""
        possible_bps = [bp for bp in self.blueprint_library.filter("vehicle.*") 
                       if int(bp.get_attribute('number_of_wheels')) == 4]
        random.shuffle(self.spawn_points)
        spawned = 0
        
        for sp in self.spawn_points:
            if spawned >= self.num_vehicles:
                break
            bp = random.choice(possible_bps)
            npc = self.world.try_spawn_actor(bp, sp)
            if npc:
                npc.set_autopilot(True, self.tm_port)
                self.traffic_actors.append(npc)
                
                if self.mode == 'native':
                    self.traffic_manager.vehicle_percentage_speed_difference(npc, random.uniform(-40, 20))
                    self.traffic_manager.ignore_lights_percentage(npc, random.uniform(20, 40))
                    self.traffic_manager.distance_to_leading_vehicle(npc, random.uniform(0.8, 1.5))
                    self.traffic_manager.random_left_lanechange_percentage(npc, 30)
                    self.traffic_manager.random_right_lanechange_percentage(npc, 30)
                else:
                    self.traffic_manager.vehicle_percentage_speed_difference(npc, random.uniform(-10, 10))
                    self.traffic_manager.ignore_lights_percentage(npc, 0)
                    self.traffic_manager.distance_to_leading_vehicle(npc, 3.0)
                    self.traffic_manager.random_left_lanechange_percentage(npc, 5)
                    self.traffic_manager.random_right_lanechange_percentage(npc, 5)
                
                spawned += 1

    def _get_obs(self):
        """Get observation"""
        transform = self.vehicle.get_transform()
        vel = self.vehicle.get_velocity()
        speed = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
        
        waypoint = self.map.get_waypoint(transform.location, project_to_road=True)
        next_waypoint = waypoint.next(5.0)[0] if waypoint.next(5.0) else waypoint
        
        lateral_dist = transform.location.distance(waypoint.transform.location)
        wp_right = waypoint.transform.get_right_vector()
        vehicle_to_wp = waypoint.transform.location - transform.location
        lateral_sign = 1.0 if np.dot([vehicle_to_wp.x, vehicle_to_wp.y], [wp_right.x, wp_right.y]) > 0 else -1.0
        lateral_dist_signed = lateral_dist * lateral_sign
        
        yaw_diff = transform.rotation.yaw - waypoint.transform.rotation.yaw
        yaw_diff = (yaw_diff + 180) % 360 - 180
        yaw_diff_rad = math.radians(yaw_diff)
        
        dx = next_waypoint.transform.location.x - transform.location.x
        dy = next_waypoint.transform.location.y - transform.location.y
        target_angle = math.atan2(dy, dx)
        current_angle = math.radians(transform.rotation.yaw)
        angle_diff = target_angle - current_angle
        angle_diff = math.atan2(math.sin(angle_diff), math.cos(angle_diff))
        
        nearby_distance = self._get_closest_vehicle_distance()
        
        obs = np.array([
            lateral_dist_signed / 3.0,
            yaw_diff_rad / math.pi,
            angle_diff / math.pi,
            speed / 15.0,
            vel.x / 15.0,
            vel.y / 15.0,
            nearby_distance / 30.0,
            float(self.current_step) / self.max_steps
        ], dtype=np.float32)
        
        return obs

    def _get_closest_vehicle_distance(self):
        """Get distance to closest vehicle"""
        if not self.vehicle:
            return 100.0
        
        ego_loc = self.vehicle.get_location()
        min_distance = 100.0
        
        for actor in self.traffic_actors:
            try:
                distance = ego_loc.distance(actor.get_location())
                if distance < min_distance:
                    min_distance = distance
            except:
                continue
        
        return min_distance

    def _draw_ego_label(self):
        """Draw EGO label"""
        if not self.vehicle:
            return
        loc = self.vehicle.get_location()
        loc.z += 2.5
        self.debug.draw_string(
            loc, 'EGO',
            draw_shadow=True,
            color=carla.Color(255, 0, 0),
            life_time=0.2
        )

    def step(self, action):
        """Execute action with proper reward handling"""
        throttle, steer, brake = action
        rewards = []  # Collect individual rewards
        done = False
        
        self.collision_count_at_step_start = len(self.collision_history)
        
        for frame_idx in range(self.frame_skip):
            smoothed_steer = 0.7 * self.prev_steer + 0.3 * steer
            self.prev_steer = smoothed_steer
            
            throttle_c = np.clip(throttle, 0, 1)
            steer_c = np.clip(smoothed_steer, -1, 1)
            brake_c = np.clip(brake, 0, 1)

            self.vehicle.apply_control(carla.VehicleControl(
                throttle=float(throttle_c), 
                steer=float(steer_c), 
                brake=float(brake_c)
            ))

            self._draw_ego_label()
            self.world.tick()
            self.current_step += 1
                    
            obs = self._get_obs()
            reward, info_step = self._compute_reward()
            
            # If collision detected, only count that frame and stop
            if info_step['collision']:
                return obs, reward, True, info_step
            
            rewards.append(reward)
                    
            if self.current_step >= self.max_steps:
                done = True
                break
        
        # Sum rewards from all frames
        reward_total = sum(rewards)
        return obs, reward_total, done, info_step

    def _compute_reward(self):
        """Compute reward - IMPROVED VERSION"""
        transform = self.vehicle.get_transform()
        loc = transform.location
        vel = self.vehicle.get_velocity()
        speed = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
        
        waypoint = self.map.get_waypoint(loc, project_to_road=True)
        
        # Progress tracking
        if self.prev_location:
            distance_traveled = loc.distance(self.prev_location)
            self.total_distance += distance_traveled
        else:
            distance_traveled = 0
        
        self.prev_location = loc
        
        # Track progress
        self.speed_history.append(speed)
        self.progress_history.append(distance_traveled)
        
        # Get waypoint info
        lateral_dist = loc.distance(waypoint.transform.location) if waypoint else 999
        
        # Progress multiplier - but NOT for penalties!
        progress = self.current_step / self.max_steps
        reward_multiplier = 1.0 + progress * 0.5  # Only for positive rewards
        
        # Base reward
        reward = 0.0
        
        # PHASE-SPECIFIC REWARDS
        if self.training_phase == 'basic':
            # Speed rewards
            if speed > 3.0:
                reward += 3.0 * reward_multiplier
            if speed > 6.0:
                reward += 2.0 * reward_multiplier
            elif speed < 0.5:
                reward -= 2.0
            
            # Forward progress
            if distance_traveled > 0.1:
                reward += distance_traveled * 15.0 * reward_multiplier
            elif distance_traveled < 0.03:
                reward -= 1.5
            
            # Lane keeping
            if lateral_dist < 2.0:
                reward += 1.0 * reward_multiplier
            elif lateral_dist > 4.0:
                reward -= 1.0
        
        # CRITICAL FIX 1: Collision penalty INCREASES with progress
        collision_this_step = False
        if len(self.collision_history) > self.collision_count_at_step_start:
            collision_this_step = True
            
            # Base penalty increases with training phase
            base_penalty = {
                'basic': -15.0,      # Increased from -10
                'normal': -50,     # Increased from -10
                'native': -15.0      # Increased from -7
            }.get(self.training_phase, -15.0)
            
            # Penalty INCREASES as episode progresses (opposite of before)
            # Early collision: -15, Late collision: -22.5
            penalty_multiplier = 1.0 + progress * 0.5
            reward = base_penalty / penalty_multiplier
            
            # Additional penalty for repeated collisions
            recent_collisions = sum(1 for c in self.collision_history 
                                if self.current_step - c['frame'] < 100)
            if recent_collisions > 1:
                reward -= 5.0 * recent_collisions
        
        # CRITICAL FIX 2: Predictive stuck detection
        stuck = False
        stuck_just_detected = False
        
        if len(self.speed_history) >= 100:  # Detect earlier (was 60)
            avg_speed = np.mean(list(self.speed_history)[-100:])
            recent_progress = sum(list(self.progress_history)[-60:]) if len(self.progress_history) >= 60 else 999
            #print(f"Avg Speed: {avg_speed:.2f}, Recent Progress: {recent_progress:.2f}")    
            # More sensitive stuck detection
            if avg_speed < 0.2 and recent_progress < 0.1:  # Was 0.5 and 2.0
                if self.current_step - self.last_stuck_step > 100:  # Was 60
                    stuck = True
                    stuck_just_detected = True
                    self.last_stuck_step = self.current_step
                    self.stuck_step_counter += 1
                elif self.current_step - self.last_stuck_step <= 100:
                    stuck = True
        
        # CRITICAL FIX 3: Stronger stuck penalties
        if stuck:
            if stuck_just_detected:
                reward -= 10.0  # Increased from 5.0
            else:
                reward -= 3.0   # Increased from 2.0
            
            # If stuck for too long, end episode
            if self.current_step - self.last_stuck_step > 300:
                collision_this_step = True  # Force episode termination
        
        info = {
            'collision': collision_this_step,
            'stuck': stuck_just_detected,
            'is_stuck': stuck,
            'speed': speed,
            'distance_traveled': self.total_distance,
            'lateral_dist': lateral_dist
        }
        
        # CRITICAL FIX 4: Wider clipping range to preserve penalty signal
        return float(np.clip(reward, -50.0, 30.0)), info  # Was -20, 20

    def close(self):
        """Clean up"""
        try:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = None
            self.world.apply_settings(settings)
        except:
            pass
        self._reset_world_actors()