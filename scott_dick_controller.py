# ECE 449 Intelligent Systems Engineering
# Fall 2023
# Dr. Scott Dick
from pickle import FALSE

# Demonstration of a fuzzy tree-based controller for Kessler Game.
# Please see the Kessler Game Development Guide by Dr. Scott Dick for a
#   detailed discussion of this source code.

from kesslergame import KesslerController # In Eclipse, the name of the library is kesslergame, not src.kesslergame
from typing import Dict, Tuple
from cmath import sqrt
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import math
import numpy as np
import matplotlib as plt

# parameters explained in definition of GENE_BOUNDS
DEFAULT_GENOME = [
    50, 120, 120, 300,
    30, 150,
    0.3, 0.7,
    0.4, 1.5,
    15, 60,
    0.3, 0.7,
    -0.3, 0.3,
    0.1, 0.2,
    0.5, 250
]

# This is manually entered from the output of GA.
BEST_GENOME = [47.35496204287006, 110.02642290860545, 121.86854273940207, 301.47837127764626, 34.7265794035354, 
               135.24323605461652, 0.32440140394076133, 0.6515129140985595, 0.3999628124452199, 1.499431615608769, 
               15.68174734963656, 70.30219737331458, 0.28216602167341553, 0.741726438936508, -0.33699415925022064, 
               0.32273897482879593, 0.1191443506215624, 0.3084465477664654, 0.502332251319624, 266.0860567698379]
class ScottDickController(KesslerController):
    def __init__(self, genome=None, enable_mines=True, debug_mines=False):
        self.enable_mines = enable_mines
        self.debug_mines = debug_mines
        self.mine_requests = 0
        self.mine_checks = 0
        self.mine_max_hits = 0
        self.mine_escape_until = -1
        self.mine_drop_frame = -1
        self.mine_position = None
        self.mine_plan = np.empty((0, 2))
        self.mine_rejected_paths = 0
        self.mine_rejected_fuzzy = 0
        self.mine_emergency_replans = 0
        self.mine_fire_frames = 0
        self.eval_frames = 0 #What is this?

        if genome is None: #
            genome = BEST_GENOME if BEST_GENOME is not None else DEFAULT_GENOME

        ( # fuzzy parameters loaded
            near_start, near_end, far_start, far_end,
            speed_a, speed_b,
            prox_a, prox_b,
            time_a, time_b,
            clear_a, clear_b,
            level_a, level_b,
            facing_a, facing_b,
            small_time, medium_time,
            dodge_blend, respawn_distance
        ) = genome

        near_start, near_end, far_start, far_end = sorted([near_start, near_end, far_start, far_end])
        self.threat_horizon = 6.0
        self.threat_safety = 150
        self.dodge_activation = 5
        self.dodge_blend = dodge_blend
        self.respawn_distance = respawn_distance

        # self.targeting_control is the targeting rulebase, which is static in this controller.      
        # Declare variables
        bullet_time = ctrl.Antecedent(np.arange(0,1.0,0.002), 'bullet_time')
        theta_delta = ctrl.Antecedent(np.arange(-1*math.pi/30,math.pi/30,0.002), 'theta_delta') # Radians due to Python; step was 0.1 (only 3 points), now 0.002 for finer aim
        ship_turn = ctrl.Consequent(np.arange(-180,180,1), 'ship_turn') # Degrees due to Kessler
        ship_fire = ctrl.Consequent(np.arange(-1,1,0.1), 'ship_fire')
        
        #Declare fuzzy sets for bullet_time (how long it takes for the bullet to reach the intercept point)
        # Widened from 0.05/0.1 to 0.1/0.2 so 'S' (fire regardless of aim) covers asteroids up to ~80 m away
        bullet_time['S'] = fuzz.trimf(bullet_time.universe,[0,0,small_time])
        bullet_time['M'] = fuzz.trimf(bullet_time.universe, [0,small_time,medium_time])
        bullet_time['L'] = fuzz.smf(bullet_time.universe,0.0,medium_time)
        
        # Declare fuzzy sets for theta_delta (degrees of turn needed to reach the calculated firing angle)
        # Hard-coded for a game step of 1/30 seconds
        theta_delta['NL'] = fuzz.zmf(theta_delta.universe, -1*math.pi/30,-2*math.pi/90)
        theta_delta['NM'] = fuzz.trimf(theta_delta.universe, [-1*math.pi/30, -2*math.pi/90, -1*math.pi/90])
        theta_delta['NS'] = fuzz.trimf(theta_delta.universe, [-2*math.pi/90,-1*math.pi/90,math.pi/90])
        # theta_delta['Z'] = fuzz.trimf(theta_delta.universe, [-1*math.pi/90,0,math.pi/90])
        theta_delta['PS'] = fuzz.trimf(theta_delta.universe, [-1*math.pi/90,math.pi/90,2*math.pi/90])
        theta_delta['PM'] = fuzz.trimf(theta_delta.universe, [math.pi/90,2*math.pi/90, math.pi/30])
        theta_delta['PL'] = fuzz.smf(theta_delta.universe,2*math.pi/90,math.pi/30)
        
        # Declare fuzzy sets for the ship_turn consequent; this will be returned as turn_rate.
        # Hard-coded for a game step of 1/30 seconds
        ship_turn['NL'] = fuzz.trimf(ship_turn.universe, [-180,-180,-120])
        ship_turn['NM'] = fuzz.trimf(ship_turn.universe, [-180,-120,-60])
        ship_turn['NS'] = fuzz.trimf(ship_turn.universe, [-120,-60,60])
        # ship_turn['Z'] = fuzz.trimf(ship_turn.universe, [-60,0,60])
        ship_turn['PS'] = fuzz.trimf(ship_turn.universe, [-60,60,120])
        ship_turn['PM'] = fuzz.trimf(ship_turn.universe, [60,120,180])
        ship_turn['PL'] = fuzz.trimf(ship_turn.universe, [120,180,180])
        
        #Declare singleton fuzzy sets for the ship_fire consequent; -1 -> don't fire, +1 -> fire; this will be  thresholded
        #   and returned as the boolean 'fire'
        ship_fire['N'] = fuzz.trimf(ship_fire.universe, [-1,-1,0.0])
        ship_fire['Y'] = fuzz.trimf(ship_fire.universe, [0.0,1,1]) 
                
        #Declare each fuzzy rule
        # Fire while turning too: only far (L) + large aim error (NL/PL) holds fire.
        # Tested on 8 seeds: hits 1103 -> 1576, deaths 20 -> 16.
        rule1 = ctrl.Rule(bullet_time['L'] & theta_delta['NL'], (ship_turn['NL'], ship_fire['N']))
        rule2 = ctrl.Rule(bullet_time['L'] & theta_delta['NM'], (ship_turn['NM'], ship_fire['Y']))
        rule3 = ctrl.Rule(bullet_time['L'] & theta_delta['NS'], (ship_turn['NS'], ship_fire['Y']))
        # rule4 = ctrl.Rule(bullet_time['L'] & theta_delta['Z'], (ship_turn['Z'], ship_fire['Y']))
        rule5 = ctrl.Rule(bullet_time['L'] & theta_delta['PS'], (ship_turn['PS'], ship_fire['Y']))
        rule6 = ctrl.Rule(bullet_time['L'] & theta_delta['PM'], (ship_turn['PM'], ship_fire['Y']))
        rule7 = ctrl.Rule(bullet_time['L'] & theta_delta['PL'], (ship_turn['PL'], ship_fire['N']))
        rule8 = ctrl.Rule(bullet_time['M'] & theta_delta['NL'], (ship_turn['NL'], ship_fire['Y']))
        rule9 = ctrl.Rule(bullet_time['M'] & theta_delta['NM'], (ship_turn['NM'], ship_fire['Y']))
        rule10 = ctrl.Rule(bullet_time['M'] & theta_delta['NS'], (ship_turn['NS'], ship_fire['Y']))
        # rule11 = ctrl.Rule(bullet_time['M'] & theta_delta['Z'], (ship_turn['Z'], ship_fire['Y']))
        rule12 = ctrl.Rule(bullet_time['M'] & theta_delta['PS'], (ship_turn['PS'], ship_fire['Y']))
        rule13 = ctrl.Rule(bullet_time['M'] & theta_delta['PM'], (ship_turn['PM'], ship_fire['Y']))
        rule14 = ctrl.Rule(bullet_time['M'] & theta_delta['PL'], (ship_turn['PL'], ship_fire['Y']))
        rule15 = ctrl.Rule(bullet_time['S'] & theta_delta['NL'], (ship_turn['NL'], ship_fire['Y']))
        rule16 = ctrl.Rule(bullet_time['S'] & theta_delta['NM'], (ship_turn['NM'], ship_fire['Y']))
        rule17 = ctrl.Rule(bullet_time['S'] & theta_delta['NS'], (ship_turn['NS'], ship_fire['Y']))
        # rule18 = ctrl.Rule(bullet_time['S'] & theta_delta['Z'], (ship_turn['Z'], ship_fire['Y']))
        rule19 = ctrl.Rule(bullet_time['S'] & theta_delta['PS'], (ship_turn['PS'], ship_fire['Y']))
        rule20 = ctrl.Rule(bullet_time['S'] & theta_delta['PM'], (ship_turn['PM'], ship_fire['Y']))
        rule21 = ctrl.Rule(bullet_time['S'] & theta_delta['PL'], (ship_turn['PL'], ship_fire['Y']))
     
        #DEBUG
        #bullet_time.view()
        #theta_delta.view()
        #ship_turn.view()
        #ship_fire.view()
     
     
        
        # Declare the fuzzy controller, add the rules 
        # This is an instance variable, and thus available for other methods in the same object. See notes.                         
        # self.targeting_control = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5, rule6, rule7, rule8, rule9, rule10, rule11, rule12, rule13, rule14, rule15])
             
        self.targeting_control = ctrl.ControlSystem()
        self.targeting_control.addrule(rule1)
        self.targeting_control.addrule(rule2)
        self.targeting_control.addrule(rule3)
        # self.targeting_control.addrule(rule4)
        self.targeting_control.addrule(rule5)
        self.targeting_control.addrule(rule6)
        self.targeting_control.addrule(rule7)
        self.targeting_control.addrule(rule8)
        self.targeting_control.addrule(rule9)
        self.targeting_control.addrule(rule10)
        # self.targeting_control.addrule(rule11)
        self.targeting_control.addrule(rule12)
        self.targeting_control.addrule(rule13)
        self.targeting_control.addrule(rule14)
        self.targeting_control.addrule(rule15)
        self.targeting_control.addrule(rule16)
        self.targeting_control.addrule(rule17)
        # self.targeting_control.addrule(rule18)
        self.targeting_control.addrule(rule19)
        self.targeting_control.addrule(rule20)
        self.targeting_control.addrule(rule21)

        # Threat fuzzy system is a first stage FIS
        t_close = ctrl.Antecedent(np.arange(0, 3.01, 0.05), 't_close')
        clearance = ctrl.Antecedent(np.arange(0, 151, 1), 'clearance')
        threat_level = ctrl.Consequent(np.arange(0, 1.01, 0.01), 'threat_level')

        t_close['soon'] = fuzz.zmf(t_close.universe, time_a, time_b)
        t_close['late'] = fuzz.smf(t_close.universe, time_a, time_b)
        clearance['tight'] = fuzz.zmf(clearance.universe, clear_a, clear_b)
        clearance['wide'] = fuzz.smf(clearance.universe, clear_a, clear_b)
        threat_level['low'] = fuzz.zmf(threat_level.universe, level_a, level_b)
        threat_level['high'] = fuzz.smf(threat_level.universe, level_a, level_b)

        threat_rule1 = ctrl.Rule(t_close['soon'] & clearance['tight'], threat_level['high'])
        threat_rule2 = ctrl.Rule(t_close['soon'] & clearance['wide'], threat_level['low'])
        threat_rule3 = ctrl.Rule(t_close['late'], threat_level['low'])
        self.threat_control = ctrl.ControlSystem([threat_rule1, threat_rule2, threat_rule3])

        # Position fuzzy system is another first stage FIS
        asteroid_dist = ctrl.Antecedent(np.arange(0, 1301, 1), 'asteroid_dist')
        closing_speed = ctrl.Antecedent(np.arange(0, 401, 1), 'closing_speed')
        proximity_level = ctrl.Consequent(np.arange(0, 1.01, 0.01), 'proximity_level')

        asteroid_dist['near'] = fuzz.zmf(asteroid_dist.universe, near_start, near_end)
        asteroid_dist['medium'] = fuzz.trimf(asteroid_dist.universe, [near_start, (near_start + far_start) / 2, far_end])
        asteroid_dist['far'] = fuzz.smf(asteroid_dist.universe, far_start, far_end)

        closing_speed['slow'] = fuzz.zmf(closing_speed.universe, speed_a, speed_b)
        closing_speed['fast'] = fuzz.smf(closing_speed.universe, speed_a, speed_b)
        proximity_level['low'] = fuzz.zmf(proximity_level.universe, prox_a, prox_b)
        proximity_level['high'] = fuzz.smf(proximity_level.universe, prox_a, prox_b)

        prox_rule1 = ctrl.Rule(asteroid_dist['near'], proximity_level['high'])
        prox_rule2 = ctrl.Rule(asteroid_dist['medium'] & closing_speed['fast'], proximity_level['high'])
        prox_rule3 = ctrl.Rule(asteroid_dist['medium'] & closing_speed['slow'], proximity_level['low'])
        prox_rule4 = ctrl.Rule(asteroid_dist['far'], proximity_level['low'])
        self.position_control = ctrl.ControlSystem([prox_rule1, prox_rule2, prox_rule3, prox_rule4])

        # Second stage FIS
        thrust_threat = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'threat_level')
        thrust_prox = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'proximity_level')
        facing = ctrl.Antecedent(np.arange(-1, 1.01, 0.01), 'facing')
        ship_thrust = ctrl.Consequent(np.arange(-300, 301, 1), 'ship_thrust')

        # (2) Fuzzy sets. The level inputs reuse the first-stage output breakpoints.
        thrust_threat['low'] = fuzz.zmf(thrust_threat.universe, level_a, level_b)
        thrust_threat['high'] = fuzz.smf(thrust_threat.universe, level_a, level_b)
        thrust_prox['low'] = fuzz.zmf(thrust_prox.universe, prox_a, prox_b)
        thrust_prox['high'] = fuzz.smf(thrust_prox.universe, prox_a, prox_b)

        # Fuzzy sets for facing: 'behind' when negative, 'in_front' when positive,
        # blending smoothly between facing_a and facing_b
        facing['behind'] = fuzz.zmf(facing.universe, facing_a, facing_b)
        facing['in_front'] = fuzz.smf(facing.universe, facing_a, facing_b)

        # Fuzzy sets for thrust: 'stop' stays below the ship's drag (80),
        # so the ship slows down and holds position
        ship_thrust['back'] = fuzz.trimf(ship_thrust.universe, [-300, -300, 0])
        ship_thrust['stop'] = fuzz.trimf(ship_thrust.universe, [-50, 0, 50])
        ship_thrust['forward'] = fuzz.trimf(ship_thrust.universe, [0, 300, 300])

        # (3) Rules:
        #     threatened or close, danger in front -> back away
        #     threatened or close, danger behind   -> move forward (away from it)
        #     low threat and low proximity         -> hold position
        thrust_rule1 = ctrl.Rule((thrust_threat['high'] | thrust_prox['high']) & facing['in_front'], ship_thrust['back'])
        thrust_rule2 = ctrl.Rule((thrust_threat['high'] | thrust_prox['high']) & facing['behind'], ship_thrust['forward'])
        thrust_rule3 = ctrl.Rule(thrust_threat['low'] & thrust_prox['low'], ship_thrust['stop'])

        # (4) Put the rules into a control system
        self.thrust_control = ctrl.ControlSystem([thrust_rule1, thrust_rule2, thrust_rule3])

        # Build the simulations once and reuse them every frame (much faster)
        self.shooting_sim = ctrl.ControlSystemSimulation(self.targeting_control)
        self.threat_sim = ctrl.ControlSystemSimulation(self.threat_control)
        self.position_sim = ctrl.ControlSystemSimulation(self.position_control)
        self.thrust_sim = ctrl.ControlSystemSimulation(self.thrust_control)

        # Mine FIS: three predicted hits minimum, safe blast clearance,
        # and enough clearance from asteroids along the entire escape route.
        mine_hits = ctrl.Antecedent(np.arange(0, 11, 1), 'mine_hits')
        escape_dist = ctrl.Antecedent(np.arange(0, 701, 1), 'escape_dist')
        path_clear = ctrl.Antecedent(np.arange(0, 101, 1), 'path_clear')
        mine_desire = ctrl.Consequent(np.linspace(0, 1, 101), 'mine_desire')
        mine_hits['few'] = fuzz.zmf(mine_hits.universe, 2, 3)
        mine_hits['many'] = fuzz.smf(mine_hits.universe, 2, 3)
        escape_dist['unsafe'] = fuzz.zmf(escape_dist.universe, 200, 260)
        escape_dist['safe'] = fuzz.smf(escape_dist.universe, 200, 260)
        path_clear['risky'] = fuzz.zmf(path_clear.universe, 12, 35)
        path_clear['clear'] = fuzz.smf(path_clear.universe, 12, 35)
        mine_desire['no'] = fuzz.trimf(mine_desire.universe, [0, 0, 0.5])
        mine_desire['yes'] = fuzz.trimf(mine_desire.universe, [0.5, 1, 1])
        self.mine_control = ctrl.ControlSystem([
            ctrl.Rule(mine_hits['few'] | escape_dist['unsafe'] | path_clear['risky'],
                      mine_desire['no']),
            ctrl.Rule(mine_hits['many'] & escape_dist['safe'] & path_clear['clear'],
                      mine_desire['yes'])
        ])
        self.mine_sim = ctrl.ControlSystemSimulation(self.mine_control)

    @staticmethod
    def _wrapped_delta(a, b, size):
        """Conservative shortest displacement on a wrapping map."""
        return (a - b + size / 2) % size - size / 2

    @staticmethod
    def _forecast_asteroids(game_state, steps):
        """Positions for each future game frame; assumes no asteroid splits."""
        asteroids = list(game_state['asteroids'])
        size = np.asarray(game_state['map_size'], dtype=float)
        p = np.asarray([a['position'] for a in asteroids], dtype=float).reshape(-1, 2)
        v = np.asarray([a['velocity'] for a in asteroids], dtype=float).reshape(-1, 2)
        radii = np.asarray([a['radius'] for a in asteroids], dtype=float)
        t = np.arange(1, steps + 1) * game_state['delta_time']
        return (p[None, :, :] + t[:, None, None] * v[None, :, :]) % size, radii

    @staticmethod
    def _simulate_paths(ship_state, game_state, plans):
        """Approximate Kessler's signed-speed/heading dynamics at game frequency.

        plans[candidate, frame] is (thrust, turn_rate). Midpoint integration
        handles drag, reverse thrust and speed saturation; the real engine
        integrates analytically. Safety margins absorb small numerical errors.
        """
        dt = game_state['delta_time']
        size = np.asarray(game_state['map_size'], dtype=float)
        drag, vmax = ship_state['drag'], ship_state['max_speed']
        count, steps, _ = plans.shape
        pos = np.tile(np.asarray(ship_state['position'], dtype=float), (count, 1))
        heading = np.full(count, math.radians(ship_state['heading']), dtype=float)
        speed = np.full(count, ship_state['speed'], dtype=float)
        result = np.empty((count, steps, 2), dtype=float)
        # Two half steps improve accuracy at the zero and max-speed boundaries.
        h = dt / 2
        for k in range(steps):
            thrust = plans[:, k, 0]
            omega = np.deg2rad(plans[:, k, 1])
            for _ in range(2):
                sign = np.where(abs(speed) > 1e-10, np.sign(speed), np.sign(thrust))
                acc = thrust - drag * sign
                acc = np.where((abs(speed) <= 1e-10) & (abs(thrust) <= drag), 0, acc)
                new_speed = speed + acc * h
                crosses = (speed * new_speed < 0)
                # If the ship crosses zero, apply drag in the opposite direction.
                stop_t = np.divide(-speed, acc, out=np.zeros_like(speed), where=abs(acc)>1e-10)
                after_zero = np.sign(thrust) * np.maximum(abs(thrust)-drag, 0) * np.maximum(h-stop_t, 0)
                new_speed = np.where(crosses, after_zero, new_speed)
                new_speed = np.clip(new_speed, -vmax, vmax)
                middle = heading + omega * h / 2
                travel = (speed + new_speed) * h / 2
                pos = (pos + travel[:, None] * np.column_stack((np.cos(middle), np.sin(middle)))) % size
                speed = new_speed
                heading += omega * h
            result[:, k] = pos
        return result

    def _candidate_plans(self, ship_state, game_state, steps, thrust, turn_rate, previous=None):
        """Sample straight and curved paths, with optional boost then coast.

        Include plans starting with the ordinary fuzzy command, so that shooting
        and dodging remain possible. The previous remaining plan is a fallback.
        """
        dt = game_state['delta_time']
        low, high = ship_state['thrust_range']
        left, right = ship_state['turn_rate_range']
        prefix = min(steps, max(1, round(0.1 / dt)))
        plans = []
        # A normal-command-only route is preferred whenever it is safe.
        plans.append(np.tile([thrust, turn_rate], (steps, 1)))
        for power in (max(low, -420), 0.0, min(high, 420)):
            for angle in (-90, -45, 0, 45, 90):
                # Turn at a legal rate for just long enough to reach the offset.
                rate = left if angle < 0 else right if angle > 0 else 0.0
                turn_steps = min(steps, max(0, round(abs(angle / rate) / dt))) if rate else 0
                for boost in (0.9, 1.6, steps * dt):
                    base = np.zeros((steps, 2), dtype=float)
                    base[:min(steps, round(boost / dt)), 0] = power
                    base[:turn_steps, 1] = rate
                    plans.append(base)
                    # Permit the existing fuzzy thrust and targeting for the next
                    # 0.1 seconds, followed by a planned escape.
                    aimed = base.copy()
                    aimed[:prefix] = [thrust, turn_rate]
                    plans.append(aimed)
                    # Keep the fuzzy turn even if thrust must change to escape.
                    aimed_turn = base.copy()
                    aimed_turn[:prefix, 1] = turn_rate
                    plans.append(aimed_turn)
        if previous is not None and len(previous) == steps:
            plans.append(previous.copy())
        return np.asarray(plans, dtype=float)

    def _evaluate_mine_paths(self, ship_state, game_state, plans, asteroid_path,
                             radii, mine_position=None):
        """Return blast distance, minimum path clearance, and predicted hits."""
        size = np.asarray(game_state['map_size'], dtype=float)
        paths = self._simulate_paths(ship_state, game_state, plans)
        # The engine places a new mine AFTER the ship moves on the drop frame.
        centers = paths[:, 0] if mine_position is None else np.broadcast_to(mine_position, paths[:, 0].shape)
        # Actual mine collision checks use ordinary coordinates, not wrapped distance.
        # Use wrapped distance for OUR safety as an extra conservative check.
        blast = np.linalg.norm(self._wrapped_delta(paths[:, -1], centers, size), axis=-1)
        # Check every game frame, not just the final escape position.
        clear = np.full(len(plans), 1000.0)
        ship_radius = ship_state['radius']
        if len(radii):
            for k in range(paths.shape[1]):
                delta = self._wrapped_delta(paths[:, k, None, :], asteroid_path[k, None, :, :], size)
                gap = np.linalg.norm(delta, axis=-1) - radii[None, :] - ship_radius
                clear = np.minimum(clear, gap.min(axis=1))
            # Use direct distance exactly as the game does for mine hits.
            # A small extra margin avoids counting borderline contacts.
            dist = np.linalg.norm(asteroid_path[-1, None, :, :] - centers[:, None, :], axis=-1)
            hits = np.sum(dist <= 150.0 + radii[None, :] - 5.0, axis=1)
        else:
            hits = np.zeros(len(plans), dtype=int)
        return centers, blast, clear, hits

    def _mine_plan_choice(self, ship_state, game_state, thrust, turn_rate, steps,
                          mine_position=None, previous=None):
        asteroid_path, radii = self._forecast_asteroids(game_state, steps)
        deploying = mine_position is None
        if deploying:
            # Fast rejection: no candidate can deploy a mine more than one frame
            # of maximum-speed travel from the current ship position.
            if len(radii) < 3:
                return None
            size = np.asarray(game_state['map_size'], dtype=float)
            delta = self._wrapped_delta(asteroid_path[-1], np.asarray(ship_state['position']), size)
            possible = np.count_nonzero(np.linalg.norm(delta, axis=-1) <= 150 + radii + ship_state['max_speed'] * game_state['delta_time'])
            self.mine_max_hits = max(self.mine_max_hits, int(possible))
            if possible < 3:
                return None
        plans = self._candidate_plans(ship_state, game_state, steps, thrust, turn_rate, previous)
        centers, blast, clear, hits = self._evaluate_mine_paths(ship_state, game_state, plans, asteroid_path, radii, mine_position)
        # 170 m is lethal contact (blast radius + ship radius). Require a margin.
        blast_min = 220.0 if deploying else 195.0
        path_min = 18.0 if deploying else 12.0
        viable = (blast >= blast_min) & (clear >= path_min)
        if deploying:
            viable &= hits >= 3
            self.mine_max_hits = max(self.mine_max_hits, int(hits.max()))
            if not np.any(viable):
                self.mine_rejected_paths += 1
                return None
        # Prefer normal fuzzy movement/aim for the next command when it is safe.
        aim_cost = abs(plans[:, 0, 1] - turn_rate) / 180
        thrust_cost = abs(plans[:, 0, 0] - thrust) / 480
        rating = np.minimum(blast - blast_min, 100) * 0.35 + np.minimum(clear - path_min, 70) * 0.5
        rating -= 22 * aim_cost + 10 * thrust_cost
        if deploying:
            rating += 5 * hits
        if np.any(viable):
            idx = int(np.argmax(np.where(viable, rating, -np.inf)))
        else:
            # A mine is already live: choose the least-bad forecast rather than
            # continue blindly. Neither collision avoidance nor survival is guaranteed.
            self.mine_emergency_replans += 1
            # Balance actual predicted collision penetration and blast penetration.
            emergency = 3 * np.minimum(blast - 170, 0) + 4 * np.minimum(clear, 0)
            emergency += 0.05 * np.minimum(blast, 300) + 0.1 * np.minimum(clear, 50)
            idx = int(np.argmax(emergency))
        return plans[idx], centers[idx].copy(), float(blast[idx]), float(clear[idx]), int(hits[idx])

    def mine_actions(self, ship_state, game_state, thrust, turn_rate):
        """Fuzzy decision to deploy; require a viable planned path first."""
        dt = game_state['delta_time']
        if (not self.enable_mines or not ship_state['can_deploy_mine']
                or ship_state['is_respawning']
                or game_state['time_limit'] - game_state['time'] < 3.0 + 2 * dt):
            return False
        self.mine_checks += 1
        # Recheck deployment opportunities at 10 Hz rather than all 30 frames/s.
        frame = game_state['frame']
        if frame % max(1, round(0.1 / dt)):
            return False
        steps = math.ceil(3.0 / dt - 1e-9) + 1
        choice = self._mine_plan_choice(ship_state, game_state, thrust, turn_rate, steps)
        if choice is None:
            return False
        plan, center, blast, clear, hits = choice
        self.mine_sim.input['mine_hits'] = min(hits, 10)
        self.mine_sim.input['escape_dist'] = min(blast, 700)
        self.mine_sim.input['path_clear'] = min(max(clear, 0), 100)
        self.mine_sim.compute()
        desire = self.mine_sim.output['mine_desire']
        if desire <= 0.5:
            self.mine_rejected_fuzzy += 1
            return False
        self.mine_plan = plan
        self.mine_position = center
        self.mine_escape_until = frame + steps
        self.mine_drop_frame = frame
        self.mine_requests += 1
        if self.debug_mines:
            print(f"Mine requested at {game_state['time']:.2f}s: hits={hits}, "
                  f"blast clearance={blast:.1f}, path clearance={clear:.1f}, desire={desire:.3f}")
        return True

    def _active_mine_actions(self, ship_state, game_state, thrust, turn_rate, fire, drop):
        """Replan from real game state every ~0.1 seconds; never disable firing."""
        frame = game_state['frame']
        dt = game_state['delta_time']
        if not drop and frame == self.mine_drop_frame + 1:
            # Confirm the actual mine position using the engine's reported state.
            mines = list(game_state['mines'])
            if mines:
                actual = min(mines, key=lambda m: np.linalg.norm(np.asarray(m['position']) - self.mine_position))
                if np.linalg.norm(np.asarray(actual['position']) - self.mine_position) < 12:
                    self.mine_position = np.asarray(actual['position'], dtype=float)
                    self.mine_escape_until = frame + math.ceil(actual['remaining_time'] / dt - 1e-9)
        steps = self.mine_escape_until - frame
        if steps <= 0:
            return thrust, turn_rate, fire, False
        # Refresh the remaining path frequently, using newly spawned asteroids too.
        if not drop and (frame == self.mine_drop_frame + 1 or frame % max(1, round(0.1 / dt)) == 0 or len(self.mine_plan) != steps):
            choice = self._mine_plan_choice(ship_state, game_state, thrust, turn_rate, steps,
                                            self.mine_position, self.mine_plan)
            if choice is not None:
                self.mine_plan = choice[0]
        if len(self.mine_plan):
            thrust, turn_rate = map(float, self.mine_plan[0])
            self.mine_plan = self.mine_plan[1:]
        if fire:
            self.mine_fire_frames += 1
        return thrust, turn_rate, bool(fire), bool(drop)

    def actions(self, ship_state: Dict, game_state: Dict) -> Tuple[float, float, bool, bool]:
        """
        Method processed each time step by this controller.
        """
        frame = game_state['frame']
        if frame == 0 or ship_state['is_respawning']:
            self.mine_escape_until = -1
            self.mine_plan = np.empty((0, 2))
        # Continue normal targeting and thrust inference even during mine escape.

        # These were the constant actions in the basic demo, just spinning and shooting.
        #thrust = 0 <- How do the values scale with asteroid velocity vector?
        #turn_rate = 90 <- How do the values scale with asteroid velocity vector?
        
        # Answers: Asteroid position and velocity are split into their x,y components in a 2-element ?array each.
        # So are the ship position and velocity, and bullet position and velocity. 
        # Units appear to be meters relative to origin (where?), m/sec, m/sec^2 for thrust.
        # Everything happens in a time increment: delta_time, which appears to be 1/30 sec; this is hardcoded in many places.
        # So, position is updated by multiplying velocity by delta_time, and adding that to position.
        # Ship velocity is updated by multiplying thrust by delta time.
        # Ship position for this time increment is updated after the the thrust was applied.
        

        # My demonstration controller does not move the ship, only rotates it to shoot the nearest asteroid.
        # Goal: demonstrate processing of game state, fuzzy controller, intercept computation 
        # Intercept-point calculation derived from the Law of Cosines, see notes for details and citation.

        # Find the closest asteroid (disregards asteroid velocity)
        ship_pos_x = ship_state["position"][0]     # See src/kesslergame/ship.py in the KesslerGame Github
        ship_pos_y = ship_state["position"][1]       
        # Also find the "threat": the asteroid on a collision course that arrives soonest
        # (used for dodging; aiming still uses the nearest asteroid)
        ship_vx, ship_vy = ship_state["velocity"]
        target = None
        threat = None
        for a in game_state["asteroids"]:
            rx = a["position"][0] - ship_pos_x
            ry = a["position"][1] - ship_pos_y
            curr_dist = math.sqrt(rx**2 + ry**2)
            if target is None or curr_dist < target["dist"]:
                target = dict(aster=a, dist=curr_dist)
            # Relative velocity of the asteroid as seen from the ship
            vx = a["velocity"][0] - ship_vx
            vy = a["velocity"][1] - ship_vy
            v2 = vx**2 + vy**2
            if v2 < 1e-6:
                continue
            # Time until the asteroid is closest to the ship, and how close it gets
            t_close = -(rx*vx + ry*vy) / v2
            if t_close <= 0 or t_close > self.threat_horizon:
                continue
            cx = rx + vx*t_close
            cy = ry + vy*t_close
            miss = math.sqrt(cx**2 + cy**2)
            if miss < a["radius"] + self.threat_safety:
                if threat is None or t_close < threat["t"]:
                    threat = dict(aster=a, dist=curr_dist, t=t_close, cx=cx, cy=cy, miss=miss, clear=miss - a["radius"], vx=vx, vy=vy)
        if target is None:
            self.eval_frames += 1
            if self.enable_mines and frame < self.mine_escape_until:
                return self._active_mine_actions(ship_state, game_state, 0.0, 0.0, False, False)
            return 0.0, 0.0, False, False
        # target is now the nearest asteroid object. 
        # Calculate intercept time given ship & asteroid position, asteroid velocity vector, bullet speed (not direction).
        # Based on Law of Cosines calculation, see notes.
        
        # Side D of the triangle is given by target.dist. Need to get the asteroid-ship direction
        #    and the angle of the asteroid's current movement.
        # REMEMBER TRIG FUNCTIONS ARE ALL IN RADAINS!!!
        
        
        asteroid_ship_x = ship_pos_x - target["aster"]["position"][0]
        asteroid_ship_y = ship_pos_y - target["aster"]["position"][1]
        
        asteroid_ship_theta = math.atan2(asteroid_ship_y,asteroid_ship_x)
        
        asteroid_direction = math.atan2(target["aster"]["velocity"][1], target["aster"]["velocity"][0]) # Velocity is a 2-element array [vx,vy].
        my_theta2 = asteroid_ship_theta - asteroid_direction
        cos_my_theta2 = math.cos(my_theta2)
        # Need the speeds of the asteroid and bullet. speed * time is distance to the intercept point
        asteroid_vel = math.sqrt(target["aster"]["velocity"][0]**2 + target["aster"]["velocity"][1]**2)
        bullet_speed = 800 # Hard-coded bullet speed from bullet.py
        
        # Determinant of the quadratic formula b^2-4ac
        targ_det = (-2 * target["dist"] * asteroid_vel * cos_my_theta2)**2 - (4*(asteroid_vel**2 - bullet_speed**2) * (target["dist"]**2))
        
        # Combine the Law of Cosines with the quadratic formula for solve for intercept time. Remember, there are two values produced.
        intrcpt1 = ((2 * target["dist"] * asteroid_vel * cos_my_theta2) + math.sqrt(targ_det)) / (2 * (asteroid_vel**2 -bullet_speed**2))
        intrcpt2 = ((2 * target["dist"] * asteroid_vel * cos_my_theta2) - math.sqrt(targ_det)) / (2 * (asteroid_vel**2-bullet_speed**2))
        
        # Take the smaller intercept time, as long as it is positive; if not, take the larger one.
        if intrcpt1 > intrcpt2:
            if intrcpt2 >= 0:
                bullet_t = intrcpt2
            else:
                bullet_t = intrcpt1
        else:
            if intrcpt1 >= 0:
                bullet_t = intrcpt1
            else:
                bullet_t = intrcpt2
                
        # Calculate the intercept point. The work backwards to find the ship's firing angle my_theta1.
        # Velocities are in m/sec, so bullet_t is in seconds. Add one tik, hardcoded to 1/30 sec.
        intrcpt_x = target["aster"]["position"][0] + target["aster"]["velocity"][0] * (bullet_t+1/30)
        intrcpt_y = target["aster"]["position"][1] + target["aster"]["velocity"][1] * (bullet_t+1/30)

        
        my_theta1 = math.atan2((intrcpt_y - ship_pos_y),(intrcpt_x - ship_pos_x))
        
        # Lastly, find the difference betwwen firing angle and the ship's current orientation. BUT THE SHIP HEADING IS IN DEGREES.
        shooting_theta = my_theta1 - ((math.pi/180)*ship_state["heading"])
        
        # Wrap all angles to (-pi, pi)
        shooting_theta = (shooting_theta + math.pi) % (2 * math.pi) - math.pi
        
        # Pass the inputs to the rulebase and fire it
        shooting = self.shooting_sim
        
        shooting.input['bullet_time'] = bullet_t
        shooting.input['theta_delta'] = shooting_theta
        
        shooting.compute()
        
        # Get the defuzzified outputs
        turn_rate = shooting.output['ship_turn']
        
        if shooting.output['ship_fire'] >= 0:
            fire = True
        else:
            fire = False
        
        # Firing cancels respawn invulnerability, so hold fire while respawning,
        # unless no asteroid is within 250 m (then waiting just wastes time)
        if ship_state["is_respawning"] and target["dist"] < self.respawn_distance:
            fire = False
               
        # And return your three outputs to the game simulation. Controller algorithm complete.
        # Is the nearest asteroid in front of the ship (+1) or behind it (-1)?
        heading = math.radians(ship_state["heading"])
        dist = max(target["dist"], 1e-6)
        to_ast_x = (target["aster"]["position"][0] - ship_pos_x) / dist
        to_ast_y = (target["aster"]["position"][1] - ship_pos_y) / dist
        thrust_dist = target["dist"]
        closing_value = -((target["aster"]["velocity"][0] - ship_vx) * to_ast_x
                          + (target["aster"]["velocity"][1] - ship_vy) * to_ast_y)
        if threat is not None:
            # Danger direction: where the asteroid will be at closest approach
            # (moving away from it dodges sideways), blended with its current direction
            td = max(threat["dist"], 1e-6)
            if threat["miss"] > self.dodge_activation:
                dx, dy = threat["cx"]/threat["miss"], threat["cy"]/threat["miss"]
            else:
                # Head-on: dodge to one side, perpendicular to its path
                vs = math.sqrt(threat["vx"]**2 + threat["vy"]**2)
                dx, dy = -threat["vy"]/vs, threat["vx"]/vs
            dx += self.dodge_blend * (threat["aster"]["position"][0] - ship_pos_x) / td
            dy += self.dodge_blend * (threat["aster"]["position"][1] - ship_pos_y) / td
            n = max(math.sqrt(dx**2 + dy**2), 1e-6)
            to_ast_x, to_ast_y = dx/n, dy/n
        facing_value = math.cos(heading) * to_ast_x + math.sin(heading) * to_ast_y

        # First stage FIS
        threat_sim = self.threat_sim
        threat_sim.input['t_close'] = threat["t"] if threat is not None else 3.0
        threat_sim.input['clearance'] = min(max(threat["clear"], 0), 150) if threat is not None else 150
        threat_sim.compute()

        position_sim = self.position_sim
        position_sim.input['asteroid_dist'] = min(thrust_dist, 1300)
        position_sim.input['closing_speed'] = min(max(closing_value, 0), 400)
        position_sim.compute()

        # Second stage computation
        thrust_sim = self.thrust_sim
        thrust_sim.input['threat_level'] = threat_sim.output['threat_level']
        thrust_sim.input['proximity_level'] = position_sim.output['proximity_level']
        thrust_sim.input['facing'] = facing_value
        thrust_sim.compute()
        thrust = thrust_sim.output['ship_thrust']

        self.eval_frames += 1
        # Active mines take precedence, but fuzzy firing is always preserved.
        if self.enable_mines and frame < self.mine_escape_until:
            return self._active_mine_actions(ship_state, game_state, thrust, turn_rate, fire, False)
        drop_mine = self.mine_actions(ship_state, game_state, thrust, turn_rate)
        if drop_mine:
            return self._active_mine_actions(ship_state, game_state, thrust, turn_rate, fire, True)
        
        #DEBUG
        pass  # print(thrust, bullet_t, shooting_theta, turn_rate, fire)
        
        return thrust, turn_rate, fire, drop_mine

    @property
    def name(self) -> str:
        return "ScottDick Controller"