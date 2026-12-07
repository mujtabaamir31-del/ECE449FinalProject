# ECE 449 Intelligent Systems Engineering, Fall 2026 - Group 20 Project
# Members: Sai Raghava Chowdary Mallampalli, Yifei Wang Jr, Mujtaba Amir
# Genetic fuzzy tree controller for the Kessler Game (v2.4.0).
# Built on Dr. Scott Dick's demonstration controller (targeting FIS + intercept math).
#
# Fuzzy tree:
#   targeting FIS            -> turn_rate, fire
#   threat FIS, position FIS -> thrust FIS (2nd stage) -> thrust
#   threat level             -> mine FIS -> drop_mine
#   escape-turn FIS          -> turn_rate while fleeing a mine
# The membership-function parameters in the genome are tuned by the genetic algorithm
# at the bottom of this file:  python group20_controller.py ga

from kesslergame import KesslerController # In Eclipse, the name of the library is kesslergame, not src.kesslergame
from typing import Dict, Tuple
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import math
import numpy as np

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
    0.5, 250,
    120, 200,
    2, 4
]

# Genes 0-19: evolved by run_ga() below (see best_genome.json).
# Genes 20-23 (mine FIS) were added later and are hand-tuned.
# On 32 test games vs test_controller: evolved 7142 hits / 63 deaths, hand-tuned DEFAULT 6134 / 71.
# Mine genes loosened from (150, 230, 3, 5) so mines are used in most games:
# 49 mines in 32 games (was 14), still 32/32 wins (6369 hits vs 957).
BEST_GENOME = [47.35496204287006, 110.02642290860545, 121.86854273940207, 301.47837127764626, 34.7265794035354, 
               135.24323605461652, 0.32440140394076133, 0.6515129140985595, 0.3999628124452199, 1.499431615608769, 
               15.68174734963656, 70.30219737331458, 0.28216602167341553, 0.741726438936508, -0.33699415925022064, 
               0.32273897482879593, 0.1191443506215624, 0.3084465477664654, 0.502332251319624, 266.0860567698379,
               120, 200, 2, 4]
class Group20Controller(KesslerController):
    def __init__(self, genome=None, enable_mines=True, debug_mines=False):
        self.enable_mines = enable_mines
        self.debug_mines = debug_mines
        self.mine_requests = 0
        self.eval_frames = 0  # frames processed (for timing)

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
            dodge_blend, respawn_distance,
            gap_a, gap_b,
            mine_hits_a, mine_hits_b
        ) = genome

        near_start, near_end, far_start, far_end = sorted([near_start, near_end, far_start, far_end])
        gap_a, gap_b = sorted([gap_a, gap_b])
        mine_hits_a, mine_hits_b = sorted([mine_hits_a, mine_hits_b])
        self.threat_horizon = 1.5   # only asteroids arriving within 1.5 s are threats
        self.threat_safety = 35     # ...and passing within 35 m of the ship's edge (+radius)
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

        # Mine FIS (separate branch of the fuzzy tree):
        #   inputs : mine_hits   = asteroids predicted inside the blast when it goes off (3 s)
        #            nearest_gap = free space between the ship and the closest asteroid
        #            threat_level = output of the first-stage threat FIS (links the tree)
        #   output : mine_desire (> 0 -> drop a mine)
        mine_hits = ctrl.Antecedent(np.arange(0, 11, 1), 'mine_hits')
        nearest_gap = ctrl.Antecedent(np.arange(0, 301, 1), 'nearest_gap')
        mine_threat = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'threat_level')
        mine_desire = ctrl.Consequent(np.linspace(-1, 1, 101), 'mine_desire')
        mine_threat['low'] = fuzz.zmf(mine_threat.universe, level_a, level_b)
        mine_threat['high'] = fuzz.smf(mine_threat.universe, level_a, level_b)
        mine_hits['few'] = fuzz.zmf(mine_hits.universe, mine_hits_a, mine_hits_b)
        mine_hits['many'] = fuzz.smf(mine_hits.universe, mine_hits_a, mine_hits_b)
        nearest_gap['crowded'] = fuzz.zmf(nearest_gap.universe, gap_a, gap_b)
        nearest_gap['roomy'] = fuzz.smf(nearest_gap.universe, gap_a, gap_b)
        mine_desire['N'] = fuzz.trimf(mine_desire.universe, [-1, -1, 0])
        mine_desire['Y'] = fuzz.trimf(mine_desire.universe, [0, 1, 1])
        self.mine_control = ctrl.ControlSystem([
            # Worth it, room to escape, nothing about to hit us -> drop
            ctrl.Rule(mine_hits['many'] & nearest_gap['roomy'] & mine_threat['low'], mine_desire['Y']),
            # Too few asteroids to blow up -> don't waste a mine
            ctrl.Rule(mine_hits['few'], mine_desire['N']),
            # An asteroid is right next to us -> escaping the blast is too risky
            ctrl.Rule(nearest_gap['crowded'], mine_desire['N']),
            # An asteroid is on a collision course -> deal with that first
            ctrl.Rule(mine_threat['high'], mine_desire['N']),
        ])
        self.mine_sim = ctrl.ControlSystemSimulation(self.mine_control)

        # Escape-turn FIS: while fleeing a mine, line the ship's nose or tail up
        # with the escape direction (thrust only pushes along the heading).
        #   input : escape_err = angle from heading to the escape axis, folded to [-90, 90] deg
        #   output: escape_turn (deg/s)
        escape_err = ctrl.Antecedent(np.arange(-90, 91, 1), 'escape_err')
        escape_turn = ctrl.Consequent(np.arange(-180, 181, 1), 'escape_turn')
        escape_err['neg'] = fuzz.trimf(escape_err.universe, [-90, -90, 0])
        escape_err['zero'] = fuzz.trimf(escape_err.universe, [-20, 0, 20])
        escape_err['pos'] = fuzz.trimf(escape_err.universe, [0, 90, 90])
        escape_turn['right'] = fuzz.trimf(escape_turn.universe, [-180, -180, 0])
        escape_turn['none'] = fuzz.trimf(escape_turn.universe, [-60, 0, 60])
        escape_turn['left'] = fuzz.trimf(escape_turn.universe, [0, 180, 180])
        self.escape_control = ctrl.ControlSystem([
            ctrl.Rule(escape_err['neg'], escape_turn['right']),
            ctrl.Rule(escape_err['zero'], escape_turn['none']),
            ctrl.Rule(escape_err['pos'], escape_turn['left']),
        ])
        self.escape_sim = ctrl.ControlSystemSimulation(self.escape_control)

    def mine_decision(self, ship_state, game_state, threat_level):
        """Fuzzy decision whether to drop a mine at the ship's current position."""
        if (not self.enable_mines or not ship_state['can_deploy_mine']
                or ship_state['is_respawning'] or len(game_state['mines']) > 0
                or game_state['time_limit'] - game_state['time'] < 3.5):
            return False
        width, height = game_state['map_size']
        sx, sy = ship_state['position']
        fuse = 3.0        # mines explode 3 s after being dropped
        blast = 150.0     # blast radius
        hits = 0
        gap = 300.0
        for a in game_state['asteroids']:
            # Where will this asteroid be when the mine explodes? (map wraps around)
            fx = (a['position'][0] + a['velocity'][0] * fuse) % width
            fy = (a['position'][1] + a['velocity'][1] * fuse) % height
            if math.hypot(fx - sx, fy - sy) < blast + a['radius'] - 10:
                hits += 1
            gap = min(gap, math.hypot(a['position'][0] - sx, a['position'][1] - sy) - a['radius'] - ship_state['radius'])
        self.mine_sim.input['mine_hits'] = min(hits, 10)
        self.mine_sim.input['nearest_gap'] = min(max(gap, 0), 300)
        self.mine_sim.input['threat_level'] = threat_level
        self.mine_sim.compute()
        drop = bool(self.mine_sim.output['mine_desire'] > 0)
        if drop:
            self.mine_requests += 1
            if self.debug_mines:
                print(f"Mine at {game_state['time']:.1f}s: predicted hits={hits}, gap={gap:.0f}")
        return drop

    def actions(self, ship_state: Dict, game_state: Dict) -> Tuple[float, float, bool, bool]:
        """
        Method processed each time step by this controller.
        """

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
        # Live mines (ours or the enemy's) are dangers too: the blast reaches
        # 150 m + ship radius. Pick the one that explodes soonest.
        mine = None
        for m in game_state["mines"]:
            mdx = m["position"][0] - ship_pos_x
            mdy = m["position"][1] - ship_pos_y
            md = math.sqrt(mdx**2 + mdy**2)
            if md < 150 + 20 + 60 and (mine is None or m["remaining_time"] < mine["t"]):
                mine = dict(t=m["remaining_time"], d=md, dx=mdx, dy=mdy)

        # First stage FIS: how threatening is the asteroid on a collision course?
        threat_sim = self.threat_sim
        threat_sim.input['t_close'] = min(threat["t"], 3.0) if threat is not None else 3.0
        threat_sim.input['clearance'] = min(max(threat["clear"], 0), 150) if threat is not None else 150
        threat_sim.compute()
        asteroid_threat = threat_sim.output['threat_level']
        threat_level = asteroid_threat
        fleeing_mine = False

        # Same threat FIS for the mine (time until it explodes, distance to the
        # blast edge). The ship follows whichever danger is bigger, so the
        # same fuzzy thrust rules carry it out of the blast without ignoring asteroids.
        if mine is not None:
            threat_sim.input['t_close'] = min(mine["t"], 3.0)
            threat_sim.input['clearance'] = min(max(mine["d"] - 170, 0), 150)
            threat_sim.compute()
            mine_threat = threat_sim.output['threat_level']
            if mine_threat >= asteroid_threat:
                threat_level = mine_threat
                fleeing_mine = True
                if mine["d"] > 1:
                    to_ast_x, to_ast_y = mine["dx"] / mine["d"], mine["dy"] / mine["d"]
                else:
                    # Standing on the mine: treat it as behind us, so we move forward
                    to_ast_x, to_ast_y = -math.cos(heading), -math.sin(heading)
                thrust_dist = max(mine["d"] - 120, 0)   # "near" until well outside the blast
                closing_value = 0.0
        facing_value = math.cos(heading) * to_ast_x + math.sin(heading) * to_ast_y

        position_sim = self.position_sim
        position_sim.input['asteroid_dist'] = min(thrust_dist, 1300)
        position_sim.input['closing_speed'] = min(max(closing_value, 0), 400)
        position_sim.compute()

        # Second stage computation
        thrust_sim = self.thrust_sim
        thrust_sim.input['threat_level'] = threat_level
        thrust_sim.input['proximity_level'] = position_sim.output['proximity_level']
        thrust_sim.input['facing'] = facing_value
        thrust_sim.compute()
        thrust = thrust_sim.output['ship_thrust']

        # While fleeing a mine, steer so the escape direction is straight ahead or behind
        if fleeing_mine and mine["d"] < 170 + 30:
            away = math.degrees(math.atan2(-to_ast_y, -to_ast_x))
            err = (away - ship_state["heading"] + 180) % 360 - 180
            if err > 90:
                err -= 180      # closer to point the tail away and reverse
            elif err < -90:
                err += 180
            self.escape_sim.input['escape_err'] = err
            self.escape_sim.compute()
            turn_rate = self.escape_sim.output['escape_turn']

        self.eval_frames += 1
        drop_mine = self.mine_decision(ship_state, game_state, asteroid_threat)

        #DEBUG
        pass  # print(thrust, bullet_t, shooting_theta, turn_rate, fire)
        
        return thrust, turn_rate, fire, drop_mine

    @property
    def name(self) -> str:
        return "ECE 449 Group 20 Project - Mallampalli, Wang, Amir"

# ======================================================================
# Genetic algorithm (genetic fuzzy tree optimization)
#
# Usage (needs test_controller.py from the Kessler examples in the same folder):
#   python group20_controller.py ga         # evolve a genome -> best_genome.json
#   python group20_controller.py validate   # compare BEST_GENOME vs DEFAULT_GENOME
#
# Nothing below runs when the game imports this file as a controller.
# ======================================================================

import random
import json
from kesslergame import Scenario, TrainerEnvironment, GraphicsType

# Each gene's minimum and maximum allowed value
GENE_BOUNDS = [
    (20, 150),     # 0  Near asteroid threshold
    (70, 250),     # 1  End of near membership
    (70, 250),     # 2  Start of far membership
    (200, 500),    # 3  End of far membership
    (10, 100),     # 4  closing_speed: end of "slow" full membership
    (110, 300),    # 5  closing_speed: start of "fast" full membership
    (0.1, 0.45),   # 6  proximity_level low/high breakpoint A
    (0.55, 0.9),   # 7  proximity_level low/high breakpoint B
    (0.2, 1.0),    # 8  t_close: "soon" full membership ends
    (1.1, 2.5),    # 9  t_close: "late" full membership starts
    (5, 40),       # 10 clearance: "tight" full membership ends
    (50, 140),     # 11 clearance: "wide" full membership starts
    (0.1, 0.45),   # 12 threat_level low/high breakpoint A
    (0.55, 0.9),   # 13 threat_level low/high breakpoint B
    (-0.8, -0.05), # 14 facing breakpoint A
    (0.05, 0.8),   # 15 facing breakpoint B
    (0.05, 0.15),  # 16 Small bullet time
    (0.16, 0.4),   # 17 Medium bullet time
    (0.1, 1.0),    # 18 Dodge direction blending
    (100, 400),    # 19 Respawn firing distance
    (60, 200),     # 20 mine nearest_gap: "crowded" -> "roomy" start
    (140, 300),    # 21 mine nearest_gap: "roomy" full membership
    (1, 4),        # 22 mine_hits: "few" -> "many" start
    (3, 7),        # 23 mine_hits: "many" full membership
]

POPULATION_SIZE = 20
GENERATIONS = 12
ELITE_COUNT = 2
MUTATION_RATE = 0.10
CROSSOVER_RATE = 0.80

NUM_GAMES = 8              # training games per genome (more games = less overfitting)
NUM_VALIDATION_GAMES = 16  # unseen games used to check the result
NUM_ASTEROIDS = 10
MAP_SIZE = (1000, 800)
TIME_LIMIT = 60
BASE_SEED = 1000
VALIDATION_SEED = 9000

GAME_SETTINGS = {
    'perf_tracker': False,
    'graphics_type': GraphicsType.NoGraphics,
    'realtime_multiplier': 1,
    'graphics_obj': None,
    'frequency': 30
}


# ---------------- fitness evaluation ----------------

def create_scenario(seed):
    random.seed(seed)
    np.random.seed(seed)
    return Scenario(
        name=f"GA Evaluation {seed}",
        num_asteroids=NUM_ASTEROIDS,
        ship_states=[
            {'position': (400, 400), 'angle': 90, 'lives': 3, 'team': 1, 'mines_remaining': 3},
            {'position': (600, 400), 'angle': 90, 'lives': 3, 'team': 2, 'mines_remaining': 3},
        ],
        map_size=MAP_SIZE,
        seed=seed,
        time_limit=TIME_LIMIT,
        ammo_limit_multiplier=0,
        stop_if_no_ammo=False
    )


# Runs one game of our controller (with the given genome) vs test_controller
def run_one_game(genome, seed):
    from test_controller import TestController  # imported here so the controller alone needs no extra file
    py_state = random.getstate()
    np_state = np.random.get_state()
    try:
        scenario = create_scenario(seed)
        game = TrainerEnvironment(settings=GAME_SETTINGS.copy())
        score, perf_data = game.run(
            scenario=scenario,
            controllers=[Group20Controller(genome=genome), TestController()]
        )
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)

    candidate = score.teams[0]
    opponent = score.teams[1]
    return {
        "candidate_hits": candidate.asteroids_hit,
        "opponent_hits": opponent.asteroids_hit,
        "candidate_deaths": candidate.deaths,
        "opponent_deaths": opponent.deaths,
        "candidate_accuracy": candidate.accuracy,
        "opponent_accuracy": opponent.accuracy
    }


# Fitness of a genome = sum over NUM_GAMES training games
def evaluate_controller(genome):
    total_fitness = 0
    for game_number in range(NUM_GAMES):
        try:
            results = run_one_game(genome, BASE_SEED + game_number)
        except Exception:
            return -1e6  # a genome that crashes the game is the worst possible

        hits = results["candidate_hits"]
        opponent_hits = results["opponent_hits"]
        deaths = results["candidate_deaths"]
        accuracy = results["candidate_accuracy"]

        game_fitness = 10 * hits - 15 * deaths + 5 * (hits - opponent_hits)
        game_fitness += accuracy * 0.1  # break ties using accuracy
        total_fitness += game_fitness
    return total_fitness


# Plays NUM_VALIDATION_GAMES unseen games and returns the totals
def validate(genome):
    total_hits = 0
    total_opponent_hits = 0
    total_deaths = 0
    total_accuracy = 0
    for game_number in range(NUM_VALIDATION_GAMES):
        results = run_one_game(genome, VALIDATION_SEED + game_number)
        total_hits += results["candidate_hits"]
        total_opponent_hits += results["opponent_hits"]
        total_deaths += results["candidate_deaths"]
        total_accuracy += results["candidate_accuracy"]
    return {
        "candidate_hits": total_hits,
        "opponent_hits": total_opponent_hits,
        "deaths": total_deaths,
        "mean_accuracy": total_accuracy / NUM_VALIDATION_GAMES,
        "beats_test_controller": total_hits > total_opponent_hits
    }


# ---------------- genetic operators ----------------

def create_individual():
    return [random.uniform(low, high) for low, high in GENE_BOUNDS]


# Seeded with the hand-tuned genome and mutations of it, so the GA can only improve on it
def create_population():
    population = [DEFAULT_GENOME[:]]
    population += [mutate(DEFAULT_GENOME[:]) for _ in range(POPULATION_SIZE // 2)]
    while len(population) < POPULATION_SIZE:
        population.append(create_individual())
    return population


def tournament_selection(population, fitness_scores, k=3):
    candidates = random.sample(range(len(population)), k)
    winner = max(candidates, key=lambda i: fitness_scores[i])
    return population[winner][:]


# Blend crossover: each child gene is a random weighted mix of the parents' genes
def crossover(parent1, parent2):
    child1 = []
    child2 = []
    for g1, g2, (low, high) in zip(parent1, parent2, GENE_BOUNDS):
        alpha = random.random()
        c1 = alpha * g1 + (1 - alpha) * g2
        c2 = alpha * g2 + (1 - alpha) * g1
        child1.append(max(low, min(high, c1)))
        child2.append(max(low, min(high, c2)))
    return child1, child2


# Gaussian mutation, clipped to the gene bounds
def mutate(individual):
    for i, (low, high) in enumerate(GENE_BOUNDS):
        if random.random() < MUTATION_RATE:
            individual[i] += random.gauss(0, (high - low) * 0.10)
            individual[i] = max(low, min(high, individual[i]))
    return individual


# ---------------- main GA loop ----------------

def run_ga():
    from multiprocessing import Pool

    population = create_population()
    best_individual = None
    best_fitness = float("-inf")

    pool = Pool()  # evaluate the population in parallel (one genome per CPU core)

    for generation in range(GENERATIONS):
        fitness_scores = pool.map(evaluate_controller, population)
        generation_best = max(fitness_scores)
        best_index = fitness_scores.index(generation_best)

        if generation_best > best_fitness:
            best_fitness = generation_best
            best_individual = population[best_index][:]

        print(f"Generation {generation + 1}: "
              f"Best fitness = {generation_best:.2f}, "
              f"Overall best = {best_fitness:.2f}")

        # Elitism: the best genomes survive unchanged, so the best fitness never drops
        ranked = sorted(zip(population, fitness_scores), key=lambda x: x[1], reverse=True)
        new_population = [individual[:] for individual, score in ranked[:ELITE_COUNT]]

        while len(new_population) < POPULATION_SIZE:
            parent1 = tournament_selection(population, fitness_scores)
            parent2 = tournament_selection(population, fitness_scores)
            if random.random() < CROSSOVER_RATE:
                child1, child2 = crossover(parent1, parent2)
            else:
                child1, child2 = parent1[:], parent2[:]
            new_population.append(mutate(child1))
            if len(new_population) < POPULATION_SIZE:
                new_population.append(mutate(child2))

        population = new_population

    pool.close()
    pool.join()

    hand_result = validate(DEFAULT_GENOME)
    best_result = validate(best_individual)

    # Copy "genes" into BEST_GENOME only if validation_evolved beats validation_hand_tuned
    result = {
        "fitness": best_fitness,
        "genes": best_individual,
        "validation_hand_tuned": hand_result,
        "validation_evolved": best_result
    }
    with open("best_genome.json", "w") as f:
        json.dump(result, f, indent=4)

    print("\nOptimization complete!")
    print("Best fitness :", best_fitness)
    print("Best genome  :", best_individual)
    print("Hand-tuned   :", hand_result)
    print("Evolved      :", best_result)


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "ga":
        random.seed(42)
        run_ga()
    elif mode == "validate":
        print("BEST_GENOME   :", validate(BEST_GENOME))
        print("DEFAULT_GENOME:", validate(DEFAULT_GENOME))
    else:
        print("Usage: python group20_controller.py [ga | validate]")
