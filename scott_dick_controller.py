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




class ScottDickController(KesslerController):
    
    
        
    def __init__(self):
        self.eval_frames = 0 #What is this?

        # self.targeting_control is the targeting rulebase, which is static in this controller.      
        # Declare variables
        bullet_time = ctrl.Antecedent(np.arange(0,1.0,0.002), 'bullet_time')
        theta_delta = ctrl.Antecedent(np.arange(-1*math.pi/30,math.pi/30,0.002), 'theta_delta') # Radians due to Python; step was 0.1 (only 3 points), now 0.002 for finer aim
        ship_turn = ctrl.Consequent(np.arange(-180,180,1), 'ship_turn') # Degrees due to Kessler
        ship_fire = ctrl.Consequent(np.arange(-1,1,0.1), 'ship_fire')
        
        #Declare fuzzy sets for bullet_time (how long it takes for the bullet to reach the intercept point)
        # Widened from 0.05/0.1 to 0.1/0.2 so 'S' (fire regardless of aim) covers asteroids up to ~80 m away
        bullet_time['S'] = fuzz.trimf(bullet_time.universe,[0,0,0.1])
        bullet_time['M'] = fuzz.trimf(bullet_time.universe, [0,0.1,0.2])
        bullet_time['L'] = fuzz.smf(bullet_time.universe,0.0,0.2)
        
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

        # ===== Thrust fuzzy system =====
        # (1) Declare variables
        #     inputs : distance to nearest asteroid (0-1300),
        #              facing = is that asteroid in front (+1) or behind (-1) the ship
        #     output : thrust (-300 to 300)
        asteroid_dist = ctrl.Antecedent(np.arange(0, 1301, 1), 'asteroid_dist')
        facing = ctrl.Antecedent(np.arange(-1, 1.01, 0.01), 'facing')
        ship_thrust = ctrl.Consequent(np.arange(-300, 301, 1), 'ship_thrust')

        # (2) Fuzzy sets for distance:
        #     near   = fully near below 50, not near beyond 120
        #     medium = peaks at 120, fades out at 50 and 300
        #     far    = starts at 120, fully far beyond 300
        asteroid_dist['near'] = fuzz.zmf(asteroid_dist.universe, 50, 120)
        asteroid_dist['medium'] = fuzz.trimf(asteroid_dist.universe, [50, 120, 300])
        asteroid_dist['far'] = fuzz.smf(asteroid_dist.universe, 120, 300)

        # Fuzzy sets for facing: 'behind' when negative, 'in_front' when positive,
        # blending smoothly between -0.3 and 0.3
        facing['behind'] = fuzz.zmf(facing.universe, -0.3, 0.3)
        facing['in_front'] = fuzz.smf(facing.universe, -0.3, 0.3)

        # Fuzzy sets for thrust: 'stop' stays below the ship's drag (80),
        # so the ship slows down and holds position
        ship_thrust['back'] = fuzz.trimf(ship_thrust.universe, [-300, -300, 0])
        ship_thrust['stop'] = fuzz.trimf(ship_thrust.universe, [-50, 0, 50])
        ship_thrust['forward'] = fuzz.trimf(ship_thrust.universe, [0, 300, 300])

        # (3) Rules:
        #     near and in front -> back away
        #     near and behind   -> move forward (away from it)
        #     medium            -> hold position
        #     far               -> hold position (charging toward far asteroids built up too much speed to stop)
        thrust_rule1 = ctrl.Rule(asteroid_dist['near'] & facing['in_front'], ship_thrust['back'])
        thrust_rule2 = ctrl.Rule(asteroid_dist['near'] & facing['behind'], ship_thrust['forward'])
        thrust_rule3 = ctrl.Rule(asteroid_dist['medium'], ship_thrust['stop'])
        thrust_rule4 = ctrl.Rule(asteroid_dist['far'], ship_thrust['stop'])

        # (4) Put the rules into a control system
        self.thrust_control = ctrl.ControlSystem([thrust_rule1, thrust_rule2, thrust_rule3, thrust_rule4])

        # Build the simulations once and reuse them every frame (much faster)
        self.shooting_sim = ctrl.ControlSystemSimulation(self.targeting_control)
        self.thrust_sim = ctrl.ControlSystemSimulation(self.thrust_control)

        
    def actions(self, ship_state: Dict, game_state: Dict) -> Tuple[float, float, bool]:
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
            if t_close <= 0 or t_close > 1.5:
                continue
            cx = rx + vx*t_close
            cy = ry + vy*t_close
            miss = math.sqrt(cx**2 + cy**2)
            if miss < a["radius"] + 20 + 15:
                if threat is None or t_close < threat["t"]:
                    threat = dict(aster=a, dist=curr_dist, t=t_close, cx=cx, cy=cy, miss=miss, vx=vx, vy=vy)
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
        if ship_state["is_respawning"] and target["dist"] < 250:
            fire = False
               
        # And return your three outputs to the game simulation. Controller algorithm complete.
        # Is the nearest asteroid in front of the ship (+1) or behind it (-1)?
        heading = math.radians(ship_state["heading"])
        dist = max(target["dist"], 1e-6)
        to_ast_x = (target["aster"]["position"][0] - ship_pos_x) / dist
        to_ast_y = (target["aster"]["position"][1] - ship_pos_y) / dist
        thrust_dist = target["dist"]
        if threat is not None:
            # Danger direction: where the asteroid will be at closest approach
            # (moving away from it dodges sideways), blended with its current direction
            td = max(threat["dist"], 1e-6)
            if threat["miss"] > 5:
                dx, dy = threat["cx"]/threat["miss"], threat["cy"]/threat["miss"]
            else:
                # Head-on: dodge to one side, perpendicular to its path
                vs = math.sqrt(threat["vx"]**2 + threat["vy"]**2)
                dx, dy = -threat["vy"]/vs, threat["vx"]/vs
            dx += 0.5 * (threat["aster"]["position"][0] - ship_pos_x) / td
            dy += 0.5 * (threat["aster"]["position"][1] - ship_pos_y) / td
            n = max(math.sqrt(dx**2 + dy**2), 1e-6)
            to_ast_x, to_ast_y = dx/n, dy/n
            # Treat a soon-arriving asteroid as "near" even if it is still far away
            thrust_dist = min(thrust_dist, threat["t"] * 250)
        facing_value = math.cos(heading) * to_ast_x + math.sin(heading) * to_ast_y

        thrust_sim = self.thrust_sim
        thrust_sim.input['asteroid_dist'] = thrust_dist
        thrust_sim.input['facing'] = facing_value
        thrust_sim.compute()
        thrust = thrust_sim.output['ship_thrust']

        drop_mine = False
        
        self.eval_frames +=1
        
        #DEBUG
        pass  # print(thrust, bullet_t, shooting_theta, turn_rate, fire)
        
        return thrust, turn_rate, fire, drop_mine

    @property
    def name(self) -> str:
        return "ScottDick Controller"