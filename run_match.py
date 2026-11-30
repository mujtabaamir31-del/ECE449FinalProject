# Head-to-head: ScottDickController (team 1) vs TestController (team 2).
# Usage:
#   .venv/bin/python run_match.py          # with graphics window
#   .venv/bin/python run_match.py --fast   # no graphics, max speed
import sys
import time

from kesslergame import Scenario, KesslerGame, TrainerEnvironment, GraphicsType
from test_controller import TestController
from scott_dick_controller import ScottDickController

scenario = Scenario(name='Test Scenario',
                    num_asteroids=5,
                    ship_states=[
                        {'position': (400, 400), 'angle': 90, 'lives': 3, 'team': 1, "mines_remaining": 3},
                        {'position': (600, 400), 'angle': 90, 'lives': 3, 'team': 2, "mines_remaining": 3},
                    ],
                    map_size=(1000, 800),
                    time_limit=60,
                    ammo_limit_multiplier=0,
                    stop_if_no_ammo=False)

fast = "--fast" in sys.argv
settings = {'perf_tracker': True,
            'graphics_type': GraphicsType.NoGraphics if fast else GraphicsType.Tkinter,
            'realtime_multiplier': 1,
            'graphics_obj': None,
            'frequency': 30}
game = TrainerEnvironment(settings=settings) if fast else KesslerGame(settings=settings)

pre = time.perf_counter()
score, perf_data = game.run(scenario=scenario,
                            controllers=[ScottDickController(), TestController()])

print('Scenario eval time: ' + str(time.perf_counter() - pre))
print(score.stop_reason)
print('Teams:         ' + str([c.name for c in score.final_controllers]))
print('Asteroids hit: ' + str([team.asteroids_hit for team in score.teams]))
print('Deaths:        ' + str([team.deaths for team in score.teams]))
print('Accuracy:      ' + str([team.accuracy for team in score.teams]))
print('Mean eval time:' + str([team.mean_eval_time for team in score.teams]))
