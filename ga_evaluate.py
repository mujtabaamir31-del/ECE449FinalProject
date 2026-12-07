# ga_evaluate.py

import random
import numpy as np
from kesslergame import (Scenario, TrainerEnvironment, GraphicsType)

from scott_dick_controller import ScottDickController, DEFAULT_GENOME
from test_controller import TestController

NUM_GAMES = 8          # training games per genome (more games = less overfitting)
NUM_VALIDATION_GAMES = 16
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

# Creates the scenario
def create_scenario(seed):
    random.seed(seed)
    np.random.seed(seed)

    scenario = Scenario(
        name=f"GA Evaluation {seed}",
        num_asteroids=NUM_ASTEROIDS,
        ship_states=[
            {
                'position': (400, 400),
                'angle': 90,
                'lives': 3,
                'team': 1,
                'mines_remaining': 3
            },
            {
                'position': (600, 400),
                'angle': 90,
                'lives': 3,
                'team': 2,
                'mines_remaining': 3
            }
        ],
        map_size=MAP_SIZE,
        seed=seed,
        time_limit=TIME_LIMIT,
        ammo_limit_multiplier=0,
        stop_if_no_ammo=False
    )
    return scenario

# Runs one instance of a game with both controllers in the scenario
def run_one_game(genome, seed):
    py_state = random.getstate()
    np_state = np.random.get_state()

    try:
        scenario = create_scenario(seed)
        game = TrainerEnvironment(settings=GAME_SETTINGS.copy())
        score, perf_data = game.run(
            scenario=scenario,
            controllers=[
                ScottDickController(genome=genome), # our controller
                TestController() # the test controller that constantly rotates and has no thrust
            ]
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

# Runs a certain number of games given a genome for the controller and returns fitness
def evaluate_controller(genome):
    total_fitness = 0
    for game_number in range(NUM_GAMES): # game testing loop
        seed = BASE_SEED + game_number
        try:
            results = run_one_game(genome, seed) # run a singular test
        except Exception:
            return -1e6

        hits = results["candidate_hits"] # obtain results here
        opponent_hits = results["opponent_hits"]
        deaths = results["candidate_deaths"]
        accuracy = results["candidate_accuracy"]

        # Calculate fitness
        game_fitness = (10 * hits - 15 * deaths + 5 * (hits - opponent_hits))
        game_fitness += accuracy * 0.1 # break ties using accuracy.
        total_fitness += game_fitness
    return total_fitness # return sum of fitnesses across games for controller


# Runs the validation of 5 games against test with tie breaker of accuracy and returns data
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

if __name__ == "__main__":
    test_genome = DEFAULT_GENOME
    fitness = evaluate_controller(test_genome)
    print("\nTest fitness:", fitness)
    print("Validation:", validate(test_genome))