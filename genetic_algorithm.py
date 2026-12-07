import random
import json
import statistics
from multiprocessing import Pool

from scott_dick_controller import DEFAULT_GENOME
from ga_evaluate import evaluate_controller
from ga_evaluate import validate

# Each gene's minimum and maximum allowed value in tuple format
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

# helper that creates random bounds based on limits
def create_individual():
    return [random.uniform(low, high) for low, high in GENE_BOUNDS]

# main creator of population (lineup ensures it can only improve or stay neutral)
def create_population():
    population = [DEFAULT_GENOME[:]]
    population += [mutate(DEFAULT_GENOME[:]) for _ in range(POPULATION_SIZE // 2)]
    while len(population) < POPULATION_SIZE:
        population.append(create_individual())
    return population

# determines winner from tourney
def tournament_selection(population, fitness_scores, k=3):
    candidates = random.sample(range(len(population)), k)
    winner = max(candidates, key=lambda i: fitness_scores[i])
    return population[winner][:]

# randomly weighted inheritence of genes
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

# self-explainable
def mutate(individual):
    for i, (low, high) in enumerate(GENE_BOUNDS):
        if random.random() < MUTATION_RATE:
            individual[i] += random.gauss(0, (high - low) * 0.10)
            individual[i] = max(low, min(high, individual[i]))
    return individual

# main function that runs and displays output of the genetic algorithm
def run_ga():
    population = create_population()

    best_individual = None
    best_fitness = float("-inf")

    pool = Pool()   # evaluate the population in parallel (one game per CPU core)

    for generation in range(GENERATIONS):
        # find the best individual this generation.
        fitness_scores = pool.map(evaluate_controller, population)
        generation_best = max(fitness_scores)
        best_index = fitness_scores.index(generation_best)

        if generation_best > best_fitness: # if better than best, make it the new best
            best_fitness = generation_best
            best_individual = population[best_index][:]

        print( # for us
            f"Generation {generation + 1}: "
            f"Best fitness = {generation_best:.2f}, "
            f"Overall best = {best_fitness:.2f}"
        )

        # creates new population but keeps best of current so that we can only improve
        ranked = sorted(zip(population, fitness_scores), key=lambda x: x[1], reverse=True)
        new_population = [individual[:] for individual, score in ranked[:ELITE_COUNT]]
        # create the rest of the next generation.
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

    # write the best
    result = {
        "fitness": best_fitness,
        "genes": best_individual,
        "validation_hand_tuned": hand_result,
        "validation_evolved": best_result
    }

    # Saved so the result can be copied into BEST_GENOME in scott_dick_controller.py.
    # Only copy it if validation_evolved beats validation_hand_tuned (unseen games).
    with open("best_genome.json", "w") as f:
        json.dump(result, f, indent=4)

    print("\nOptimization complete!")
    print("Best fitness :", best_fitness)
    print("Best genome  :", best_individual)
    print("Hand-tuned   :", hand_result)
    print("Evolved      :", best_result)


if __name__ == "__main__":
    random.seed(42)
    run_ga()