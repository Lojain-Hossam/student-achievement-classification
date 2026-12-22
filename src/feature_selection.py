"""
feature_selection.py
--------------------
Two families of feature selection:

A) FILTER methods  - score every feature alone, keep the ones above a threshold
                     (Spearman correlation and Mutual Information with the target).

B) WRAPPER method  - a GENETIC ALGORITHM searches for the best SUBSET of
                     features. Each individual is a binary chromosome:
                         1 = keep the feature, 0 = drop it
                     and its fitness is the cross-validation accuracy of a model trained
                     on the kept features. With 25 features there are 2^25 (33 million)
                     subsets, so brute force is impossible - exactly the situation
                     where a GA is useful.
"""
import random

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score

from config import SEED


# ======================================================================== A) filters
def filter_scores(X, y):
    """Spearman |r| and Mutual Information of every feature with the target."""
    spearman = X.corrwith(y, method="spearman").abs()
    mutual_info = pd.Series(mutual_info_classif(X, y, random_state=SEED), index=X.columns)
    return pd.DataFrame({"Spearman |r|": spearman, "Mutual information": mutual_info}
                        ).sort_values("Spearman |r|", ascending=False)


def select_by_correlation(scores, threshold=0.05):
    """Keep the features whose |Spearman r| with the target is above the threshold."""
    return list(scores.index[scores["Spearman |r|"] > threshold])


def select_by_mutual_info(scores, top_k=10):
    """Keep the top-k features by mutual information."""
    return list(scores["Mutual information"].sort_values(ascending=False).index[:top_k])


# ======================================================================== B) genetic algorithm
class GeneticFeatureSelector:
    """Genetic algorithm for feature selection, built with the usual 5 components:
         1. Population   2. Fitness   3. Selection (tournament)   4. Crossover   5. Mutation
       + elitism (the best individual is always copied to the next generation)."""

    def __init__(self, model, population_size=30, generations=25, mutation_rate=0.05,
                 tournament_k=3, feature_penalty=0.002, cv_folds=3, seed=SEED):
        self.model = model                      # the "judge" model used inside the fitness
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.tournament_k = tournament_k
        self.feature_penalty = feature_penalty  # small cost per kept feature
        self.cv_folds = cv_folds
        self.seed = seed
        self.cache = {}                         # chromosome -> fitness (avoid recomputing)
        self.history = []

    # ------------------------------------------------------------- 1. population
    def create_initial_population(self):
        return [[random.randint(0, 1) for _ in range(self.gene_length)]
                for _ in range(self.population_size)]

    # ------------------------------------------------------------- 2. fitness
    def accuracy(self, individual):
        key = tuple(individual)
        if key not in self.cache:
            features = [f for f, gene in zip(self.features, individual) if gene == 1]
            if not features:                    # an empty subset cannot predict anything
                self.cache[key] = 0.0
            else:
                self.cache[key] = cross_val_score(self.model, self.X[features], self.y,
                                                  cv=self.cv).mean()
        return self.cache[key]

    def calculate_fitness(self, individual):
        # accuracy minus a small penalty per feature: between two subsets with the same
        # accuracy, the smaller (simpler) one wins.
        return self.accuracy(individual) - self.feature_penalty * sum(individual)

    # ------------------------------------------------------------- 3. selection
    def selection_k(self, population):
        competitors = random.sample(population, self.tournament_k)
        return max(competitors, key=self.calculate_fitness)

    # ------------------------------------------------------------- 4. crossover
    def crossover(self, parent1, parent2):
        split_point = random.randint(1, self.gene_length - 1)
        return parent1[:split_point] + parent2[split_point:]

    # ------------------------------------------------------------- 5. mutation (bit flip)
    def mutation(self, individual):
        return [1 - gene if random.random() < self.mutation_rate else gene
                for gene in individual]

    # ------------------------------------------------------------- the evolutionary loop
    def fit(self, X, y, verbose=True):
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.X, self.y = X, y
        self.features = list(X.columns)
        self.gene_length = len(self.features)
        self.cv = StratifiedKFold(self.cv_folds, shuffle=True, random_state=self.seed)

        population = self.create_initial_population()
        for generation in range(1, self.generations + 1):
            elite = max(population, key=self.calculate_fitness)
            new_population = [elite]                         # elitism
            while len(new_population) < self.population_size:
                parent1 = self.selection_k(population)
                parent2 = self.selection_k(population)
                child = self.crossover(parent1, parent2)
                child = self.mutation(child)
                new_population.append(child)
            population = new_population

            best = max(population, key=self.calculate_fitness)
            self.history.append({
                "generation": generation,
                "best_accuracy": self.accuracy(best),
                "mean_accuracy": float(np.mean([self.accuracy(i) for i in population])),
                "n_features": sum(best),
            })
            if verbose and (generation % 5 == 0 or generation == 1):
                h = self.history[-1]
                print(f"Gen {generation:2d} | best CV accuracy {h['best_accuracy']:.4f} "
                      f"| {h['n_features']:2d} features | population mean "
                      f"{h['mean_accuracy']:.4f}")

        self.best_individual = best
        self.selected_features = [f for f, gene in zip(self.features, best) if gene == 1]
        return self
