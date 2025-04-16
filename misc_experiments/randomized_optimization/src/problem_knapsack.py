import numpy as np

car_data = [
    {"carName": "F-Series", "weight": 6404, "price": 35640},
    {"carName": "Silverado", "weight": 6527, "price": 34295},
    {"carName": "Ram Pickup", "weight": 6490, "price": 37090},
    {"carName": "RAV4", "weight": 3648, "price": 28150},
    {"carName": "CR-V", "weight": 3488, "price": 31150},
    {"carName": "Rogue", "weight": 3441, "price": 27200},
    {"carName": "Camry", "weight": 3475, "price": 26840},
    {"carName": "Tundra", "weight": 5860, "price": 35950},
    {"carName": "Civic", "weight": 3077, "price": 22695},
    {"carName": "Tucson", "weight": 3466, "price": 25250},
    {"carName": "Sierra", "weight": 4500, "price": 32795},  # Chevrolet Sierra
    {"carName": "Escape", "weight": 3770, "price": 25885},  # Ford Escape
    {"carName": "Tacoma", "weight": 4360, "price": 27425},  # Toyota Tacoma
    {"carName": "HR-V", "weight": 3117, "price": 21520},  # Honda HR-V
    {"carName": "Compass", "weight": 3778, "price": 25310},  # Jeep Compass
    {"carName": "Palisade", "weight": 4432, "price": 34785},  # Hyundai Palisade
    {"carName": "CR-V Hybrid", "weight": 3519, "price": 34150},  # Honda CR-V Hybrid
    {"carName": "RAV4 Hybrid", "weight": 3726, "price": 31225},  # Toyota RAV4 Hybrid
    {"carName": "Accord", "weight": 3294, "price": 26700},  # Honda Accord
    {"carName": "Altima", "weight": 3381, "price": 25040},  # Nissan Altima
    {"carName": "Bronco Sport", "weight": 4061, "price": 27660},  # Ford Bronco Sport
    {"carName": "Passport", "weight": 4121, "price": 34890},  # Honda Passport
    {"carName": "Pilot", "weight": 4497, "price": 38790},  # Honda Pilot
    {"carName": "Telluride", "weight": 4478, "price": 34090},  # Kia Telluride
    {"carName": "Sorento", "weight": 4115, "price": 30490},  # Kia Sorento
    {"carName": "Highlander", "weight": 4397, "price": 36250},  # Toyota Highlander
    {"carName": "CX-5", "weight": 3579, "price": 27000},  # Mazda CX-5
    {"carName": "CX-9", "weight": 4093, "price": 34270},  # Mazda CX-9
    {"carName": "Outlander", "weight": 3617, "price": 25995},  # Mitsubishi Outlander
    {"carName": "Legacy", "weight": 3497, "price": 22850},  # Subaru Legacy
]


# Define the custom fitness function for the Knapsack problem
def knapsack_fitness(state, weights, values, max_weight):
    """
    Fitness function for the knapsack problem.
    Args:
        state (array): array of state values.
        weights (list): list of item weights.
        values (list): list of item values.
        max_weight (int): maximum weight capacity of the knapsack.
    Returns:
        int: total value of items in the knapsack.
    """
    total_weight = np.dot(state, weights)
    total_value = np.dot(state, values)
    if total_weight > max_weight:
        return 0
    else:
        return total_value
