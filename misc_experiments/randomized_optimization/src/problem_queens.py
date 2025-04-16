"""
    Contains optimization problem helper functions for 8 Queens
"""


# Define alternative N-Queens fitness function for maximization problem
def queens_max(state):
    # Initialize counter
    fitness_score = 0
    # For all pairs of queens
    for i in range(len(state) - 1):
        for j in range(i + 1, len(state)):
            # If no attacks in any direction, then increment counter
            noattack = 1
            # Check for horizontal attacks
            noattack &= state[j] != state[i]
            # Check for diagnal up attacks
            noattack &= state[j] != state[i] + (j - i)
            # Check for diagnal down attacks
            noattack &= state[j] != state[i] - (j - i)
            fitness_score += noattack

    return fitness_score


def print_queens_board(state):
    grid = ""
    for r in range(8):
        for c in range(8):
            if c == state[r]:
                grid += "o "
            else:
                grid += ". "
        grid += "\n"


if __name__ == "__main__":
    # The following main function are for test and development purposes, not part of assignment
    state = [4, 0, 7, 3, 6, 2, 1, 5]
    print_queens_board(state)
    print(queens_max(state))
