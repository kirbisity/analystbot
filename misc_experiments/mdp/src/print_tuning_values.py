output ='''
1e-1
0.0153 0.0339 0.0102 0.0146
-0.0696 -0.1397 0.0798 0.0794

1e-2
0.0340 0.0517 0.0129 0.0165
-0.1400 -0.1421 0.0798 0.0798

1e-3
0.0531 0.0900 0.0150 0.0182
-0.1408 -0.1408 0.0798 0.0798

1e-3
0.0531 0.0900 0.0150 0.0182
-0.1408 -0.1408 0.0798 0.0798

1e-4
0.0731 0.1359 0.0151 0.0198
-0.1407 -0.1407 0.0798 0.0798

1e-5
0.0898 0.1776 0.0153 0.0215
-0.1407 -0.1407 0.0798 0.0798

1e-6
0.1091 0.2179 0.0166 0.0226
-0.1407 -0.1407 0.0798 0.0798

1e-7
0.1284 0.2598 0.0177 0.0237
-0.1407 -0.1407 0.0798 0.0798
'''

frozen = False
lines = output.split("\n\n")
for line in lines:
    items = line.split()
    v = items[0]
    if frozen:
        timeVI = items[1]
        timePI = items[2]
        meanVI = items[5]
        meanPI = items[6]
    else:
        timeVI = items[3]
        timePI = items[4]
        meanVI = items[7]
        meanPI = items[8]
    print(f'\\textbf{{{v}}} & {timeVI} & {timePI} & {meanVI} & {meanPI} \\\\')


import matplotlib.pyplot as plt

# Initial epsilon value
epsilon = 1.0
# Epsilon decay rate
epsilon_decay = 0.9999
# Minimum epsilon value
min_epsilon = 0.01

# List to store epsilon values for plotting
epsilon_values = [epsilon]

num_episodes = 10000  # Total number of episodes

for _ in range(num_episodes):
    # Decay epsilon, but not below the minimum value
    epsilon = max(min_epsilon, epsilon * epsilon_decay)
    epsilon_values.append(epsilon)

plt.figure(figsize=(5, 5))
plt.plot(epsilon_values, label='Epsilon')
plt.title(f'Epsilon Decay Over Episodes epsilon_decay = {epsilon_decay}')
plt.xlabel('Episodes')
plt.ylabel('Epsilon Value')
plt.legend()
plt.grid(True)
plt.show()