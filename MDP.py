# אור בן גלים, ת.ז: 212925937
#!/usr/bin/env python3
import sys
from math import gamma

import numpy as np
import matplotlib.pyplot as plt

ACTIONS = ['U', 'D', 'L', 'R']
DIRECTIONS = {
    'U': (-1, 0),
    'D': (1, 0),
    'L': (0, -1),
    'R': (0, 1)
}
POLICY_SYMBOL = {'U': '^', 'D': 'v', 'L': '<', 'R': '>'}

class MDP:
    def __init__(self, states, rewards, gamma=0.9, p=0.8):
        # states - מטריצת מרחב המצבים
        # rewards - מטריצת התגמולים
        # gamma - גאמא עבור נוסחת בלמן
        # p - ההסתברות שהפעולה המיועדת תתבצע
        self.states = states
        self.rewards = rewards
        self.gamma = gamma
        self.p = p
        self.rows, self.cols = states.shape

    def is_valid(self, row, col):
        return 0 <= row < self.rows and 0 <= col < self.cols and self.states[row, col] != 0

    def is_terminal(self, row, col):
        return self.states[row, col] == -1

    def actions(self, row, col):
        # בודק את התקינות ומחזיר את כל הפעולות האפשריות מקואורדינטה (row, col)
        if self.is_terminal(row, col): return []
        result = []
        for action in ACTIONS:
            row_dir, col_dir = DIRECTIONS[action]
            if self.is_valid(row + row_dir, col + col_dir): result.append(action)
        return result

    def transition(self, row, col, action):
        # מחזיר את ההסתברויות מעבר עבור פעולה מסוימת בקואורדינטה מסוימת
        row_dir, col_dir = DIRECTIONS[action]
        intended_direction = (row + row_dir, col + col_dir)
        if not self.is_valid(*intended_direction): return {}
        probabilities = {intended_direction: self.p}
        diagonal_probability = (1 - self.p) / 2
        if action in ['U', 'D']:
            diagonals = [(row + row_dir, col - 1), (row + row_dir, col + 1)]
        else:
            diagonals = [(row - 1, col + col_dir), (row + 1, col + col_dir)]
        for diagonal in diagonals:
            if self.is_valid(*diagonal):
                probabilities[diagonal] = probabilities.get(diagonal, 0) + diagonal_probability
            else:
                probabilities[intended_direction] += diagonal_probability
        return probabilities

def value_iteration(mdp: MDP, eps=1e-4):
    utility = mdp.rewards.copy()
    iterations = 0
    # לולאה שנמשכת עד שהשינוי בערכי התועלת קטן מאפסילון
    while True:
        delta = 0
        new_utility = utility.copy()
        for row in range(mdp.rows):
            for col in range(mdp.cols):
                if not mdp.is_valid(row, col) or mdp.is_terminal(row, col):
                    continue
                vals = []
                for action in mdp.actions(row, col):
                    transition = mdp.transition(row, col, action)
                    vals.append(sum(p * utility[s] for s, p in transition.items()))
                # מקבל את מקסימום סכומי ההסתברויות לפעולה מוכפל בגאמא יחד עם ערך התגמול הנוכחי
                new_utility[row, col] = mdp.rewards[row, col] + mdp.gamma * max(vals)
                delta = max(delta, abs(new_utility[row, col] - utility[row, col]))
        utility = new_utility
        iterations += 1
        if delta < eps: break
    return utility, extract_policy(mdp, utility), iterations

def policy_iteration(mdp: MDP, eps=1e-4):
    policy = {}
    # בחר בפעולה האפשרית הראשונה כדי להרכיב מנגנון ראשוני
    for row in range(mdp.rows):
        for col in range(mdp.cols):
            if mdp.is_valid(row, col) and not mdp.is_terminal(row, col):
                policy[(row, col)] = mdp.actions(row, col)[0]
    stats = []
    # לולאה שנמשכת עד שהמנגנון יציב
    while True:
        utility = mdp.rewards.copy()
        eval_iter = 0
        # Policy Evaluation
        while True:
            delta = 0
            new_utility = utility.copy()
            for (row, col), action in policy.items():
                transition = mdp.transition(row, col, action)
                new_utility[row, col] = mdp.rewards[row, col] + mdp.gamma * sum(p * utility[s] for s, p in transition.items())
                delta = max(delta, abs(new_utility[row, col] - utility[row, col]))
            utility = new_utility
            eval_iter += 1
            if delta < eps: break
        stats.append(eval_iter)
        stable = True
        # Policy Improvement
        for (row, col) in policy:
            best = policy[(row, col)]
            best_val = -1e9
            for action in mdp.actions(row, col):
                transition = mdp.transition(row, col, action)
                val = sum(p * utility[s] for s, p in transition.items())
                if val > best_val:
                    best_val = val
                    best = action
            if best != policy[(row, col)]:
                policy[(row, col)] = best
                stable = False
        if stable: break
    return utility, extract_policy(mdp, utility), stats

def extract_policy(mdp, utility):
    # מחלץ את המנגנון ומייצג אותו בעזרת סימבולים מתאימים
    policy = np.full(mdp.states.shape, ' ', dtype=object)
    for row in range(mdp.rows):
        for col in range(mdp.cols):
            if mdp.states[row, col] == 0: policy[row, col] = 'x'
            elif mdp.is_terminal(row, col): policy[row, col] = 'o'
            else:
                vals = {}
                for action in mdp.actions(row, col):
                    transition = mdp.transition(row, col, action)
                    vals[action] = sum(p * utility[s] for s, p in transition.items())
                maxv = max(vals.values())
                best = [action for action, val in vals.items() if abs(val - maxv) < 1e-6]
                policy[row, col] = '+' if len(best) > 1 else POLICY_SYMBOL[best[0]]
    return policy

def plot_values(mdp, utility, title, fname):
    # הדפס תצוגה
    utility_plot = utility.copy()
    for row in range(mdp.rows):
        for col in range(mdp.cols):
            if mdp.is_terminal(row, col):
                utility_plot[row, col] = 0.0

    maxAbsReward = np.max(abs(mdp.rewards))
    plt.imshow(utility_plot, vmin=-maxAbsReward, vmax=maxAbsReward, cmap='seismic')
    plt.colorbar()
    plt.title(title)
    plt.savefig(fname)
    plt.show()

def plot_policy(policy, title, fname):
    # מדפיס את המנגנון המתקבל
    rows, cols = policy.shape
    fig, ax = plt.subplots()

    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_xticks(range(cols + 1))
    ax.set_yticks(range(rows + 1))
    ax.grid(True)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])

    for row in range(rows):
        for col in range(cols):
            ax.text(
                col + 0.5,
                row + 0.5,
                policy[row, col],
                ha='center',
                va='center',
                fontsize=16
            )

    ax.set_title(title)
    plt.savefig(fname, bbox_inches='tight')
    plt.show()

def main():
    data = np.load(sys.argv[1])
    print(data['states'])
    print(data['rewards'])
    mdp = MDP(data['states'], data['rewards'])
    mode = sys.argv[2]
    if mode == 'ValueIteration':
        utility, policy, iterations = value_iteration(mdp)
        plot_values(mdp, utility, f"Value Iteration ({iterations})", "input1_2026a_p1_ValueIteration_Values_OrrBenGalim.jpg")
        plot_policy(policy, "Policy", "input1_2026a_ValueIteration_p1_Policy_OrrBenGalim.jpg")
    elif mode == 'PolicyIteration':
        utility, policy, stats = policy_iteration(mdp)
        plot_values(mdp, utility, "Policy Iteration", "input1_2026a_PolicyIteration_Values_OrrBenGalim.jpg")
        plot_policy(policy, "Policy", "input1_2026a_PolicyIteration_Policy_OrrBenGalim.jpg")
        plt.plot(stats)
        plt.xlabel('Policy Iteration')
        plt.ylabel('Value Eval Iterations')
        plt.savefig('input1_2026a_PolicyIteration_stats.jpg')
        plt.show()
        print(policy)

if __name__ == '__main__':
    main()
