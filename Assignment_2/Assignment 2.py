import numpy as np
import gym
import time
from assignment2_utils import describe_env, get_action_description, describe_obs, simulate_episodes
import warnings

# Suppress the DeprecationWarning
warnings.filterwarnings("ignore", category=DeprecationWarning)

class QLearningAgent:
    def __init__(self, num_obs, num_actions, alpha=0.1, gamma=0.9, epsilon=0.1):
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = np.zeros((num_obs, num_actions))

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.num_actions)  # Explore
        else:
            return np.argmax(self.q_table[state])  # Exploit

    def train(self, env, episodes=1000):
        rewards_per_episode = []
        steps_per_episode = []
        cumulative_rewards = []

        for episode in range(episodes):
            state, _ = env.reset()
            total_reward = 0
            steps = 0
            done = False

            while not done:
                action = self.select_action(state)
                next_state, reward, done, _, _ = env.step(action)
                total_reward += reward
                steps += 1

                # Q-learning update
                best_next_action = np.argmax(self.q_table[next_state])
                td_target = reward + self.gamma * self.q_table[next_state][best_next_action]
                self.q_table[state][action] += self.alpha * (td_target - self.q_table[state][action])

                state = next_state

            rewards_per_episode.append(total_reward)
            steps_per_episode.append(steps)
            cumulative_rewards.append(np.mean(rewards_per_episode[-100:]))  # Average cumulative reward over the last 100 episodes

        return rewards_per_episode, steps_per_episode, cumulative_rewards

def simulate_episodes_with_delay(env, agent, num_episodes=3, delay=0.1):
    for _ in range(num_episodes):
        done = False
        state, _ = env.reset()
        describe_obs(state)
        env.render()
        while not done:
            # Select action based on trained policy
            action = agent.select_action(state)
            next_state, _, done, _, _ = env.step(action)
            state = next_state
            env.render()
            time.sleep(delay)  # Add delay to avoid unresponsive GUI
        time.sleep(1.0)  # Pause between episodes for clarity

# Initialize the Taxi environment
env = gym.make("Taxi-v3")

# Describe the environment
num_obs, num_actions = describe_env(env)

# Initialize Q-learning agent
agent = QLearningAgent(num_obs=num_obs, num_actions=num_actions)

# Train the agent and collect metrics
episodes = 1000  # or any desired number of episodes
rewards, steps, cumulative_rewards = agent.train(env, episodes=episodes)

# Report metrics
print("Training Metrics:")
print(f"Total Episodes: {episodes}")
print(f"Average Steps per Episode: {np.mean(steps):.2f}")
print(f"Average Return per Episode: {np.mean(rewards):.2f}")
print(f"Average Cumulative Reward per Episode: {np.mean(cumulative_rewards):.2f}")

# Simulate the trained agent with a small delay to avoid GUI unresponsiveness
env2 = gym.make("Taxi-v3", render_mode="human")
simulate_episodes_with_delay(env2, agent, num_episodes=5, delay=0.1)
