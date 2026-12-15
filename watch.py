import gymnasium as gym
from stable_baselines3 import PPO

# 1. Create the environment with 'human' render mode to open a live window
env = gym.make("HalfCheetah-v5", render_mode="human")

# 2. Load the best model saved by EvalCallback
# (Change to "ppo_halfcheetah" if you want the final timestep model instead)
model = PPO.load("ppo_halfcheetah")

# 3. Run 5 episodes so you can watch it walk
for episode in range(5):
  obs, info = env.reset()
  done = False
  total_reward = 0

  while not done:
    # deterministic=True removes random exploration noise for smooth walking
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    done = terminated or truncated

  print(f"Episode {episode + 1} Reward: {total_reward:.1f}")

env.close()
