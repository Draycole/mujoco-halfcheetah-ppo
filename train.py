import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import EvalCallback
from gymnasium.wrappers import RecordVideo

# Create HalfCheetah environment
env = gym.make("HalfCheetah-v5")
eval_env = gym.make("HalfCheetah-v5")

# Inspect the environment
print("=== HalfCheetah-v5 Environment ===")
print(f"Observation Space: {env.observation_space}")
print(f"  Shape: {env.observation_space.shape}")
print(f"Action Space: {env.action_space}")
print(f"  Shape: {env.action_space.shape}")
print(f"  Range: [{env.action_space.low[0]}, {env.action_space.high[0]}]")

# Set up evaluation callback
eval_callback = EvalCallback(
    eval_env,
    best_model_save_path="./best_cheetah/",
    log_path="./cheetah_eval_logs/",
    eval_freq=10000,
    n_eval_episodes=5,
    deterministic=True,
)

# Train PPO for 500,000 timesteps
print("\nTraining PPO on HalfCheetah for 500,000 timesteps...")
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    device="auto",
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    tensorboard_log="./cheetah_tb_logs/",
)
model.learn(total_timesteps=500_000, callback=eval_callback)

# Save model
model.save("ppo_halfcheetah")
print("Model saved as 'ppo_halfcheetah.zip'")

# Evaluate
mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10)
print(f"\nMean Reward: {mean_reward:.1f} +/- {std_reward:.1f}")

# Plot training curve
eval_results = np.load("./cheetah_eval_logs/evaluations.npz")
timesteps = eval_results["timesteps"]
results = eval_results["results"]
mean_rewards = np.mean(results, axis=1)

plt.figure(figsize=(10, 6))
plt.plot(timesteps, mean_rewards, linewidth=2, color="orange")
plt.fill_between(
    timesteps,
    mean_rewards - np.std(results, axis=1),
    mean_rewards + np.std(results, axis=1),
    alpha=0.2,
    color="orange",
)
plt.xlabel("Training Timesteps", fontsize=12)
plt.ylabel("Mean Episode Reward", fontsize=12)
plt.title("PPO Training Progress: HalfCheetah Locomotion", fontsize=14)
plt.legend(["Mean Reward"], fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("cheetah_training_curve.png", dpi=150)
plt.show()
print("Training curve saved as 'cheetah_training_curve.png'")

# Record video
video_env = RecordVideo(
    gym.make("HalfCheetah-v5", render_mode="rgb_array"),
    video_folder="./cheetah_videos/",
    name_prefix="trained_cheetah",
    episode_trigger=lambda x: True,
)

obs, info = video_env.reset()
done = False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = video_env.step(action)
    done = terminated or truncated

video_env.close()
print("Video saved in ./cheetah_videos/ folder")

eval_env.close()
env.close()