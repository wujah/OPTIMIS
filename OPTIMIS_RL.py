# ==========================================
# M-INSPECT v4 - Cell 4
# RL Doctor training (resumable)
# ==========================================



import os
import re
import json
import glob
import time
import random
import shutil
import subprocess
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import gymnasium as gym
import matplotlib.pyplot as plt

from torchdiffeq import odeint as neuro_odeint
from IPython.display import clear_output

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv

SEED = 11
TOTAL_TIMESTEPS = 300000
CHECKPOINT_EVERY = 10000
FORCE_RESTART_RL = False

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_global_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

WEIGHTS_PATH = os.path.join(DIRS["models"], "optimis_cart_neuroode_drug_aware.pth")
SYNAPSE_EXE_DRIVE = os.path.join(DIRS["bin"], "cart_synapse.exe")
SYNAPSE_EXE_LOCAL = "./cart_synapse.exe"

RL_LOG_DIR = os.path.join(DIRS["logs"], "rl")
RL_CKPT_DIR = os.path.join(DIRS["checkpoints"], "rl")
RL_PLOT_DIR = os.path.join(DIRS["plots"], "rl")
RL_META_PATH = os.path.join(DIRS["meta"], "rl_training_state.json")

FINAL_MODEL_PATH = os.path.join(DIRS["models"], "optimis_rl_cart_doctor_v4_FINAL.zip")
INTERRUPT_MODEL_PATH = os.path.join(DIRS["models"], "optimis_rl_cart_doctor_v4_INTERRUPTED.zip")

os.makedirs(RL_LOG_DIR, exist_ok=True)
os.makedirs(RL_CKPT_DIR, exist_ok=True)
os.makedirs(RL_PLOT_DIR, exist_ok=True)

if not os.path.exists(WEIGHTS_PATH):
    raise FileNotFoundError(f"Could not find NeuroODE weights: {WEIGHTS_PATH}")

if not os.path.exists(SYNAPSE_EXE_DRIVE):
    raise FileNotFoundError(f"Could not find persistent synapse executable: {SYNAPSE_EXE_DRIVE}")

shutil.copy2(SYNAPSE_EXE_DRIVE, SYNAPSE_EXE_LOCAL)
os.chmod(SYNAPSE_EXE_LOCAL, 0o755)
print("Restored executable locally:", SYNAPSE_EXE_LOCAL)

class DrugAwareCARTNeuroODE(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, 3),
        )
        self.register_buffer(
            "scale",
            torch.tensor([5000.0, 500.0, 2000.0, 1.0, 1.0], dtype=torch.float32)
        )

    def forward(self, t, y):
        y_scaled = y / self.scale
        scaled_rates = self.net(y_scaled)
        macro_rates = scaled_rates * self.scale[:3]
        dfrac_dt = torch.zeros_like(y[..., 3:4])
        ddrug_dt = torch.zeros_like(y[..., 4:5])
        return torch.cat([macro_rates, dfrac_dt, ddrug_dt], dim=-1)

class CARTFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=64):
        super().__init__(observation_space, features_dim)
        obs_dim = observation_space.shape[0]
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, features_dim),
            nn.SiLU(),
        )

    def forward(self, observations):
        return self.net(observations)

def run_synapse_model(
    kbind_base: float,
    kunbind_base: float,
    dt: float,
    rec_inact: int,
    rec_act: int,
    drug: float,
    cytokines: float,
    exe_path: str = "./cart_synapse.exe",
) -> float:
    inp = f"{kbind_base} {kunbind_base} {dt} {rec_inact} {rec_act} {drug} {cytokines}\n"

    try:
        proc = subprocess.Popen(
            [exe_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        stdout, stderr = proc.communicate(input=inp, timeout=5)

        if proc.returncode != 0:
            print("Synapse model non-zero exit:", stderr)
            return float(rec_act)

        return float(stdout.strip())
    except Exception as e:
        print("Synapse model failed:", e)
        return float(rec_act)

class CARTDoctorEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, trained_neuroode, max_steps=50, synapse_exe="./cart_synapse.exe"):
        super().__init__()
        self.digital_twin = trained_neuroode
        self.digital_twin.eval()
        self.max_steps = max_steps
        self.synapse_exe = synapse_exe

        self.observation_space = gym.spaces.Box(
            low=-10.0, high=10.0, shape=(9,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(1,), dtype=np.float32
        )

        self.state = None
        self.prev_tumor = None
        self.prev_cytokines = None
        self.prev_dose = None
        self.patient_class = None
        self.kbind_base = None
        self.steps = 0

    def _sample_patient(self):
        self.patient_class = int(self.np_random.integers(0, 2))

        if self.patient_class == 1:
            self.kbind_base = float(self.np_random.normal(0.9, 0.05))
        else:
            self.kbind_base = float(self.np_random.normal(0.1, 0.02))

        start_tumor = float(self.np_random.normal(1000.0, 100.0))
        start_cart = float(self.np_random.normal(100.0, 10.0))
        start_cyto = max(0.0, float(self.np_random.normal(10.0, 3.0)))
        start_receptors = 0.0

        self.state = np.array(
            [start_tumor, start_cart, start_cyto, start_receptors],
            dtype=np.float32
        )

        self.prev_tumor = start_tumor
        self.prev_cytokines = start_cyto
        self.prev_dose = 0.0
        self.steps = 0

    def _get_obs(self):
        tumor, cart, cytokines, receptors = self.state
        delta_tumor = tumor - self.prev_tumor
        delta_cyto = cytokines - self.prev_cytokines
        step_frac = self.steps / float(self.max_steps)
        class_hint = float(self.patient_class)

        return np.array([
            tumor / 4000.0,
            cart / 1000.0,
            cytokines / 1500.0,
            receptors / 100.0,
            delta_tumor / 500.0,
            delta_cyto / 200.0,
            self.prev_dose,
            step_frac,
            class_hint,
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._sample_patient()
        return self._get_obs(), {}

    def _run_synapse(self, receptors, cytokines, drug_dose):
        rec_act = int(np.clip(receptors, 0, 100))
        rec_inact = max(0, 100 - rec_act)

        raw_new_receptors = run_synapse_model(
            kbind_base=self.kbind_base,
            kunbind_base=0.2,
            dt=1.0,
            rec_inact=rec_inact,
            rec_act=rec_act,
            drug=float(drug_dose),
            cytokines=float(cytokines),
            exe_path=self.synapse_exe,
        )

        new_receptors = 0.7 * float(receptors) + 0.3 * float(raw_new_receptors)
        return float(np.clip(new_receptors, 0.0, 100.0))

    def step(self, action):
        tumor, cart, cytokines, receptors = self.state

        raw_dose = float(np.clip(action[0], 0.0, 1.0))
        drug_dose = 0.7 * self.prev_dose + 0.3 * raw_dose

        new_receptors = self._run_synapse(receptors, cytokines, drug_dose)

        y0 = torch.tensor(
            [tumor, cart, cytokines, new_receptors / 100.0, drug_dose],
            dtype=torch.float32,
            device=DEVICE
        )

        with torch.no_grad():
            next_state = neuro_odeint(
                self.digital_twin,
                y0,
                torch.tensor([0.0, 1.0], dtype=torch.float32, device=DEVICE)
            )[-1]

        self.state = np.array([
            max(0.0, float(next_state[0].item())),
            max(0.0, float(next_state[1].item())),
            max(0.0, float(next_state[2].item())),
            float(new_receptors),
        ], dtype=np.float32)

        current_tumor = float(self.state[0])
        current_cyto = float(self.state[2])

        delta_tumor = float(self.prev_tumor - current_tumor)
        delta_cyto = float(current_cyto - self.prev_cytokines)

        reward = 0.0
        done = False

        reward -= current_tumor / 1500.0
        reward += np.clip(delta_tumor / 50.0, -2.0, 2.0)

        reward -= max(0.0, current_cyto - 200.0) / 50.0
        reward -= max(0.0, delta_cyto) / 100.0

        reward -= 0.05 * drug_dose
        reward -= 0.1 * abs(drug_dose - self.prev_dose)

        if current_cyto >= 500.0:
            reward -= 100.0
            done = True

        if current_tumor < 10.0 and current_cyto < 200.0:
            reward += 100.0
            done = True

        self.prev_tumor = current_tumor
        self.prev_cytokines = current_cyto
        self.prev_dose = drug_dose
        self.steps += 1

        if self.steps >= self.max_steps:
            done = True
            reward -= current_tumor / 500.0

        info = {
            "tumor": current_tumor,
            "cart": float(self.state[1]),
            "cytokines": current_cyto,
            "receptors": float(self.state[3]),
            "dose": float(drug_dose),
            "patient_class": int(self.patient_class),
        }

        return self._get_obs(), float(reward), done, False, info

class CohortPlotCallback(BaseCallback):
    def __init__(self, eval_env, eval_freq=10000, save_dir=None, num_patients=12, verbose=0):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.save_dir = save_dir
        self.num_patients = num_patients
        if self.save_dir is not None:
            os.makedirs(self.save_dir, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        rows = []

        for pid in range(self.num_patients):
            obs, _ = self.eval_env.reset(seed=1000 + pid)

            for day in range(self.eval_env.max_steps):
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = self.eval_env.step(action)

                rows.append({
                    "Patient_ID": pid,
                    "Day": day,
                    "Tumor": info["tumor"],
                    "CART": info["cart"],
                    "Cytokines": info["cytokines"],
                    "Receptors_Active": info["receptors"],
                    "Dasatinib_Dose": info["dose"],
                    "Aggressive": info["patient_class"],
                })

                if done or truncated:
                    break

        df = pd.DataFrame(rows)
        if df.empty:
            return True

        df["Cohort"] = np.where(df["Aggressive"] == 1, "Aggressive", "Standard")

        summary = df.groupby(["Day", "Cohort"]).agg(
            Tumor=("Tumor", "mean"),
            Cytokines=("Cytokines", "mean"),
            Receptors_Active=("Receptors_Active", "mean"),
            Dasatinib_Dose=("Dasatinib_Dose", "mean"),
        ).reset_index()

        clear_output(wait=True)
        fig, axes = plt.subplots(4, 1, figsize=(10, 14), sharex=True)
        fig.suptitle(f"M-INSPECT v4 RL | Step {self.num_timesteps}", fontsize=16, fontweight="bold")

        for cohort, sub in summary.groupby("Cohort"):
            axes[0].plot(sub["Day"], sub["Tumor"], label=cohort)
            axes[1].plot(sub["Day"], sub["Receptors_Active"], label=cohort)
            axes[2].plot(sub["Day"], sub["Cytokines"], label=cohort)
            axes[3].plot(sub["Day"], sub["Dasatinib_Dose"], label=cohort)

        axes[0].set_ylabel("Tumor")
        axes[0].set_title("Tumor Burden")
        axes[1].set_ylabel("Active Receptors")
        axes[1].set_title("Microscale Receptor Control")
        axes[2].set_ylabel("Cytokines")
        axes[2].set_title("Systemic Toxicity")
        axes[2].axhline(500, color="red", linestyle="--", label="Lethal Threshold")
        axes[3].set_ylabel("Dose")
        axes[3].set_xlabel("Day")
        axes[3].set_title("Dasatinib Policy")
        axes[3].set_ylim(-0.05, 1.05)

        for ax in axes:
            ax.legend()

        plt.tight_layout(rect=[0, 0.03, 1, 0.96])

        if self.save_dir:
            plot_path = os.path.join(self.save_dir, f"cohort_step_{self.num_timesteps}.png")
            plt.savefig(plot_path, dpi=150)
            print(f"Saved plot to: {plot_path}")

        plt.show()
        plt.close(fig)
        return True

def get_latest_rl_checkpoint(ckpt_dir, prefix="rl_model"):
    pattern = os.path.join(ckpt_dir, f"{prefix}_*_steps.zip")
    ckpts = glob.glob(pattern)
    if not ckpts:
        return None, 0

    def extract_steps(path):
        m = re.search(rf"{re.escape(prefix)}_(\d+)_steps\.zip$", os.path.basename(path))
        return int(m.group(1)) if m else -1

    ckpts = sorted(ckpts, key=extract_steps)
    latest = ckpts[-1]
    latest_steps = extract_steps(latest)
    return latest, latest_steps

def save_rl_state(model, total_target_steps):
    with open(RL_META_PATH, "w") as f:
        json.dump(
            {
                "num_timesteps": int(model.num_timesteps),
                "total_target_timesteps": int(total_target_steps),
                "saved_at_unix": time.time(),
            },
            f,
            indent=2
        )

digital_twin = DrugAwareCARTNeuroODE().to(DEVICE)
digital_twin.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
digital_twin.eval()
for param in digital_twin.parameters():
    param.requires_grad = False

print(f"Loaded drug-aware NeuroODE weights from {WEIGHTS_PATH}")

def make_env(trained_neuroode, rank, seed=0):
    def _init():
        env = CARTDoctorEnv(
            trained_neuroode=trained_neuroode,
            synapse_exe=SYNAPSE_EXE_LOCAL
        )
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    return _init

train_env = DummyVecEnv([make_env(digital_twin, rank=i, seed=SEED) for i in range(4)])
eval_env = Monitor(CARTDoctorEnv(trained_neuroode=digital_twin, synapse_exe=SYNAPSE_EXE_LOCAL))
plot_env = CARTDoctorEnv(trained_neuroode=digital_twin, synapse_exe=SYNAPSE_EXE_LOCAL)

eval_callback = EvalCallback(
    eval_env,
    best_model_save_path=RL_LOG_DIR,
    log_path=RL_LOG_DIR,
    eval_freq=10000,
    deterministic=True,
    render=False
)

plot_callback = CohortPlotCallback(
    eval_env=plot_env,
    eval_freq=10000,
    save_dir=RL_PLOT_DIR,
    num_patients=12
)

checkpoint_callback = CheckpointCallback(
    save_freq=CHECKPOINT_EVERY,
    save_path=RL_CKPT_DIR,
    name_prefix="rl_model",
    save_replay_buffer=False,
    save_vecnormalize=False,
)

callback_list = CallbackList([eval_callback, plot_callback, checkpoint_callback])

policy_kwargs = dict(
    features_extractor_class=CARTFeatureExtractor,
    features_extractor_kwargs=dict(features_dim=64),
    net_arch=dict(pi=[64, 64], vf=[64, 64]),
)

rl_doctor = None
already_done = 0

if not FORCE_RESTART_RL:
    latest_ckpt, latest_steps = get_latest_rl_checkpoint(RL_CKPT_DIR, prefix="rl_model")
    if latest_ckpt is not None:
        print(f"Resuming from RL checkpoint: {latest_ckpt}")
        rl_doctor = PPO.load(
            latest_ckpt,
            env=train_env,
            device=DEVICE,
            print_system_info=True,
        )
        already_done = int(rl_doctor.num_timesteps)

if rl_doctor is None:
    print("No RL checkpoint found. Starting fresh training run.")
    rl_doctor = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        clip_range=0.2,
        vf_coef=0.5,
        max_grad_norm=0.5,
        seed=SEED,
        policy_kwargs=policy_kwargs,
        verbose=1,
        device=DEVICE,
        tensorboard_log=os.path.join(RL_LOG_DIR, "tb"),
    )
    already_done = 0

remaining_timesteps = max(0, TOTAL_TIMESTEPS - already_done)

print(f"Target total timesteps : {TOTAL_TIMESTEPS}")
print(f"Already completed      : {already_done}")
print(f"Remaining to train     : {remaining_timesteps}")

save_rl_state(rl_doctor, TOTAL_TIMESTEPS)

if remaining_timesteps == 0:
    print("RL training already complete. Saving final copy.")
    rl_doctor.save(FINAL_MODEL_PATH)
    save_rl_state(rl_doctor, TOTAL_TIMESTEPS)
    print("Final model saved to:", FINAL_MODEL_PATH)
else:
    try:
        print("\nStarting/resuming RL training...")
        rl_doctor.learn(
            total_timesteps=remaining_timesteps,
            callback=callback_list,
            reset_num_timesteps=False,
            progress_bar=True,
        )

        rl_doctor.save(FINAL_MODEL_PATH)
        save_rl_state(rl_doctor, TOTAL_TIMESTEPS)
        print("\nTraining complete. Final RL model saved to:", FINAL_MODEL_PATH)

    except KeyboardInterrupt:
        print("\nRL training interrupted. Saving emergency checkpoint...")
        rl_doctor.save(INTERRUPT_MODEL_PATH)
        save_rl_state(rl_doctor, TOTAL_TIMESTEPS)
        print("Interrupted RL model saved to:", INTERRUPT_MODEL_PATH)
        raise

    except Exception as e:
        print("\nRL training crashed with error:", e)
        crash_path = os.path.join(DIRS["models"], "optimis_rl_cart_doctor_v4_CRASH.zip")
        rl_doctor.save(crash_path)
        save_rl_state(rl_doctor, TOTAL_TIMESTEPS)
        print("Crash RL model saved to:", crash_path)
        raise