"""Simulasi penjadwalan beban diskret dengan Q-learning tabular."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Appliance:
    name: str
    watts: float
    power_factor: float
    quantity: int
    priority: int
    intervals: tuple[tuple[int, int], ...]
    protected: bool = False

    @property
    def active_power(self) -> float:
        return self.watts * self.quantity

    @property
    def apparent_power(self) -> float:
        return self.active_power / self.power_factor


def clock_label(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def interval_mask(intervals, step_minutes=15):
    """Gabungan interval [mulai, selesai), termasuk lintas tengah malam."""
    times = np.arange(0, 1440, step_minutes)
    mask = np.zeros(len(times), dtype=bool)
    for start, end in intervals:
        if not (0 <= start < 1440 and 0 <= end <= 1440):
            raise ValueError("Jam mulai harus 00:00–23:45 dan jam selesai 00:00–24:00.")
        if start % step_minutes or end % step_minutes:
            raise ValueError("Jam harus mengikuti resolusi 15 menit.")
        if start == end:
            raise ValueError("Jam mulai dan selesai harus berbeda. Gunakan 00:00–24:00 untuk sehari penuh.")
        if start < end:
            mask |= (times >= start) & (times < end)
        else:
            mask |= (times >= start) | (times < end)
    return mask


class HomeEnvironment:
    """Satu hari representatif. Batas kapasitas memakai jumlah VA konservatif."""

    def __init__(self, appliances, capacity_va=900.0, tariff=1352.0):
        self.appliances = tuple(appliances)
        self.capacity_va = float(capacity_va)
        self.tariff = float(tariff)
        self.step_minutes = 15
        self.dt = self.step_minutes / 60
        self.steps = 96
        self._validate()
        self.powers = np.array([a.active_power for a in self.appliances])
        self.va = np.array([a.apparent_power for a in self.appliances])
        self.weights = np.array([2 ** (a.priority - 1) for a in self.appliances])
        self.bits = 1 << np.arange(len(self.appliances))
        self.requested = np.column_stack([
            interval_mask(a.intervals) for a in self.appliances
        ])
        self.request_masks = self.requested.astype(int) @ self.bits
        self.actions = np.arange(1 << len(self.appliances))
        self.action_on = ((self.actions[:, None] & self.bits) > 0).astype(int)
        self.action_watts = self.action_on @ self.powers
        self.action_va = self.action_on @ self.va
        protected_bits = sum(int(bit) for bit, a in zip(self.bits, self.appliances) if a.protected)
        self.feasible = []
        for slot, requested_mask in enumerate(self.request_masks):
            requested_mask = int(requested_mask)
            required = requested_mask & protected_bits
            if self.action_va[required] > self.capacity_va + 1e-9:
                label = clock_label(slot * self.step_minutes)
                raise ValueError(
                    f"Pada {label}, beban wajib ON berjumlah {self.action_va[required]:.1f} VA "
                    f"dan melebihi {self.capacity_va:.0f} VA. Sesuaikan jadwal, daya, atau pilihan wajib ON."
                )
            # Semua permintaan dilayani ketika kapasitas cukup.
            if self.action_va[requested_mask] <= self.capacity_va + 1e-9:
                feasible = np.array([requested_mask], dtype=int)
            else:
                valid = (
                    ((self.actions | requested_mask) == requested_mask)
                    & ((self.actions & required) == required)
                    & (self.action_va <= self.capacity_va + 1e-9)
                )
                feasible = self.actions[valid]
            self.feasible.append(feasible)
        self.rewards = []
        for slot, feasible in enumerate(self.feasible):
            unserved = self.requested[slot] - self.action_on[feasible]
            service_penalty = 10 * (unserved @ self.weights) * self.dt
            costs = self.action_watts[feasible] / 1000 * self.dt * self.tariff
            reference_cost = max(self.tariff * self.capacity_va / 1000, 1.0)
            self.rewards.append(-service_penalty - 0.1 * costs / reference_cost)

    def _validate(self):
        if not 1 <= len(self.appliances) <= 10:
            raise ValueError("Aktifkan 1 sampai 10 jenis beban.")
        if not np.isfinite(self.capacity_va) or self.capacity_va <= 0:
            raise ValueError("Batas VA harus positif.")
        if not np.isfinite(self.tariff) or self.tariff < 0:
            raise ValueError("Tarif harus bernilai nol atau positif.")
        names = [a.name.strip() for a in self.appliances]
        if any(not name for name in names) or len(names) != len(set(names)):
            raise ValueError("Nama beban aktif harus terisi dan berbeda satu sama lain.")
        for appliance in self.appliances:
            if not np.isfinite(appliance.watts) or appliance.watts <= 0:
                raise ValueError(f"Daya {appliance.name} harus positif.")
            if not 0 < appliance.power_factor <= 1:
                raise ValueError(f"Faktor daya {appliance.name} harus lebih dari 0 sampai 1.")
            if appliance.quantity < 1 or int(appliance.quantity) != appliance.quantity:
                raise ValueError("Jumlah unit harus berupa bilangan bulat positif.")
            if appliance.priority not in range(1, 6):
                raise ValueError("Prioritas harus 1–5. Angka 5 paling tinggi.")
            if not 1 <= len(appliance.intervals) <= 2:
                raise ValueError("Setiap beban aktif harus memiliki satu atau dua interval.")

    def switching_counts(self, slot, previous_action):
        if slot == 0:
            return np.zeros(len(self.feasible[slot]), dtype=int)
        continuous_request = int(self.request_masks[slot] & self.request_masks[slot - 1])
        return np.array([
            ((int(action) ^ previous_action) & continuous_request).bit_count()
            for action in self.feasible[slot]
        ])

    def reward_vector(self, slot, previous_action):
        return self.rewards[slot] - 0.25 * self.switching_counts(slot, previous_action)


class QLearningAgent:
    def __init__(self, env, learning_rate=0.15, gamma=0.95, seed=42):
        if not 0 < learning_rate <= 1 or not 0 <= gamma <= 1:
            raise ValueError("Learning rate harus (0, 1] dan gamma harus [0, 1].")
        self.env = env
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.q_table = {}

    def values(self, slot, previous_action):
        state = (slot, previous_action)
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(self.env.feasible[slot]), dtype=float)
        return self.q_table[state]

    def greedy_index(self, slot, previous_action):
        values = self.values(slot, previous_action)
        tied = np.flatnonzero(values == values.max())
        # Pemecah nilai Q seri memakai reward langsung, lalu urutan mask.
        rewards = self.env.reward_vector(slot, previous_action)
        return int(tied[np.argmax(rewards[tied])])

    def train(self, episodes=2000, progress: Callable | None = None):
        if int(episodes) != episodes or episodes < 1:
            raise ValueError("Jumlah episode harus bilangan bulat positif.")
        history = []
        for episode in range(episodes):
            epsilon = 0.02 + 0.98 * (1 - episode / max(episodes - 1, 1)) ** 2
            previous_action = 0
            total_reward = 0.0
            total_cost = 0.0
            for slot in range(self.env.steps):
                values = self.values(slot, previous_action)
                if self.rng.random() < epsilon:
                    index = int(self.rng.integers(len(values)))
                else:
                    index = self.greedy_index(slot, previous_action)
                action = int(self.env.feasible[slot][index])
                reward = float(self.env.reward_vector(slot, previous_action)[index])
                target = reward
                if slot + 1 < self.env.steps:
                    target += self.gamma * self.values(slot + 1, action).max()
                values[index] += self.learning_rate * (target - values[index])
                previous_action = action
                total_reward += reward
                total_cost += self.env.action_watts[action] / 1000 * self.env.dt * self.env.tariff
            history.append((episode + 1, total_reward, total_cost, epsilon))
            if progress is not None and ((episode + 1) % max(1, episodes // 100) == 0 or episode + 1 == episodes):
                progress((episode + 1) / episodes)
        return pd.DataFrame(history, columns=["Episode", "Reward", "Biaya (Rp)", "Epsilon"])

    def evaluate(self):
        actions = []
        previous_action = 0
        for slot in range(self.env.steps):
            index = self.greedy_index(slot, previous_action)
            action = int(self.env.feasible[slot][index])
            actions.append(action)
            previous_action = action
        return build_results(self.env, np.array(actions))


def build_results(env, actions):
    on = env.action_on[actions].astype(bool)
    baseline_w = env.requested @ env.powers
    optimized_w = on @ env.powers
    baseline_va = env.requested @ env.va
    optimized_va = on @ env.va
    baseline_energy = baseline_w / 1000 * env.dt
    optimized_energy = optimized_w / 1000 * env.dt
    starts = [clock_label(slot * env.step_minutes) for slot in range(env.steps)]
    ends = [clock_label((slot + 1) * env.step_minutes) for slot in range(env.steps)]
    profile = pd.DataFrame({
        "Mulai": starts, "Selesai": ends,
        "Daya awal (W)": baseline_w, "Daya Q-learning (W)": optimized_w,
        "VA awal": baseline_va, "VA Q-learning": optimized_va,
        "Energi awal (kWh)": baseline_energy, "Energi Q-learning (kWh)": optimized_energy,
        "Biaya awal (Rp)": baseline_energy * env.tariff,
        "Biaya Q-learning (Rp)": optimized_energy * env.tariff,
        "Awal melebihi batas": baseline_va > env.capacity_va + 1e-9,
    })
    schedule = profile[["Mulai", "Selesai"]].copy()
    for index, appliance in enumerate(env.appliances):
        schedule[appliance.name] = np.where(
            on[:, index], "ON", np.where(env.requested[:, index], "OFF · dibatasi", "OFF · di luar jadwal")
        )
    schedule["Total W"] = optimized_w
    schedule["Total VA"] = optimized_va
    schedule["Biaya (Rp)"] = optimized_energy * env.tariff
    duration_rows = []
    interval_rows = []
    for index, appliance in enumerate(env.appliances):
        requested_hours = float(env.requested[:, index].sum() * env.dt)
        served_hours = float(on[:, index].sum() * env.dt)
        duration_rows.append({
            "Beban": appliance.name, "Prioritas": appliance.priority,
            "Daya/unit (W)": appliance.watts, "Jumlah": appliance.quantity,
            "PF": appliance.power_factor, "Total VA beban": appliance.apparent_power,
            "Diminta (jam/hari)": requested_hours, "ON (jam/hari)": served_hours,
            "Tidak terlayani (jam/hari)": requested_hours - served_hours,
            "Layanan (%)": 100 * served_hours / requested_hours if requested_hours else 100.0,
        })
        padded = np.r_[False, on[:, index], False].astype(int)
        for start, end in zip(np.flatnonzero(np.diff(padded) == 1), np.flatnonzero(np.diff(padded) == -1)):
            interval_rows.append({
                "Beban": appliance.name, "Mulai ON": clock_label(int(start) * env.step_minutes),
                "Selesai ON": clock_label(int(end) * env.step_minutes),
                "Durasi (jam)": float((end - start) * env.dt),
            })
    return {
        "profile": profile, "schedule": schedule, "duration": pd.DataFrame(duration_rows),
        "intervals": pd.DataFrame(interval_rows, columns=["Beban", "Mulai ON", "Selesai ON", "Durasi (jam)"]),
        "on": on,
    }
