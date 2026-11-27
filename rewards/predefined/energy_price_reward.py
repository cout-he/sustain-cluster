from rewards.base_reward import BaseReward
from rewards.registry_utils import register_reward
import numpy as np # Import numpy

@register_reward("energy_price")
class EnergyPriceReward(BaseReward):
    """
    Calculates a reward signal based on the total energy cost incurred
    across all datacenters during the simulation timestep.
    Penalizes higher costs.
    """
    def __init__(self, normalize_factor: float = 100.0):
        """
        Args:
            normalize_factor (float): A factor to divide the total cost by,
                                      scaling the reward. Adjust based on expected
                                      cost magnitudes per timestep. Defaults to 100.0.
        """
        super().__init__()
        # Use np.float64 for potentially higher precision if costs can be large
        self.normalize_factor = np.float64(normalize_factor) if normalize_factor != 0 else np.float64(1.0) # Avoid division by zero

    def __call__(self, cluster_info: dict, current_tasks: list, current_time):
        """
        Calculates the reward based on the actual total DC energy cost (USD)
        incurred across all datacenters during the simulation timestep.

        Args:
            cluster_info (dict): Dictionary containing simulation results with
                                 cluster_info["datacenter_infos"][dc_name]["__common__"]["energy_cost_USD"].
            current_tasks (list): List of tasks considered in this step.
            current_time: Current simulation time.

        Returns:
            float: Reward value (negative cost scaled by normalize_factor).
        """
        total_energy_cost_usd = np.float64(0.0)
        for dc_info in cluster_info.get("datacenter_infos", {}).values():
            total_energy_cost_usd += np.float64(
                dc_info.get("__common__", {}).get("energy_cost_USD", 0.0)
            )

        reward = -total_energy_cost_usd / self.normalize_factor
        self.last_reward = float(reward)
        return self.last_reward

    # def get_last_value(self):
    #     return self.last_reward