from rewards.base_reward import BaseReward
from rewards.registry_utils import register_reward

@register_reward("carbon_emissions")
class CarbonEmissionsReward(BaseReward):
    def __init__(self, normalize_factor: float = 100.0):
        super().__init__()
        self.normalize_factor = normalize_factor

    def __call__(self, cluster_info, current_tasks, current_time):
        total_emissions_kg = 0.0
        for dc_info in cluster_info.get("datacenter_infos", {}).values():
            total_emissions_kg += dc_info.get("__common__", {}).get("carbon_emissions_kg", 0.0)
        total_emissions_kg += cluster_info.get("transmission_emissions_total_kg", 0.0)

        reward = -total_emissions_kg / self.normalize_factor
        self.last_reward = float(reward)
        return self.last_reward

    def get_last_value(self):
        return self.last_reward