import calendar
import os
import json
import numpy as np
import pandas as pd
import psychrolib as psy

# Set the unit system for psychrolib
psy.SetUnitSystem(psy.SI)

_WEATHER_CACHE = {}

class CoherentNoise:
    """Class to add coherent noise to the data.

        Args:
            base (List[float]): Base data
            weight (float): Weight of the noise to be added
            desired_std_dev (float, optional): Desired standard deviation. Defaults to 0.1.
            scale (int, optional): Scale. Defaults to 1.
    """
    def __init__(self, base, weight, desired_std_dev=0.1, scale=1):
        """Initialize CoherentNoise class

        Args:
            base (List[float]): Base data
            weight (float): Weight of the noise to be added
            desired_std_dev (float, optional): Desired standard deviation. Defaults to 0.1.
            scale (int, optional): Scale. Defaults to 1.
        """
        self.base = base
        self.weight = weight
        self.desired_std_dev = desired_std_dev
        self.scale = scale
        
    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed)


    def generate(self, n_steps):
        """
        Generate coherent noise 

        Args:
            n_steps (int): Length of the data to generate.

        Returns:
            numpy.ndarray: Array of generated coherent noise.
        """
        steps = self.rng.normal(loc=0, scale=self.scale, size=n_steps)
        random_walk = np.cumsum(self.weight * steps)
        normalized_noise = (random_walk / np.std(random_walk)) * self.desired_std_dev
        return self.base + normalized_noise


# Function to normalize a value v given a minimum and a maximum
def normalize(v, min_v, max_v):
    """Function to normalize values

    Args:
        v (float): Value to be normalized
        min_v (float): Lower limit
        max_v (float): Upper limit

    Returns:
        float: Normalized value
    """
    return (v - min_v)/(max_v - min_v)

# Function to generate cosine and sine values for a given hour and day
def sc_obs(current_hour, current_day, days_in_year=365):
    """Generate sine and cosine of the hour and day

    Args:
        current_hour (int): Current hour of the day
        current_day (int): Current day of the year
        days_in_year (int, optional): Number of days in the year (365 or 366).

    Returns:
        List[float]: Sine and cosine of the hour and day
    """
    # Normalize and round the current hour and day
    two_pi = np.pi * 2

    norm_hour = round(current_hour/24, 3) * two_pi
    norm_day = round((current_day)/float(days_in_year), 3) * two_pi
    
    # Calculate cosine and sine values for the current hour and day
    cos_hour = np.cos(norm_hour)*0.5 + 0.5
    sin_hour = np.sin(norm_hour)*0.5 + 0.5
    cos_day = np.cos(norm_day)*0.5 + 0.5
    sin_day = np.sin(norm_day)*0.5 + 0.5
    
    return [cos_hour, sin_hour, cos_day, sin_day]

class Time_Manager():
    """
    Class to manage the time dimension over an episode and handle termination
    based on simulation duration.

    Args:
        init_day (int, optional): Initial day of the year (0-364). Defaults to 0.
        timezone_shift (int, optional): Timezone shift in hours from UTC. Defaults to 0.
        duration_days (int, optional): Maximum duration of an episode in days.
                                       If None, the episode runs indefinitely (or until
                                       another termination condition is met). Defaults to None.
    """
    def __init__(self, init_day=0, timezone_shift=0, duration_days=None, simulation_year=None):
        """Initialize the Time_Manager class."""
        self.start_day_config = init_day # Store the configured initial day
        self.timezone_shift = timezone_shift
        self.duration_days = duration_days
        self.simulation_year = simulation_year
        self.days_in_year = (
            366 if (simulation_year is not None and calendar.isleap(int(simulation_year))) else 365
        )
        self.timestep_per_hour = 4 # 15-minute timesteps

        # Internal state variables initialized in reset()
        self.day = 0
        self.hour = 0
        self.current_timestep_in_year = 0 # Overall timestep within the year
        self.episode_step_counter = 0
        self.max_episode_timesteps = None

    def reset(self, init_day=None, init_hour=None, seed=None):
        """
        Resets the time manager to a specific day and hour, and resets the
        episode step counter.

        Args:
            init_day (int, optional): Day to start from (0-364). Defaults to the value
                                      provided during initialization.
            init_hour (int, optional): Hour to start from (0-23). Defaults to 0, adjusted
                                       by timezone_shift if not specified otherwise.
            seed (int, optional): Random seed (not used directly here but kept for consistency).

        Returns:
            list: Sine and cosine features for the initial hour and day.
        """
        if seed is not None:
            # We don't use rng here directly, but good practice if needed later
            pass

        # Use provided init day/hour or default to configured start day / 0 hour
        self.day = init_day if init_day is not None else self.start_day_config
        # Default to 0 hour unless specified, timezone_shift is not applied here anymore
        # The user should provide the desired starting hour directly.
        self.hour = init_hour if init_hour is not None else 0

        # Ensure day and hour are within valid ranges
        self.day = int(self.day) % self.days_in_year # Wrap around year if needed
        self.hour = int(self.hour) % 24

        # Calculate the absolute timestep within the year
        self.current_timestep_in_year = int(self.day * 24 * self.timestep_per_hour + self.hour * self.timestep_per_hour)

        # Reset episode duration tracking
        self.episode_step_counter = 0
        if self.duration_days is not None:
            self.max_episode_timesteps = self.duration_days * 24 * self.timestep_per_hour
        else:
            self.max_episode_timesteps = None # Run indefinitely

        # Return initial time features
        return sc_obs(self.hour, self.day, self.days_in_year)


    def step(self):
        """
        Advances the time by one timestep (15 minutes) and checks for episode termination
        based on duration.

        Returns:
            int: Current day of the year (0-364 or 0-365 in leap years).
            float: Current hour of the day (0.0 - 23.75).
            list: Sine and cosine features for the current hour and day.
            bool: Done flag (True if episode duration reached, False otherwise).
        """
        # Increment counters
        self.current_timestep_in_year += 1
        self.episode_step_counter += 1

        # Advance time
        self.hour += 1.0 / self.timestep_per_hour
        if self.hour >= 24.0:
            self.hour = 0.0
            self.day += 1
            if self.day >= self.days_in_year: # Wrap day around the year
                self.day = 0
                # Also wrap the absolute timestep if needed, although less critical usually
                self.current_timestep_in_year = 0

        # Check for termination based on duration
        done = False
        if self.max_episode_timesteps is not None:
            if self.episode_step_counter >= self.max_episode_timesteps:
                done = True

        # Return current day, hour, time features, and done flag
        return self.day, self.hour, sc_obs(self.hour, self.day, self.days_in_year), done

    def get_current_state(self):
        """Return current day, hour, time features, and done flag without advancing."""
        done = False
        if self.max_episode_timesteps is not None:
            if self.episode_step_counter >= self.max_episode_timesteps:
                done = True
        return self.day, self.hour, sc_obs(self.hour, self.day, self.days_in_year), done


# Class to manage carbon intensity data
class CI_Manager():
    """Manager of the carbon intensity data.

    Args:
        filename (str, optional): Filename of the carbon intensity data. Defaults to ''.
        location (str, optional): Location identifier. Defaults to 'NYIS'.
        init_day (int, optional): Initial day of the episode. Defaults to 0.
        future_steps (int, optional): Number of steps of the CI forecast. Defaults to 4.
        weight (float, optional): Weight value for coherent noise. Defaults to 0.1.
        desired_std_dev (float, optional): Desired standard deviation for coherent noise. Defaults to 5.
        timezone_shift (int, optional): Shift for the timezone. Defaults to 0.
    """
    def __init__(self, location, simulation_year=2020, init_day=0, future_steps=4, weight=0.1, desired_std_dev=5, timezone_shift=0):
        """Initialize the CI_Manager class.

        Args:
            filename (str, optional): Filename of the carbon intensity data. Defaults to ''.
            location (str, optional): Location identifier. Defaults to 'NYIS'.
            init_day (int, optional): Initial day of the episode. Defaults to 0.
            future_steps (int, optional): Number of steps of the CI forecast. Defaults to 4.
            weight (float, optional): Weight value for coherent noise. Defaults to 0.1.
            desired_std_dev (float, optional): Desired standard deviation for coherent noise. Defaults to 5.
            timezone_shift (int, optional): Shift for the timezone. Defaults to 0.
        """
        self.location = location
        self.simulation_year = simulation_year
        self.init_day = init_day
        self.future_steps = future_steps
        self.weight = weight
        self.desired_std_dev = desired_std_dev
        self.timezone_shift = timezone_shift

        self.timestep_per_hour = 4
        self.time_steps_day = 24 * self.timestep_per_hour
        
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # Obtain the parent directory of the current script
        parent_dir = os.path.dirname(script_dir)
        
        filename = f"data/carbon_intensity/{location}/{simulation_year}/{location}_{simulation_year}_hourly.csv"
        
        # Join the parent directory with the filename
        filename = os.path.join(parent_dir, filename)
        
        if not os.path.exists(filename):
            raise FileNotFoundError(f"CI file not found: {filename}")

        df = pd.read_csv(filename)
        df["Datetime (UTC)"] = pd.to_datetime(df["Datetime (UTC)"])
        df = df.sort_values("Datetime (UTC)").reset_index(drop=True)

        if "Carbon Intensity gCO₂eq/kWh (direct)" not in df.columns:
            raise ValueError("Expected column missing: 'Carbon Intensity gCO₂eq/kWh (direct)'")

        self.carbon_data = df["Carbon Intensity gCO₂eq/kWh (direct)"].values
        # assert len(self.carbon_data) == 8760, "Expected 8760 hourly values."

        self._interpolate()
        self.coherent_noise = CoherentNoise(base=0, weight=weight, desired_std_dev=desired_std_dev)

    def _interpolate(self):
        # Exact 15-minute UTC grid: index h*4 + q corresponds to hour h + 0.25*q
        n = len(self.carbon_data)
        x = np.arange(n + 1)
        fp = np.append(self.carbon_data, self.carbon_data[0])
        x_interp = np.arange(n * self.timestep_per_hour) / float(self.timestep_per_hour)
        smooth = np.interp(x_interp, x, fp)
        self.carbon_smooth = smooth
        self.original_data = self.carbon_smooth.copy()

    def reset(self, init_day=None, init_hour=None, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.coherent_noise.seed(seed)
        
        day = init_day if init_day is not None else self.init_day
        hour = init_hour if init_hour is not None else 0
        self.time_step = (day * self.time_steps_day + hour * self.timestep_per_hour) % len(self.original_data)

        self.carbon_smooth = self.original_data
        window = np.take(
            self.carbon_smooth,
            np.arange(self.time_step, self.time_step + 30 * self.time_steps_day),
            mode="wrap",
        )
        max_30d = np.max(window)
        min_30d = np.min(window)
        self.norm_carbon = (self.carbon_smooth - min_30d) / (max_30d - min_30d + 1e-8)

        return self._get_state()

    def step(self):
        self.time_step = (self.time_step + 1) % len(self.carbon_smooth)
        return self._get_state()

    def _get_state(self):
        c = self.carbon_smooth[self.time_step]
        norm = self.norm_carbon[self.time_step]
        forecast = np.take(
            self.norm_carbon,
            np.arange(self.time_step + 1, self.time_step + 1 + self.future_steps),
            mode="wrap",
        )
        return norm, forecast, c

    def get_current_state(self):
        return self._get_state()

    def get_current_ci(self, norm=True):
        if norm:
            return self.norm_carbon[self.time_step]
        else:
            return self.carbon_smooth[self.time_step]


    def get_forecast_ci(self):
        return self.norm_carbon[self.time_step + 1:self.time_step + 1 + self.future_steps]

    def get_n_past_ci(self, n):
        return self.norm_carbon[max(0, self.time_step - n):self.time_step]

def load_weather_data(weather_file):
    """
    Reads weather data from a JSON file and converts it into a Pandas DataFrame.
    
    Args:
        weather_file (str): Path to the weather JSON file.
    
    Returns:
        pd.DataFrame: DataFrame containing hourly weather data.
    """
    with open(weather_file, 'r') as f:
        weather_data = json.load(f)

    # Extract timestamps and data variables
    hourly_data = weather_data["hourly"]
    
    # Convert to Pandas DataFrame
    df = pd.DataFrame({
        "time": pd.to_datetime(hourly_data["time"]),
        "temperature_2m": hourly_data["temperature_2m"],
        "relative_humidity_2m": hourly_data["relative_humidity_2m"],
        "cloudcover": hourly_data["cloudcover"],
        "windspeed_10m": hourly_data["windspeed_10m"]
    })

    return df

# Class to manage weather data

class Weather_Manager():
    def __init__(self, location='US-NY-NYIS', simulation_year=2023, init_day=0, weight=0.02, desired_std_dev=0.75, timezone_shift=0, elevation=27.0, debug=False, add_noise=False, roll_days_max=0):
        self.location = location
        self.simulation_year = simulation_year
        self.init_day = init_day
        self.weight = weight
        self.desired_std_dev = desired_std_dev
        self.timezone_shift = timezone_shift
        self.elevation = elevation
        self.debug = debug
        self.add_noise = add_noise
        self.roll_days_max = roll_days_max

        self.timestep_per_hour = 4
        self.time_steps_day = self.timestep_per_hour * 24
        
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # Obtain the parent directory of the current script
        parent_dir = os.path.dirname(script_dir)
        
        filename = f"data/weather/{self.location}/{self.simulation_year}.json"
        
        # Join the parent directory with the filename
        filename = os.path.join(parent_dir, filename)

        # Load weather data (cached per location & year to avoid recomputing psychrolib wet-bulb)
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Weather data file not found: {filename}")
        cache_key = (self.location, int(self.simulation_year))
        if cache_key in _WEATHER_CACHE:
            cached = _WEATHER_CACHE[cache_key]
            self.file_utc_offset_hours = cached["file_utc_offset_hours"]
            self.elevation = cached["elevation"]
            self.weather_df = cached["weather_df"]
            self.temperature_data = cached["temperature_data"].copy()
            self.humidity_data = cached["humidity_data"].copy()
            self.cloudcover_data = cached["cloudcover_data"].copy()
            self.windspeed_data = cached["windspeed_data"].copy()
            self.wet_bulb_data = cached["wet_bulb_data"].copy()
            self.min_temp, self.max_temp = -30.0, 55.0
            self.min_wb_temp, self.max_wb_temp = -30.0, 50.0
            self.norm_temp_data = normalize(self.temperature_data, self.min_temp, self.max_temp)
            self.norm_wet_bulb_data = normalize(self.wet_bulb_data, self.min_wb_temp, self.max_wb_temp)
        else:
            self.weather_df = self._load_weather_data(filename)
            # Interpolate to simulation timestep (15 min)
            self._interpolate_weather_data()
            _WEATHER_CACHE[cache_key] = {
                "file_utc_offset_hours": self.file_utc_offset_hours,
                "elevation": self.elevation,
                "weather_df": self.weather_df,
                "temperature_data": self.temperature_data.copy(),
                "humidity_data": self.humidity_data.copy(),
                "cloudcover_data": self.cloudcover_data.copy(),
                "windspeed_data": self.windspeed_data.copy(),
                "wet_bulb_data": self.wet_bulb_data.copy(),
            }

        # Prepare noise and base arrays
        self.coherent_noise = CoherentNoise(base=0, weight=self.weight, desired_std_dev=self.desired_std_dev)

        self.original_temp_data = self.temperature_data.copy()
        self.original_wb_data = self.wet_bulb_data.copy()

    def _load_weather_data(self, file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)

        # Open-Meteo JSON hourly timestamps are stored in the file's local timezone
        # indicated by utc_offset_seconds. Roll hourly series by -offset_hours so that
        # index h corresponds to UTC hour h (reading local hour h + offset_hours).
        utc_offset_seconds = raw.get("utc_offset_seconds", 0)
        offset_hours = int(round(utc_offset_seconds / 3600.0))
        self.file_utc_offset_hours = offset_hours
        if "elevation" in raw and raw["elevation"] is not None:
            self.elevation = float(raw["elevation"])

        temp = np.roll(np.asarray(raw["hourly"]["temperature_2m"], dtype=float), -offset_hours)
        rh = np.roll(np.asarray(raw["hourly"]["relative_humidity_2m"], dtype=float), -offset_hours)
        cc = np.roll(np.asarray(raw["hourly"]["cloudcover"], dtype=float), -offset_hours)
        ws = np.roll(np.asarray(raw["hourly"]["windspeed_10m"], dtype=float), -offset_hours)

        # Compute psychrometric wet-bulb temperature from dry-bulb temp, relative humidity, and site elevation
        atm_pressure = psy.GetStandardAtmPressure(self.elevation)
        rh_frac = np.clip(rh / 100.0, 0.01, 1.0)
        wb_hourly = np.array(
            [
                psy.GetTWetBulbFromRelHum(float(np.clip(t_c, -40.0, 60.0)), float(r), atm_pressure)
                for t_c, r in zip(temp, rh_frac)
            ],
            dtype=float,
        )

        df = pd.DataFrame({
            "time": pd.to_datetime(raw["hourly"]["time"]),
            "temperature_2m": temp,
            "relative_humidity_2m": rh,
            "wet_bulb_2m": wb_hourly,
            "cloudcover": cc,
            "windspeed_10m": ws,
        })

        return df

    def _interpolate_weather_data(self):
        # Exact 15-minute UTC grid: index h*4 + q corresponds to hour h + 0.25*q
        n = len(self.weather_df)
        x = np.arange(n + 1)
        new_x = np.arange(n * self.timestep_per_hour) / float(self.timestep_per_hour)

        def _interp_cyclic(values):
            arr = np.asarray(values, dtype=float)
            return np.interp(new_x, x, np.append(arr, arr[0]))

        self.temperature_data = _interp_cyclic(self.weather_df["temperature_2m"])
        self.humidity_data = _interp_cyclic(self.weather_df["relative_humidity_2m"])
        self.cloudcover_data = _interp_cyclic(self.weather_df["cloudcover"])
        self.windspeed_data = _interp_cyclic(self.weather_df["windspeed_10m"])
        self.wet_bulb_data = _interp_cyclic(self.weather_df["wet_bulb_2m"])

        # Normalize temperature and wet bulb without clipping sub-zero winter temperatures
        self.min_temp, self.max_temp = -30.0, 55.0
        self.min_wb_temp, self.max_wb_temp = -30.0, 50.0
        self.norm_temp_data = normalize(self.temperature_data, self.min_temp, self.max_temp)
        self.norm_wet_bulb_data = normalize(self.wet_bulb_data, self.min_wb_temp, self.max_wb_temp)

    # Function to reset the time step and return the weather at the first time step
    def reset(self, init_day=None, init_hour=None, seed=None, add_noise=None, roll_days_max=None):
        """Reset Weather_Manager to a specific initial UTC day and hour.

        Args:
            init_day (int, optional): UTC day of year (0-indexed) to start from.
            init_hour (int, optional): UTC hour (0-23) to start from.
            seed (int, optional): Random seed (used only when add_noise or roll_days_max > 0).
            add_noise (bool, optional): Override self.add_noise for this episode.
            roll_days_max (int, optional): Override self.roll_days_max for this episode.

        Returns:
            tuple: Temperature, normalized temperature, wet bulb temperature, normalized wet bulb temperature.
        """
        day = init_day if init_day is not None else self.init_day
        hour = init_hour if init_hour is not None else 0
        self.time_step = (day * self.time_steps_day + hour * self.timestep_per_hour) % len(self.original_temp_data)

        use_noise = self.add_noise if add_noise is None else add_noise
        max_roll = self.roll_days_max if roll_days_max is None else roll_days_max

        if not self.debug:
            self.temperature_data = self.original_temp_data.copy()
            self.wet_bulb_data = self.original_wb_data.copy()

            if use_noise:
                self.coherent_noise.seed(seed)
                coh_noise = self.coherent_noise.generate(len(self.original_temp_data))
                self.temperature_data = self.temperature_data + coh_noise
                self.wet_bulb_data = self.wet_bulb_data + coh_noise

            if max_roll and max_roll > 0:
                rng = np.random.default_rng(seed)
                num_roll_days = int(rng.integers(0, max_roll))
                self.temperature_data = np.roll(self.temperature_data, num_roll_days * self.time_steps_day)
                self.wet_bulb_data = np.roll(self.wet_bulb_data, num_roll_days * self.time_steps_day)

            self.temperature_data = np.clip(self.temperature_data, self.min_temp, self.max_temp)
            temp_window = np.take(
                self.temperature_data,
                np.arange(self.time_step, self.time_step + 30 * self.time_steps_day),
                mode="wrap",
            )
            max_30_days = np.max(temp_window)
            min_30_days = np.min(temp_window)
            self.norm_temp_data = (self.temperature_data - min_30_days) / (max_30_days - min_30_days + 1e-8)

            self.wet_bulb_data = np.clip(self.wet_bulb_data, self.min_wb_temp, self.max_wb_temp)
            self.norm_wet_bulb_data = self.wet_bulb_data
        else:
            # Use a fixed temperature for debugging and wet bulb temperature
            self.temperature_data = np.ones_like(self.original_temp_data) * 30
            self.norm_temp_data = np.ones_like(self.original_temp_data) * 0.5
            self.wet_bulb_data = np.ones_like(self.original_wb_data) * 25
            self.norm_wet_bulb_data = self.wet_bulb_data

        n = len(self.temperature_data)
        self._current_temp = self.temperature_data[self.time_step]
        self._next_temp = self.temperature_data[(self.time_step + 1) % n]
        self._current_norm_temp = self.norm_temp_data[self.time_step]
        self._next_norm_temp = self.norm_temp_data[(self.time_step + 1) % n]
        self._current_wet_bulb = self.wet_bulb_data[self.time_step]
        self._current_norm_wet_bulb = self.norm_wet_bulb_data[self.time_step]

        return self._current_temp, self._current_norm_temp, self._current_wet_bulb, self._current_norm_wet_bulb

    def get_current_state(self):
        return self._current_temp, self._current_norm_temp, self._current_wet_bulb, self._current_norm_wet_bulb

    # Function to advance the time step and return the weather at the new time step
    def step(self):
        """Step on the Weather_Manager

        Returns:
            tuple: Current temperature, normalized temperature, wet bulb temperature, normalized wet bulb temperature.
        """
        n = len(self.temperature_data)
        self.time_step = (self.time_step + 1) % n

        self._current_temp = self.temperature_data[self.time_step]
        self._next_temp = self.temperature_data[(self.time_step + 1) % n]
        self._current_norm_temp = self.norm_temp_data[self.time_step]
        self._next_norm_temp = self.norm_temp_data[(self.time_step + 1) % n]
        self._current_wet_bulb = self.wet_bulb_data[self.time_step]
        self._current_norm_wet_bulb = self.norm_wet_bulb_data[self.time_step]

        return self._current_temp, self._current_norm_temp, self._current_wet_bulb, self._current_norm_wet_bulb
    
    def get_current_temperature(self):
        return self._current_norm_temp
    
    def get_next_temperature(self):
        return self._next_norm_temp
    
    def get_n_next_temperature(self, n):
        return self.norm_temp_data[self.time_step+1:self.time_step+1+n]
    
    def get_current_wet_bulb(self):
        return self._current_wet_bulb


class ElectricityPrice_Manager:
    def __init__(self, location, simulation_year, timezone_shift=0):
        self.location = location
        self.simulation_year = simulation_year
        self.timezone_shift = timezone_shift
        self.prices = None
        self.index = 0
        self._load_data()

    def _load_data(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # Obtain the parent directory of the current script
        parent_dir = os.path.dirname(script_dir)
        
        filename = f"data/electricity_prices/standardized/{self.location}/{self.simulation_year}/{self.location}_electricity_prices_{self.simulation_year}.csv"
        
        # Join the parent directory with the filename
        filename = os.path.join(parent_dir, filename)

        # print(f"Loading electricity prices from {file_path}")
        df = pd.read_csv(filename)

        # Convert UTC timestamp to datetime and sort to ensure order
        df["Datetime (UTC)"] = pd.to_datetime(df["Datetime (UTC)"])
        df = df.sort_values("Datetime (UTC)").reset_index(drop=True)

        # Store as numpy array of prices
        self.original_prices = df["Price (USD/MWh)"].values
        
        # Remove outliers using IQR
        Q1 = np.percentile(self.original_prices, 15)
        Q3 = np.percentile(self.original_prices, 85)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        self.original_prices = np.clip(self.original_prices, lower, upper)

        # There should be 8760 entries (or 8784 in leap year)
        assert len(self.original_prices) in [8760, 8784], f"Unexpected number of rows: {len(self.original_prices)}"
        
        self._interpolate_prices()

    def _interpolate_prices(self):
        self.timestep_per_hour = 4  # 15 min steps
        n = len(self.original_prices)
        x = np.arange(n + 1)
        fp = np.append(self.original_prices, self.original_prices[0])
        new_x = np.arange(n * self.timestep_per_hour) / float(self.timestep_per_hour)
        self.prices = np.interp(new_x, x, fp)

    def reset(self, init_day, init_hour, seed=None):
        if seed is not None:
            np.random.seed(seed)
            
        self.index = (init_day * 24 * self.timestep_per_hour + init_hour * self.timestep_per_hour) % len(self.prices)
        return self.get_current_price()

    def get_current_price(self):
        return self.prices[self.index]

    def get_future_prices(self, n=1):
        end = min(self.index + n, len(self.prices))
        return self.prices[self.index:end]

    def get_past_prices(self, n=1):
        start = max(self.index - n, 0)
        return self.prices[start:self.index]

    def step(self):
        self.index = (self.index + 1) % len(self.prices)
        return self.get_current_price()
