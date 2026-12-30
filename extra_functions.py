#
# Author: Jacob Maurer
# Date: 11/30/2026
# Purpose: House extra function implementations to keep the main notebook clear
#
import numpy as np

def monte_carlo_predictions(pct_slope, pct_intercept, noise_dist, n_sims, n_years, y0, v0, **noise_dist_args):
    """_summary_

    Args:
        pct_slope (float): the calculated percent change slope value to project percent changes
        pct_intercept (float): the calculated percent change bias value to project percent changes
        noise_dist (Callable): A random distribution generator function that takes args found in noise_dist_args
        n_sims (int): the number of samples to take
        n_years (int): the number of years into the future to project (max 3 for given data)
        y0 (int): the value of the first year (3, for our data) 
        v0 (float): The value of the previous year

    Returns:
        ndarray[float]: The mean prediction as follows [V_t+1, V_t+2, V_t+3]
    """
    mean  = np.zeros((n_years+1,))
    mean[0] = v0
    for y in range(1, n_years+1):
        min_increase = (pct_slope*(y0+y) + pct_intercept)
        noisy_pcts = noise_dist(**noise_dist_args, size=(n_sims,))+min_increase
        noisy_vals = (1+noisy_pcts)*mean[y-1]
        mean[y] = np.mean(noisy_vals)
    return mean[1:]

def calculate_smoothing(P0, Pc, smoothing):
    """A helper function that calulates the EMA for a given set of values

    Args:
        P0 (float): The previous value
        Pc (float): The current value
        smoothing (float): The exponential smoothing constant (K/(time+1))

    Returns:
        float: The next price smoothed by EMA
    """
    return smoothing * Pc + (1-smoothing)*P0

def exponential_moving_average(Pm1, P0, V0, max_time):
    """The function that calculates the exponential moving average (EMA) for a projection period

    Args:
        Pm1 (float): A given percent change from 2 years ago
        P0 (float): A given percent change from 1 year ago
        V0 (float): The initial value form 1 year ago
        max_time (int): The time to project to (in our case, 6)

    Returns:
        ndarray[float]: the projected values using the EMA method
    """
    values = [Pm1, P0]
    k = 2.0/(max_time+1)
    formatted_vals = [V0]
    for i in range(3, max_time):
        values.append(calculate_smoothing(values[i-3], values[i-2], k))
        formatted_vals.append((1+values[-1])*formatted_vals[-1])
    return np.asarray(formatted_vals)[1:]
    
def simple_moving_average(array, V0, window, max_time):
    values = array[0:window].tolist()
    formatted_vals = [V0]
    for i in range(window, max_time):
        values.append(sum(values[i-window:i])/window)
        formatted_vals.append((1+values[-1])*formatted_vals[-1])
    return np.asarray(formatted_vals)[1:]

# Taken form the notebook graph_runge_kutta_a3.ipynb
def rk1_step(deriv, pct_change, val, h):
    """Performs a single Runge-Katta 1 (Euler) step

    Args:
        deriv (Callable): A function that represents the function to integrate
        pct_change (float): the percent change value for that step
        val (float): the previous value of val
        h (float): the step size to take when predicting the next value

    Returns:
        float: the integrated value after performing an RK1 step 
    """
    k1 = deriv(pct_change, val)
    return val + h * k1

def rk2_step(deriv, pct_change, val, h):
    """Performs a single Runge-Katta 2 (Heun) step
    
    Args:
        deriv (Callable): A function that represents the function to integrate
        pct_change (float): the percent change value for that step
        val (float): the previous value of val
        h (float): the step size to take when predicting the next value

    Returns:
        float: the integrated value after performing an RK2 step 
    """
    k1 = deriv(pct_change, val)
    k2 = deriv(pct_change + h, val + h * k1)
    return val + h * (k1 + k2) / 2.0

def rk3_step(deriv, pct_change, val, h):
    """Performs a single Runge-Katta 3 (Katta) step

    Args:
        deriv (Callable): A function that represents the function to integrate
        pct_change (float): the percent change value for that step
        val (float): the previous value of val
        h (float): the step size to take when predicting the next value

    Returns:
        float: the integrated value after performing an RK3 step 
    """
    k1 = deriv(pct_change, val)
    k2 = deriv(pct_change + h/2, val + h*k1/2)
    k3 = deriv(pct_change + h, val - h*k1 + 2*h*k2)
    return val + h * (k1 + 4*k2 + k3) / 6.0

def rk4_step(deriv, pct_change, val, h):
    """Performs a single Runge-Katta 4 (Classic) step

    Args:
        deriv (Callable): A function that represents the function to integrate
        pct_change (float): the percent change value for that step
        val (float): the previous value of val
        h (float): the step size to take when predicting the next value

    Returns:
        float: the integrated value after performing an RK4 step 
    """
    k1 = deriv(pct_change, val)
    k2 = deriv(pct_change + h/2, val + h*k1/2)
    k3 = deriv(pct_change + h/2, val + h*k2/2)
    k4 = deriv(pct_change + h, val + h*k3)
    return val + h * (k1 + 2*k2 + 2*k3 + k4) / 6.0