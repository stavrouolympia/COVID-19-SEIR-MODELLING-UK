#!/usr/bin/env python
# coding: utf-8

# <font color= "yellow">Determinitic and stochastic SEIR modelling of UK COVID-19 waves
# 
# <font color="yellow">Olympia Stavrou

# <font color="pink"> This project implements deterministic and stochastic SEIR models to analyse UK COVID-19 epidemic waves.
# <font color="pink">contents:
# <font color="pink">- Data preprocessing
# <font color="pink">- Time-varying SEIR model fitting
# <font color="pink">- Stochastic Gillespie simulations
# <font color="pink">- Monte Carlo analysis
# 
# <font color="pink">Requirements:
# <font color="pink">- numpy
# <font color="pink">- pandas
# <font color="pink">- scipy
# <font color="pink">- matplotlib
# 
# <font color="pink">To run:
# <font color="pink">- Ensure libraries are installed
# <font color="pink">- Run the script sequentially
# 
# <font color="pink">Data source:
# <font color="pink">- Our World in Data COVID-19 dataset
# <font color="pink">Our World in Data (2024). COVID-19 Data. GitHub repository. Available from: https://github.com/owid/covid-19-data.[Online]. [Accessed 12 February 2026].

# In[1]:


# Importing libraries
import pandas as pd
import numpy as np
from scipy.integrate import odeint
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


# # <font color="pink"> Data Loading and Preprocessing

# In[2]:


# Loading csv data file and checking
df = pd.read_csv("owid-covid-data.csv")


# In[3]:


# Extracting UK data and checking
uk = df[df["location"] == "United Kingdom"].copy()
uk["location"].unique()


# In[4]:


# Converting data types
uk["date"] = pd.to_datetime(uk["date"])
uk["new_cases_smoothed"] = pd.to_numeric(uk["new_cases_smoothed"], errors="coerce")
uk["population"] = pd.to_numeric(uk["population"], errors="coerce")


# # <font color="pink"> October-December 2020 Wave

# In[5]:


# Extracting 2020 growth wave sept to november and checking
wave_growth = uk[(uk["date"] >= "2020-10-01") & (uk["date"] <= "2020-12-01")].copy()
wave_growth.head(10)
# Further smoothing the data due to reporting delays, testing policies
wave_growth["model_cases"] = wave_growth["new_cases_smoothed"].rolling(7).mean()


# In[6]:


# Extracting new_cases column raw for bars
raw_cases = wave_growth["new_cases_smoothed"].fillna(0).clip(lower=0)


# In[7]:


# Removing missing data no more NaNs 
wave_growth = wave_growth.dropna(subset=["model_cases"])


# In[8]:


# Creating a time variable measured in days
wave_growth["t"] = np.arange(len(wave_growth))


# In[9]:


# Extracting population size
N = wave_growth["population"].iloc[0]
print(N)


# In[10]:


# Preparing the observed data vector
cases_data = wave_growth["model_cases"].values
t_data = wave_growth["t"].values


# # <font color="pink"> SEIR Model Definition

# In[11]:


# Defining incidence function
# Time-varying SEIR model
def seir_model_timevarying(y, t, beta0, k, sigma, gamma, N):
    S, E, I, R = y
    beta_t = beta0 * np.exp(-k * t) #Defining time-varying transmission rate
    dSdt = -beta_t * S * I / N #Susceptible
    dEdt = beta_t * S * I / N - sigma * E #Exposed
    dIdt = sigma * E - gamma * I #Infected
    dRdt = gamma * I #Recovered
    return [dSdt, dEdt, dIdt, dRdt]


# Incidence function for fitting
def model_incidence_timevarying(t, beta0, k, f):

    sigma = 1/5
    gamma = 1/9

    I0_oct = cases_data[0] * 6 #Estimating number of infectious individuals at the start of the wave x6 as reported cases underestimate real infections
    E0_oct = cases_data[0] * 5 #Estimating number of exposed individuals people infected but not yet infectious due to incubation period
    R0_oct = 0 #Assuming no recovered individuals at start of wave to not overcomplicate
    S0_oct = f * N - I0_oct - E0_oct #Calculates initial susceptible population total susceptible - people already infected (using f to account for prior infections, immunity and behavioural heterogeneity)

    y0_oct = [S0_oct, E0_oct, I0_oct, R0_oct] #Initial state of the epidemic for ODE solver to start simulation

    solution = odeint(seir_model_timevarying, y0_oct, t, args=(beta0, k, sigma, gamma, N)) #Solving the differential equations to actually simulate the epidemic

    S_oct, E_oct, I_oct, R_oct = solution.T #Extracting the compartments for S(t), E(t), I(t), R(t)
    beta_t = beta0 * np.exp(-k * t) #Recomputing beta(t) this recreates the time varying transmission rate for incidence

    incidence = beta_t * S_oct * I_oct / N #Calculating incidence new infections per day to compare with cases_data
    return incidence #Predicted daily cases from the model


# # <font color="pink"> Parameter Fitting

# In[12]:


# Initial guess for beta
from scipy.optimize import curve_fit
# Starting values for the optimising algorithm using reasonable guesses
initial_guess = [0.6, 0.01, 0.9] # beta0 initial transmission rate, k rate of transmission decline, f susceptible fraction respectively
# Fitting the model
params, covariance = curve_fit(model_incidence_timevarying, t_data, cases_data, p0=initial_guess, bounds=([0, 0, 0.5], [2, 1, 1]), maxfev=30000)
# Extracting fitted parameters
beta0_fit, k_fit, f_fit = params
# Printing results
print("Estimated beta0:", beta0_fit) # initial transmission rate at start of wave the higher the faster infection spread
print("Estimated k:", k_fit) # controls how quickly transmission declines the smaller the slower behavioural change
print("Estimated f:", f_fit) # Proportion of population thats susceptible during this wave


# In[13]:


# Generating model prediction curve
model_fit = model_incidence_timevarying(t_data, beta0_fit, k_fit, f_fit)
# Plotting model fit vs data
plt.figure(figsize=(8,5))
plt.plot(t_data, cases_data, label="Smoothed Observed Data", color="deepskyblue", linewidth=2) #Real epidemic data
plt.plot(t_data, model_fit, label="Deterministic SEIR β(t) Fit", color="limegreen", linewidth=2) #Model prediction
# background bar chart of real data 
# Use the index of wave_growth to align raw_cases perfectly
plt.bar(t_data, raw_cases.loc[wave_growth.index], alpha=0.2, width=1.0, color='grey', label="Observed Raw Data")
plt.xlabel("Days")
plt.ylabel("Daily Cases")
plt.title("Time-Varying SEIR Fit (Oct–Dec 2020)")
plt.legend()
plt.grid(True)
plt.savefig("Time-Varying SEIR Fit (Oct-Dec).png", dpi=600, bbox_inches="tight")
plt.show()


# In[14]:


# Computing R0
gamma = 1/9 #Redefining recovery rate
R0_oct = (beta0_fit / gamma) #Calculating basic reproduction number average number of secondary infections caused by 1 infected individual in a fully susceptible population
print("Estimated R0:", R0_oct) #Printing estimated value


# # <font color="pink"> Stochastic Simulation (Gillespie)

# In[15]:


# Scaling population as its computationally impossible to simulate the entire 67 million UK population down to 100,000
N_scaled = 100000
scale = N_scaled / N #Scaling factor
# Biological parameters
sigma = 1/5
gamma = 1/9


# In[16]:


# Modifying Gillespie for time varying beta
def stochastic_seir_timevarying(beta0, k, sigma, gamma, S0_oct, E0_oct, I0_oct, R0_oct, t_max): #Defining stochastic SEIR model
    t = 0 #Starting time of simulation
    S_oct, E_oct, I_oct, R_oct = S0_oct, E0_oct, I0_oct, R0_oct
    #Lists storing epidemic trajectory over time
    times = [t]
    S_list = [S_oct]
    E_list = [E_oct]
    I_list = [I_oct]
    R_list = [R_oct]
    
    # tracking infection events 
    infection_times = []
    # simulation loop until either simulation time is reached or epidemic dies out at I=0
    while t < t_max and I_oct > 0:
        beta_t = beta0 * np.exp(-k * t)
        rate_infection = beta_t * S_oct * I_oct / N_scaled
        rate_progression = sigma * E_oct
        rate_recovery = gamma * I_oct
        #Total rate of all possible events
        rate_total = rate_infection + rate_progression + rate_recovery
        if rate_total == 0:
            break
        # Time to next event
        t += np.random.exponential(1 / rate_total)

        # Determine which event occurs
        r = np.random.uniform(0, rate_total)

        if r < rate_infection: #This means an infection occurs
            S_oct -= 1
            E_oct += 1
            infection_times.append(t) #recording infection event
        elif r < rate_infection + rate_progression: #This means an exposed person becomes infectious
            E_oct -= 1
            I_oct += 1
        else: #An infectious person recovers
            I_oct -= 1
            R_oct += 1

        times.append(t)
        S_list.append(S_oct)
        E_list.append(E_oct)
        I_list.append(I_oct)
        R_list.append(R_oct)
    return (np.array(times), np.array(S_list), np.array(E_list), np.array(I_list), np.array(R_list), np.array(infection_times))    


# In[17]:


def compute_daily_incidence(infection_times, t_max):
    incidence = np.zeros(t_max)

    for t_event in infection_times:
        day = int(t_event)
        if day < t_max:
            incidence[day] += 1
    return incidence


# In[18]:


# Creating stochastic comparison plot deterministic models show average behaviour stochastic models show variability
plt.figure(figsize=(9,6))
n_runs_plot = 100 #Number of stochastic runs
for i in range(n_runs_plot):
    I0_oct = int(cases_data[0] * 6 * scale)
    E0_oct = int(cases_data[0] * 5 * scale)
    R0_oct = 0
    S0_oct = int(f_fit * N_scaled - I0_oct - E0_oct)
    t, S_oct, E_oct, I_oct, R_oct, infection_times = stochastic_seir_timevarying(beta0_fit, k_fit, sigma, gamma, S0_oct, E0_oct, I0_oct, R0_oct, len(t_data))
    incidence = compute_daily_incidence(infection_times, len(t_data)) #converting to daily incidence
    plt.plot(t_data, incidence / scale, alpha=0.1)
plt.plot(t_data, model_fit, linewidth=2, color="forestgreen", label="Deterministic SEIR") 
plt.scatter(t_data, cases_data, alpha=1, s=12, color="royalblue", label="Observed data")
plt.xlabel("Days")
plt.ylabel("Daily Cases")
plt.title("Oct-Dec Wave: Stochastic vs Deterministic \n Time-Varying SEIR fit (incidence)")
plt.legend()
plt.grid(True)
plt.savefig("Stochastic trajectoriesvs Deterministic Time-Varying SEIR fit (incidence) Oct-Dec.png", dpi=600, bbox_inches="tight")
plt.show()


# In[19]:


all_incidence = []
n_runs = 100
for i in range (n_runs):
    I0_oct = int(cases_data[0] * 6 * scale)
    E0_oct = int(cases_data[0] * 5 * scale)
    R0_oct = 0
    S0_oct = int(f_fit * N_scaled - I0_oct - E0_oct)
    t, S_oct, E_oct, I_oct, R_oct, infection_times = stochastic_seir_timevarying(beta0_fit, k_fit, sigma, gamma, S0_oct, E0_oct, I0_oct, R0_oct, len(t_data))
    incidence = compute_daily_incidence(infection_times, len(t_data))
    all_incidence.append(incidence)
all_incidence = np.array(all_incidence)
mean_incidence = np.mean(all_incidence, axis=0)
plt.figure(figsize=(9,6))
plt.plot(t_data, model_fit, color="forestgreen", label="Deterministic", linewidth=2)
plt.plot(t_data, cases_data, color="deepskyblue", linestyle="--", label="Observed", linewidth=1.5)
plt.plot(t_data, mean_incidence / scale, color="cornflowerblue", label="Mean Stochastic", linewidth=2)
plt.title("Mean Incidence vs Time-Varying SEIR fit (Oct-Dec Wave)")
plt.xlabel("Days")
plt.ylabel("Daily Cases")
plt.legend()
plt.grid(True)
plt.savefig("mean incidence vs time-varying SEIR fit Oct-Dec.png", dpi=600, bbox_inches="tight")
plt.show()


# # <font color="pink"> Monte Carlo Analysis

# In[20]:


# Running monte carlo
def monte_carlo_wave(n_runs):
    peak_I = []
    peak_time = []
    
    for i in range(n_runs):
        I0_oct = int(cases_data[0] * 6 * scale)
        E0_oct = int(cases_data[0] * 5 * scale)
        R0_oct = 0
        S0_oct = int(f_fit * N_scaled - I0_oct - E0_oct)
        
        t, S_oct, E_oct, I_oct, R_oct, incidence = stochastic_seir_timevarying(beta0_fit, k_fit, sigma, gamma, S0_oct, E0_oct, I0_oct, R0_oct, len(t_data))
        peak_I.append(np.max(I_oct))
        peak_time.append(t[np.argmax(I_oct)])
    return np.array(peak_I), np.array(peak_time)


# In[21]:


peak_I, peak_time = monte_carlo_wave(10000)


# # <font color="pink"> ALPHA WAVE December 2020 - February 2021

# # <font color="pink"> Data Loading and Preprocessing

# In[22]:


# Filtering UK dataset to alpha growth period (.copy() prevents pandas warning errors)
wave_alpha = uk[(uk["date"] >= "2020-12-07") & (uk["date"] <= "2021-02-20")].copy()


# In[23]:


# Smoothing and cleaning data 
wave_alpha["model_cases"] = (wave_alpha["new_cases_smoothed"].rolling(7).mean())
wave_alpha = wave_alpha.dropna(subset=["model_cases"])
raw_cases_alpha = wave_alpha["new_cases_smoothed"].fillna(0).clip(lower=0)
# Creating a time variable
wave_alpha["t"] = np.arange(len(wave_alpha))
cases_data_alpha = wave_alpha["model_cases"].values
t_data_alpha = wave_alpha["t"].values
sigma_alpha = 1/5
gamma_alpha = 1/9


# # <font color="pink"> Parameter Fitting

# In[24]:


# Fitting time-varying SEIR
params_alpha, covariance_alpha = curve_fit(model_incidence_timevarying, t_data_alpha, cases_data_alpha, p0=[0.8, 0.01, 0.75], bounds=([0.3, 0.0001, 0.5], [3.0, 0.03, 0.95]), maxfev=40000)
beta0_alpha, k_alpha, f_alpha = params_alpha


# In[25]:


# Calculating R0
R0_alpha = beta0_alpha / gamma_alpha
print("Alpha R0:", R0_alpha)


# In[26]:


# Plotting deterministic time-varying seir fit
model_fit_alpha = model_incidence_timevarying(t_data_alpha, beta0_alpha, k_alpha, f_alpha)
plt.figure(figsize=(9,6))
plt.plot(t_data_alpha, cases_data_alpha, color="deeppink", label="Observed")
plt.plot(t_data_alpha, model_fit_alpha, linestyle="--", color="darkred",label="SEIR Fit")
plt.bar(t_data_alpha, raw_cases_alpha.loc[wave_alpha.index], alpha=0.2, width=1.0, color='grey', label="Observed Raw Data")
plt.legend()
plt.xlabel("Days")
plt.ylabel("Daily cases")
plt.title("Deterministic SEIR with Time-Varying β fit (Alpha Wave)")
plt.grid(True)
plt.savefig("Time-Varying SEIR fit alpha wave.png", dpi=600, bbox_inches="tight")
plt.show()


# # <font color="pink"> Stochastic Simulation (Gillespie)

# In[27]:


plt.figure(figsize=(8,5))
n_runs_plot = 100
for i in range(n_runs_plot):
    I0_alpha = int(cases_data_alpha[0] * 4 * scale)
    E0_alpha = int(cases_data_alpha[0] * 3 * scale)
    R0_alpha = 0
    S0_alpha = int(f_alpha * N_scaled - I0_alpha - E0_alpha)
    t, S_alpha, E_alpha, I_alpha, R_alpha, infection_times = stochastic_seir_timevarying(beta0_alpha, k_alpha, sigma_alpha, gamma_alpha, S0_alpha, E0_alpha, I0_alpha, R0_alpha, len(t_data_alpha))
    # Converting to daily incidence
    incidence = compute_daily_incidence(infection_times, len(t_data_alpha))
    # Plotting incidence (scaled back to UK)
    plt.plot(t_data_alpha, incidence / scale, alpha=0.15)
# Deterministic model
plt.plot(t_data_alpha, model_fit_alpha, linewidth=2, color="darkred", label="Deterministic SEIR")
plt.scatter(t_data_alpha, cases_data_alpha, s=20, color="deeppink", label="Observed data")
plt.xlabel("Days")
plt.ylabel("Daily Cases")
plt.title("Alpha Wave: Stochastic vs Deterministic \n Time-Varying SEIR fits (Incidence)")
plt.legend()
plt.grid(True)
plt.savefig("Stochastic trajectories vs Time-varying SEIR Alpha.png", dpi=600, bbox_inches="tight")
plt.show()


# In[28]:


all_incidence_alpha = []
n_runs = 100
for i in range(n_runs):
    I0_alpha = int(cases_data_alpha[0] * 4 * scale)
    E0_alpha = int(cases_data_alpha[0] * 3 * scale)
    R0_alpha = 0
    S0_alpha = int(f_alpha * N_scaled - I0_alpha - E0_alpha)
    t, S_alpha, E_alpha, I_alpha, R_alpha, infection_times_alpha = stochastic_seir_timevarying(beta0_alpha, k_alpha, sigma_alpha, gamma_alpha, S0_alpha, E0_alpha, I0_alpha, R0_alpha, len(t_data_alpha))
    incidence_alpha = compute_daily_incidence(infection_times_alpha, len(t_data_alpha))
    all_incidence_alpha.append(incidence_alpha)
# Converting to array
all_incidence_alpha = np.array(all_incidence_alpha)
# Mean trajectory
mean_incidence_alpha = np.mean(all_incidence_alpha, axis=0)

# Plotting
plt.figure(figsize=(9,6))
plt.plot(t_data_alpha, model_fit_alpha, color="darkred", linestyle="--", label="Deterministic", linewidth=2)
plt.plot(t_data_alpha, mean_incidence_alpha / scale, color="orangered", label="Mean Stochastic", linewidth=2)
plt.plot(t_data_alpha, cases_data_alpha, color="deeppink", label="Observed data")
plt.xlabel("Days")
plt.ylabel("Daily Cases")
plt.title("Observed vs Deterministic and Stochastic SEIR Models (Alpha Wave)")
plt.legend()
plt.grid(True)
plt.savefig("mean incidence vs Time-Varying SEIR alpha.png", dpi=600, bbox_inches="tight")
plt.show()


# In[29]:


print("Alpha parameters")
print("beta0:", beta0_alpha)
print("k:", k_alpha)
print("f:", f_alpha)
print("R0 alpha:", beta0_alpha/gamma_alpha)
print(cases_data_alpha[0])
print("Oct-Dec parameters")
print("Estimated beta0:", beta0_fit) # initial transmission rate at start of wave the higher the faster infection spread
print("Estimated k:", k_fit) # controls how quickly transmission declines the smaller the slower behavioural change
print("Estimated f:", f_fit) # Proportion of population thats susceptible during this wave
print("R0 Oct-Dec:", beta0_fit/gamma)
print(cases_data[0])


# # <font color="pink"> Monte Carlo Analysis

# In[30]:


# Monte Carlo
N_scaled = 100000
scale = N_scaled / N
# Modifying Monte Carlo for Alpha parameters
def monte_carlo_alpha(n_runs):
    peak_I = []
    for i in range(n_runs):
        I0_alpha = int(cases_data_alpha[0] * 4 * scale)
        E0_alpha = int(cases_data_alpha[0] * 3 * scale)
        R0_alpha = 0
        S0_alpha = int(f_alpha * N_scaled - I0_alpha - E0_alpha)
        t, S_alpha, E_alpha, I_alpha, R_alpha, incidence= stochastic_seir_timevarying(beta0_alpha, k_alpha, sigma_alpha, gamma_alpha, S0_alpha, E0_alpha, I0_alpha, R0_alpha, len(t_data_alpha))
        peak_I.append(np.max(I_alpha))
    return np.array(peak_I)


# In[31]:


# Running 10,000 simulations
peak_I_alpha = monte_carlo_alpha(10000)
peak_I_alpha_uk = peak_I_alpha / scale


# # <font color="pink"> Comparative Plots

# In[32]:


plt.figure(figsize=(10,6))

# Oct–Dec
plt.plot(t_data, cases_data, label="Oct–Dec Observed", color="yellow", linewidth=2)
plt.plot(t_data, model_fit, linestyle="--", color="darkgreen", label="Oct–Dec SEIR")
plt.plot(t_data, mean_incidence / scale, color="cornflowerblue", label="Mean Stochastic Oct-Dec", linewidth=2)
plt.bar(t_data, raw_cases.loc[wave_growth.index], alpha=0.15, width=1.0, color='blue', label="Raw Data Oct-Dec")
# Alpha
plt.plot(t_data_alpha, cases_data_alpha, label="Alpha Observed", color="deeppink", linewidth=2)
plt.plot(t_data_alpha, model_fit_alpha, linestyle="--", color="darkred", label="Alpha SEIR")
plt.plot(t_data_alpha, mean_incidence_alpha / scale, color="orangered", label="Mean Stochastic Alpha", linewidth=2)
plt.bar(t_data_alpha, raw_cases_alpha.loc[wave_alpha.index], alpha=0.2, width=1.0, color='grey', label="Raw Data Alpha")
plt.xlabel("Days since start of wave")
plt.ylabel("Daily Cases")
plt.title("Comparison of Time-Varying SEIR Model Fits Across COVID-19 Waves")
plt.legend()
plt.grid(True)
plt.savefig("Comparison of Timevarying SEIR model fits both waves.png", dpi=600, bbox_inches="tight")
plt.show()


# In[33]:


plt.figure(figsize=(10,6))

# Normalise
cases_norm = cases_data / np.max(cases_data)
model_norm = model_fit / np.max(model_fit)

cases_alpha_norm = cases_data_alpha / np.max(cases_data_alpha)
model_alpha_norm = model_fit_alpha / np.max(model_fit_alpha)

# Plot
plt.plot(t_data, cases_norm, color="deepskyblue",label="Oct–Dec Observed")
plt.plot(t_data, model_norm, linestyle="--", color="limegreen", label="Oct–Dec SEIR")

plt.plot(t_data_alpha, cases_alpha_norm, color="deeppink", label="Alpha Observed")
plt.plot(t_data_alpha, model_alpha_norm, linestyle="--", color="darkred", label="Alpha SEIR")

plt.xlabel("Days since start of wave")
plt.ylabel("Normalised Cases")
plt.title("Normalised Comparison of Epidemic Dynamics")
plt.legend()
plt.grid(True)
plt.savefig("Normalised Comparison of time-varying SEIR fits both waves.png", dpi=600, bbox_inches="tight")
plt.show()


# In[34]:


plt.figure(figsize=(10,6))

beta_t = beta0_fit * np.exp(-k_fit * t_data)
beta_t_alpha = beta0_alpha * np.exp(-k_alpha * t_data_alpha)

plt.plot(t_data, beta_t, color="forestgreen", label="October–December β(t)")
plt.plot(t_data_alpha, beta_t_alpha, color="crimson", label="Alpha β(t)")

plt.xlabel("Days since start of wave")
plt.ylabel("Transmission Rate β(t)")
plt.title("Comparison of Transmission Decline β(t)")
plt.legend()
plt.grid(True)
plt.savefig("Comparison of transmission decline β(t) both waves.png", dpi=600, bbox_inches="tight")
plt.show()


# In[35]:


plt.figure(figsize=(10,6))

R_t = ((beta0_fit * np.exp(-k_fit * t_data)) / gamma) * (S0_oct / N_scaled)
R_t_alpha = ((beta0_alpha * np.exp(-k_alpha * t_data_alpha)) / gamma_alpha) * (S0_alpha / N_scaled)

plt.plot(t_data, R_t, color="forestgreen", label="Oct–Dec R(t)")
plt.plot(t_data_alpha, R_t_alpha, color="crimson", label="Alpha R(t)")

plt.axhline(1, linestyle="--", label="R = 1 Threshold")

plt.xlabel("Days since start of wave")
plt.ylabel("Effective Reproduction Number")
plt.title("Comparison of Effective Reproduction Number R(t) Across Waves")
plt.legend()
plt.grid(True)
plt.savefig("Comparison of effective reproduction number R(t) both waves.png", dpi=600, bbox_inches="tight")
plt.show()


# In[36]:


uk_subset = uk[
(uk["date"] >= "2020-09-01") &
(uk["date"] <= "2021-02-01")
].copy()
wave_growth = uk[(uk["date"] >= "2020-09-01") & (uk["date"] <= "2020-12-30")].copy()
wave_alpha = uk[(uk["date"] >= "2020-12-01") & (uk["date"] <= "2021-02-15")].copy()

sept_clean = wave_growth["new_cases_smoothed"].rolling(7, center=True).mean()
alpha_clean = wave_alpha["new_cases_smoothed"].rolling(7, center=True).mean()

plt.figure(figsize=(12,6))
plt.plot(wave_growth["date"], sept_clean, color='deepskyblue', label="Oct–Dec Wave")
plt.plot(wave_alpha["date"], alpha_clean, color='deeppink', label="Alpha Wave")
plt.xlabel("Date")
plt.ylabel("Daily Cases (7-day average)")
plt.title("UK COVID-19 Waves: Observed Dynamics (Sept 2020 - Feb 2021)")
plt.annotate("Wave 1 Peak", xy=(wave_growth["date"].iloc[np.argmax(sept_clean)], max(sept_clean)))
plt.annotate("Alpha Peak", xy=(wave_alpha["date"].iloc[np.argmax(alpha_clean)], max(alpha_clean)))
plt.text(pd.to_datetime("2020-10-15"), 23000, "Oct-Nov Wave")
plt.text(pd.to_datetime("2020-12-20"), 45000, "Alpha Wave")
plt.legend()
plt.grid(True)
plt.savefig("Observed covid 19 dynamics no models both waves.png", dpi=600, bbox_inches="tight")
plt.show()


# In[37]:


fig, axes = plt.subplots(1, 2, figsize=(14,5), sharey=True)

# ---- Wave 1 ----
axes[0].plot(t_data, cases_data, label="Observed", color="deepskyblue")
axes[0].plot(t_data, model_fit, "--", label="SEIR Fit", color="limegreen")
axes[0].set_title("(a) Oct–Dec 2020 Wave")
axes[0].set_xlabel("Days")
axes[0].set_ylabel("Daily Cases")
axes[0].legend()
axes[0].grid(True)

# ---- Alpha Wave ----
axes[1].plot(t_data_alpha, cases_data_alpha, label="Observed", color="deeppink")
axes[1].plot(t_data_alpha, model_fit_alpha, "--", label="SEIR Fit", color="darkred")
axes[1].set_title("(b) Alpha Wave")
axes[1].set_xlabel("Days")
axes[1].legend()
axes[1].grid(True)

plt.suptitle("Time-Varying SEIR Model Fits Across COVID-19 Waves")

plt.tight_layout()
plt.savefig("Timevarying SEIR fits both waves sidebyside.png", dpi=300, bbox_inches="tight")
plt.show()


# In[38]:


plt.figure(figsize=(8,5))
plt.hist(peak_I, bins=35, alpha=0.5, color="forestgreen", label="Oct-Dec Wave")
plt.hist(peak_I_alpha, bins=35, alpha=0.5, color="firebrick", label="Alpha Wave")
plt.axvline(np.mean(peak_I), color="darkgreen", linestyle="--", linewidth=2)
plt.axvline(np.mean(peak_I_alpha), color="darkred", linestyle="--", linewidth=2)
plt.xlabel("Peak Infected Individuals")
plt.ylabel("Frequency")
plt.title("Monte Carlo Distribution of Peak Infection (scaled)")
plt.legend()
plt.grid(True)
plt.savefig("Monte carlo distribution of peak infectiion histogram both waves.png", dpi=300, bbox_inches="tight")
plt.show()
print("Mean peak infection Oct-Dec:", np.mean(peak_I))
print("Mean peak infection Alpha:", np.mean(peak_I_alpha))


# In[39]:


# CDF overlayed
# Sorting data
peak_I_uk = peak_I / scale
peak_I_alpha_uk = peak_I_alpha / scale
sorted_alpha = np.sort(peak_I_alpha_uk)
sorted_wave1 = np.sort(peak_I_uk)

# CDF calculation
cdf_alpha = np.arange(len(sorted_alpha)) / len(sorted_alpha)
cdf_wave1 = np.arange(len(sorted_wave1)) / len(sorted_wave1)

# Plotting
plt.figure(figsize=(8,5))
plt.plot(sorted_wave1, cdf_wave1, color="forestgreen", label="Oct-Dec Wave")
plt.plot(sorted_alpha, cdf_alpha, color="firebrick", label="Alpha Wave")

# Median lines
plt.axvline(np.median(peak_I_uk), color="darkgreen", linestyle="--", label="Oct-Dec Median")
plt.axvline(np.median(peak_I_alpha_uk), color="darkred", linestyle="--", label="Alpha Median")

# Labels
plt.xlabel("Peak Infectious Population (UK scale)")
plt.ylabel("Cumulative Probability")
plt.title("CDF of Peak Infection Levels (Monte Carlo)")
plt.legend()
plt.grid(True)
plt.savefig("Monte carlo peak infection levels CDFs both waves.png", dpi=300, bbox_inches="tight")
plt.show()  
print("Median peak infection Oct-Dec:",np.median(peak_I_uk))
print("Median peak infection Alpha:", np.median(peak_I_alpha_uk))


# In[40]:


print("Oct-Dec Median peak:", np.percentile(peak_I_uk, 50))
print("Alpha median peak:", np.percentile(peak_I_alpha_uk, 50))
print("Oct-Dec 90th percentile peak:", np.percentile(peak_I_uk, 90))
print("Alpha 90th percentile:", np.percentile(peak_I_alpha_uk, 90))
print("Oct-Dec Extinction probability:", np.mean(peak_I < 10))
print("Alpha extinction probability:", np.mean(peak_I_alpha < 10))


# In[41]:


beta_t_oct = beta0_fit * np.exp(-k_fit * t_data)
beta_t_alpha = beta0_alpha * np.exp(-k_alpha * t_data_alpha)
print(beta_t_oct)
print(beta_t_alpha)


# In[42]:


print(R_t)
print(R_t_alpha)
print(np.mean(R_t))
print(np.mean(R_t_alpha))
print(np.max(R_t))
print(np.max(R_t_alpha))


# In[43]:


print("S0 oct:", S0_oct)
print("E0 oct:", E0_oct)
print("I0 oct:", I0_oct)
print("R0 oct:", R0_oct)
print("S oct:", S_oct)
print("E oct:", E_oct)
print("I oct:", I_oct)
print("R oct:", R_oct)
print("S0 alpha:", S0_alpha)
print("E0 alpha:", E0_alpha)
print("I0 alpha:", I0_alpha)
print("R0 alpha:", R0_alpha)
print("S alpha:", S_alpha)
print("E alpha:", E_alpha)
print("I alpha:", I_alpha)
print("R alpha:", R_alpha)


# In[ ]:




