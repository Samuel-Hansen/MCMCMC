import RAiSE_attributes_latest as ra
import RAiSEHD4 as RAiSE
from astropy.cosmology import FlatLambdaCDM
from astropy import units as u
import pandas as pd
from astropy.convolution import Gaussian2DKernel, interpolate_replace_nans,convolve_fft
import numpy as np
import time
import warnings
import pickle
from concurrent.futures import ThreadPoolExecutor

class MCMCMC():

    def __init__(self, nsamples, nburns, posterior, hist_arr, bins_arr,bounds,sigma = 0.02,window = 200,n_steps = 20, **kwargs):

        """Creates the MCMCMC function.
    
        Parameters
        ----------
        nsamples - integer of number of samples to run
        nburns - integer of number of burn©s to run
        posterior - class of posterior to use
        hist_arr - array of histograms to use as priors (y axis of prior - probabilities)
        bins_arr - array of buns to use as priors (x axis of prior)
        kwargs - key word arguments needed for posterior
        """
        self.nsamples = nsamples
        self.nburns = nburns
        #self.theta = theta
        self.hist_arr = hist_arr
        self.bins_arr = bins_arr
        self.posterior = posterior
        self.bounds = bounds
        self.forward_kwargs = kwargs
        self.posterior_class = self.posterior(**self.forward_kwargs)
        #boolean array which contains location of parameters with priors
        self.has_prior = np.array([isinstance(h, (list, np.ndarray)) for h in hist_arr],dtype=bool)

        #for adaptive MCMC
        self.sigma = sigma#0.1*((0.1*2.2)**(1/3))/2.2 #0.2*((0.1*2.2)**(1/len(bounds)))/2.2
        self.dtheta = abs(self.sigma*(bounds[:,1] - bounds[:,0]))

        self.sample_cov = np.diag(self.dtheta)
        self.initial_cov = np.diag(self.dtheta)
        self.adapt_start = min(self.nburns // 2, 200)  # start adapting from step 200
        self.window = window
        self.proposal_cov = (self.sample_cov)

        #for parallel tempering

        self.odd_swaps = 0  
        self.k_accept_samples = 0

        #global parameters for tracking
        self.glb_steps = 0
        self.acceptance_tracker = 0
        self.final_sample = []
        self.final_aics = []
        self.burns_sample = []
        self.n_steps = n_steps

            
    def run(self, res_lst, parameters, temps = [1], seed = 0, first_guess = None, sigma = None, savename = None, folder = None):
        
        self.glb_steps = 0
        self.final_sample = []
        self.final_aics = []
        self.acceptance_tracker = 0
        self.k_accept_samples = 0
        
        self.temps = temps
        self.covariances = np.array(np.broadcast_to(self.proposal_cov, (len(temps), *self.proposal_cov.shape)))

        self.seed = seed
        
        print("sigma = " + str(self.sigma))
        print("nburns = " + str(self.nburns))
        print("nsteps = " + str(self.n_steps))
        print("temps = ")
        print(temps)
        print("first guess")
        print(first_guess)

        #get posterior functions

        self.post_funcs_per_temp = self._make_posterior_functions(res_lst, parameters, len(temps))

        self.propose_func = self._next_step_functions(self.dtheta, self.hist_arr, self.bins_arr)        #get first guess
        aic_lst = np.array([1e11]*len(res_lst))
        np.random.seed(self.seed)

        val_lst = [[None] * len(res_lst)]*len(temps)

        accept_k = 0
        theta_temp = []
        
        self.aics_current = [np.array([1e11]*len(res_lst)) for _ in range(len(temps))]
        
        # Create one independent posterior_class instance per temperature chain.
        # This means each chain owns its own particle_data cache and cdelts,
        # so there is no shared mutable state across threads.
        if first_guess is None or len(first_guess) != len(temps):
            print("Guessing for first guess")
            try:
                print(len(first_guess), len(temps))
            except:
                print("wag")
            # Use chain 0's posterior functions to find valid starting positions.
            # (All chains evaluate the same posterior, so this is correct.)
            chain0_funcs = self.post_funcs_per_temp[0]
            for kdx in list(range(len(temps))):
                aic_lst = self.aics_current[kdx]   # was: aic_lst_lst[kdx] — NameError fix
                while not (np.all(aic_lst < 1e10) and np.all(aic_lst != 0)):
                    #runs until each parameter has an AIC
                    theta_p = self._make_first_guess()
                    theta_p = self._check_theta(theta_p)
                    for idx in list(range(len(res_lst))):
                        #for each resoltution and parameter find the AIC.
                        aic_lst[idx] = chain0_funcs[f"layer_{idx}"](theta_p, using_RAiSE = True)

                theta_temp.append(theta_p)

            self.theta_current = theta_temp   # was missing — AttributeError fix

        else:

            self.theta_current = list(first_guess)
            # get the aics at the current location, using each chain's own functions
            for temp in self.temps:
                tdx = self.temps.index(temp)
                theta = self.theta_current[tdx]
                aics_temp = []
                for idx, aic_current in enumerate(res_lst):
                    aics_temp.append(self.post_funcs_per_temp[tdx][f"layer_{idx}"](theta, using_RAiSE = True))
                self.aics_current[tdx] = aics_temp
        # if first_guess is None or len(first_guess) != len(temps):
        #     print("Guessing for first guess")
        #     try:
        #         print(len(first_guess), len(temps))
        #     except:
        #         print("wag")
        #     for kdx in list(range(len(temps))):
        #         aic_lst = aic_lst_lst[kdx]
        #         while not (np.all(aic_lst < 1e10) and np.all(aic_lst != 0)):
        #             #runs until each parameter has an AIC
        #             theta_p = self._make_first_guess()      
        #             theta_p = self._check_theta(theta_p)
        #             for idx in list(range(len(res_lst))):
        #                 #for each resoltution and parameter find the AIC. 
        #                 aic_lst[idx] = self.post_funcs[f"layer_{idx}"](theta_p, using_RAiSE = True)
    
        #         theta_temp.append(theta_p)
        # else:

        #     self.theta_current = list(first_guess)
        #                 # aic_lst[idx] = self.post_funcs[f"layer_{idx}"](theta_p, using_RAiSE = True)
        #     # get the aics at the current location
        #     for temp in self.temps:
        #         tdx = self.temps.index(temp)
        #         theta = self.theta_current[tdx]        
        #         aics_temp = []
        #         for idx, aic_current in enumerate(res_lst):
        #             aics_temp.append(self.post_funcs[f"layer_{idx}"](theta, using_RAiSE = True) )
        #         self.aics_current[tdx] = aics_temp

            

        #calcualte the new aic
        j = 0
        samples = []
        aics = []
        if len(temps) == 1:
            swap_interval = 2*(self.nsamples + self.nburns + 1)
        nchains = len(temps)

        self.burn_samples = [[] for _ in range(len(temps))]
        self.k_accept = 0
        self.ks = np.zeros(len(self.temps))
        acceptance_rate_tracker = 0
        acceptance_samples_rate_tracker = 0
        k_accept_samples = 0

        
        while self.glb_steps < self.nburns + self.nsamples + 1:
            
            self.glb_steps += self.n_steps
            print(self.glb_steps)

            # t0 = time.perf_counter()
            results = self._run_all_chains(n_steps=self.n_steps)

            # print("PARALLEL TIME")
            # print(time.perf_counter() - t0)
            for temp_idx, (samples, aics_lst, acceptance_tracker) in enumerate(results):
                # update chain state
                self.theta_current[temp_idx] = samples[-1]
                self.aics_current[temp_idx] = aics_lst[-1]
                temp = self.temps[temp_idx]
                #only add to list if greater than burns and if the lowest temperature
                if self.glb_steps > self.nburns and temp_idx == 0:
                    self.final_sample.extend(samples)
                    self.final_aics.extend(aics_lst)
                    self.acceptance_tracker += acceptance_tracker
                elif self.glb_steps <= self.nburns:
                    self.burn_samples[temp_idx].extend(samples)
                    
                #after nsteps, adapt the covariances
                #try to do this for every temperature
                if self.glb_steps >= self.adapt_start and self.glb_steps <= self.nburns:
                    self._adapt_covarances(temp)


        
            #after nsteps, see if temperatures should be swapped
            #this is done globally for ALL temperatures
            self._swap_temperatures()        
            
        return self.final_sample, self.final_aics, self.k_accept, self.ks, self.acceptance_tracker, self.covariances, self.k_accept_samples

    def _make_posterior_functions(self, res_lst, parameters):
        #posterior function creating function based on resolution and parameters
        #returns a dictionary of posterior functions

        post_funcs = {}

        idx = 0
        #get posterior functions
        for idx in list(range(len(res_lst))):
            #define posterior functions to self
            
            def make_f(idx):
                return self.posterior_class.create_posterior_function(res_lst[idx], parameters[idx])
            post_funcs[f"layer_{idx}"] = make_f(idx)
        return post_funcs

        
    def _make_first_guess(self):
        #make first guess of the MCMCM
        #returns first guess
        bounds = self.bounds
        hist_arr = self.hist_arr
        bins_arr = self.bins_arr
        #calls all parameters from uniform distribution
        theta_p = np.random.uniform(bounds[:,0], bounds[:,1])
        
        for i, hist in enumerate(hist_arr):    
            #see if there's a prior
            if type(hist) == list or isinstance(hist, np.ndarray):
                # a prior has been provided
                # adjust value
                bins = self.bins_arr[i]
                hist_sum = hist / hist.sum()       # ensure normalization
                # draw one value
                theta_p[i] = np.random.choice(bins, p=hist_sum)
        return theta_p

    def is_psd(self, matrix, tol=1e-10):
        eigenvalues = np.linalg.eigvalsh(matrix)  # use eigvalsh for symmetric
        return np.all(eigenvalues >= -tol)
        
    def propose_theta(self, theta, sample_cov,rng,temp = 1):
        """
        Draw a correlated proposal using the covariance
        estimated from the MCMC samples.
        """
    
        ndim = len(theta)
    
        proposal_cov = (temp * sample_cov)

        try:
            with warnings.catch_warnings():
                #this is a load bearing warning
                #multivariate_normal behaviour under this warning 
                warnings.filterwarnings('ignore', 
                    message='covariance is not symmetric positive-semidefinite',
                    category=RuntimeWarning)
                step = rng.multivariate_normal(
                    mean=np.zeros(ndim),
                    cov=proposal_cov
                )
        except np.linalg.LinAlgError:
            proposal_cov = (temp * self.sample_cov)   
            step = np.random.multivariate_normal(
                mean=np.zeros(ndim),
                cov=proposal_cov
            )
        return theta + step              
        
    
    def _no_priors(self, theta,dtheta):
        # no priors so don't apply one
        return theta + np.random.normal(0, dtheta)
    
    def _adjust_priors(self, theta, dtheta, hist, bins):
        #change name
        #if there are priors, select initial guess from given distribution
        hist = hist * np.exp((-(bins - theta)**2)/(2*dtheta**2))
        hist = hist/np.sum(hist) #normalised prob dens function
        cum_sum = np.cumsum(hist) #cumulative distribution
        x01 = np.random.uniform(0, 1)
        ldx = np.nonzero(x01 <= cum_sum)[0][0]
        if ldx == 0:
            topx, botx = bins[ldx], 2* bins[ldx] - bins[ldx+1]
            top_cumsum, bot_cumsum = cum_sum[ldx], 0          
        else:
            topx, botx = bins[ldx], bins[ldx-1]
            top_cumsum, bot_cumsum = cum_sum[ldx], cum_sum[ldx-1]
        d_cumsum = (x01 - bot_cumsum)/(top_cumsum - bot_cumsum)
        theta_x = botx + d_cumsum*(topx-botx)
        return theta_x
    
    def _next_step_functions(self, dtheta, hist_arr, bins_arr):
        # next step function creating function
        # takes step value (dtheta), hist and bins of priors
        # returns correct step function for taking the next step in the MCMCMC
        dtheta = np.asarray(dtheta, dtype=float)
        has_prior = np.asarray(self.has_prior, dtype=bool)
    
        # Pre-select indices for prior vs no-prior
        idx_prior = np.where(has_prior)[0]
        idx_free  = np.where(~has_prior)[0]
    
        # Pre-extract arrays for faster closures
        hist_arr  = list(hist_arr)
        bins_arr  = list(bins_arr)
        #create next step function
        def step(theta, temp):
            new_theta = np.empty_like(theta, dtype=float)
            dtheta = self.dtheta * np.sqrt(temp)


            
            # For parameters with priors
            # for i in idx_prior:
            #     new_theta[i] = self._adjust_priors(theta[i],dtheta[i],hist_arr[i],bins_arr[i])
    
            # # For parameters without priors
            # for i in idx_free:
            #     new_theta[i] = self._no_priors(theta[i],dtheta[i])
    
            return new_theta
    
        return step  
        
    def log_prior_hist(self, x, hist, bins):
        """
        Evaluate a 1D prior stored as a histogram / sampled PDF.
        """
        if np.isscalar(hist) and np.isscalar(bins):
            if hist == 0 and bins == 0:
                return 0.0
        p = np.interp(x,bins,hist,left=0.0,right=0.0)
    
        if p <= 0:
            return -np.inf
    
        return np.log(p)
    
    
    def log_prior(self, theta):
        """
        Total log-prior for all six parameters.
        Assumes independent priors.
        """
        prior_hists = self.hist_arr
        prior_bins = self.bins_arr
        lp = 0.0
    
        for i in range(len(theta)):
    
            lp_i = self.log_prior_hist(theta[i],prior_hists[i],prior_bins[i])
    
            if not np.isfinite(lp_i):
                return -np.inf
    
            lp += lp_i
    
        return lp
        
    def _check_theta(self, theta_p):
        #checks to see if proposed theta is within the bounds
        bounds_arr = self.bounds
        low, high = theta_p < bounds_arr[:,0], theta_p > bounds_arr[:,1]
        #if no, reflects theta
        theta_p[low], theta_p[high] = np.minimum(2*bounds_arr[low,0] - theta_p[low], bounds_arr[low,1]), \
                        np.maximum(2*bounds_arr[high,1] - theta_p[high], bounds_arr[high,0])
        return theta_p

    # def do_MCMCMC(self,theta,aics,sample_cov,temp,tdx,n_steps = 20):    
    #     rng = np.random.default_rng()
    #     samples = []
    #     aics_lst = []
    #     theta_current = theta
    #     aics_current = aics
    #     acceptance_tracker = 0
    
    #     for _ in range(n_steps):
        
    #         theta_p = self.propose_theta(theta_current, sample_cov,rng, temp = temp)
    #         theta_p = self._check_theta(theta_p)
        
    #         aic_lst_temp = []
    #         fully_accepted = True
        
    #         logprior_old = self.log_prior(theta_current)
        
    #         logprior_new = self.log_prior(theta_p)
        
        
            
    #         for idx, aic_current in enumerate(aics_current):
    #             aic_proposed = self.post_funcs[f"layer_{idx}"](theta_p, using_RAiSE = True)
        
        
    #             with np.errstate(over='ignore', invalid='ignore'):
    #                 log_alpha = (-0.5 * (aic_proposed - aic_current)/ temp + logprior_new - logprior_old)
    #             aic_lst_temp.append(aic_proposed)
    #             test = np.log(rng.uniform())
    #             if test >= log_alpha:
                    
    #                 fully_accepted = False
    #                 break
        
            
    #         if fully_accepted:
    #             theta_current = theta_p
    #             aics_current = aic_lst_temp
    #             acceptance_tracker += 1

    #         samples.append(theta_current)
    #         aics_lst.append(aics_current)
                
    #     return samples, aics_lst, acceptance_tracker
    def do_MCMCMC(self, theta, aics, sample_cov, temp, tdx, post_funcs, n_steps=20):
        """
        Run n_steps of Metropolis-Hastings for one temperature chain.

        post_funcs - dict of posterior functions belonging exclusively to this
                     chain (keyed "layer_0", "layer_1", ...).  Passing it in
                     rather than reading self.post_funcs_per_temp[tdx] means
                     the function touches no shared mutable state during the
                     hot inner loop.
        """
        rng = np.random.default_rng()
        samples = []
        aics_lst = []
        theta_current = theta
        aics_current = aics
        acceptance_tracker = 0

        for _ in range(n_steps):

            theta_p = self.propose_theta(theta_current, sample_cov, rng, temp=temp)
            theta_p = self._check_theta(theta_p)

            aic_lst_temp = []
            fully_accepted = True

            logprior_old = self.log_prior(theta_current)
            logprior_new = self.log_prior(theta_p)

            for idx, aic_current in enumerate(aics_current):
                aic_proposed = post_funcs[f"layer_{idx}"](theta_p, using_RAiSE=True)

                with np.errstate(over='ignore', invalid='ignore'):
                    log_alpha = (-0.5 * (aic_proposed - aic_current) / temp + logprior_new - logprior_old)
                aic_lst_temp.append(aic_proposed)
                test = np.log(rng.uniform())
                if test >= log_alpha:
                    fully_accepted = False
                    break

            if fully_accepted:
                theta_current = theta_p
                aics_current = aic_lst_temp
                acceptance_tracker += 1

            samples.append(theta_current)
            aics_lst.append(aics_current)

        return samples, aics_lst, acceptance_tracker


    def _swap_temperatures(self):
        #parallel tempering
        #see if temperatures ought to be swapped
        
        #only considers odd/even pairs (otherwise, the swaps get strange)
        for i in range(self.odd_swaps % 2, len(self.temps) - 1, 2):
            swap_temps = True
            #get current temperatures and AICs
            T_i, T_j = self.temps[i], self.temps[i + 1]
            beta_i, beta_j = 1.0 / T_i, 1.0 / T_j
    
            aics_i, aics_j = self.aics_current[i], self.aics_current[i + 1]
            
            #test if each layer will swap. If each layer will swap, then swap. If one layer will not swap, then no layer swaps
            for kdx in range(len(aics_i)):
                aic_i = aics_i[kdx]
                aic_j = aics_j[kdx]
                swap_prob = np.exp((beta_i - beta_j) * (aic_i - aic_j) / 2)
                if np.random.uniform() >= swap_prob:                    
                    swap_temps = False
                    break
                    
            if swap_temps == True:
                self.theta_current[i], self.theta_current[i + 1] =  self.theta_current[i + 1], self.theta_current[i]
                self.aics_current[i], self.aics_current[i + 1] = self.aics_current[i + 1], self.aics_current[i]
                self.ks[i] += 1
                self.k_accept += 1
                if self.glb_steps > self.nburns:
                    self.k_accept_samples += 1
                print(f"Swapped chains {i} and {i+1} at iteration {self.glb_steps}")
    
        self.odd_swaps += 1 
    
    
    def _adapt_covarances(self, temp):
        tempdx = self.temps.index(temp)
        burn_samples = self.burn_samples[tempdx]
        start = max(0, self.glb_steps - self.window)  # never go before adapt_start
    
        if (self.glb_steps - start) < self.window:
            return
        estimated_cov = np.cov(
            np.array(burn_samples[start:self.glb_steps]),
            rowvar=False
        )
        
    
        alpha = np.minimum(1.0, 2*self.glb_steps/self.nburns)
    
        
        #slowly introduce the estimated covariance
        sample_cov = self.sigma * ((1 - alpha) * self.initial_cov + alpha * estimated_cov)                    
        # Regularise relative to the scale of the blended covariance
        eps = 1e-4 * np.trace(sample_cov) / len(self.bounds)
        sample_cov += eps * np.eye(len(self.bounds))
    
        self.covariances[tempdx] = sample_cov

    # def _run_all_chains(self, n_steps=20):
    #     import time
    #     # t0 = time.perf_counter()
        
    #     with ProcessPoolExecutor(max_workers=len(self.temps)) as executor:
    #         def timed_do(temp_idx, temp):
    #             wall_start = time.perf_counter()
    #             cpu_start  = time.thread_time()   # CPU seconds for this thread only
            
    #             result = self.do_MCMCMC(
    #                 self.theta_current[temp_idx], self.aics_current[temp_idx],
    #                 self.covariances[temp_idx], temp, temp_idx,
    #                 self.post_funcs_per_temp[temp_idx], n_steps=n_steps
    #             )
            
    #             wall = time.perf_counter() - wall_start
    #             cpu  = time.thread_time()  - cpu_start
    #             print(f"chain {temp_idx}: wall={wall:.2f}s  thread_cpu={cpu:.2f}s  ratio={cpu/wall:.2f}")
    #             return result    
    #         futures = [executor.submit(timed_do, i, t) for i, t in enumerate(self.temps)]
    #         results = [f.result() for f in futures]
    #     return results

    #loky
    # def _run_all_chains(self, n_steps=20):
    #     with get_reusable_executor(max_workers=len(self.temps)) as executor:
    #         futures = [
    #             executor.submit(
    #                 self.do_MCMCMC,
    #                 self.theta_current[i],
    #                 self.aics_current[i],
    #                 self.covariances[i],
    #                 temp,
    #                 i,
    #                 self.post_funcs_per_temp[i],
    #                 n_steps=n_steps
    #             )
    #             for i, temp in enumerate(self.temps)
    #         ]
    #         results = [f.result() for f in futures]
    #     return results
    #USE This one:
    def _run_all_chains(self, n_steps=20):
        # import time
        # t0 = time.perf_counter()

        with ThreadPoolExecutor(max_workers=len(self.temps)) as executor:
            def timed_do(temp_idx, temp):
                # start = time.perf_counter() - t0
                result = self.do_MCMCMC(
                    self.theta_current[temp_idx],
                    self.aics_current[temp_idx],
                    self.covariances[temp_idx],
                    temp, temp_idx,
                    self.post_funcs_per_temp[temp_idx],
                    n_steps=n_steps
                )
                # end = time.perf_counter() - t0
                # print(f"chain {temp_idx}: {start:.2f}s — {end:.2f}s")
                return result
    
            futures = [executor.submit(timed_do, i, t) for i, t in enumerate(self.temps)]
            results = [f.result() for f in futures]
        return results


    # def _run_all_chains(self, n_steps=20):
    #     with ThreadPoolExecutor(max_workers=len(self.temps)) as executor:
    #         futures = [
    #             executor.submit(
    #                 self.do_MCMCMC,
    #                 self.theta_current[temp_idx],
    #                 self.aics_current[temp_idx],
    #                 self.covariances[temp_idx],
    #                 temp,
    #                 temp_idx,
    #                 self.post_funcs_per_temp[temp_idx],  # each chain's own posterior functions
    #                 n_steps=n_steps
    #             )

    #             for temp_idx, temp in enumerate(self.temps)
    #         ]
    #         # results come back in submission order (same order as self.temps)
    #         results = [f.result() for f in futures]

    #     return results  # list of (samples, aics_lst, acceptance_tracker)

    def _make_posterior_functions(self, res_lst, parameters, nchains):
       #makes individual posterior function for each temperature
        post_funcs_per_chain = []
        for _ in range(nchains):
            # Fresh posterior_class instance for this chain.
            pc = self.posterior(**self.forward_kwargs)
            funcs = {}
            for idx in range(len(res_lst)):
                def make_f(pc, idx):
                    return pc.create_posterior_function(res_lst[idx], parameters[idx])
                funcs[f"layer_{idx}"] = make_f(pc, idx)
            post_funcs_per_chain.append(funcs)
        return post_funcs_per_chain