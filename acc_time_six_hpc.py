import numpy as np
import timeit
import matplotlib.pyplot as plt
import pandas as pd

import RAiSEHD4 as RAiSE
import cProfile

import numpy as np
from multiprocessing import Pool
import timeit
import matplotlib.pyplot as plt
import pandas as pd
import multiprocessing
from multiprocessing import Process

import os
import numbers
import RAiSE_attributes_latest as ra
import itertools
from scipy import ndimage
import ellipse_fitting_LATEST as ef
import cProfile
import pstats
import csv


max_radius = 1.5

import RAiSE_attributes_latest as ra
from astropy.cosmology import FlatLambdaCDM
from astropy import units as u
import pandas as pd
from astropy.convolution import Gaussian2DKernel, interpolate_replace_nans,convolve_fft
from RAiSE_posterior_class_nosb_jitter_sqrt1_min_unc import RAiSE_posterior
#from parallel_tempering_class import MCMCMC
from MCMCMC import MCMCMC
import time
import get_initial_jets as gij
import prior_functions as priors

from pebble import concurrent

from concurrent.futures import TimeoutError



def _save_profile_stats(stats, theta_name,folder):
    filename = folder + theta_name + '_profile_stats.csv'
    # filename = "layer_139_time/stats_" + theta_name + '_layer_28.csv'   
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
    
        # Header
        writer.writerow([
            "function",
            "ncalls",
            "tottime",
            "percall_tottime",
            "cumtime",
            "percall_cumtime"
        ])
    
        for func, stat in stats.stats.items():
    
            cc, nc, tt, ct, callers = stat
    
            filename, line, funcname = func
    
            writer.writerow([
                f"{filename}:{line}({funcname})",
                nc,
                tt,
                tt / nc if nc else 0,
                ct,
                ct / nc if nc else 0
            ])
@concurrent.process(timeout=20000)
def get_jets(n_jets, bins_arr, hist_arr, bounds, fit_dic, parms_const, freq, beam_params_lst, beam_rms_lst,posterior,\
                    resolution = '__512',cont = 5, redshift = 0.01, geometric_idx = 0, H0 = 70, particle_data_gamma = None):
    obs_dic = {'flux': [0], 'geom': [0]}
    
    obj = posterior(obs_dic, cont, freq, fit_dic, parms_const,redshift,  beam_rms_lst, beam_params_lst, resolution, particle_data_gamma, geometric_idx = geometric_idx, H0 = H0)
    
    mask = np.array(list(fit_dic.values()), dtype=bool)
    hist_select = [h for h, m in zip(hist_arr, mask) if m]
    bins_select = [h for h, m in zip(bins_arr, mask) if m]
    bounds_select = bounds[mask]
    jets = []
    fit_lst = np.nonzero(list(fit_dic.values()))[0]
    fit_idx = list(fit_dic.values())

    hists_trans = hist_select #jet_power_hist_trans - gauss_finder(jp[0],jet_power_bins, jet_power_hist_trans, jet_power_bounds)
    
    while len(jets) < n_jets:
        parms_const = np.array(parms_const)
        
        jet_power = parms_const[0]
        source_age = parms_const[1]
        halo_mass = parms_const[2]
        equipartition = parms_const[3]
        spectral_index = parms_const[4]
        axis_ratio = parms_const[5]


        lum_data = []
        beam_test = []

        df, dg_gamma, particle_data_gamma = RAiSE.RAiSE_run(freq, redshift, axis_ratio, jet_power=jet_power, source_age=source_age, \
                    halo_mass=halo_mass, angle=0.,\
                    resolution=resolution,equipartition = equipartition,spectral_index = spectral_index,\
                                                                particle_data = particle_data_gamma)
        if len(dg_gamma) == len(freq):
            cols = list(dg_gamma[0].columns.tolist())
            rows = list(dg_gamma[0].index)
            try:
                pixel_size_kpc = ((cols[1] - cols[0]) * (rows[1] - rows[0]))*3.086e+19
            except:
                continue
            R = rows[0]
            d = -df[0]['Size (kpc)'][0]/2
            dr = rows[1] - rows[0]
            
            n = (R - d)/dr               
            unc_lst = []
            k = 0
    
            for image_data in dg_gamma:      
            
                
                
                particle_data = particle_data_gamma
                beam_params  = beam_params_lst[k]
                beam_rms  = beam_rms_lst[k]
    
                beam_fwhm_arcsec = beam_params[0]
                
                maxes_only = True
            
                #image_data = df
                #raise_pixel_size_kpc = [(cols[1] - cols[0]),  (rows[1] - rows[0])]
                #image_data = np.pad(image_data, (np.shape(df)[1]//2+1, np.shape(df)[1]//2+1), 'constant', constant_values=(0))    
           
                image_data, beam_area_pixels,raise_cdelts = obj._prep_raise_arcsec_jy(image_data, beam_rms, beam_fwhm_arcsec) 
                beam_test.append(np.max(image_data)/beam_rms)
                
                if k == geometric_idx:
                    geometric_results =  obj._get_geometric_attributes(image_data, raise_cdelts, beam_params, beam_rms,cont,  using_RAiSE = True)
            
                lum_value = obj._process_flux(image_data, raise_cdelts, beam_params, beam_rms, using_RAiSE = True)
                lum_data.append(lum_value)

                
                k += 1
            you_shall_not_pass = False
            example_dic = {'flux': lum_data, 'geom': [geometric_results]}
            # if jet exists and it can be seen:
            import os
    
            lum_data = np.array(lum_data)
    
            # print("All jets exist at all frequencies: " + str(len(lum_data) == 4))
            # print("All images are brighter than 5 times the beam rms: " + str(np.all(np.array(beam_test) > 5)))
            # print("There is some geometry: " + str(len(np.shape(geometric_results)) == 2))
            # print("The width is more than 10 pixels across: " + str(geometric_results[0][0] > 10 * raise_cdelts[0]))
            if len(lum_data) == len(freq) and np.all(np.array(beam_test) > 5) and len(np.shape(geometric_results)) == 2 and (geometric_results[0][0] > 10 * raise_cdelts[0]):
                jets.append(parms_const)
                print("Jet exists!")
                print(parms_const)
                go = True
            else:
                go = False


    return example_dic, go, particle_data_gamma

    

c = 3e8

axis_ratio = 2.8
active_age=10.14
jet_lorentz=5.
equipartition=-1.5
spectral_index=0.7
gammaCValue=5./3

halo_mass = 13.5
redshift = 0.01
resolution = '__512'
parm_lst = []

#Set up Priors

#bounds to be used
jet_power_bounds = [34, 42]
source_age_bounds = [5, 9]
halo_mass_bounds = [11, 16.99]
equipartition_bounds = [-2.7,-0.7]
spectral_index_bounds = [0.501,1]
axis_ratio_bounds = [1.1,10]
# bounds must contain only the limits of the parameters that you are varying in the order in which they appear in the fit_dic. 
# If any more, it will break (e.g it could pass a redshift value into halo mass when running RAiSE)
bounds = np.array([jet_power_bounds, source_age_bounds, halo_mass_bounds, equipartition_bounds, spectral_index_bounds, axis_ratio_bounds])
parm_dic = {'jet_power':True,'source_age':True,'halo_mass':True,'equipartition_factor':True,\
           'spectral_index':True,'axis_ratio':True}

#get priors

jet_power_bins, jet_power_hist = priors.flat_prior(jet_power_bounds)

source_age_bins, source_age_hist = priors.flat_prior(source_age_bounds)

halo_mass_bins, halo_mass_hist = priors.halo_mass_prior(halo_mass_bounds, redshift)

equipartition_bins, equipartition_hist = priors.equipartition_prior(equipartition_bounds)

spectral_index_bins, spectral_index_hist = priors.spectral_index_prior(spectral_index_bounds)

axis_ratio_bins, axis_ratio_hist = priors.axis_ratio_prior(axis_ratio_bounds)



hist_arr = [jet_power_hist,source_age_hist,halo_mass_hist,equipartition_hist,spectral_index_hist,axis_ratio_hist]
bins_arr = [jet_power_bins,source_age_bins,halo_mass_bins,equipartition_bins,spectral_index_bins,axis_ratio_bins]

#only include those priors that we care about
mask = np.array(list(parm_dic.values()), dtype=bool)
hist_select = [h for h, m in zip(hist_arr, mask) if m]
bins_select = [h for h, m in zip(bins_arr, mask) if m]


#### Properties of the telescope to convolve with #####
frequency = [np.log10(150e6),np.log10(610e6), np.log10(1.4e9), np.log10(4.86e9)]
geometric_idx = frequency.index(np.log10(1.4e9))


# cdelts = [0.7, 0.7]
# cdelts_3d6cm = [0.7, 0.7]
beam_params_3d6cm = [2.0, 2.0, 0.0]
beam_rms_3d6cm = 5.4726046e-05
# cdelts = [0.7, 0.7]
beam_params = [2., 2., 0.0]
beam_rms = 5.4726046e-05


# cdelts_1d36 = [1.5, 1.5]
beam_params_1d36 = [13.3, 8.7, 463644.0]
beam_rms_1d36 = 0.00064

# cdelts_4d86 = [1.2, 1.2]
beam_params_4d86  = [3.7, 3.7, 0.0]
beam_rms_4d86  = 2.6e-05

beam_params_150 = [6, 6, 0] # from LOFAR
beam_rms_150 = 84e-6

beam_params_610 = [5,6,0] #From GMRT
beam_rms_610 = 60e-6

beam_params_lst = [beam_params_150, beam_params_610, beam_params_1d36, beam_params_4d86]
beam_rms_lst = [beam_rms_150, beam_rms_610, beam_rms_1d36, beam_rms_4d86]

#set up posterior class
#only temporary



# H0 = 70
# cont = 5
# obj = RAiSE_posterior(obs_dic, cont, frequency, parm_dic, parms_const,redshift,  beam_rms_lst, beam_params_lst, resolution, particle_data_gamma, geometric_idx = geometric_idx, H0 = H0)

##### Set up the MCMCMC class #####
#temporary kwargs
# resolution = '__8'
# particle_data = None
# H0 = 70
# cont = 5
# example_dic = {'flux':0, 'geom':0}
# parms_const = [36, 5, 11, -1.5, 0.7, 2.83]


# kwargs =  dict(
#     obs_dic=example_dic,
#     cont=cont,
#     frequency=frequency,
#     parm_dic=parm_dic,
#     parms_const=parms_const,
#     redshift=redshift,
#     beam_rms_lst=beam_rms_lst,
#     beam_params_lst=beam_params_lst,
#     resolution=resolution,
#     particle_data=particle_data,
#     geometric_idx = geometric_idx,
# )

# sigma = 0.01
# nburns = 1500
# temps = [1,np.sqrt(50),50]
# nsamples = 1500

# MCMCMC_class = MCMCMC(nsamples, nburns, RAiSE_posterior, hist_select, bins_select,bounds[mask], **kwargs)

# seed = 123456

# m_lst = [0,1,2,3,4]

sigma = 0.01
nburns = 1500
temps = [1,np.sqrt(50),50]
nsamples = 1500
cont = 5
particle_data = None
H0 = 70
# for temps in temperatures:
#     temp_str = "_".join(map(str, temps))
#     temppath = os.path.join('data',temp_str)
#     for jet in jets:
#         jet_power = jet[0]
#         source_age = jet[1]
#         halo_mass = jet[2]
#         jet_str = 'jp_' + str(round(jet_power,2)) + '_sa_' + str(round(source_age,2)) + '_hm_' + str(round(halo_mass,2))
#         jetpath = os.path.join(temppath,jet_str)
#         for sig in sig_lst:
#             sig_str = str(round(sig, 2))
#             sigpath = os.path.join(jetpath,sig_str)
#             for burns in burns_lst:
#                 burns_str = str(burns)
#                 newpath = os.path.join(sigpath,burns_str)
#                 print(newpath)


##### build the set of jets to pass over

layer_lst = [['__2', '__32'], ['__2', '__8'], ['__2'], ['__8'], ['__2', '__2']]
j_lst = np.arange(37, 42, 1)
t_lst = np.arange(6, 9, 0.5)
h_lst = np.arange(12, 16, 1)

equipartition_factor = -1.5
spectral_index = 0.7
axis_ratio = 2.83

#three constants
#first three are deliberatly wrong, so that RAiSE will crash if they are entered by mistake
parms_const = [7.5, 16, 32, equipartition_factor, spectral_index, axis_ratio]

constants = (equipartition_factor, spectral_index, axis_ratio)

jet_lst = [combo + constants for combo in itertools.product(j_lst, t_lst, h_lst)]


jet_df = pd.read_csv('six_by_six.csv')


# pass over each jet
def main(jet_idx=None):
    m = 0
    particle_data = None

    if jet_idx is None:
        jet_idx = 0
    print("jet idx = " + str(jet_idx))

    jet = jet_df.iloc[jet_idx]
    
    jet_power = jet['0']
    source_age = jet['1']
    halo_mass = jet['2']
    equipartition = jet['3']
    spectral_index = jet['4']
    axis_ratio = jet['5']    
    jet_str = '_jp_' + str(round(jet_power,2)) + '_sa_' + str(round(source_age,2)) + '_hm_' + str(round(halo_mass,2)) +\
        '_eq_' + str(round(abs(equipartition), 2)) + '_si_' + str(round(spectral_index,2)) + '_ar_' + str(round(axis_ratio,2))
    
    layer_idx = None
    for i, layer in enumerate(layer_lst):
        layer_str = '_'.join(s.lstrip('_') for s in layer)
        folder = 'six_by_six_' + str(temps[-1]) + '/' + layer_str + '/'
        if not os.path.exists(folder):
            os.makedirs(folder)
    
    for i, layer in enumerate(layer_lst):

        theta_name = str(m) + jet_str
        samples_savename = folder + theta_name + '_samples.csv'
    
        if os.path.exists(samples_savename):
            print(theta_name + " exists.")
        else:
            print(theta_name + " does not exist.")
            layer_idx = i
            break          # stop at the first missing layer
    
    # Get the 'observed' jet from RAiSE
    try:
        print(particle_data)
        jet = np.array(jet)[1:]
        future =  get_jets(1, bins_arr, hist_arr, bounds, parm_dic, jet, frequency, beam_params_lst, beam_rms_lst,RAiSE_posterior,\
                        resolution = '__512',cont = cont, redshift = redshift, geometric_idx = geometric_idx, H0 = H0, particle_data_gamma = particle_data)
        example_dic, go, particle_data = future.result()
    except TimeoutError:
        print("Function terminated: exceeded 20000 second time limit")
        go = False

    
    #go is a Boolean which determines whether the jet exists and is reasonbaly visible
    if go:
        
        #get initial jet
        seed = round(m * 1000 + jet_power * 100 + source_age * 10 + halo_mass)
        first_jets = gij.get_initial_jets(1, len(temps), bins_arr, hist_arr, bounds, parm_dic, jet, frequency,  beam_params_lst, beam_rms_lst, posterior = RAiSE_posterior,geometric_idx = geometric_idx, seed = seed)

        fit_idx = list(parm_dic.values())   


        first_jets = np.asarray(first_jets)[:, :, fit_idx][0]        
        bounds_select = bounds[mask]

        kwargs =  dict(
            obs_dic=example_dic,
            cont=cont,
            frequency=frequency,
            parm_dic=parm_dic,
            parms_const=parms_const,
            redshift=redshift,
            beam_rms_lst=beam_rms_lst,
            beam_params_lst=beam_params_lst,
            resolution=resolution,
            particle_data=particle_data,
            geometric_idx = geometric_idx,
            sigma = sigma
        )
        print("first guess")
        print(first_jets)

        #create MCMCMC class
        MCMCMC_class = MCMCMC(nsamples, nburns, RAiSE_posterior, hist_select, bins_select,bounds_select, **kwargs)
        #run for each layer
        for layer_idx in range(layer_idx, len(layer_lst)):
            print(layer_idx)
            print(layer_lst[layer_idx])
            res_lst = layer_lst[layer_idx]
            layer_str = '_'.join(s.lstrip('_') for s in res_lst)

            #make sure each layer has the correct parameters
            if len(res_lst) == 1:
                parameters = [['flux', 'geom']]
            else:
                parameters = ['flux', 'geom']
        
            
            profiler = cProfile.Profile()
            profiler.enable()

            print("running")
            print(res_lst)
            print(parameters)
            
            wall_start1 = time.perf_counter()
            process_start1 = time.process_time()

            #Run MCMCMC
            samples_2, aics, accept_k, ks, acceptance_samples_rate_tracker, covs, k_accept_samples = MCMCMC_class.run(res_lst, parameters, seed = seed, temps = temps, first_guess = first_jets, sigma = sigma, savename = False, folder = None)
            
            wall_end1 = time.perf_counter()
            process_end1 = time.process_time()
            
            profiler.disable()
        
            # Save profiler data
            stats = pstats.Stats(profiler)
            
            _save_profile_stats(stats, theta_name, folder = folder)                    
                            
            df = pd.DataFrame(np.array(samples_2))
            samples_savename = folder + theta_name + '_samples.csv'
            df.to_csv(samples_savename)
            
            time_savename = folder + theta_name + '_time.csv'
            
            dft = pd.DataFrame(np.array([wall_end1 - wall_start1,process_end1 - process_start1, accept_k]))
            dft.to_csv(time_savename)  
            
            aics_savename = folder + theta_name + '_aics.csv'
            dg = pd.DataFrame(np.array(aics))
            dg.to_csv(aics_savename)
            
            list_of_params = [accept_k, 0, k_accept_samples, acceptance_samples_rate_tracker]
            
            np.savetxt(folder + theta_name + '_end_data.csv' , list_of_params , delimiter=",")
            dummy = 0
            for covariance in covs:
                np.savetxt(folder + theta_name + str(dummy) + "_end_cov.csv" , covariance , delimiter=",")  
                dummy += 1

    else:
        no_columns = sum(mask)
        for li in range(layer_idx, len(layer_lst)):
            layer = layer_lst[li]
            layer_str = '_'.join(s.lstrip('_') for s in layer)
            folder = 'six_by_six/' + layer_str + '/'
            samples_savename = folder + theta_name + '_samples.csv'
            df = pd.DataFrame(np.array([[np.nan] * no_columns] * nsamples))
            df.to_csv(samples_savename)
    
if __name__ == '__main__':
    import sys
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(jet_idx=idx)