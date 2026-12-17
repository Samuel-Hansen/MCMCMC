import RAiSE_attributes_latest as ra
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

import matplotlib.pyplot as plt
import numpy as np
from ipywidgets import interact


# clickable_array.py
import matplotlib.pyplot as plt
import numpy as np

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display

# interactive_click_plot.py
import matplotlib.pyplot as plt
import numpy as np

from astropy.io import fits
from astropy.wcs import WCS
from radio_beam import Beam # pip install radio-beam


                    # why are you importing the same package multiple times?



def interactive_jet(image_file, maxes_only = True, cont = 5):
    """
    docstirngs
    """
    
    # add comment
    image_data, wcs, cdelts, beam_params, beam_rms = get_fits_parameters(image_file)
    
    # add comment
    x_values = np.arange(0, image_data.shape[0])
    y_values = np.arange(0, image_data.shape[1])
    X, Y = np.meshgrid(x_values, y_values, indexing = 'ij')

    # add comment
    fig = plt.figure(1)
    ax = plt.subplot(projection=wcs, slices=('x', 'y'))
    ax.coords[0].set_ticklabel(exclude_overlapping=True)
    
    # add comment
    ax.pcolor(X, Y, np.log10(np.maximum(image_data, beam_rms)))
    ax.grid(color='white', ls='solid', lw=0)        # lw=0, does the color matter?
    
    ax.set_xlabel('right ascension', fontsize=13)
    ax.set_ylabel('declination', fontsize=13)
    
    # add comment
    text = ax.text(ax.get_xlim()[0],ax.get_ylim()[0], r'Select AGN Core', va="bottom", ha="left", color='white')
    
    # add comment
    count = 0
    lobe_coords, core_coords = [], []
    n_lst, s_lst = [], []
        
#    ring_coords, rotated_data = ra.RAiSE_attributes(image_data, cdelts, beam_params, beam_rms, [260, 253], [276, 338], cont_level=5)
#    ring_coords, rotated_data = ra.RAiSE_attributes(image_data, cdelts, beam_params, beam_rms, [260, 253], [240, 177], cont_level=5)

    #x_values = np.arange(0, len(rotated_data[:,0]), 1)
    #y_values = np.arange(0, len(rotated_data[0,:]), 1)
    #X, Y = np.meshgrid(x_values, y_values, indexing = 'ij')
    #ax.pcolor(X, Y, np.log10(np.maximum(rotated_data, beam_rms)))

    #ax.scatter(ring_coords[0], ring_coords[1], s=1, c = 'orangered', zorder=10000)
            
    #%matplotlib ipympl
    # enable interactivity if running in a normal Python shell
    plt.ion()
    
    # add comment           # not that fond of a function definition in a function, but likely will not work otherwise
    def onclick(event):
        nonlocal count # use count variable outside function

        # add comment
        ix, iy = event.xdata, event.ydata
        
        # select AGN core
        if count == 0:
            # fit beam to flux near point
            ax.plot(ix, iy, 'x', c='cyan')
            core_coords.append([ix, iy])
            # next text
            text.set_text('Select North Lobe')
            text.set_text((ix, iy))
        # select north lobe
        elif count == 1:
            # fit ellipse to flux near point
            ax.plot(ix, iy, 'x', c='cyan')
            lobe_coords.append([ix, iy])

            try:
                ring_coords,fit_coords, rotated_data, results = ra.RAiSE_attributes(image_data, cdelts, beam_params, beam_rms, core_coords[-1], lobe_coords[-1], cont_level=5)
                n_lst.append([ring_coords, rotated_data, results])
                
                #x_values = np.arange(0, len(rotated_data[:,0]), 1)
                #y_values = np.arange(0, len(rotated_data[0,:]), 1)
                #X, Y = np.meshgrid(x_values, y_values, indexing = 'ij')
                #ax.pcolor(X, Y, np.log10(np.maximum(rotated_data, beam_rms)))
    
                ax.scatter(ring_coords[0], ring_coords[1], s=1, c = 'orangered', zorder=10000)
                ax.scatter(fit_coords[0], fit_coords[1], s=1, c = 'yellow', zorder=10000)

            except Exception as e:
               print("womp womp")
               text.set_text(str(e))
    
            # next text
            #text.set_text('Select South Lobe')
            #text.set_text((ix, iy))

        # select south lobe
        elif count == 2:
            # fit ellipse to flux near point
            ax.plot(ix, iy, 'x', c='cyan')
            lobe_coords.append([ix,iy])   

            #try:
            ring_coords,fit_coords, rotated_data, results = ra.RAiSE_attributes(image_data, cdelts, beam_params, beam_rms, core_coords[-1], lobe_coords[-1], cont_level=5)
            s_lst.append([ring_coords, rotated_data, results])
                
            ax.scatter(ring_coords[0], ring_coords[1], s=1, c = 'orangered', zorder=10000)
            ax.scatter(fit_coords[0], fit_coords[1], s=1, c = 'yellow', zorder=10000)

            #ax.fill(ring_coords[0], ring_coords[1], c = 'blue', alpha = 0.5)
            #except Exception as e:
            #    print("womp womp")
            #    text.set_text(str(e))
      
            # next text
            text.set_text(r' Add to Catalogue')
        else:
            # confirm text        
            text.set_text(r'Done ...')
    
            fig.canvas.mpl_disconnect(cid)
        
        count = count + 1
    
    fig.canvas.mpl_connect('button_press_event', onclick)
    plt.show()
    return n_lst, s_lst


def get_fits_parameters(fits_image):

    # open fits image
    hdu = fits.open(fits_image)[0]
    
    # ensure FITS image data is in correct format
    naxis = len(np.shape(hdu.data))
    if naxis == 2:
        image_data = hdu.data.T # output as ra/dec order
    elif naxis == 3:
        image_data = hdu.data[0, :, :].T
    elif naxis == 4:
        image_data = hdu.data[0, 0, :, :].T
    elif naxis == 5:
        image_data = hdu.data[0, 0, 0, :, :].T
    else:
        raise Exception('Invalid number of axes in FITS image.')
        
    # find beam parameters and image projection
    wcs = WCS(hdu.header, naxis=2)
    cdelts = [np.abs(hdu.header['CDELT1'])*3600, hdu.header['CDELT2']*3600]
    beam_params = __get_beam_parameters(hdu.header)
    
    # find standard deviation to generate noise floor in images
    beam_rms = np.std(np.append(image_data[image_data < 0], -image_data[image_data < 0]))
    
    return image_data, wcs, cdelts, beam_params, beam_rms
    
def __get_beam_parameters(header, bmin = None, bmaj = None, pa = None):
     
    # find beam size in arcseconds using package (to avoid issues with different formats)
    try:
        image_beam = Beam.from_fits_header(header) # gives in degrees by default
        bmaj = image_beam.major.value*3600
        bmin = image_beam.minor.value*3600
        bpa = image_beam.pa.value*3600
    except:
        print("No BMIN, BMAJ or PA found in header. Using given values")
        bmaj = None
        bmin = None
        bpa = None
    
    return [bmaj, bmin, bpa] # convert from FWHM to sigma

def reproduce_my_jet(df, synth_beam, save_name = "mcmc_jet"):
    #out = Output()
    # next_button = Button(description="Confirm / Next")
    # reset_button = Button(description = "Reset")
    n_parm_lst = []
    s_parm_lst = []
    beam_param_lst = []
    coord_lst = []
    cont_lst = list(df['cont'])
    maxes_only = True
    for idx in range(np.shape(df)[0]):
        image_file = '~/Downloads/' + df['fits_name'][idx]
        core_coords = [[df['core_x'][idx], df['core_y'][idx]]]
        lobe_coords = [[df['lobe_x_n'][idx],df['lobe_y_n'][idx]]]
        cont = cont_lst[idx]
        try:
            image_data, wcs, beam_params, beam_rms = ra._get_image_parameters(image_file)
    
        except TypeError:
            bmin = synth_beam[0]
            bmaj = synth_beam[1]
            bpa  = synth_beam[2]
            image_data, wcs, beam_params, beam_rms = ra._get_image_parameters(image_file, bmin, bmaj, bpa)
        beam_params.append(beam_rms)
        cdelts = [beam_params[0],beam_params[1]]
        beam_area_pix = beam_params[2]
        
        x_values = np.arange(0, len(image_data[:,0]), 1)
        y_values = np.arange(0, len(image_data[0,:]), 1)
        X,Y = np.meshgrid(x_values, y_values, indexing = 'ij')
        
        #image_data = image_data[50:-50,50:-50]
        # find standard deviation to generate noide floor in images
        stdev = np.std(np.append(image_data[image_data < 0], -image_data[image_data < 0]))

        
        count = 0
        
        n_lst = []
        s_lst = []
        #%matplotlib ipympl
        plt.ion()  # enable interactivity if running in a normal Python shell
            
        dic_lst = []
        #global count
        #global coords    
        img_data3 = image_data
        n_parms,n_ellip,n_skew, n_rotated_image, n_points, n_gauss_image,n_weights_plt, n_ross_weight, n_unc = \
        ra._lobe_attributes(img_data3, core_coords, lobe_coords, beam_rms,cdelts,beam_area_pix, cont = cont, maxes_only = maxes_only)
        n_lst.append(n_lst.append([n_parms,n_ellip,n_skew, n_rotated_image, n_points, n_gauss_image,n_weights_plt, n_unc]))

        core_coords = [[df['core_x'][idx], df['core_y'][idx]]]
        lobe_coords = [[df['lobe_x_s'][idx],df['lobe_y_s'][idx]]]
        s_parms,s_ellip,s_skew, s_rotated_image, s_points, s_gauss_image,s_weights_plt, s_ross_weight, s_unc = \
        ra._lobe_attributes(img_data3, core_coords, lobe_coords, beam_rms,cdelts,beam_area_pix, cont = cont, maxes_only = maxes_only)
        s_lst.append([s_parms,s_ellip,s_skew, s_rotated_image, s_points, s_gauss_image,s_weights_plt, s_unc])


        coord_lst.append([core_coords,[[df['lobe_x_n'][idx],df['lobe_y_n'][idx]], [df['lobe_x_s'][idx],df['lobe_y_s'][idx]]]])
        beam_param_lst.append(beam_params)
        n_parm_lst.append(n_lst)
        s_parm_lst.append(s_lst)

    file_lst = list(df['fits_name'])
    freq_lst = list(df['frequency'])

    results = [
        (
            file.split('/')[-1],
            np.log10(freq),
            [coords_lst[0][0][0],
            coords_lst[0][0][1],
            
            coords_lst[1][0][0],
            coords_lst[1][0][1],
            
            coords_lst[1][1][0],
            coords_lst[1][1][1]],
            
            n_parm_item[0][0],
            n_parm_item[0][-1],
            s_parm_item[0][0],
            s_parm_item[0][-1],
            beam_params[:2],   # cdelts
            beam_params[3],    # beam_fwhm_arcsec
            beam_params[-1],    # beam_rms
            cont
        )
        for file, freq, coords_lst, n_parm_item,s_parm_item, beam_params, cont in zip(file_lst, freq_lst,coord_lst, n_parm_lst,s_parm_lst, beam_param_lst, cont_lst)
    ]
    
    file_name, freqs,cooords, n_parms, n_unc,s_parms,s_unc, cdelts_lst, beam_fwhm_arsec_lst, beam_rms_lst, cont_lstt = map(list, zip(*results))
    
    big_lst = [
        [file,freq, *coooords, *nparms, *nuncs, *sparms, *suncs, *cdelts, beam_fwhm, beam_rms, cont]
        for file,freq, coooords, nparms, nuncs,sparms, suncs, cdelts, beam_fwhm, beam_rms, cont in zip(
            file_name,freqs,cooords, n_parms, n_unc,s_parms, s_unc, cdelts_lst, beam_fwhm_arsec_lst, beam_rms_lst, cont_lstt
        )
    ]
    columns = ["fits_name", "frequency", "core_x", "core_y", "lobe_x_n", "lobe_y_n","lobe_x_s", "lobe_y_s",
               "width_n", "length_n", "extent_n", "luminosity_n",
               "unc_width_n","unc_length_n","unc_extent_n","unc_luminosity_n",
               "width_s", "length_s", "extent_s", "luminosity_s",
               "unc_width_s","unc_length_s","unc_extent_s","unc_luminosity_s",
               "cdelts1","cdelts2","beam_fwhm_arcsec","beam_rms", "cont"]
    df = pd.DataFrame(big_lst, columns = columns)
    df.to_csv(save_name +".csv", index=False)

    print("Saved!")    