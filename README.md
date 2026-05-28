# Introduction

This package provides a Python implementation of the Optimal Estimation (OE) approach
(see, e.g., https://doi.org/10.1142/3171 and https://doi.org/10.1029/RG014i004p00609). 
It can be used for the retrieval of atmospheric properties, such as temperature, 
species concentration, winds, etc. from high- or low-resolution spectroscopic data.

Requires packages: `numpy, scipy, astropy, multiprocessing, subprocess, pickle, configparser, copy, time, sys, os`.
Optional Intel MKL Python library could be used to speed up matrix operations.

# Content of the package

poe.py
-------
Defines basic class for the solution of the OE problem. It calls forward model
that must be provided by the user, be defined in a separate class, and accept
model-specific arguments. The pOE class provides two methods for the solution
of the inverse problem:

1. LM1, or the n-form of the OE problem, which uses Non-linear Levenberg-Marquardt algorithm 
with gamma scalling of the covariance matrix.

2. LM2, or the m-form of the OE problem, which uses Non-linear Levenberg-Marquardt algorithm 
with gamma scalling of the state vector.

In practice, LM1 method is good and stable enough for most problems.

invparam.py
-----------
This class defines inversion parameters of the Levenberg-Marquardt algorithm like, 
e.g., errors, numerical tolerance, number of iterations, etc.

readin.py
---------
Defines the class that reads the input data and sets the initial guess for the state vector.

The observed data is provided in separate ASCII file(s) that can have various input formats 
(see comments in the source files). 

The initial atmospheric state must be provided in specific block-like format.
An exmaple of the input file for the MPS forward model is given in the example folder.

forward.py
----------
Defines the class that handles calculation of the forward model.
This class must be provided by the user, and it must define
`forward_model()` method that returns predicted spectrum for a given set of free parameters:
```
def forward_model(self,prefix,htp,obs,cs,op,xvec,evec,xvec_name,log_vmr=False,nthreads=0):
...
#
# call your favorite forward model here
#
y = func()
...
return y
```
The pOE package works with two types of forward models. First one is the forward model
developed at the Max-Planck-Institute for Solar System Research by Christopher Jarchow et al. 
(e.g., [1995SPIE.2586..196J](https://ui.adsabs.harvard.edu/abs/1995SPIE.2586..196J)), 
that calculates spectra of Solar System planets at microwave frequencies. 
The second one is the [Tau-REx](https://github.com/ucl-exoplanets/TauREx3) forward model described 
in [2015ApJ...802..107W](https://ui.adsabs.harvard.edu/abs/2015ApJ...802..107W) 
and [2015ApJ...813...13W](https://ui.adsabs.harvard.edu/abs/2015ApJ...813...13W),
and extended by [2019A&A...629A.109S](https://ui.adsabs.harvard.edu/abs/2019A&A...629A.109S) 
to predict spectra of exoplanets. 

For this reason, there is a number of input variables that pOE needs to pass to the `forward_model()`:

_prefix_: multiprocess-dependent string that can be added to the names of temporary files 
          created by the forward models. It avoids writing to the same files by different child processes.
          It is an empty string "" in case when it is not required (e.g., no multiprocessing).

_htp_: python disctionary that contains some of the fixed atmospheric parameters for each altitude point
```
htp = {
       "hl"  : array of lower altitide boundaries (m),
       "hu"  : array of upper altitude boundaries (m),
       "p"   : array of pressures (Pa),
       "nh2" : array of H2 VMR (needed for the CIA calculation),
       "nhe" : array of He VMR (needed for the CIA calculation),
       "nch4": array of CH4 VMR (needed for the CIA calculation),
       "nco2": array of CO2 VMR (needed for the CIA calculation),
       "nn2" : array of N2 VMR (needed for the CIA calculation)
      }
```
This dictionary is initialized in the `ReadIn.read()`.

_obs_: python disctionary that contains observations
```
obs = {
       "sp_interval" : list containing first and last frequency for each spectral interval:
                       [[fmin1,fmax1],[fmin2,fmax2],...]
       "x_measured"  : array of observed frequencies
       "dx_measured" : array of channel widths for each observed frequency (can be zeros)
       "y_measured"  : array of mesurements
       "filter_name" : array of strings with IDs or names assigned to each channel/filter/frequency
      }
```  
This dictionary is initialized in the `ReadIn.read()`.
     
_cs_: python dictionary that contains some calculation settings required by a forward model.
      It can be used to pass extra parameters for the preferred forward models or be ignored
      by setting `cs=None`.
    
Example:
```
cs = {"binning_method":"mean","resolution":1e6,...}
``` 
This dictionary is initialized in the `ReadIn.read()`.
    
_os_: python disctionary used to pass pre-calculated opacity arrays to the Tau-REx forward model. 
      Can be set to `None`.
    
This dictionary is initialized in the `ReadIn.read()`.

_xvec_: state vector. It is overwritten at each inversion iteration.

_evec_: apriori state vector errors. It is not modified during inversion.

_xvec_name_: string of names of state vector elements (e.g., "T", "VMR", etc.) which is useful for, e.g., output/visualization.

_log_vmr_: tells forward model that VMRs are given as log10(VMR) in the input file.

_nthreads_: number of threads to calculate forward model.

Currently, the `forward.py` uses custom build external packages to handle some mathematical
operations (like, e.g., data binning) and IO string analysis. This must be replaced
or commented out when using alternatives.

In concusion, a user defined forward model should accept these arguments (even if not used)
to provide compatability with the pOE class.

# Running the inversion

The [./example](example) folder contains test retrieval of the HCN concentrations and temperature
in the atmosphere of Titan from the IRAM-30 observations. This example is very similar
to the results shown in Fig. 4 of [2022A&A...658A..88R](https://ui.adsabs.harvard.edu/abs/2022A&A...658A..88R) 
and produces similar results. The folder contains following files:

1. Input file with observed HCN line:

[hcn32_r_19mar2011-ta-nucorr.obs](example/hcn32_r_19mar2011-ta-nucorr.obs)

2. Input file with line data, initial parameters, atmospheric structure, etc.

[retrieval-hcn-example.init](example/retrieval-hcn-example.init)

This file is required for the MPS forward model and it has a block structure
where each block of input data is separated by blank line(s). 

The blocks are:

_Spectral line data_: it can contain multiple spectral lines of the same species, 
where for each spectral line the following data must be provided (blank separated):
 
    molecule name;
    log10 of isotopic abundance;
    central frequency of the line (MHz);
    error for the central frequency (MHz);
    log10 of integrated intensity (nm*nm*MHz at 300K);
    number of degrees of freedom in the rotational partition function;
    lower state energy relative to the ground state (1/cm);
    upper state degeneracy;
    species tag or molecular identifier (in case of JPL);
    molecular mass (g);
    line parameters catalog of origin (e.g., JPL or HIT for HITRAN)

_f0_: reference (central) frequency (MHz). Normally not used, set to zero.

_R_: radius of the planet (m)

_theta_: zenith angle (deg)

_rh_: receiver height relative to the surface of the planet

_cl_: correlation lenght for each depth-dependent free parameter (i.e., T, wind, VMRs), 
      either in meters or in pressure scale heights (if <100 the code assumes pressure scale height)

_bw_: antenna beam configuration, which is `totalflux` for the current input
      because the sounding is done for the whole planet disk.

The next block contains atmospheric structure and initial guesses for each free parameter.

    hl    : lower altitude of an atmospheric layer (km)
    hu    : upper altitude of an atmospheric layer (km)
    p     : pressure (Pa)
    H2    : H2 VMR (needed for the CIA calculation)
    He    : He VMR (needed for the CIA calculation)
    CH4   : CH4 VMR (needed for the CIA calculation)
    CO2   : CO2 VMR (needed for the CIA calculation)
    N2    : N2 VMR (needed for the CIA calculation)
    T     : temperature (K)
    stdev : temperature uncertainty (K)
    wind  : line-of-sight component of the wind velocity (m/s)
    stdev : wind uncertainty (m/s)
    HCN   : HCN VMR
    stdev : HCN VMR uncertainty

More species can be added by simply including additional columns of (VMR, VMR_err) 
and new species block at the top of the input file.
But temperature and wind velocity should always be provided as free parameters.

_offset_: this is the vertical offset of the flux/intensity and its uncertainty.
          This offset(s) will be applied to the calculated spectrum and is treated as free parameter.

_scale_: this is the scaling factor for the flux/intensity and its uncertainty.
         This scaling factor(s) will be applied to the calculated spectrum and is treated as free parameter.

_Tsurface_: surface temperature (K) and its uncertainty.

To mute a free parameter and keep its value fixed, it is sufficient to assign very small error bars to its initial guess.
For example, muting the scaling factor looks like this:
```
scale: 1 1e-10
```
In this case, the scaling factor will have a fixed value `1` (i.e., no scaling) and will not be modified at output.

Note that muting, e.g., temperature, wind, or VMRs requires setting their initial uncertainty to small numbers
at each altitude point. However, the code will still treat them as free parameters and calculate derivatives
to fill in Jacobian matrix, so there will be no reduction in total calculation time.

3. Python script to run the retreival: [run-poe.py](example/run_poe.py)

To execute it, type in the command line and choose your favorite number of threads:
```
python run-poe.py --nthreads=8
```

4. Output file: output.pickle

The output is stored as a output.pickle file. The python script [plot-poe-pickle.py](plotting/plot-poe-pickle.py) can be used
to quickly visualize retreival results, e.g.:
```
python plot-poe.py --aplot --dplot --alt output.pickle
```
