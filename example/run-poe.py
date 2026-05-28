import numpy as np
import sys
import getopt

# add path to the ./src folder

sys.path.append('../src')

from poe import pOE


# number of multiprocessing threads can be given via command line
# default is no multiprocessing (nthreads=1)

nthreads = 1

opts, args = getopt.getopt(sys.argv[1:],'h',['nthreads='])

for opt in opts:
    if opt[0] == '--nthreads':
        nthreads = int(opt[1])
    elif opt[0] == '-h':
        print('Usage: python '+sys.argv[0]+' --nthreads=n')
        exit()
    else:
        print('unknown option ',opt)
        exit()

# initialize calculations
# inputs are:
# - name of the input file in MPS format (retrieval.init)
# - observations in *obs format, multiple files are supported and should be provided as a python list
# - name of the forward model (can be 'mps' for planets and 'taurex' for exoplanets)

p = pOE('retrieval-hcn-example.init',['hcn32_r_19mar2011-ta-nucorr.obs'],'mps')

# initialize state vector, tune some parameters

p.params.constant_vmr = False
p.params.log_vmr      = True
p.params.max_itr      = 100

p.params.print_param()

p.init_state_vector()

# define some planetary parameters
# p0 is the surface pressure (Pa)

# WARNING: 
# p0>0 will automatically engage solving for hydrostatic equilibrium
# to get new pressure scale at each iteration. This can be a problem
# at high altitudes because the molecular weight is assumed to be constant!

#planet = {'name':'Titan', 'mu':27.8, 'mass':1.3452e23, 'radius':2575e3, 'p0':1.467e5}
planet = {'name':'Titan', 'mu':27.8, 'mass':1.3452e23, 'radius':2575e3, 'p0':0}

# run OE
# oe_method can be LM1 (n-form) or LM2 (m-form)

result = p.solve(oe_method="LM1",planet_dict=planet,nthreads=nthreads)

# save results as *bwd file
# old way, avoid it
#p.save_result_to_bwd(result,filename='output.bwd')

# save results as *pickle file
p.save_result_to_pickle(result,filename='output.pickle')
