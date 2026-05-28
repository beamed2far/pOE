import numpy as np
import multiprocessing
import subprocess
import pickle
import copy
import sys
import os
import time
import spectools as spt
from iotools import linetype
from astropy import constants as cc
from scipy import interpolate

class ForwardModel(object):
    
    def __init__(self,fmodel_type=None,path_to_filters=None):

        self.fmodel_type     = fmodel_type
        self.path_to_filters = path_to_filters
        
        if self.fmodel_type == "taurex":
            print("using Tau-REx forward model")
        elif self.fmodel_type == "mps":
            self.model_exec = "./fwd-util"
            print("using MPS (Chr. Jarchow et al.) planetary atmospheres forward model")
            if not os.path.isfile(self.model_exec):
                print("cannot find "+self.model_exec+" in local folder")
                exit()
        else:
            raise Exception("unknown forward model: ",self.fmodel_type)
            

    def taurex_create_spectrum(self,param_filename="Parfiles/default.par",pickled=False,\
                               do_opacity_array=True,opacity_array_file=None,\
                               sp_filename=False,nthreads=0):
    
        sys.path.append('./classes')
        sys.path.append('./library')
        sys.path.append('.')
    
        from parameters      import parameters
        from transmission    import transmission
        from emission        import emission
        from atmosphere      import atmosphere
        from data            import data
        from create_spectrum import create_spectrum
        
        import argparse
    
# loading parameter file parser
        parser = argparse.ArgumentParser()
    
        parser.add_argument('-p',
                          dest='param_filename',
                          default=param_filename,
                          help='Input parameter file'
                          )
# parser.add_argument('--save_sp',       # spectrum is always saved!
#                   action='store_true',
#                   dest='save_sp',
#                   default=True)
    
        parser.add_argument('--pickle', # store spectrum in its pickled version (faster for highres spectra)
                          action='store_true',
                          dest='pickle_save_sp',
                          default=pickled,
                          help='Store the final output spectrum in Python pickle format. This is much faster for high resolution '
                               'spectra than using ascii files. See also --sp_filename.')
    
        parser.add_argument('--sp_filename',
                          dest='sp_filename',
                          default=sp_filename,
                          help='Specify a custom file path and filename for the output spectrum (note that the path is relative'
                               'to the current working folder). Remember that if using --pickle_save_sp the ouput spectrum '
                               'is stored in Python pickle format.')
    
        parser.add_argument('--save_instance',
                          action='store_true',
                          dest='save_instance',
                          default=False,
                          help = 'Save a dictionary in .pickle format containing the full spectrum instance, including mixing ratio and ' \
                                 'temperature profiles used, and all the paramaters used to generate the spectrum.'
                                 'See also the options --opacity__contriv, --contrib_func. Default file path is in the'
                                 'Output folder specified in parameter file, and the default filename is '
                                 'SPECTRUM_INSTANCE_out.pickle. Otherwise see --instance_filename')
    
        parser.add_argument('--instance_filename',
                          dest='instance_filename',
                          default=False,
                          help = 'Specify a custom file path and filename for the output spectrum instance dictionary (stored'
                                 'in Python pickle format.')
    
        # default to true
        # parser.add_argument('--opacity_contrib',  # calculates the opacity contribution for each opacity source.
        #                   dest='opacity_contrib', # stored in SPECTRUM_INSTANCE_out.pickle, so use '--save_instance' as well
        #                   action='store_true',
        #                   default=False,
        #                   help = 'Calculates the opacity contribution for each opacity source. It computes one spectrum for '
        #                          'each opacity source, suppressing the contribution from all the other sources. Stored in the instance'
        #                          'dictionary (see option --save_instance) under ["data"]["opacity_contrib"][<opacity_source>]')
    
        parser.add_argument('--contrib_func',
                          dest='contrib_func',
                          action='store_true',
                          default=False,
                          help = 'Only valid for emission. Store the contribution function as a funciton of pressure and wavelength.'
                                 'The 2d array is stored in the instance dictionary (see option --save_instance), '
                                 'under ["data"]["contrib_func"].',)
    
        parser.add_argument('--transmittance',
                          dest='transmittance',
                          action='store_true',
                          default=False,
                          help = 'Only valid for transmission. Store the spectral transmittance as a function of pressure'
                                 ' as a funciton of pressure and wavelength. The transmittance is integrated over the path '
                                 'parallel to the line of sight. The 2d array is stored in the instance dictionary (see option --save_instance), '
                                 'under ["data"]["transmittance"].',)
    
        parser.add_argument('--nthreads',  # run forward model in multithreaded mode (use Python multiprocesing for sigma array interpolation
                           dest='nthreads', # and openmp parallel version of cpp code). You need to spcify the number of cores to use,
                           default=nthreads,
                           type=int,
                           help = 'Run forward model in multithreaded mode (using NTHREADS cores). NTHREADS should not '
                                  'be larger than the number of cores available.')
    
        # plotting parameters
        parser.add_argument('--plot',
                          dest='plot_spectrum',
                          action='store_true',
                          default=False,
                          help='Display an instantanous plot after the spectrum is computed.')
    
        parser.add_argument('--save_plots',
                          dest='save_plots',
                          action='store_true',
                          default=False,
                          help='Save a range of plots in the Output folder specified.')
    
        parser.add_argument('--plot_profiles',
                            action='store_true',
                            dest='plot_profiles',
                            default=False)
    
        parser.add_argument('--plot_resolution',
                            dest='plot_resolution',
                            default=100,
                            help='Output plot spectrum resolution. Set to 0 for native resolution.')
    
        parser.add_argument('--plot_contrib',
                            action='store_true',
                            dest='plot_contrib',
                            default=False,
                            help='Plot the contribution of each molecule to the spectrum')
    
        parser.add_argument('--plot_title',
                            dest='plot_title',
                            default=False)
    
        parser.add_argument('--plot_prefix',
                            dest='plot_prefix',
                            default=False)
    
        parser.add_argument('--plot_out_folder',
                            dest='plot_out_folder',
                            default=False)
    
# add command line interface to parameter file
        params_tmp = parameters(mpi=False, log=False)
# get all param names
        params_dict = params_tmp.params_to_dict()
        for param in params_dict:
            if type(params_dict[param]) == list:
# manage lists
                parser.add_argument('--%s' % param,
                                    action='append',
                                    dest=param,
                                    default=None,
                                    type = type(params_dict[param][0])
                                    )
            else:
                parser.add_argument('--%s' % param,
                                    dest=param,
                                    default=None,
                                    type = type(params_dict[param])
                                    )
        options = parser.parse_args()
    
# Initialise parameters instance
        params = parameters(options.param_filename, mode='forward_model', mpi=False)
    
# Override params object from command line input
        for param in params_dict:
            if getattr(options, param) != None:
    
                value = getattr(options, param)
                if param == 'planet_mass':
                    value *= MJUP
                if param == 'planet_radius':
                    value *= RJUP
                if param == 'star_radius':
                    value *= RSOL
                if param == 'atm_mu':
                    value *= AMU
                setattr(params, param, value)
    
# checks
        if params.gen_type == 'transmission' and options.contrib_func:
            logging.error('Options --contrib_func is only valid in emission. Maybe you wanted to use --transmittance? ')
    
        if params.gen_type == 'emission' and options.transmittance:
            logging.error('Options --transmittance is only valid in transmission. Maybe you wanted to use --contrib_func ?')
    
        if (options.transmittance or options.contrib_func) and not options.save_instance:
            logging.warning('Options --transmittance and --contrib_func require --save_instance. This options is '
                            'switched on automatically. The instance of the spectrum will be stored in a .pickle file'
                            'in the Output folder.')
            options.save_instance = True
    
        spectrumob = create_spectrum(params=params, do_opacity_array=do_opacity_array, nthreads=options.nthreads)
    
        print("do op array? ",do_opacity_array)
    
        if not do_opacity_array:
            print('loading sigma_array from '+opacity_array_file)
#        sigma_array = pickle.load( open(opacity_array_file,'rb') )
            f = open(opacity_array_file,'rb')
            sigma_array = np.fromfile(f,dtype=float)
            f.close()
            print("file "+opacity_array_file+" loaded successfully")
            if spectrumob.atmosphereob.params.in_opacity_method in ['xsec_lowres', 'xsec_highres', 'xsec_sampled', 'xsec']:
                spectrumob.atmosphereob.sigma_array = sigma_array
#            spectrumob.atmosphereob.sigma_array_flat = spectrumob.atmosphereob.sigma_array.flatten()
            elif spectrumob.atmosphereob.params.in_opacity_method in ['ktab', 'ktable', 'ktables']:
                spectrumob.atmosphereob.ktables_array = sigma_array
                spectrumob.atmosphereob.ktables_array_flat = spectrumob.atmosphereob.ktables_array.flatten()
    
        sp_instance = spectrumob.generate_spectrum(save_instance=options.save_instance,
                                                   instance_filename=options.instance_filename,
                                                   opacity_contrib=False,
                                                   contrib_func=options.contrib_func,
                                                   transmittance=options.transmittance)
    
        spectrumob.save_spectrum(sp_filename=options.sp_filename, pickled=options.pickle_save_sp)
    
        if do_opacity_array:
            if spectrumob.atmosphereob.params.in_opacity_method in ['xsec_lowres', 'xsec_highres', 'xsec_sampled', 'xsec']:
                sigma_array_out = spectrumob.atmosphereob.sigma_array
            elif spectrumob.atmosphereob.params.in_opacity_method in ['ktab', 'ktable', 'ktables']:
                sigma_array_out = spectrumob.atmosphereob.ktables_array
        else:
            sigma_array_out = None
    
        return sigma_array_out


    def forward_model_taurex(self,prefix,header,p,active_gases,active_gases_file,inactive_gases,\
                             opacity_method,xsec_path,cia_path,do_opacity_array,opacity_array_file,\
                             wln_windows,x_measured,dx_measured,filter_name,y_measured,xvec,xvec_name,\
                             log_vmr=False,instrum=None,binning_method=None,nthreads=0):
    
        if instrum is None:
            instrum = [0]
            binning_method = ['']
    
        indx_t = [i for i,s in enumerate(xvec_name) if s == "T"]
        if len(p) != len(indx_t):
            raise Exception("T and P have different dimensions")
    
        indx_vmr = []
        for mol in active_gases:
            indx = [i for i,s in enumerate(xvec_name) if s == "VMR "+mol]
            if len(indx) == 1:
                print("using constant VMR("+mol+")")
            elif len(indx) != len(indx_t):
                raise Exception("T and VMR("+mol+") have different dimensions")
            indx_vmr.append(indx)
    
# create input VMR file
        file_vmr = prefix+'taurex-vmr.asc'
        if active_gases_file:
            fac = open(active_gases_file,'r')
            mol_line = fac.readline()
            fac.close()
            fac = np.loadtxt(active_gases_file,skiprows=1)
            if fac[0,0] > fac[-1:0]: fac = fac[::-1,:]
            nl,nm = fac.shape
            nm -= 1
            vmr = np.zeros((nm,len(p)),dtype=float)
            for im in range(nm):
                vmr[im,:] = np.interp(p,fac[:,0],fac[:,im+1])
            f = open(file_vmr,'w')
            f.write(mol_line)
            for il in range(len(p)):
                f.write("{:e}".format(p[il]))
                for im in range(nm):
                    f.write("  {:e}".format(vmr[im,il]))
                f.write("\n")
            f.close()
        else:
            f = open(file_vmr,'w')
            for mol in active_gases:
                f.write("   "+mol)
            f.write("\n")
            for ih in range(len(indx_t)):
                f.write("  {:e}".format(p[ih]))
                for imol, mol in enumerate(active_gases):
                    this_ih = ih if len(indx_vmr[imol]) > 1 else 0
                    vmr = xvec[indx_vmr[imol][this_ih]]
                    vmr = 10.**vmr if log_vmr else vmr
                    f.write("  {:e}".format(vmr))
                f.write("\n")
            f.close()

# create input TP file
        file_tp = prefix+'taurex-tp.asc'
        f = open(file_tp,'w')
        for ih in range(len(indx_t)):
            f.write("{0:e}  {1:e}".format(p[ih],xvec[indx_t[ih]])+"\n")
        f.close()
    
# create taurex parameter file
        y = np.zeros(len(x_measured),dtype=float)
        indx_y_offset = [i for i,s in enumerate(xvec_name) if s == "y_offset"]
        indx_y_scale  = [i for i,s in enumerate(xvec_name) if s == "y_scale"]
        
        wln_beg_list = wln_windows[0]
        wln_end_list = wln_windows[1]
    
        if do_opacity_array:
            opacity_array_file = []
        
        if len(indx_y_offset) != len(wln_beg_list):
            raise Exception("y offset and spectral windows have different dimensions")
        
        for iwln in range(len(wln_beg_list)):
            wln_beg, wln_end = wln_beg_list[iwln], wln_end_list[iwln]
            
            file_par = prefix+'taurex.par'
            f = open(file_par,'w')
            
            f.write("[General]"+"\n")
            f.write("type = emission"+"\n")
            f.write("manual_waverange = True"+"\n")
            f.write("wavemin = "+str(wln_beg)+"\n")
            f.write("wavemax = "+str(wln_end)+"\n")
            f.write("\n")
    
            f.write("[Input]"+"\n")
            f.write("opacity_method = "+opacity_method[iwln]+"\n")
            f.write("xsec_path = "+xsec_path[iwln]+"\n")
            f.write("ktab_path = "+xsec_path[iwln]+"\n")
            f.write("cia_path = "+cia_path+"\n")
            f.write("\n")
    
            for line in header:
                if "[InputPOEM]" in line: break
                f.write(line)
            
            f.write("nlayers = "+str(len(p))+"\n")
            f.write("max_pressure = "+str(max(p))+"\n")
            f.write("min_pressure = "+str(min(p))+"\n")
            f.write("inactive_gases = "+", ".join(inactive_gases)+"\n")
            f.write("active_gases = file"+"\n")
            f.write("active_gases_file = "+file_vmr+"\n")
            f.write("tp_type = file"+"\n")
            f.write("tp_file = "+file_tp+"\n")
            f.close()

# execute taurex forward model
            file_out = prefix+'taurex-sp.dat'
        
#            cmd = ['python3','create_spectrum.py','--pickle']
#            if nthreads > 1: cmd += ['--nthreads='+str(nthreads)]
#            cmd += ['--sp_filename='+file_out,'-p',file_par]        
    
            if do_opacity_array:
                opfile = None
            else:
                opfile = opacity_array_file[iwln]
    
            pickle_ready = False
            ntry         = 0
            while not pickle_ready:
                sigma_array = self.taurex_create_spectrum(param_filename=file_par,pickled=True,do_opacity_array=do_opacity_array,\
                                                          opacity_array_file=opfile,sp_filename=file_out,nthreads=nthreads)
#                print(multiprocessing.current_process().name+" executing: ",' '.join(cmd))
#                proc = subprocess.Popen(cmd,stdin=None,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
#                stat = proc.communicate()
#                proc.wait()
    
                try:
                    spec = pickle.load( open(file_out,'rb') )
                    pickle_ready = True
                except:
                    ntry += 1
                    print("Problem loading pickle file "+file_out+", will try again ["+str(ntry)+"]...")
           
            if do_opacity_array:
                sigma_array_file_name = "_sigma_array_temp_ll_"+str(wln_beg)+"-"+str(wln_end)+".dat"
#            pickle.dump(sigma_array,open(sigma_array_file_name,'wb'),protocol=4)
                f = open(sigma_array_file_name,'wb')
                f.write(sigma_array)
                f.close()
                opacity_array_file.append(sigma_array_file_name)
                del sigma_array

# !!! wavelength must be increasing !!!
            spec = spec[::-1,:]
            spec[:,1] *= 1e3
            if opacity_method[iwln] == "xsec_highres":
                spec[:,1] /= np.mean(spec[:,1])
            if len(indx_y_scale) > 0:
                spec[:,1] *= xvec[indx_y_scale[iwln]]
            
            os.remove(file_out)
            os.remove(file_par)
            
            if opacity_method[iwln] == "xsec_sampled":
                loc = (x_measured >= wln_beg) & (x_measured <= wln_end) & (dx_measured < 0)
            else:
                loc = (x_measured >= wln_beg) & (x_measured <= wln_end)
            this_x_measured  = x_measured[loc]
            this_dx_measured = dx_measured[loc]
            this_filter_name = filter_name[loc]
            this_y = np.zeros(len(this_x_measured))
            
            loc_phot = (this_dx_measured > 0)
    
            for iloc in range(len(this_x_measured)):
                if ~loc_phot[iloc]: continue
                if this_filter_name[iloc] == "none":
                    wblue = this_x_measured[iloc] - this_dx_measured[iloc]/2.
                    wred  = this_x_measured[iloc] + this_dx_measured[iloc]/2.
                    sel = np.where((spec[:,0] >= wblue) & (spec[:,0] <= wred))[0]
                    if len(sel) < 3:
                        print("too few points found in the range ",wblue,wred)
                        exit()
                    xx  = spec[sel,0]
                    yy  = spec[sel,1]
                    value = np.trapz(yy,xx)/(wred-wblue)
                    this_y[iloc] = value
                elif this_filter_name[iloc] != "":
                    filter_file_name = self.path_to_filters+"/"+this_filter_name[iloc]
                    print("loading filter values from "+filter_file_name)
                    filter_value = np.loadtxt(filter_file_name)
# transform AA to micron
                    filter_value[:,0] *= 1e-4
                    fint = interpolate.InterpolatedUnivariateSpline(filter_value[:,0],filter_value[:,1],k=3)
                    sel = np.where((spec[:,0] >= filter_value[0,0]) & (spec[:,0] <= filter_value[-1,0]))[0]
                    xx = spec[sel,0]
                    yy = spec[sel,1]
                    fv = fint(xx)
                    this_y[iloc] = np.trapz(yy*fv,xx)/np.trapz(fv,xx)
                else:
                    print("no filter name was given to some photometric points!")
                    exit()
    
            if np.any(~loc_phot):
                if instrum[iwln] > 0:
                    if binning_method[iwln] == "bin2R":
                        wb, sb = spt.binning.bin2R(spec[:,0],spec[:,1],instrum[iwln])
                        yconv = np.interp(spec[:,0],wb,sb)
                    elif binning_method[iwln] == "gaussW":
                        wb, dv = spt.binning.lam2lam_vel_equi_grid(spec[0,0],spec[-1,0],1e6)
                        sb = np.interp(wb,spec[:,0],spec[:,1])
                        fwhm = cc.c.si.value*1e-3 / instrum[iwln]
                        sb = spt.convolve.gaussbroadW(dv,sb,fwhm/2.)
                        yconv = np.interp(spec[:,0],wb,sb)
                    elif binning_method[iwln] == "gaussR":
                        wb, sb = spt.convolve.gaussbroadR(spec[:,0],spec[:,1],instrum[iwln])
                        yconv = np.interp(spec[:,0],wb,sb)
                    else:
                        raise Exception("unknown spectrum binning method!")
                else:
                    yconv = copy.deepcopy(spec[:,1])
#                fi = interpolate.InterpolatedUnivariateSpline(spec[:,0],yconv,k=3)
#                this_y[~loc_phot] = fi(this_x_measured[~loc_phot])
                this_y[~loc_phot] = np.interp(this_x_measured[~loc_phot],spec[:,0],yconv)
            
            y[loc] = this_y + xvec[indx_y_offset[iwln]]
            
        os.remove(file_tp)
        os.remove(file_vmr)
    
        return y, opacity_array_file if do_opacity_array == True else None


    def forward_model_mps(self,prefix,header,sp_interval,\
                          hl,hu,p,nh2,nhe,nch4,nco2,nn2,\
                          xvec,evec,nvec,freq_obs,\
                          log_vmr=False,model_R=None,model_binning=None):
    
        indx_y_offset  = [i for i,s in enumerate(nvec) if s == "y_offset"]
        indx_y_scale   = [i for i,s in enumerate(nvec) if s == "y_scale"]
        indx_t_surface = [i for i,s in enumerate(nvec) if s == "T_surface"][0]

# extract line transitions
        spec_line = []
        for i,line in enumerate(header):
            if (":" in line): break
            spec_line.append(line)

# reduce header
        header_local = header[i:]

# extract theta's
        for i,line in enumerate(header_local):
            if ("theta:" in line): break
        ss = line.split()[1:]
        itheta = int(i*1)
        theta = []
        for i in range(len(sp_interval)):
            theta.append(float(ss[i]))

# some checks        
        if len(indx_y_offset) != len(indx_y_scale):
            print("Inconsistent size! y_offset != y_scale: ",\
                  len(indx_y_offset),len(indx_y_scale))
            exit()

        if (len(indx_y_offset) != len(sp_interval)) or ((len(indx_y_scale) != len(sp_interval))):
            print("Inconsistent size! y_offset/y_scale != number of fit regions: ",\
                  len(indx_y_offset),len(indx_y_scale),len(sp_interval))
            exit()

        if len(indx_y_offset) != len(sp_interval):
            print("Inconsistent size! y_offset/y_scale != number of fit regions: ",\
                  len(indx_y_offset),len(sp_interval))
            exit()

# calculate spectrum for each spectral interval
        y = []

        i1 = 0
        i2 = 0

        for ir,this_interval in enumerate(sp_interval):

            bwd_file = prefix+'bwd.init'

            f = open(bwd_file,'w')

            for spline in spec_line:
                f.write(spline)

# extract vmr from the state vector
            vmr_v = [xvec[i] for i,s in enumerate(nvec) if "VMR" in s]
            vmr_e = [evec[i] for i,s in enumerate(nvec) if "VMR" in s]
            vmr_n = [nvec[i] for i,s in enumerate(nvec) if "VMR" in s]
            
            nspecies = len( set(vmr_n) )
            
            const_vmr = True if nspecies == len(vmr_n) else False

            header_local[itheta] = ' theta: '+str(theta[ir]) + '\n'

            for line in header_local:
                f.write(line)

            for i in range(len(p)):
                f.write('{:f}'.format(hl[i])+' - '+'{:f}'.format(hu[i])+'  '+'{:e}'.format(p[i])+'  '+\
                        '{:e}'.format(nh2[i])+'  '+'{:e}'.format(nhe[i])+'  '+'{:e}'.format(nch4[i])+'  '+\
                        '{:e}'.format(nco2[i])+'  '+'{:e}'.format(nn2[i])+'  ')
# write T
                f.write('{:e}'.format(xvec[i])+'  '+'{:e} '.format(evec[i]))
# write wind
                f.write('{:e}'.format(xvec[i+len(p)])+'  '+'{:e} '.format(evec[i+len(p)]))
# write VMR
                for j in range(nspecies):
                    idx = j if const_vmr else i+j*len(p)
                    f.write('   {:e}'.format(vmr_v[idx])+'  '+'{:e} '.format(vmr_e[idx]))
                f.write("\n")
            f.write("\n")
    
            f.write("offset:     "+"{:e}".format(0)+'  '+"{:e}".format(0)+'\n')
            f.write("Tsurface:   "+"{:e}".format(xvec[indx_t_surface])+'  '+"{:e}".format(evec[indx_t_surface]))
            f.close()

            cmd = [self.model_exec,bwd_file,'-i']
            if log_vmr: cmd += ['-l']
#            cmd += ['-o',prefix+'_dummy.fwd']

# execute forward model            
            print(multiprocessing.current_process().name+" executing: ",' '.join(cmd))

            menu_input = open('menu_interval_'+str(ir+1)+'.input')

            proc = subprocess.Popen(cmd,stdin=menu_input,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)

            stdout, stderr = proc.communicate()
            
            menu_input.close()
            
            stdout = stdout.split("\n")
            
            found_sp = False
            for k in range(len(stdout)):
                if ( "= spectrum =" in stdout[k] ):
                    found_sp = True
                    break
            
            if ( not found_sp ):
                print("failed to compute spectrum, cmd was:")
                print(" ".join(cmd))
                exit()

            k += 1
            nf = int(stdout[k].split("=")[-1])
            xt = np.zeros(nf)
            yt = np.zeros(nf)
            
            for i in range(nf):
                k += 1
                ss = stdout[k].split()
                xt[i] = float(ss[0])
                yt[i] = float(ss[1])

#            fname_x = bwd_file+'-x.dat'
#            fname_y = bwd_file+'-y.dat'
#            
#            try:
#                xt = np.fromfile(fname_x,dtype=float,count=-1)
#                yt = np.fromfile(fname_y,dtype=float,count=-1)
#            except:
#                print("cannot read output files "+fname_x+' and/or '+fname_y)
#                exit()

# select relevant frequencies for a given spectral interval
            i1 = i2
            i2 = i1 + this_interval['nf']
            
            freq_ir = freq_obs[i1:i2]

            if model_R > 0:
# Interpolate original output of the forward model to the desired frequency grid according to model_R.
                fint = interpolate.CubicSpline(xt,yt)
                xt = spt.binning.gen_R_grid(xt[0],xt[-1],model_R)
                yt = fint(xt)
                if model_binning == 'same':
                    xt, yt = spt.binning.bin2R(xt,yt,0,wl_binned=freq_ir)
                else:
# bin forward model spectrum to the resolution of the observed frequency grid
                    instrum_mean = np.mean( freq_ir[1:]/abs(freq_ir-np.roll(freq_ir,1))[1:] )
                    xt, yt = spt.binning.bin2R(xt,yt,instrum_mean)
                    fint = interpolate.CubicSpline(xt,yt)
                    xt = freq_ir*1
                    yt = fint(xt)
            else:
# Avoid binning and simply interpolate forward model spectrum to the observed frequency grid.
# Valid only if both observed and calculated spectra are of sufficiently high and comparable resolutions
# so that interpolation will not affect appearance of spectroscopic features.
                fint = interpolate.CubicSpline(xt,yt)
                xt = freq_ir*1
                yt = fint(xt)
                
#            print(multiprocessing.current_process().name+' removing '+fname_x)
#            os.remove(fname_x)
#            time.sleep(0.05)
#            print(multiprocessing.current_process().name+' removing '+fname_y)
#            os.remove(fname_y)
#            time.sleep(0.05)

#            print(multiprocessing.current_process().name+' removing '+bwd_file)
            os.remove(bwd_file)
            time.sleep(0.05)
#            print(multiprocessing.current_process().name+' removing '+prefix+'_dummy.fwd')
#            os.remove(prefix+'_dummy.fwd')
#            time.sleep(0.05)

            yt *= xvec[indx_y_scale[ir]]
            yt += xvec[indx_y_offset[ir]]
    
            y = np.concatenate((y,yt))
        
        return y


    def forward_model(self,prefix,htp,obs,cs,op,xvec,evec,xvec_name,log_vmr=False,nthreads=0):
        
        if self.fmodel_type == "mps":
            y = self.forward_model_mps(
                     prefix,
                     cs["header"],
                     obs["sp_interval"],
                     htp["hl"],
                     htp["hu"],
                     htp["p"],
                     htp["nh2"],
                     htp["nhe"],
                     htp["nch4"],
                     htp["nco2"],
                     htp["nn2"],
                     xvec,
                     evec,
                     xvec_name,
                     obs["x_measured"],
                     log_vmr=log_vmr,
                     model_R=cs['instrum'],
                     model_binning=cs['binning_method']
                    )
        elif self.fmodel_type == "taurex":
            y, opfile = self.forward_model_taurex(
                             prefix,
                             cs["header"],
                             htp["p"],
                             cs["active_gases"],
                             cs["active_gases_file"],
                             cs["inactive_gases"],
                             cs["opacity_method"],
                             cs["xsec_path"],
                             cs["cia_path"],
                             op["do_opacity_array"],
                             op["opacity_array"],
                             cs["fit_window"],
                             obs["x_measured"],
                             obs["dx_measured"],
                             obs["filter_name"],
                             obs["y_measured"],
                             xvec,
                             xvec_name,
                             log_vmr=log_vmr,
                             instrum=cs["instrum"],
                             binning_method=cs["binning_method"],
                             nthreads=nthreads
                            )
            if op["do_opacity_array"]:
                op["opacity_array"] = opfile
        else:
            raise Exception("unknown forward model: "+self.fmodel_type)
    
        return y
