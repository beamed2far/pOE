import numpy as np
import time
from iotools import linetype
import copy
import configparser

class ReadIn(object):
    
    def __init__(self,file_init,file_obs):

        self.file_init = file_init

# Accepts multiple files with observations, in which case
# file_obs needs to be a list of filenames.
        self.file_obs  = [file_obs] if type(file_obs) == str else file_obs
    

    def read(self,param,fmodel_type):
        r'''
        This method reads input file (*.init) that defines inversion model and initial atmospheric structure,
        and then reads files with observed spectroscopic data. All data will be stored in several dictionaries 
        allocated within the parent class.
        The observations are provided in ASCII data file(s) that can have following structure:
           a) 3 columns [x,y,y_err]
           b) 4 columns [x,x_width,y,y_err], where x_width is the width of each channel
           c) 5 columns [x,x_width,filter_name,y,y_err], where filter_name is a string (without spaces)
        x can be frequency (e.g., solar system planets) or wavelength (e.g., exoplanets).
        y_err is 1-sigma error.
        The observed data will be sorted in the ascending order of the frequency/wavelength, 
        and then merged into single 1D arrays. Therefore, in case of multiple files, 
        each file must have a unique set of x values.
        '''

        header, nvars, hl, hu, p0, nh2, \
        nhe, nch4, nco2, nn2, xvec0, evec0 = self.read_init(self.file_init).values()

# nvars is actually = VMR(species 1) + VMR(species 2) + ... + T + wind
        nvmr = nvars - 2

        sp_interval = []
        x_measured  = []
        dx_measured = []
        filter_name = []
        y_measured  = []
        e_measured  = []
        
        for ifile,this_file in enumerate(self.file_obs):
            try:
                d = np.loadtxt(this_file)
                nrow,ncol = d.shape
                if ncol == 3:
                    this_x_measured  = d[:,0]
                    this_y_measured  = d[:,1]
                    this_e_measured  = d[:,2]
                    this_dx_measured = np.zeros(len(this_x_measured),dtype=float)
                else:
                    this_x_measured  = d[:,0]
                    this_dx_measured = d[:,1]
                    this_y_measured  = d[:,2]
                    this_e_measured  = d[:,3]
                this_filter_name = np.zeros(len(this_x_measured),dtype=str)
            except:
                print("file "+this_file+" probably contains filter names...")
                time.sleep(1)
                this_x_measured  = []
                this_dx_measured = []
                this_filter_name = []
                this_y_measured  = []
                this_e_measured  = []
                fu = open(this_file,'r')
                for line in fu:
                    d = line.split()
                    if (not linetype.has_data(d[0])): continue
                    this_x_measured  = np.append(this_x_measured,float(d[0]))
                    this_dx_measured = np.append(this_dx_measured,float(d[1]))
                    this_filter_name = np.append(this_filter_name,d[2])
                    this_y_measured  = np.append(this_y_measured,float(d[3]))
                    this_e_measured  = np.append(this_e_measured,float(d[4]))
                fu.close()

# make sure x is increasing
#
            if this_x_measured[0] > this_x_measured[-1]:
                this_x_measured  = this_x_measured[::-1]
                this_dx_measured = this_dx_measured[::-1]
                this_filter_name = this_filter_name[::-1]
                this_y_measured  = this_y_measured[::-1]
                this_e_measured  = this_e_measured[::-1]

            x_measured  = np.append(x_measured,this_x_measured)
            dx_measured = np.append(dx_measured,this_dx_measured)
            filter_name = np.append(filter_name,this_filter_name)
            y_measured  = np.append(y_measured,this_y_measured)
            e_measured  = np.append(e_measured,this_e_measured)
            spint = {'fmin':min(this_x_measured),'fmax':max(this_x_measured),'nf':len(this_x_measured)}
            sp_interval.append(spint)

        active_gases      = []
        inactive_gases    = []
        active_gases_file = None
        wavemin           = []
        wavemax           = []
        instrum           = 0
        op_method         = ""
        xsec_path         = ""
        cia_path          = ""
        bin_method        = None

        if fmodel_type == "taurex":
            
            s = "".join(header)
            config = configparser.ConfigParser()
            config.read_string(s)
            active_gases = config["InputPOE"]["active_gases"]
            if active_gases == "file":
                active_gases_file = config["InputPOE"]["active_gases_file"]
                active_gases = ""
            else:
                active_gases_file = ""
                active_gases = active_gases.split(",") if "," in active_gases else active_gases.split()
            inactive_gases = config["InputPOE"]["inactive_gases"]
            inactive_gases = inactive_gases.split(",") if "," in inactive_gases else inactive_gases.split()
            param.constant_vmr = True if config["InputPOE"]["constant_vmr"] == "True" else False
            wavemin    = config["InputPOE"]["wavemin"]
            wavemin    = [float(s) for s in wavemin.split()]
            wavemax    = config["InputPOE"]["wavemax"]
            wavemax    = [float(s) for s in wavemax.split()]
            instrum    = config["InputPOE"]["instrum"]
            instrum    = [float(s) for s in instrum.split()]
            bin_method = config["InputPOE"]["binning_method"]
            bin_method = [s for s in bin_method.split()]
            op_method  = config["InputPOE"]["opacity_method"]
            op_method  = [s for s in op_method.split()]
            xsec_path  = config["InputPOE"]["xsec_path"]
            xsec_path  = [s for s in xsec_path.split()]
            cia_path   = config["InputPOE"]["cia_path"]
            
        elif fmodel_type == "mps":
# extract info about how many species we have from the list of line transitions            
            spec_line = []
            
            for i,line in enumerate(header):
                if (not linetype.has_data(line)): continue
                if (":" in line): break
                spec_line.append(line)
            
            for iline,spline in enumerate(spec_line):
                spc = spline.split()[0]
                if spc not in active_gases:
                    active_gases.append(spc)
            
# xvec0 contains T, wind velocity, VMR of all gases considered (if provided), 
# then the flux offset and the flux scaling facotor for each input spectral region, 
# and then the assumed surface temperature (if provided)

# extract names of variables from the comment line
        for h in header:
            if "stdev" in h: break
        
        ss    = h.split()[10:]
        names = ss[0::2]
        
        xvec = np.array([],dtype=float)
        evec = np.array([],dtype=float)
        nvec = []

# populate the final state vector
        idx = 0

        for i,this_name in enumerate(names):
# sort active_gases according to names[] just in case
            for iag,ag in enumerate(active_gases):
                if ag == this_name:
                    temp = active_gases[i-(nvars-nvmr)]
                    active_gases[i-(nvars-nvmr)] = active_gases[iag]
                    active_gases[iag] = temp
                    break
# correct vectors if constant_vmr=True
            n = len(p0)
            if i > 1:
                prefix = "VMR "
                if param.constant_vmr:
                    n = 1
            else:
                prefix = ""

            xvec  = np.concatenate((xvec,xvec0[idx:idx+n]))
            evec  = np.concatenate((evec,evec0[idx:idx+n]))
            nvec += [prefix+this_name]*n
            
            idx += len(p0)

        nreg = len(self.file_obs)
        
        xvec  = np.concatenate((xvec,xvec0[idx:idx+nreg]))
        evec  = np.concatenate((evec,evec0[idx:idx+nreg]))
        nvec += ["y_offset"]*nreg
        
        idx  += nreg
        
        xvec  = np.concatenate((xvec,xvec0[idx:idx+nreg]))
        evec  = np.concatenate((evec,evec0[idx:idx+nreg]))
        nvec += ["y_scale"]*nreg
        
        idx += nreg

        if fmodel_type == "mps":
            xvec  = np.concatenate((xvec,xvec0[idx:idx+1]))
            evec  = np.concatenate((evec,evec0[idx:idx+1]))
            nvec += ["T_surface"]

# self-checking

        if len(nvec) != len(xvec):
            print("Number of state vector names ("+str(len(nvec))+
                  ") does not agree with the number of state vector elements ("+str(len(xvec))+")!")
            print("Please check the input file (wrong y_offset, y_scale, number of spectral regions, etc.?)")
            exit()

# init correlation length
        cl = np.zeros(nvars,dtype=float)

        for h in header:
            if 'cl:' in h:
                ss = h.rstrip('\n').split()[1:]
                for i in range(nvars):
                    cl[i] = float(ss[i])
                    if (param.constant_vmr) and (i > 1):
                        print("Forcing correlation length = 0 for species #"+str(i+1)+" because VMR is constant")
                        cl[i] = 0.

        print("Using correlation length = ",cl)
        
        time.sleep(1)

# a dummy variable, center frequency f0, compatability purpose only
        x0_measured = 0.
        
        for h in header:
            if 'f0:' in h:
                ss = h.rstrip('\n').split()
                x0_measured = float(ss[-1])*1e6

# print state vector
        print("input state vector:")
        
        for v1,v2,v3 in zip(xvec,evec,nvec):
            print(v3,' = ',v1,' +/- ',v2)

# store input data into a few separate structures
#
# initial state vector
        self.init_state  = {"xvec":xvec,"evec":evec,"name":nvec}

# fixed atmospheric parameters
        self.htp = {"hl":hl,"hu":hu,"p":p0,'nh2':nh2,'nhe':nhe,'nch4':nch4,'nco2':nco2,'nn2':nn2}

# observations
        self.obs = {"x_measured":x_measured,"dx_measured":dx_measured,"x0_measured":x0_measured,\
                    "y_measured":y_measured,"e_measured":e_measured,\
                    "filter_name":filter_name,"sp_interval":sp_interval}

# opacity array needed for the taurex forward model
        self.opacity_array = {"do_opacity_array":True,"opacity_array":None}

# some additional calculation setting parameters
        self.calc_settings = {"header":header,"nvars":nvars,\
                              "active_gases":active_gases,"active_gases_file":active_gases_file,\
                              "inactive_gases":inactive_gases,"correlation_length":cl,\
                              "opacity_method":op_method,"xsec_path":xsec_path,"cia_path":cia_path,\
                              "fit_window":[wavemin,wavemax],"instrum":instrum,"binning_method":bin_method}


    def read_init(self,filename):
        
        header = []
        
        f = open(filename,'r')
    
        for line in f:
            header.append(line)
            if 'stdev' in line: break
    
        hl,hu,p,nh2,nhe,nch4,nco2,nn2,xp = [[] for i in range(9)]
    
        for line in f:
            if (not linetype.has_data(line)): break
            ss = line.split()
            hl.append(float(ss[0]))
            hu.append(float(ss[2]))
            p.append(float(ss[3]))
            nh2.append(float(ss[4]))
            nhe.append(float(ss[5]))
            nch4.append(float(ss[6]))
            nco2.append(float(ss[7]))
            nn2.append(float(ss[8]))
            xpi = []
            for si in ss[9:]:
                xpi.append(float(si))
            xp.append(xpi)
    
        hl   = np.asarray(hl)
        hu   = np.asarray(hu)
        p    = np.asarray(p)
        nh2  = np.asarray(nh2)
        nhe  = np.asarray(nhe)
        nch4 = np.asarray(nch4)
        nco2 = np.asarray(nco2)
        nn2  = np.asarray(nn2)
    
# create state vector
        nvars = int(len(xp[0])/2)
        
        xvec = np.zeros(len(xp)*nvars,dtype=float)
        evec = np.zeros(len(xp)*nvars,dtype=float)
        
        k = -1
        
        for isp in range(nvars):
            for i in range(len(xp)):
                k += 1
                xvec[k] = xp[i][isp*2  ]
                evec[k] = xp[i][isp*2+1]
    
        for line in f:
            if (not linetype.has_data(line)): continue
            ss = line.split()
            xvec = np.concatenate((xvec,[float(ss[1])]))
            evec = np.concatenate((evec,[float(ss[2])]))
    
        f.close()
    
        del xp
        
        out = {
           "header" : header,
           "nvars"  : nvars,
           "hl"     : hl,
           "hu"     : hu,
           "p"      : p,
           "nh2"    : nh2,
           "nhe"    : nhe,
           "nch4"   : nch4,
           "nco2"   : nco2,
           "nn2"    : nn2,
           "xvec"   : xvec,
           "evec"   : evec
        }
        
        return out


    def read_fwd(self,file_fwd):
    
        x, dx, y, sy = [], [], [], []
    
        f = open(file_fwd,'r')
    
        for line in f:
            if linetype.empty(line):
                break
            else:
                ss = line.split()
                xx, yy = float(ss[0]), float(ss[1])
                x.append(xx)
                dx.append(yy)
    
        try:
            line = f.readline()
            line = f.readline()
        except:
            print("corrupt file: "+file_fwd)
            exit()
            
        for i in range(len(x)):
            line = f.readline()
            ss = line.split()
            xx, yy = float(ss[0]), float(ss[1])
            y.append(xx)
            sy.append(yy)
    
        f.close()
    
        x  = np.asarray(x)
        dx = np.asarray(dx)
        y  = np.asarray(y)
        sy = np.asarray(sy)
        
        return x,dx,y,sy


    def read_result_file_bwd(self,filename):
        '''
        Read file with results generated by pOEm. 
        The filename is normally a file with standard fields produced by Christopher's
        planeraty atmospheres backward model (e.g. bwd format) with some additional info.
        The difference is that the filename is expected to have only one block of data,
        i.e., no time-series observations are supported.
        '''
        
        fu = open(filename,'r')
        
        m      = int(fu.readline())
        n      = int(fu.readline())
        ntheta = int(fu.readline())
        nvars  = int(fu.readline())
        
        line = fu.readline()
        line = fu.readline()
        day  = float(fu.readline())
        line = fu.readline()
        line = fu.readline()
            
        x  = np.zeros(m,dtype=float)
        dx = np.zeros(m,dtype=float)
        yo = np.zeros(m,dtype=float)
        er = np.zeros(m,dtype=float)
        yc = np.zeros(m,dtype=float)
            
        for i in range(m):
            line = fu.readline()
            ss = line.split()
            x[i]  = float(ss[0])
            dx[i] = float(ss[1])
            yo[i] = float(ss[2])
            er[i] = float(ss[3])
            yc[i] = float(ss[4])
        
        line = fu.readline()
        line = fu.readline()
        ss = line.split()
        chi2_best, cfr_best = float(ss[0]), float(ss[1])
        line = fu.readline()
            
        hl   = np.zeros(n,dtype=float)
        hu   = np.zeros(n,dtype=float)
        p0   = np.zeros(n,dtype=float)
        nh2  = np.zeros(n,dtype=float)
        nhe  = np.zeros(n,dtype=float)
        nch4 = np.zeros(n,dtype=float)
        nco2 = np.zeros(n,dtype=float)
        nn2  = np.zeros(n,dtype=float)
        x0   = np.zeros((nvars,n),dtype=float)
        x    = np.zeros((nvars,n),dtype=float)
        xe   = np.zeros((nvars,n),dtype=float)
        xn   = ["T"] + ["wind"] + ["VMR"]*(nvars-2)
        
        for i in range(n):
            line = fu.readline()
            ss   = line.split()
            hl[i]   = float(ss[0])
            hu[i]   = float(ss[1])
            p0[i]   = float(ss[3])
            nh2[i]  = float(ss[4])
            nhe[i]  = float(ss[5])
            nch4[i] = float(ss[6])
            nco2[i] = float(ss[7])
            nn2[i]  = float(ss[8])
            j = 8
            for k in range(nvars):
                x0[k,i] = float(ss[k*2+1+j])
                x [k,i] = float(ss[k*2+2+j])
                xe[k,i] = float(ss[k*2+3+j])
                j += 1
        
        fu.readline()
        Sx = np.zeros((n*nvars,n*nvars),dtype=float)
        for i in range(n*nvars):
            ss = fu.readline().split()
            for j in range(n*nvars):
                Sx[i,j] = float(ss[j])
        fu.readline()
        ve = np.zeros((n*nvars,n*nvars),dtype=float)
        for i in range(n*nvars):
            ss = fu.readline().split()
            for j in range(n*nvars):
                ve[i,j] = float(ss[j])
        fu.readline()
        A = np.zeros((n*nvars,n*nvars),dtype=float)
        for i in range(n*nvars):
            ss = fu.readline().split()
            for j in range(n*nvars):
                A[i,j] = float(ss[j])
        try:
            fu.readline()
            D = np.zeros((n*nvars,m*ntheta),dtype=float)
            for i in range(m*ntheta):
                ss = fu.readline().split()
                for j in range(n*nvars):
                    D[j,i] = float(ss[j])
        except:
            D = None
        
        try:
            comment = fu.read()
        except:
            comment = []
        
        fu.close()
        
        out = {
               "m"      : m,
               "n"      : n,
               "ntheta" : ntheta,
               "nvars"  : nvars,
               "x"      : x,
               "dx"     : dx,
               "yo"     : yo,
               "er"     : er,
               "yc"     : yc,
               "hl"     : hl, 
               "hu"     : hu,
               "p0"     : p0,
               "nh2"    : nh2,
               "nhe"    : nhe,
               "nch4"   : nch4,
               "nco2"   : nco2,
               "nn2"    : nn2,
               "x0"     : x0,
               "x"      : x,
               "xe"     : xe,
               "xn"     : xn,
               "Sx"     : Sx,
               "ve"     : ve,
               "A"      : A,
               "D"      : D
              }
        
        return out
        
