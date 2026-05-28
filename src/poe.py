import numpy as np
import os
import sys
import time
import copy
import pickle
import subprocess
import multiprocessing
from scipy import linalg
try:
    from scipy.integrate import cumtrapz as ctrapz
except:
    from scipy.integrate import cumulative_trapezoid as ctrapz

from invparam import InverseParam
from readin import ReadIn
from forward import ForwardModel

class pOE(object):
    
    def __init__(self,file_init,file_obs,fmodel_type):

        self.params = InverseParam()
        self.input  = ReadIn(file_init,file_obs)
        self.fmod   = ForwardModel(fmodel_type=fmodel_type)
        

    def init_state_vector(self):

        self.input.read(self.params,self.fmod.fmodel_type)

        self.xa = self.input.init_state["xvec"]
        self.ea = self.input.init_state["evec"]
        self.na = self.input.init_state["name"]

# apriori covariance matrix
# Also, do not construct observed covariance matrix here (self.Sx),
# because it can be very large. Since in most cases this matrix
# is diagonal then simply construct it in places where needed.

        self.Sxa = np.zeros((len(self.xa),len(self.xa)),dtype=float)
        for i in range(len(self.xa)):
            self.Sxa[i][i] = self.ea[i]**2

# copy essentials from the input class to the local class
# in order to simplify things a bit

        self.obs           = self.input.obs
        self.opacity_array = self.input.opacity_array
        self.calc_settings = self.input.calc_settings

# htp[] can change if we solve for hydrostatic equilibrium,
# therefore keep a working copy of it.
        self.htp = copy.deepcopy(self.input.htp)

        if self.params.log_vmr:
            indx_vmr = self.get_indx_vmr()
            for i in range(len(indx_vmr)):
                if self.xa[indx_vmr[i]] > 0:
                    x  = self.xa[indx_vmr[i]]
                    xe = self.ea[indx_vmr[i]]
                    xe = np.log10(x+xe) - np.log10(x)
                    x  = np.log10(x)
                    self.xa[indx_vmr[i]] = copy.deepcopy(x)
                    self.ea[indx_vmr[i]] = copy.deepcopy(xe)
                else:
                    xe = self.ea[indx_vmr[i]]
                self.Sxa[indx_vmr[i],indx_vmr[i]] = xe**2

# Apply correlation length
        cl = self.calc_settings["correlation_length"]
        if cl is not None:
            print("applying correlation length to the state error matrix")
            hu = self.input.htp["hu"]
            hl = self.input.htp["hl"]
            if cl[0] > 100:
                self.layer_correlation_h(hl,hu,cl,vmin=self.params.error_matrix_cl_value_min)
            else:
                self.layer_correlation_p(self.input.htp["p"],cl,vmin=self.params.error_matrix_cl_value_min)

# Normalize errors
        if self.params.normalize_errors:
            print("normalizing state error matrix")
            self.Sxa_norm_v, self.Sxa_norm_m = self.sx_mv_norm(self.Sxa)
        else:
            self.Sxa_norm_v, self.Sxa_norm_m = 1., 1.
        self.Sxa /= self.Sxa_norm_m

# clean up the error matrix from small numbers to decrease the numerical noise in matrix inversions
        self.Sxa[np.abs(self.Sxa) < self.params.error_matrix_norm_value_min] = 0.


    def layer_correlation_h(self, hl, hu, cl, vmin=0):
        r'''
        C.D. Rodgers: Characterization and Error Analysis of Profiles Retrieved
        From Remote Sounding Measurements, J. of Geophys. Research,
        Vol. 95 No D5, pp. 5587 - 5595, 1990 (implementation of equation (16))
        '''

        h = (hl + hu) / 2.
        n = len(h)
        
        for k, this_cl in enumerate(cl):
            if (this_cl <= 0.0): continue
            for i in range(n-1):
                for j in range(i+1,n,1):
                    a = np.sqrt(self.Sxa[i+k*n,i+k*n]*self.Sxa[j+k*n,j+k*n])
                    e = np.exp( -((h[i]-h[j])/this_cl)**2 )
                    self.Sxa[i+k*n,j+k*n] = a * e
                    if (self.Sxa[i+k*n,j+k*n] < vmin) and (vmin > 0):
                        self.Sxa[i+k*n,j+k*n] = 0.
                    self.Sxa[j+k*n,i+k*n] = copy.deepcopy(self.Sxa[i+k*n,j+k*n])



    def layer_correlation_p(self, p, cl, vmin=0):
        '''
        Layer correlation matrix based on pressure scale height
        '''       
        n = len(p)
        
        for k, this_cl in enumerate(cl):
            if (this_cl <= 0.0): continue
            for i in range(n-1):
                for j in range(i+1,n,1):
                    a = np.sqrt(self.Sxa[i+k*n,i+k*n]*self.Sxa[j+k*n,j+k*n])
                    e = np.exp( -abs(np.log(p[i]/p[j])) / this_cl )
                    self.Sxa[i+k*n,j+k*n] = a * e
                    if (self.Sxa[i+k*n,j+k*n] < vmin) and (vmin > 0):
                        self.Sxa[i+k*n,j+k*n] = 0.
                    self.Sxa[j+k*n,i+k*n] = copy.deepcopy(self.Sxa[i+k*n,j+k*n])
        


    def sx_mv_norm(self,S):
        '''
        Compute normalization vector and normalization matrix
        of the square matrix S.
        '''
    
        n,m = S.shape
        
        if n != m:
            raise Exception("input matrix S must be square matrix!")
    
        norm_v = np.zeros(n,dtype=float)
        norm_m = np.zeros((n,m),dtype=float)
    
        for i in range(n):
            try:
                norm_v[i] = np.sqrt(S[i,i])
            except:
                print(S[i,i])
                ValueError("check elements of input matrix")
    
        for i in range(n):
            for j in range(m):
                norm_m[i,j] = norm_v[j]*norm_v[i]
    
        return norm_v, norm_m


    def worker(self, input, output):
    
        for func, args in iter(input.get, 'stop'):
            result = self.calculate(func, args)
            output.put(result)


    def calculate(self, func, args):
    
#        print(multiprocessing.current_process().name+': computing spectrum...')
        result = func(*args)
#        print(multiprocessing.current_process().name+': done')
        return result


    def jac_row(self,xvec,evec,nvec,xloc):
    
#        print(multiprocessing.current_process().name+" calculating jacobian row %d" % xloc)

# perturb each state value by 1%
        delta = 0.01
    
        file_prefix = "_x"+str(xloc)+"-"
    
        dx = xvec[xloc]*delta

# calculate two-side derivatives (i.e., +/-dx)
        this_x = copy.deepcopy(xvec)
        this_x[xloc] += dx
        dx_p = this_x[xloc]
        y_p = self.fmod.forward_model(file_prefix,self.htp,self.obs,self.calc_settings,self.opacity_array,\
                                      this_x,evec,nvec,log_vmr=self.params.log_vmr,nthreads=self.params.nthreads)
    
        this_x = copy.deepcopy(xvec)
        this_x[xloc] -= dx
        dx_m = this_x[xloc]
        y_m = self.fmod.forward_model(file_prefix,self.htp,self.obs,self.calc_settings,self.opacity_array,\
                                      this_x,evec,nvec,log_vmr=self.params.log_vmr,nthreads=self.params.nthreads)
    
        Kij = 0.5*(y_p - y_m)/dx
    
        return xloc, Kij


    def forward_model_yK(self,xvec,evec,nvec,jac=False):

        if (self.params.nthreads > 1) and (jac):
            y = self.fmod.forward_model("",self.htp,self.obs,self.calc_settings,self.opacity_array,\
                                           xvec,evec,nvec,log_vmr=self.params.log_vmr,nthreads=self.params.nthreads)

            K = np.zeros((len(self.obs['x_measured']),len(xvec)),dtype=float)

            task_queue = multiprocessing.Queue()
            done_queue = multiprocessing.Queue()
    
# define tasks
            tasks = []
            for xloc in range(len(xvec)):
                tasks.append( (self.jac_row,(xvec,evec,nvec,xloc)) )
# put tasks in queue
            for task in tasks:
                task_queue.put(task)
# execute tasks
            for i in range(self.params.nthreads):
                p = multiprocessing.Process(target=self.worker, args=(task_queue, done_queue))
                p.daemon = False
                p.start()
# fill in K
            for i in range(len(tasks)):
                xloc, Kij = done_queue.get()
                K[:,xloc] = copy.deepcopy(Kij)
# tell child processes to stop
            for i in range(self.params.nthreads):
                task_queue.put('stop')
            task_queue.close()
            done_queue.close()
        else:
            if jac:
                raise Exception("Nothing to do!")
            y = self.fmod.forward_model("",self.htp,self.obs,self.calc_settings,self.opacity_array,\
                                           xvec,evec,nvec,log_vmr=self.params.log_vmr)
            K = None
    
        return y, K


    def cost_function(self, y_calculated, y_measured, Sy_measured, x, x0, Sx0, Sx0_norm_v):
# usual chi2    
        term1 = sum((y_calculated-y_measured)**2/Sy_measured.diagonal())
# apriori contribution
        xe = (x - x0) / Sx0_norm_v
        Sexe, res, rank, s = linalg.lstsq(Sx0,xe)
        term2 = sum(xe*Sexe)
# final cost function        
        costfunc = term1 + term2

        return term1, term2, costfunc


    def solve_Rodgers_matrix_m_form(self, K, y_calculated, y_measured, Sy_measured, x0, Sx0, x, Sx0_norm_v, gamma=1.):
        '''
        Solve Rodgers equation in its m-form.
        This does not contain any explicit matrix inversions, 
        but no gamma scaling of the error matrix could be implemented.
        Use gamma scaling of the resulting state vector outside this routine instead.
        '''
        print("solving OE equation (m-form)")
        try:
            import mkl
            mkl.set_num_threads(self.params.nthreads)
            print("using MKL multi-threading support for numpy/scipy matrix operations")
        except:
            print("no MKL support available, procceed without mult-threading in matrix operations")

        if gamma != 1.:
            print("no gamma scaling is allowed in the m-form equation")
            exit()
    
        m,n = np.shape(K)
    
        KSKS = np.dot(K,np.dot(Sx0,K.T)) + gamma*Sy_measured
    
        yy  = (y_measured - y_calculated)
    
        xx = (x - x0) / Sx0_norm_v
    
        Kxxyy    = yy + np.dot(K,xx)
        KSKSxxyy = linalg.solve(KSKS,Kxxyy)
        SKyy     = np.dot( Sx0,np.dot(K.T,KSKSxxyy) )
        
        xnew = x0 + Sx0_norm_v*SKyy
    
# calculate final error covariance matrix
        SSKK   = np.dot(K,np.dot(Sx0,K.T)) + Sy_measured
        KS     = np.dot(K,Sx0)
        SSKKKS = linalg.solve(SSKK,KS)
        Sx     = Sx0 - np.dot(Sx0,np.dot(K.T,SSKKKS))
    
        print("cond(Sx) (small/large=good/bad) = ",np.linalg.cond(Sx))
        
        return xnew, Sx


    def solve_Rodgers_matrix_n_form(self, K, y_calculated, y_measured, Sy_measured, x0, Sx0, x, Sx0_norm_v, gamma=0.):
        '''
        Solve Rodgers equation in its n-form avoiding explicit matrix inversions.
        Modified for gamma scaling.
        '''
        print("solving OE equation (n-form)")
        try:
            import mkl
            mkl.set_num_threads(self.params.nthreads)
            print("using MKL multi-threading support for numpy/scipy matrix operations")
        except:
            print("no MKL support available, procceed without mult-threading in matrix operations")

        m,n = np.shape(K)
    
# this block must be changed if Sy_measured[] is not diagonal
        So_inv = np.zeros((m,m),dtype=float)
        for i in range(m):
            So_inv[i,i] = 1./Sy_measured[i,i]
    
        So_invK   = np.dot(So_inv,K)
        KTSo_invK = np.dot(K.T,So_invK)
    
        xx = (x - x0) / Sx0_norm_v
    
# simple linalg.inv() is very inaccurate here because
# Sx0 matrix can be very badly conditioned.
# Thus we solve a linear problem to find an inverse of Sx0

        print("cond(Sx0) = ",np.linalg.cond(Sx0))

#    Sa_invxx = np.dot(linalg.inv(Sx0),xx)
        Sa_invxx, res, rank, s = linalg.lstsq(Sx0,xx)
    
        yy  = (y_measured - y_calculated)    

        KTSo_invyy = np.dot(np.dot(K.T,So_inv), yy)

# Replace (Sa^-1 + K^T*So^-1*K)^-1 by its alternative form (Eq.22 of Rodgers (1976))
# accounting for gamma scaling
    
        KSKT  = np.dot(K,np.dot(Sx0,K.T))
        KSKTS = 1./(1.+gamma)*KSKT + Sy_measured
        KS    = np.dot(K,Sx0)
        d     = linalg.solve(KSKTS,KS)
        Sx    = Sx0/(1.+gamma) - np.dot(Sx0,np.dot(K.T,d))/(1.+gamma)**2
    
        b = KTSo_invyy - Sa_invxx
#    A = (1.0+gamma)*Sa_inv + KTSo_invK
#    xx, res, rank, s = linalg.lstsq(A,b)
        xx = np.dot(Sx,b)
    
# new state vector
        xnew = x + Sx0_norm_v*xx
    
# calculate final error covariance matrix
        KSKTS = KSKT + Sy_measured
        KS    = np.dot(K,Sx0)
        b     = linalg.solve(KSKTS,KS)
        Sx    = Sx0 - np.dot(Sx0,np.dot(K.T,b))
    
        print("cond(Sx) = ",np.linalg.cond(Sx))

        return xnew, Sx


    def state_vector_converged(self, xold, xnew, Sx, Sx_norm_v, dx_min):
    
        xx = (xnew-xold) / Sx_norm_v

# avoid explicit matrix inversion
        dx, res, rank, s = linalg.lstsq(Sx,xx)
        dx *= xx
    
        converged = np.all(dx/len(xold) < dx_min)  
    
        return converged


    def hydrostatic(self,t,h):

        M  = self.planet["mass"]
        R  = self.planet["radius"]
        mu = self.planet["mu"]
        p0 = self.planet["p0"]
        
        g = 6.67408e-11 * M / (R+h)**2
        y = - (mu*1.660538921e-27)*g / 1.38064852e-23 / t
        
        p = ctrapz(y,h,initial=0.)
        
        p = p0 * np.exp(p)
    
        return p


    def get_indx_y_offset(self):
       
        indx = np.asarray( [i for i in range(len(self.na)) if self.na[i] == "y_offset"] )
        return indx


    def get_indx_y_scale(self):
       
        indx = np.asarray( [i for i in range(len(self.na)) if self.na[i] == "y_scale"] )
        return indx


    def get_indx_t_surface(self):

        indx = np.asarray( [i for i in range(len(self.na)) if self.na[i] == "T_surface"] )
        return indx


    def get_indx_this_vmr(self,species):

        sname = "VMR " + species
        indx  = np.asarray( [i for i in range(len(self.na)) if self.na[i] == sname] )
        return indx


    def get_indx_vmr(self):

        sname = "VMR"
        indx  = np.asarray( [i for i in range(len(self.na)) if sname in self.na[i]] )
        return indx


    def get_indx_t(self):

        indx = np.asarray( [i for i in range(len(self.na)) if self.na[i] == "T"] )
        return indx

    def get_indx_wind(self):

        indx = np.asarray( [i for i in range(len(self.na)) if self.na[i] == "wind"] )
        return indx


    def lm_fit_n_form(self):
        r'''
        Non-linear Levenberg-Marquardt algorithm 
        with gamma scalling of the covariance matrix.
        This algorithm uses the n-form of the OE problem.
        '''
        xvec = copy.deepcopy(self.xa)
        evec = copy.deepcopy(self.ea)
        nvec = copy.deepcopy(self.na)

# Define observation covariance matrix.
# It is assumed to be always diagonal, i.e. ignore any correlation
# between observed data points.
#
        m = len(self.obs['x_measured'])
        Sy_measured = np.zeros((m,m),dtype=float)
        for i in range(m):
            Sy_measured[i,i] = self.obs['e_measured'][i]**2

        indx_y_offset  = self.get_indx_y_offset()
        indx_y_scale   = self.get_indx_y_scale()
        indx_t_surface = self.get_indx_t_surface()
        indx_t         = self.get_indx_t()
        indx_wind      = self.get_indx_wind()
        indx_vmr       = self.get_indx_vmr()

        chi2 = []
        xx2  = []
        cfr  = []
        itr  = 0

        gamma = 0.

        converged_cf = False
        converged_dx = False
        converged    = False

        while (not converged) & (itr < self.params.max_itr):
        
            itr += 1
            
            print("Calling forward model and jacobian...")
            
            y_calculated, K = self.forward_model_yK(xvec,evec,nvec,jac=True)

            m,n = K.shape

            if (self.params.normalize_errors):
                for j in range(m):
                    K[j,:] *= self.Sxa_norm_v

            data_dict = {}
            data_dict["xo"] = self.obs['x_measured']
            data_dict["yo"] = self.obs['y_measured']
            data_dict["xm"] = self.obs['x_measured']
            data_dict["ym"] = y_calculated
            pickle.dump(data_dict,open("iter_store.pickle",'wb'))
        
            this_chi2, this_xx2, this_cf = self.cost_function(y_calculated, self.obs['y_measured'], Sy_measured, \
                                                              xvec, self.xa, self.Sxa, self.Sxa_norm_v)
            cfr.append(this_cf/len(self.obs['y_measured']))
            chi2.append(this_chi2)
            xx2.append(this_xx2)

# make sure we are entering new iteration with good value for gamma
            if (itr > 1):
                gamma_limit = self.params.gamma_factor_div*self.params.gamma_min
                gamma = gamma/self.params.gamma_factor_div if (gamma >= gamma_limit) else 0.
        
            print("\n")
            print("iteration = ", itr)
            print("y offset = " , xvec[indx_y_offset])
            print("y scale = "  , xvec[indx_y_scale])
            if indx_t_surface > 0:
                print("T surface = " , xvec[indx_t_surface])
            print("chi2   = ",chi2[-1])
            print("xx2    = ",xx2[-1])
            print("chi2_r = ",chi2[-1]/len(self.obs['y_measured']))
            print("xx2_r  = ",xx2[-1]/len(self.obs['y_measured']))
            print("cf_r   = ",cfr[-1])
            print("\n")
        
            y_calculated_t = copy.deepcopy(y_calculated)
            
            this_cfr_0 = cfr[-1]
            xvec_found = False

            while (not xvec_found):
                xvec_new, Sx = self.solve_Rodgers_matrix_n_form(K, y_calculated, self.obs['y_measured'], Sy_measured,\
                                                             self.xa, self.Sxa, xvec, self.Sxa_norm_v, gamma)
                xvec_new[indx_t] = abs(xvec_new[indx_t])
                if self.planet["p0"] > 0:
                    print("solving for hydrostaic equilibrium...")
                    h = (self.htp["hl"] + self.htp["hu"])/2.
                    h = np.append(h,0.)
                    t = xvec_new[indx_t]
                    t = np.append(t,xvec_new[indx_t_surface])
                    p = self.hydrostatic(t[::-1],h[::-1])
                    p = p[1:]
                    self.htp["p"] = p[::-1]

                if (not self.params.log_vmr):
                    xvec_new[indx_vmr] = abs(xvec_new[indx_vmr])

                print("x     xnew")
                for i in range(n):
                    print("{:e} {:e}".format(xvec[i],xvec_new[i]))
        
                print("Calling forward model...")
                y_calculated_t, _ = self.forward_model_yK(xvec_new,evec,nvec,jac=False)
                
                this_ch2, this_xx2, this_cf = self.cost_function(y_calculated_t, self.obs['y_measured'], Sy_measured, \
                                                                 xvec_new, self.xa, self.Sxa, self.Sxa_norm_v)
                this_cfr = this_cf / len(self.obs['y_measured'])
                
                print("old cfn = ",this_cfr_0)
                print("new cfn = ",this_cfr)
                print("gamma   = ",gamma)
        
                if (this_cfr < this_cfr_0):
                    xvec_found = True
                else:
                    if (gamma < self.params.gamma_min):
                        gamma = self.params.gamma_min
                    elif (gamma >= self.params.gamma_max):
                        xvec_found = False
                        break
                    else:
                        gamma *= self.params.gamma_factor_mul
                        if (gamma > self.params.gamma_max):
                            gamma = self.params.gamma_max
        
            converged_dx = self.state_vector_converged(xvec,xvec_new,Sx,self.Sxa_norm_v,self.params.state_vec_tol)
            converged_cf = False if itr == 1 else abs(1.-this_cfr/this_cfr_0) < self.params.cost_func_tol
            converged    = converged_cf and converged_dx
            
            print("test convergence: cf=",converged_cf,", dx=",converged_dx)
            
            if (xvec_found):
                print("new x found")
                xvec = copy.deepcopy(xvec_new)
            else:
                print("new x could not be found")
                if converged_cf and converged_dx:
                    xvec = copy.deepcopy(xvec_new)
        
            print("x vector:")
            for i in range(n):
                print("{:e}".format(xvec[i]))
    
            if not xvec_found: break
        
        if (not converged):
            print("cannot converge, will print results from the last iteration")
        
        for this_chi2,this_cfr in zip(chi2,cfr):
            print("chi2 = ",this_chi2,", cfr = ",this_cfr)
        
# final calculation of y_calculated and chisqr that correspond to the last obtained profile
        y_calculated, _ = self.forward_model_yK(xvec,evec,nvec,jac=False)
        this_chi2, this_xx2, this_cf = self.cost_function(y_calculated, self.obs['y_measured'], Sy_measured,\
                                                          xvec, self.xa, self.Sxa, self.Sxa_norm_v)
        cfr.append(this_cf/len(self.obs['y_measured']))
        chi2.append(this_chi2)
        xx2.append(this_xx2)
        
        print("y offset = ", xvec[indx_y_offset])
        print("y scale = " , xvec[indx_y_scale])
        if indx_t_surface > 0:
            print("T surface = ", xvec[indx_t_surface])
        print("chi2   (final) = ",chi2[-1])
        print("xx2    (final) = ",xx2[-1])
        print("chi2_r (final) = ",chi2[-1]/len(self.obs['y_measured']))
        print("xx2_r  (final) = ",xx2[-1]/len(self.obs['y_measured']))
        print("cf_r   (final) = ",cfr[-1])

        result = {"converged_cf":converged_cf,"converged_dx":converged_dx,"xvec_found":xvec_found,\
                  "niter":itr,"gamma":gamma,"cfr":cfr,"chi2":chi2,"xx2":xx2,\
                  "xvec":xvec,"Sx":Sx,"K":K,"htp":self.htp,"y_calculated":y_calculated}
        
        return result


    def lm_fit_m_form(self):
        r'''
        Non-linear Levenberg-Marquardt algorithm 
        with gamma scalling of the state vector.
        This algorithm uses the m-form of the OE problem.
        '''
        xvec = copy.deepcopy(self.xa)
        evec = copy.deepcopy(self.ea)
        nvec = copy.deepcopy(self.na)

# Define observation covariance matrix.
# It is assumed to be always diagonal, i.e. ignore any correlation
# between observed data points.
#
        m = len(self.obs['x_measured'])
        Sy_measured = np.zeros((m,m),dtype=float)
        for i in range(m):
            Sy_measured[i,i] = self.obs['e_measured'][i]**2

        indx_y_offset  = self.get_indx_y_offset()
        indx_y_scale   = self.get_indx_y_scale()
        indx_t_surface = self.get_indx_t_surface()
        indx_t         = self.get_indx_t()
        indx_wind      = self.get_indx_wind()
        indx_vmr       = self.get_indx_vmr()

        chi2  = []
        xx2   = []
        cfr   = []
        itr   = 0

        gamma = 1.
        
        xvec_list  = []
        
        converged_dx = False
        converged_cf = False
        converged    = False
        
        while (not converged) & (itr < self.params.max_itr):
        
            itr += 1
    
            xvec_list.append(xvec)
    
            print("Calling forward model and jacobian...")
            
            y_calculated, K = self.forward_model_yK(xvec,evec,nvec,jac=True)
        
            m,n = K.shape
        
            if (self.params.normalize_errors):
                for j in range(m):
                    K[j,:] *= self.Sxa_norm_v
    
            this_chi2, this_xx2, this_cf = self.cost_function(y_calculated, self.obs['y_measured'], Sy_measured,\
                                                              xvec, self.xa, self.Sxa, self.Sxa_norm_v)
            cfr.append(this_cf/len(self.obs['y_measured']))
            xx2.append(this_xx2)
            chi2.append(this_chi2)
    
            print("\n")
            print("iteration = ", itr)
            print("y offset = " , xvec[indx_y_offset])
            print("y scale = "  , xvec[indx_y_scale])
            if indx_t_surface > 0:
                print("T surface = " , xvec[indx_t_surface])
            print("chi2   = ",chi2[-1])
            print("xx2    = ",xx2[-1])
            print("chi2_r = ",chi2[-1]/len(self.obs['y_measured']))
            print("xx2_r  = ",xx2[-1]/len(self.obs['y_measured']))
            print("cf_r   = ",cfr[-1])
            print("\n")
    
            xvec_new, Sx = self.solve_Rodgers_matrix_m_form(K, y_calculated, self.obs['y_measured'], Sy_measured,\
                                                         self.xa, self.Sxa, xvec, self.Sxa_norm_v, 1.)
    
            xvec_found = True
            
            iold = max([itr-2,0])
            inew = itr - 1
            
            if (cfr[inew] > cfr[iold]) & (itr > 1):
                xvec_found = False
                while (not xvec_found):
                    gamma *= 10.
                    if gamma > self.params.gamma_max:
                        print("new x could not be found")
                        break
                    xvec_new = xvec + (xvec_new - xvec) / (1. + gamma)
                    if self.planet["p0"] > 0:
                        print("solving for hydrostaic equilibrium...")
                        h = (self.htp["hl"] + self.htp["hu"])/2.
                        h = np.append(h,0.)
                        t = xvec_new[indx_t]
                        t = np.append(t,xvec_new[indx_t_surface])
                        p = self.hydrostatic(t[::-1],h[::-1])
                        p = p[1:]
                        self.htp["p"] = p[::-1]
                    print("Calling forward model...")
                    y_calculated_t, _ = self.forward_model_yK(xvec_new,evec,nvec,jac=False)
                    this_chi2, this_xx2, this_cf = self.cost_function(y_calculated_t, self.obs['y_measured'], Sy_measured, \
                                                                      xvec_new, self.xa, self.Sxa, self.Sxa_norm_v)
                    this_cfr = this_cf/len(self.obs['y_measured'])
                    print("subitr gamma = ",gamma)
                    print("subitr old cost function = ",cfr[iold])
                    print("subitr new cost function = ",this_cfr)
                    xvec_found = (this_cfr < cfr[iold])
            else:
                print("new guess is OK, proceed normally")
                if itr > 1: gamma *= 0.3
                xvec_new = xvec + (xvec_new - xvec) / (1. + gamma)
                if self.planet["p0"] > 0:
                    print("solving for hydrostaic equilibrium...")
                    h = (self.htp["hl"] + self.htp["hu"])/2.
                    h = np.append(h,0.)
                    t = xvec_new[indx_t]
                    t = np.append(t,xvec_new[indx_t_surface])
                    p = self.hydrostatic(t[::-1],h[::-1])
                    p = p[1:]
                    self.htp["p"] = p[::-1]
                print("new gamma = ",gamma)
                this_cfr = cfr[inew]

# state_vec_converged() does not always work properly with this method.
# CF could be large and could still be improved, but state_vec_converged() would return True.
# Thus, additionally make use of the relative CF change to test whether the solution has indeed converged.
#
            converged_dx = self.state_vector_converged(xvec,xvec_new,Sx,self.Sxa_norm_v,self.params.state_vec_tol)
            converged_cf = False if itr == 1 else abs(1.-this_cfr/cfr[iold]) < self.params.cost_func_tol
            converged    = converged_cf and converged_dx
            
            print("test convergence: cf=",converged_cf,", dx=",converged_dx)
            
            if (xvec_found):
                print("new x found")
                xvec = copy.deepcopy(xvec_new)
            else:
                print("new x could not be found")
                print("converged=",converged)
                if converged:
                    xvec = copy.deepcopy(xvec_new)
                else:
                    xvec = xvec_list[iold]
                    if self.planet["p0"] > 0:
                        print("solving for hydrostaic equilibrium...")
                        h = (self.htp["hl"] + self.htp["hu"])/2.
                        h = np.append(h,0.)
                        t = xvec[indx_t]
                        t = np.append(t,xvec[indx_t_surface])
                        p = self.hydrostatic(t[::-1],h[::-1])
                        p = p[1:]
                        self.htp["p"] = p[::-1]

            print("x vector:")
            for i in range(n):
                print("{:e}".format(xvec[i]))
            
            if not xvec_found: break

        if (not converged):
            print("cannot converge, will print what is left")
        
        for this_chi2,this_cfr in zip(chi2,cfr):
            print("chi2 = ",this_chi2,", cfr = ",this_cfr)
        
# final calculation of 'y_calculated' and 'chisqr' belonging to the last obtained profile
#
        y_calculated, _ = self.forward_model_yK(xvec,evec,nvec,jac=False)
        this_chi2, this_xx2, this_cf = self.cost_function(y_calculated, self.obs['y_measured'], Sy_measured, \
                                                          xvec, self.xa, self.Sxa, self.Sxa_norm_v)
        cfr.append(this_cf/len(self.obs['y_measured']))
        chi2.append(this_chi2)
        xx2.append(this_xx2)
        
        print("y offset = ", xvec[indx_y_offset])
        print("y scale = " , xvec[indx_y_scale])
        if indx_t_surface > 0:
            print("T surface = ", xvec[indx_t_surface])
        print("chi2   (final) = ",chi2[-1])
        print("xx2    (final) = ",xx2[-1])
        print("chi2_r (final) = ",chi2[-1]/len(self.obs['y_measured']))
        print("xx2_r  (final) = ",xx2[-1]/len(self.obs['y_measured']))
        print("cf_r   (final) = ",cfr[-1])

        result = {"converged_cf":converged_cf,"converged_dx":converged_dx,"xvec_found":xvec_found,\
                  "niter":itr,"gamma":gamma,"cfr":cfr,"chi2":chi2,'xx2':xx2,\
                  "xvec":xvec,"Sx":Sx,"K":K,"htp":self.htp,"y_calculated":y_calculated}
        
        return result


    def solve(self,oe_method="LM1",planet_dict={'name':'','p0':0},nthreads=1):
        r'''
        Solve inverse problem using OE method defined in n- or m-form.
        '''
        self.planet          = planet_dict
        self.oe_method       = oe_method
        self.params.nthreads = nthreads

        print("--------------------------------")
        print("fitting method: ",self.oe_method)
        print("--------------------------------")
        print("using ",self.params.nthreads," threads")
        print("--------------------------------")
        
        time.sleep(1)

        t1 = time.time()
        
# call taurex forward model to create opacity array 
# to be distributed among child processes at later steps
        if self.fmod.fmodel_type == "taurex":
            os.environ["OMP_NUM_THREADS"] = str(self.params.nthreads)
            print("generating opacity array...")
            op["do_opacity_array"] = True
            y = self.fmod.forward_model("",self.htp,self.obs,self.calc_settings,self.opacity_array,\
                                           xvec,evec,nvec,log_vmr=self.params.log_vmr,nthreads=self.params.nthreads)
            self.opacity_array["do_opacity_array"] = False
            os.environ["OMP_NUM_THREADS"] = "1"
            print("done")

        if self.planet["p0"] > 0:
            print("solving for hydrostaic equilibrium...")
            print("Warning: molecular weight is assumed to be constant with altitude!")
            time.sleep(1)
            h = (self.htp["hl"] + self.htp["hu"])/2.
            h = np.append(h,0.)
            indx_t = self.get_indx_t()
            indx_t_surface = self.get_indx_t_surface()
            t = self.xa[indx_t]
            t = np.append(t,self.xa[indx_t_surface])
            p = self.hydrostatic(t[::-1],h[::-1])
            p = p[1:]
            p = p[::-1]
            self.htp["p"] = p

# solve inverse problem
        if self.oe_method == "LM1":
            result = self.lm_fit_n_form()
        elif self.oe_method == "LM2":
            result = self.lm_fit_m_form()
        else:
            raise Exception("unknown OE method: "+self.oe_method)

# compute essential matricies
# note that G=D in Rodgers' paper
        print("calculating contribution function matrix...")
        Sx = result["Sx"]
        K  = result["K"]
        m  = len(self.obs['x_measured'])
        Sy_measured_inv = np.zeros((m,m),dtype=float)
        for i in range(m):
            Sy_measured_inv[i,i] = 1./self.obs['e_measured'][i]**2
        D = np.dot( Sx, np.dot(K.T,Sy_measured_inv) )
        print("calculating averaging kernel matrix...")
        A = np.dot(D,K)
        
# back normalization
        if (self.params.normalize_errors):
            m,n = K.shape
            for j in range(m):
                K[j,:] /= self.Sxa_norm_v
            self.Sxa *= self.Sxa_norm_m
            Sx  *= self.Sxa_norm_m
            n,m = D.shape
            for i in range(n):
                D[i,:] *= self.Sxa_norm_v[i]
            norm2 = np.repeat(self.Sxa_norm_v,n).reshape(n,n,order='C')
            norm2 = norm2/(1./norm2)
            A *= norm2
        
        result["A" ] = A  # (n x n)
        result["D" ] = D  # (n x m)
        result["Sx"] = Sx # (n x n)
        result["K" ] = K  # (m x n)
        
        t2 = time.time()
        result["calc_time"] = t2 - t1

        if self.fmod.fmodel_type == "taurex":
            print("removing sigma files...")
            for this_file in self.opacity_array["opacity_array"]:
                os.remove(this_file)
        
        print("execution time: "+"{:e}".format(result["calc_time"]/60./60.)+" h")
        
        return result

    def save_result_to_pickle(self,result,filename=""):

        if filename == "":
            filename == "out.pickle"
        f_out = open(filename,'w')

        out = {}
        
        out['matrix'] = {}
        out['matrix']['A']  = result['A']
        out['matrix']['D']  = result['D']
        out['matrix']['Sx'] = result['Sx']
        out['matrix']['K']  = result['K']
        
        nvars = self.calc_settings["nvars"]

        out['nvars']   = nvars
        out['npoints'] = len(self.obs['x_measured'])
        out['nlayers'] = len(self.htp["p"])
        out['ntheta']  = 1
        
        out['forward_model_type'] = self.fmod.fmodel_type     

        out['cfr']  = result["cfr"]
        out['chi2'] = result["chi2"]
        out['xx2']  = result["xx2"]

        out['data'] = {}
        out['data']['x_measured']   = self.obs['x_measured']
        out['data']['dx_measured']  = self.obs['dx_measured']
        out['data']['y_measured']   = self.obs['y_measured']
        out['data']['e_measured']   = self.obs['e_measured']
        out['data']['y_calculated'] = result["y_calculated"]
        
        out['atmosphere'] = {}
        out['atmosphere']['hl']        = self.htp["hl"]
        out['atmosphere']['hu']        = self.htp["hu"]
        out['atmosphere']['p']         = self.htp["p"]
        out['atmosphere']['nh2']       = self.htp["nh2"]
        out['atmosphere']['nhe']       = self.htp["nhe"]
        out['atmosphere']['nch4']      = self.htp["nch4"]
        out['atmosphere']['nco2']      = self.htp["nco2"]
        out['atmosphere']['nn2']       = self.htp["nn2"]
        out['atmosphere']['p_surface'] = self.planet["p0"]

        if self.planet["p0"] > 0:
            out['atmosphere']['p_old'] = self.input.htp["p"]
        
        xapr_all = [[] for i in range(nvars)]
        xvec_all = [[] for i in range(nvars)]
        serr_all = [[] for i in range(nvars)]

        for i in range(len(self.htp["p"])):
            for ispecies in range(nvars):
                k = len(self.htp["p"])+(ispecies-1) if (ispecies > 0) & (self.params.constant_vmr) else i+len(self.htp["p"])*ispecies
                xapr_all[ispecies].append(self.xa[k])
                xvec_all[ispecies].append(result["xvec"][k])
                serr_all[ispecies].append(np.sqrt(result['Sx'][k][k]))

        out['fit_vars'] = {}
        
        for ispecies in range(nvars):
            out['fit_vars']['var'+str(ispecies+1)+'_init']  = np.array(xapr_all[ispecies])
            out['fit_vars']['var'+str(ispecies+1)+'_final'] = np.array(xvec_all[ispecies])
            out['fit_vars']['var'+str(ispecies+1)+'_error'] = np.array(serr_all[ispecies])

        indx_y_offset  = self.get_indx_y_offset()
        indx_y_scale   = self.get_indx_y_scale()
        indx_t_surface = self.get_indx_t_surface()
        indx_t         = self.get_indx_t()
        indx_wind      = self.get_indx_wind()
        indx_vmr       = self.get_indx_vmr()

        if indx_t_surface > 0:
            out['fit_vars']['t_surface'] = result['xvec'][indx_t_surface]
        
        out['fit_vars']['y_scale']  = result['xvec'][indx_y_scale]
        out['fit_vars']['y_offset'] = result['xvec'][indx_y_offset]
        
        out['calc_settings'] = self.calc_settings
        
        out['fitting_method'] = self.oe_method

        out['chi2']  = np.array(result["chi2"])
        out['chi2r'] = np.array(result["chi2"])/len(self.obs['y_measured'])
        out['cfr']   = np.array(result["cfr"])
        out['xx2r']  = np.array(result["xx2"])/len(self.obs['y_measured'])

        out["test convergence cf"] = result["converged_cf"]
        out["test convergence dx"] = result["converged_dx"]

        pickle.dump(out,open(filename,'wb'))

        print("results saved to "+filename)
        print("\nDone\n")



    def save_result_to_bwd(self,result,filename=""):

        A  = result["A"] 
        D  = result["D"]
        Sx = result["Sx"]
        K  = result["K"]
        
        nvars = self.calc_settings["nvars"]
        
        if filename == "":
            filename == "out.bwd"
        f_out = open(filename,'w')
        
        f_out.write('npoints = '+str(len(self.obs['x_measured']))+'\n')
        f_out.write('nlayers = '+str(len(self.htp["p"]))+'\n')
        f_out.write('ntheta  = 1\n')
        f_out.write('nvars   = '+str(nvars)+'\n\n\n')
        
        f_out.write("0.000\n\n\n")
        
        if self.obs['x_measured'][0] > 1e6:
            f_out.write('#    freq(MHz)          width           obs          stdev         model\n')
        else:
            f_out.write('#    lam(mum)           width           obs          stdev         model\n')
        
        y_calculated = result["y_calculated"]
        
        for j in range(len(self.obs['x_measured'])):
            factor = 1. if self.fmod.fmodel_type == "taurex" else 1e-6
            f_out.write(
                        "   {:10.7e}    ".format((self.obs['x_measured'][j]-self.obs['x0_measured'])*factor) +
                        "{:10.7e} ".format(self.obs['dx_measured'][j]*factor) +
                        "{:10.7e} ".format(self.obs['y_measured'][j]) + 
                        "{:10.7e} ".format(self.obs['e_measured'][j]) +
                        "{:10.7e}".format(y_calculated[j]) + "\n"
                        )
        f_out.write("\n")
        
        cfr  = result["cfr"]
        chi2 = result["chi2"]
        xx2  = result["xx2"]
        
        f_out.write("chi2 = {:9.2f}\n".format(chi2[-1]))
        f_out.write("cost function (reduced) = {:9.2f}".format(cfr[-1]))
        f_out.write("\n\n")

        f_out.write("#   hl         hu          p            H2           He           CH4         CO2           N2           T_init              T             stdev           wind_init          wind             stdev" +\
                    "".join(["           vmr_init            vmr            stdev" for ispecies in range(nvars-2)])+'\n')
        for i in range(len(self.htp["p"])):
            f_out.write("{: 10.3f} {: 10.3f} {:.6e} {:.6e} {:.6e} {:.6e} {:.6e} {:.6e}".format(self.htp["hl"][i], self.htp["hu"][i], self.htp["p"][i], self.htp["nh2"][i], self.htp["nhe"][i], self.htp["nch4"][i], self.htp["nco2"][i], self.htp["nn2"][i]))
            for ispecies in range(nvars):
                k = len(self.htp["p"])+(ispecies-1) if (ispecies > 0) & (self.params.constant_vmr) else i+len(self.htp["p"])*ispecies
                f_out.write(" {:16.8e} {:16.8e} {:16.8e}".format(self.xa[k],result["xvec"][k],np.sqrt(Sx[k][k])))
            f_out.write("\n")

        f_out.write("\n")

        indx_y_offset  = self.get_indx_y_offset()
        indx_y_scale   = self.get_indx_y_scale()
        indx_t_surface = self.get_indx_t_surface()
        indx_t         = self.get_indx_t()
        indx_wind      = self.get_indx_wind()
        indx_vmr       = self.get_indx_vmr()

        print('Storing covariance matrix...')

        n = len(indx_t) + len(indx_wind) + len(indx_vmr)
        m = n
        if self.params.constant_vmr:
            nn = len(indx_t) + len(indx_wind) + len(indx_vmr)*len(indx_t)
            mm = nn
            Z = np.zeros((nn,mm),dtype=np.float64)
            Z[0:n,0:m] = Sx[0:n,0:m]
            for imol in range(len(self.calc_settings["active_gases"])):
                for ih in range(len(indx_t)):
                    Z[(len(indx_t)+len(indx_wind))*(imol+1)+ih,(len(indx_t)+len(indx_wind))*(imol+1)+ih] = \
                                     Sx[len(indx_t)+len(indx_wind)+imol,len(indx_t)+len(indx_wind)+imol]
            n, m = nn, mm
        else:
            Z = Sx
        for i in range(n):
            for j in range(m):
                f_out.write("{:15.7e} ".format(Z[i][j]))
            f_out.write("\n")
        f_out.write("\n")

        print('Storing averaging kernels...')

        n = len(indx_t) + len(indx_wind) + len(indx_vmr)
        m = n
        if self.params.constant_vmr:
            nn = len(indx_t) + len(indx_wind) + len(indx_vmr)*len(indx_t)
            mm = nn
            Z = np.zeros((nn,mm),dtype=np.float64)
            Z[0:n,0:m] = A[0:n,0:m]
            for imol in range(len(self.calc_settings["active_gases"])):
                for ih in range(len(indx_t)):
                    Z[(len(indx_t)+len(indx_wind))*(imol+1)+ih,(len(indx_t)+len(indx_wind))*(imol+1)+ih] = \
                                      A[len(indx_t)+len(indx_wind)+imol,len(indx_t)+len(indx_wind)+imol]
            n, m = nn, mm
        else:
            Z = A
        for i in range(n):
            for j in range(m):
                f_out.write("{:15.7e} ".format(Z[i][j]))
            f_out.write("\n")
        f_out.write("\n")

        print('Storing contribution functions...')

        n = len(indx_t) + len(indx_wind) + len(indx_vmr)
        m = len(self.obs['x_measured'])
        if self.params.constant_vmr:
            nn = len(indx_t) + len(indx_wind) + len(indx_vmr)*len(indx_t)
            mm = m
            Z = np.zeros((nn,mm),dtype=np.float64)
            Z[0:n,0:m] = D[0:n,0:m]
            n, m = nn, mm
        else:
            Z = D
        for j in range(m):
            for i in range(n):
                f_out.write("{:15.7e} ".format(Z[i][j]))
            f_out.write("\n")
        f_out.write("\n")

        xvec = result["xvec"]
        if indx_t_surface > 0:
            f_out.write("T surface = "+str(xvec[indx_t_surface])+"\n")
        f_out.write("P surface = "+str(self.planet["p0"])+"\n")
        if self.planet["p0"] > 0:
            f_out.write("      h            P(old)               P(new)"+"\n")
            for hl,hu,pold,pnew in zip(self.htp["hl"],self.htp["hu"],self.input.htp["p"],self.htp["p"]):
                f_out.write("{0:10.3f}    {1:16.8e}    {2:16.8e}".format((hl+hu)/2,pold,pnew)+"\n")
        f_out.write("y scale = "+str(xvec[indx_y_scale])+"\n")
        f_out.write("y offset = "+str(xvec[indx_y_offset])+"\n")
        f_out.write("correlation length = "+str(self.calc_settings["correlation_length"])+"\n")
        f_out.write("S matrix elements min value = "+str(self.params.error_matrix_cl_value_min)+"\n")
        f_out.write("fitting method = "+self.oe_method+"\n")
        f_out.write("\n")
        for i in range(len(chi2)):
            f_out.write("iter = "+str(i+1)+" chi2 = "+str(chi2[i])+" cfr = "+str(cfr[i])+\
                        " chi2r = "+str(chi2[i]/len(self.obs['y_measured']))+" xx2r = "+str(xx2[i]/len(self.obs['y_measured']))+"\n")
        f_out.write("test convergence cf = "+str(result["converged_cf"])+"\n")
        f_out.write("test convergence dx = "+str(result["converged_dx"])+"\n")
        
        f_out.close()

        print("results saved to "+filename)
        print("\nDone\n")
