# This class defines various parameters for the inversion algorithm

class InverseParam(object):
    
    def __init__(self):
        
        self.normalize_errors = True

        self.error_matrix_cl_value_min   = 0.
        self.error_matrix_norm_value_min = 0.

        self.constant_vmr = False
        self.log_vmr      = False
        
        self.nthreads = 10
        
        self.gamma_factor_div = 2.
        self.gamma_factor_mul = 3.
        self.gamma_max        = 1e10
        self.gamma_min        = 1.
        
        self.cost_func_tol = 1e-3
        self.state_vec_tol = 1e-3
        
        self.max_itr = 20


    def print_param(self):
        
        print("=================================")
        print("Current inversion parameters are:")
        print("error matrix off-diagonal elements min value (ignored if correlation length is zero): ",self.error_matrix_cl_value_min)
        print("normalized error matrix elements min value: ",self.error_matrix_norm_value_min)
        print("do error matrix normalization: ",self.normalize_errors)
        print("using log10 for VMR: ",self.log_vmr)
        print("assume constant VMR: ",self.constant_vmr)
        print("number of multiprocessing threads: ",self.nthreads)
        print("maximum number of iterations: ",self.max_itr)
        print("state vector tolerance: ",self.state_vec_tol)
        print("cost function tolerance: ",self.cost_func_tol)
        print("maximum gamma: ",self.gamma_max)
        print("gamma threshold: ",self.gamma_min)
        print("gamma multiplication factor: ",self.gamma_factor_mul)
        print("gamma division factor: ",self.gamma_factor_div)
        print("=================================")
