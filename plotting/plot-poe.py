import matplotlib.pyplot as plt
import matplotlib as mpl
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import sys
import getopt
import pickle

xlog   = False
ylog   = False
aplot  = False
dplot  = False
alt    = False
pa2bar = False
bar2pa = False
ptrue  = False

opts, args = getopt.getopt(sys.argv[1:],'h',['xlog','ylog','aplot','dplot','alt','pa2bar','bar2pa','ptrue='])

for opt, arg in opts:
    if opt in '--xlog':
        xlog = True
    if opt in '--ylog':
        ylog = True
    if opt in '--aplot':
        aplot = True
    if opt in '--dplot':
        dplot = True
    if opt in '--alt':
        alt = True
    if opt in '--pa2bar':
        pa2bar = True
        bar2pa = False
    if opt in '--bar2pa':
        bar2pa = True
        pa2bar = False
    if opt in '--ptrue':
        ptrue = True
        ftrue = arg.split(',')


file_pickle = args[0]

d = pickle.load(open(file_pickle,'rb'))

nfreq    = d['npoints']
nd       = d['nlayers']
nspecies = d['nvars']

xo = d['data']['x_measured']
dx = d['data']['dx_measured']
yo = d['data']['y_measured']
er = d['data']['e_measured']
yc = d['data']['y_calculated']
    
if xo[0] > 1e4:
    xo /= 1e3
    xlabel = r"$\nu$, GHz"
else:
    xlabel = r"$\lambda$, $\mu$m"
    
chisqr = d['chi2r'][-1]
print('chi2r = ',chisqr)

Sx = d['matrix']['Sx']
A  = d['matrix']['A']
D  = d['matrix']['D']

ax = plt.subplot2grid((nspecies, 4), (0,0))

if xlog: ax.set_xscale("log")
if ylog: ax.set_yscale("log")

ax.plot(xo,yo,'o',label='data',color='black')
ax.plot(xo,yc,'-o',label='model',color='red')
ax.set_ylabel('intensity')
ax.set_title('spectra')
ax.set_xlabel(xlabel)
ax.legend()

if nspecies > 1:
    ax = plt.subplot2grid((nspecies, 4), (1,0))
    if xlog: ax.set_xscale("log")
    ax.plot(xo,yo-yc)
    ax.set_ylabel('residuals')
    ax.set_xlabel(xlabel)

for i in range(nspecies):

    ax = plt.subplot2grid((nspecies, 4), (i,1))
    
    if i == 0:
        ax.set_title('fit parameters')
    
    param_a = d['fit_vars']['var'+str(i+1)+'_init']
    param   = d['fit_vars']['var'+str(i+1)+'_final']
    
    hl = d['atmosphere']['hl']
    hu = d['atmosphere']['hu']
    
    if alt:
        y = (hl+hu)/2/1e3 
    else:
        y = d['atmosphere']['p']*1
        ylabel = 'pressure'
        if pa2bar:
            y /= 1e5
            ylabel += ', bar'
        if bar2pa:
            y *= 1e5
            ylabel += ', Pa'

    if alt:
        ax.set_ylabel('altitude, km')
    else:
        ax.set_yscale('log')
        ax.set_ylim((max(y),min(y)))
        ax.set_ylabel(ylabel)
        

    param_e = d['fit_vars']['var'+str(i+1)+'_error']

    if (np.all(param > 0) and np.all(param < 1)):
        ax.set_xscale('log')

    ax.plot(param_a, y, '--',color='blue',label='initial guess')

    ax.plot(param, y, color='red',label='retrieved solution')
    ax.fill_betweenx(y,param-param_e,param+param_e,facecolor='red', alpha=0.4)

    if ptrue:

        data_true = np.loadtxt(ftrue[i])
        
        n1,n2 = data_true.shape

        if n2 == 2:
            xtrue = data_true[:,1]
            ytrue = data_true[:,0]/1e3
        else:
            xtrue = data_true[:,2]
            ytrue = (data_true[:,0]+data_true[:,1])/2

        if i > 1 and np.all(param < 0) and np.all(xtrue > 0) and np.all(xtrue < 1):
            xtrue = np.log10(xtrue)

        ax.plot(xtrue,ytrue/1e3,marker='x',linestyle='--',color='darkgreen',label='true solution')

    flag = np.zeros(nd,dtype=bool)

    amax = 0.
    for j in range(nd):
        amax = np.max([amax,np.max(abs(A[j+i*nd,i*nd:i*nd+nd]))])

    if amax == 0.: amax = 1.

    for j in range(nd):

        Ai = A[j+i*nd,i*nd:i*nd+nd]/amax

        if np.any(Ai > 1e-2):
            flag[j] = True

    if np.any(flag):
        v = np.sum(param[flag]*param_e[flag]**2) / np.sum(param_e[flag]**2)
#        print(i+1,min(y[flag]),max(y[flag]),v)

    if i == 0:
        ax.set_xlabel('T, K')
    elif i == 1:
        ax.set_xlabel('line-of-site wind velocity, m/s')
    else:
        ax.set_xlabel('VMR')

    ax.legend()
    
if aplot:

    for i in range(nspecies):

        ax = plt.subplot2grid((nspecies, 4), (i,2))
        
        if i == 0:
            ax.set_title('averaging kernels')

        if alt:
            y = (hl+hu)/2/1e3 
        else:
            y = d['atmosphere']['p']*1
            ylabel = 'pressure'
            if pa2bar:
                y /= 1e5
                ylabel += ', bar'
            if bar2pa:
                y *= 1e5
                ylabel += ', Pa'

        if not alt:
            ax.set_yscale('log')
            ax.set_ylim((max(y),min(y)))

        amax = 0.

        for j in range(nd):
            amax = np.max([amax,np.max(abs(A[j+i*nd,i*nd:i*nd+nd]))])

        if amax == 0.: amax = 1.

        for j in range(nd):
            ax.plot(A[j+i*nd,i*nd:i*nd+nd]/amax,y)

if dplot:

    cm = plt.get_cmap("cool")

    for i in range(nspecies):

        ax = plt.subplot2grid((nspecies, 4), (i,3))
        
        if i == 0:
            ax.set_title('contribution functions')
        
        if alt:
            y = (hl+hu)/2/1e3 
        else:
            y = d['atmosphere']['p']*1
            ylabel = 'pressure'
            if pa2bar:
                y /= 1e5
                ylabel += ', bar'
            if bar2pa:
                y *= 1e5
                ylabel += ', Pa'
        
        if not alt:
            ax.set_yscale('log')
            ax.set_ylim((max(y),min(y)))
        
        for j in range(nfreq):
            xrel = (xo[j] - xo[0]) / (xo[-1] - xo[0])
            c = cm(xrel)
            ax.plot(D[i*nd:i*nd+nd,j],y,color=c)

        norm = mpl.colors.Normalize(vmin=min(xo), vmax=max(xo))

        inset_ax = inset_axes(ax,height="3%",width="50%",loc=1)

        cbl = mpl.colorbar.ColorbarBase(inset_ax,cmap=cm,norm=norm,orientation='horizontal')

        cbl.set_label(xlabel)


plt.show()
