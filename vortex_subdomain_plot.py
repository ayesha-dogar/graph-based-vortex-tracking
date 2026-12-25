#this code use cluster analysis to classify the vortices.
#the classification is implemented according to the distribution of x-centre points along x-direction.
#reorganized vortex classes, combine streamwise short vortex and curved short vortex to short vortex.
#combine branches and forks to branches.
#consider periodic boundary condition.

import numpy as np
import scipy
import h5py
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import scipy.ndimage.morphology as morphology
import sys
import os
#import itertools
import random
import struct


plt.rcParams["font.family"] = "Times New Roman"

#number of vortices in each class
colors=['r','b','y','g','m','w','c']
markers=['o','s','v','^','<','>','p','D']
#colors=itertools.cycle(('r','b','k','y','g','m','w','c'))
def save_fig(delta_x,delta_z,indices,centres,fig_name):
	Nx,Ny,Nz=centres.shape
	fig_ratio=(delta_z*Nz)/(delta_x*Nx)
	#f,ax=plt.subplots(figsize=(12,12*fig_ratio))#
	fig=plt.figure(figsize=(20,6))#
	ax=fig.add_subplot(111,aspect='equal')
	#ax.set_aspect('equal')
	ax.axis([0, 4000, 0, 800])#1.1*np.amax(uplus)]) 
	for lab in indices:
		vor=np.argwhere(centres==lab)[:,[0,2]]
		ax.scatter(vor[::1,0]*delta_x,vor[::1,1]*delta_z,100,color=random.choice(colors),marker=random.choice(markers),edgecolor='k')
	ax.set_xlabel(r'$x^+$', fontsize=36)
	ax.set_ylabel(r'$z^+$', fontsize=36)
	ax.set_yticks([0,200,400,600,800])
	plt.tick_params(labelsize=32) #adjust the font sizes of the axes label
	plt.tight_layout() #automaticly adjust the canvas.
	plt.savefig(fig_name)


def Q_criterion(ufile,Nx,Ny,Nz):
	#os.system('./gradient.x '+ufile+'.h5')
	gf=h5py.File('gradient.h5','r')	

	gradient=np.array(gf['/data/u']).reshape((9,Nx,Ny,Nz))
	gf.close()
	Q = (-gradient[1,:,:,:]*gradient[3,:,:,:]-gradient[2,:,:,:]*gradient[6,:,:,:]-gradient[5,:,:,:]*gradient[7,:,:,:])-0.5*(gradient[0,:,:,:]*gradient[0,:,:,:]+gradient[4,:,:,:]*gradient[4,:,:,:]+gradient[8,:,:,:]*gradient[8,:,:,:])
	return Q


def save_fig3d(xgrid,ygrid,zgrid,Re,indices,centres,fig_name):
	fig_ratio_z=zgrid[-1]/xgrid[-1]
	fig_ratio_y=1./xgrid[-1]
	xgrid=xgrid*np.sqrt(2*Re)
	zgrid=zgrid*np.sqrt(2*Re)
	ygrid=ygrid*np.sqrt(2*Re)
	fig=plt.figure(figsize=(12,12*fig_ratio_z))
	ax=fig.add_subplot(111,projection='3d')
	ax.axis([0, Nx*delta_x, 0, Nz*delta_z])#1.1*np.amax(uplus)]) 
	for lab in indices:
		vor=np.argwhere(centres==lab)
		ax.scatter(xgrid[vor[:,0]],zgrid[vor[:,2]], ygrid[vor[:,1]],s=50, c=random.choice(colors),marker=random.choice(markers),depthshade=False)
	plt.savefig(fig_name)



def binarywrite(strings,f):
	charlength=len(strings)
	bytes=struct.pack(str(charlength)+'s',strings)
	f.write(bytes)


def vortex_extract(filename,xgrid,ygrid,zgrid,core,Q,geom_info,N):

	Lxb,Lxe,Lyb,Lye,Lzb,Lze=geom_info
	indx_b = np.argmin(np.absolute(xgrid-Lxb))
	indx_e = np.argmin(np.absolute(xgrid-Lxe))
	indy_b = np.argmin(np.absolute(ygrid-Lyb))
	indy_e = np.argmin(np.absolute(ygrid-Lye))
	indz_b = np.argmin(np.absolute(zgrid-Lzb))
	indz_e = np.argmin(np.absolute(zgrid-Lze))

	xgrid_s=xgrid[indx_b:indx_e+1]
	ygrid_s=ygrid[indy_e:indy_b+1]
	zgrid_s=zgrid[indz_b:indz_e+1]
	Nx=xgrid_s.size
	Ny=ygrid_s.size
	Nz=zgrid_s.size
	print Nx,Ny,Nz
	
	f = open(filename+'.vtk','wb')
	binarywrite("# vtk DataFile Version 3.0 \n",f)
	binarywrite("Flow_Data data \n",f)
	binarywrite("ASCII \n",f)
	binarywrite("DATASET RECTILINEAR_GRID \n",f)
	binarywrite("DIMENSIONS %d %d %d \n" % (Nx, Ny, Nz),f)

	binarywrite("X_COORDINATES %d FLOAT\n" % Nx,f)
	xgrid_s.tofile(f, sep=" ")
	binarywrite("\n",f)

	binarywrite("Y_COORDINATES %d FLOAT\n" % Ny,f)
	ygrid_s.tofile(f, sep=" ")
	binarywrite("\n",f)

	binarywrite("Z_COORDINATES %d FLOAT\n" % Nz,f)
	zgrid_s.tofile(f, sep=" ")
	binarywrite("\n",f)

	binarywrite("POINT_DATA %d \n" % (Nx*Ny*Nz),f)
	binarywrite("SCALARS Q FLOAT\n",f)
	binarywrite("LOOKUP_TABLE default \n",f)
	Q[indx_b:indx_e+1,indy_e:indy_b+1,indz_b:indz_e+1].transpose((2,1,0)).tofile(f,sep=" ")

	vortex_num,vortex_size=np.unique(core[indx_b:indx_e+1,indy_e:indy_b+1,indz_b:indz_e+1],return_counts=True)
	vortex_order=np.append(vortex_num,vortex_size).reshape((2,-1))
	vortex_order=vortex_order[:,np.argwhere(vortex_order[0,:]!=0)].reshape((2,-1))
	sort_index=np.argsort(vortex_order[1,:])
	print sort_index
	print vortex_order[:,sort_index][-1:-N:-1]
	for vor_id in vortex_order[0,sort_index][-1:-N:-1]: 
		print vor_id
		vor_name = 'vortex'+str(int(vor_id))
		vortex=(core[indx_b:indx_e+1,indy_e:indy_b+1,indz_b:indz_e+1]==vor_id).astype('int')
		binarywrite("SCALARS %s FLOAT\n"%(vor_name),f)
		binarywrite("LOOKUP_TABLE default \n",f)
		vortex.transpose((2,1,0)).tofile(f,sep=" ")
	f.close()



coredir='rv1.0/'
count=0
Re=14400.
for files in range(3000,3001,50):
	print 'timestep='+str(files)

	#total-centres
	cfile=coredir+'coreT'+str(files)
	f=h5py.File(cfile+'.h5','r')
	tcentres=np.array(f['/data/centres'],dtype='int')

	ufile='u'+str(files)
	uf=h5py.File(ufile+'.h5','r')
	u=np.array(uf['/data/u'])


	if count==0:
		xgrid=np.array(f['/geom/x'])
		ygrid=np.array(f['/geom/y'])
		zgrid=np.array(f['/geom/z'])
		Nx=xgrid.shape[0]
		Ny=ygrid.shape[0]
		Nz=zgrid.shape[0]
		delta_x=xgrid[1]*np.sqrt(2*Re)
		delta_z=zgrid[1]*np.sqrt(2*Re)


	u=np.reshape(u,(3,Nx,Ny,Nz))#u[nd,nx,nz,ny]

	Q = Q_criterion(ufile,Nx,Ny,Nz)
	N=30
	geom_info=(1,3,-1,0.2,0.5,1.9)
	vortex_extract(coredir+'local_vortex_visu',xgrid,ygrid,zgrid,tcentres,Q,geom_info,N)



#plt.show()




