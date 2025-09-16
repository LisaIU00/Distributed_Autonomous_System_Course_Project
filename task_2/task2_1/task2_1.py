import numpy as np
import networkx as nx
from matplotlib import pyplot as plt
import matplotlib.colors as mcolors
import plot2_1 as p21
import functions2_1 as f21

print("\n#-----------------------------------------------------------")
print("#TASK 2.1 : Problem Set-up")
print("#-----------------------------------------------------------\n")

'''
The goal of this task is to implement a distributed control algorithm that allows the robots
to keep the formation tight, and, at the same time, be close to some private targets.
'''

###### Constant value #######
MAXITERS = 1000 # number of maximum iteration
NN = 5 #number of agents
I_NN = np.eye(NN)
dd = 2 # number of element for each agents
alpha = 1e-3 #stepsize
termcost = 1e-6 #term condition

#generate a connected graph of the preferred type and compute set of weight (AA)
Adj, choice_graph = f21.generate_graph(NN)
AA = f21.metropolis_hastings_weights(NN,Adj)

# Define data structure to Aggregative Gradient Tracking
ZZ = np.zeros((MAXITERS, NN, dd))
SS = np.zeros((MAXITERS, NN, dd))
VV = np.zeros((MAXITERS, NN, dd))
RR = np.zeros((NN, dd)) #targets
cost_var = np.zeros((MAXITERS)) #cost variable
grad = np.zeros((NN, dd))
norm_grad = np.zeros((MAXITERS))

#Initialization robot
for ii in range(NN):
    ZZ[0][ii] = np.array([np.random.uniform(-3, 3), np.random.uniform(-3, 3)])

# Initialization targets
for ii in range(NN):
    RR[ii] = np.array([np.random.uniform(-20, 20), np.random.uniform(-20, 20)])

# Initialization VV and SS
for ii in range(NN):
    SS[0][ii] = ZZ[0,ii,:]#f21.phi(ZZ[0,ii,:])[0]
    _, _, VV[0, ii] = f21.cost(ZZ[0, ii], RR[ii], SS[0, ii] )


#Aggregative Tracking Algorithm
for kk in range(MAXITERS-1):
    if kk%100:
        print("Iteration ", kk)
    br = np.array([np.sum(ZZ[kk, :, 0])/NN, np.sum(ZZ[kk, :, 1])/NN])

    for ii in range(NN):

        N_ii = np.nonzero(Adj[ii])[0]

        SS[kk+1, ii] += AA[ii, ii]*SS[kk, ii]
        VV[kk+1, ii] += AA[ii, ii]*VV[kk, ii]

        for jj in N_ii:
            SS[kk+1, ii] += AA[ii, jj]*SS[kk, jj]
            VV[kk+1, ii] += AA[ii, jj]*VV[kk, jj]

        cost_temp, der_cost_wrt_z, der_cost_wrt_sigma_old = f21.cost(ZZ[kk, ii], RR[ii], SS[kk, ii] )
        der_phi = f21.phi(ZZ[kk,ii,:])[1]

        grad[ii] = der_cost_wrt_z+ der_phi @ VV[kk, ii] 
        
        ZZ[kk+1, ii] = ZZ[kk, ii] - alpha*grad[ii] 

        SS[kk+1, ii] += ZZ[kk+1, ii] - ZZ[kk, ii]

        _, _, der_cost_wrt_sigma_new = f21.cost(ZZ[kk+1, ii], RR[ii], SS[kk+1, ii])

        VV[kk+1, ii] += der_cost_wrt_sigma_new - der_cost_wrt_sigma_old

        cost_var[kk] += cost_temp


    norm_grad[kk] = np.linalg.norm(grad)
    if norm_grad[kk]<termcost:
        MAXITERS=kk
        break

# plot result
for ii in range(NN):
    f21.cost(ZZ[MAXITERS-1, ii], RR[ii], SS[MAXITERS-1, ii] )

p21.plot_cost(MAXITERS,cost_var, choice_graph)
p21.plot_gradient(MAXITERS,norm_grad, choice_graph)

# animation
T_max = 3.0
horizon = ZZ.shape[0]

plt.figure("Animation")
p21.animation(ZZ, SS, NN, RR, MAXITERS-1, Adj,  )