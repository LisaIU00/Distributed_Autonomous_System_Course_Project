import numpy as np
from matplotlib import pyplot as plt
import networkx as nx
import functions1_1 as f11
import plots1_1 as p11
import random


print("\n#-----------------------------------------------------------")
print("#TASK 1.1 : Distributed Optimization")
print("#-----------------------------------------------------------\n")

'''
Implement the Gradient Tracking algorithm to solve a consensus optimization problem
'''

###### Constant value #######
NN = 5  #number of agents
dd = 2 #number of element for each agents
termcost = 1e-6 #term condition
alpha = 1e-2 #stepsize
MAXITERS = 2000 #number of maximum iteration

# generate a connected graph of the preferred type and compute set of weight (AA)
Adj, choice_graph = f11.generate_graph(NN)
AA = f11.metropolis_hastings_weights(NN,Adj)

# Initialization
Q = []
for n in range(NN):
    Q.append(np.random.rand(dd,dd))
    
R = np.ones((NN, dd))

ZZ_gt = np.zeros((MAXITERS, NN, dd))
ZZ_gt[0] = np.ones((NN, dd))*0.1
SS_gt = np.zeros((MAXITERS, NN, dd)) #trackers
cost_gt = np.zeros((MAXITERS))
norm_cost_grad_gt = np.zeros((MAXITERS)) #norma del gradiente del costo

# Initialize the trackers
for ii in range(NN):
    _, SS_gt[0, ii] = f11.quadratic_fn(ZZ_gt[0, ii], Q[ii], R[ii])

# Gradient Tracking Algorithm
for kk in range(MAXITERS - 1):
    if kk % 10 == 0:
        print(f"Iteration {kk}")
        
    for ii in range(NN):
        N_ii = np.nonzero(Adj[ii])[0]
        
        ZZ_gt[kk+1, ii] += AA[ii, ii] * ZZ_gt[kk, ii]
        SS_gt[kk+1, ii] += AA[ii, ii] * SS_gt[kk, ii]
        for jj in N_ii:
            ZZ_gt[kk+1, ii] += AA[ii, jj] * ZZ_gt[kk, jj]
            SS_gt[kk+1, ii] += AA[ii, jj] * SS_gt[kk, jj]
        
        ZZ_gt[kk+1, ii] -= alpha * SS_gt[kk, ii]

        _, grad_ell_ii_new = f11.quadratic_fn(ZZ_gt[kk+1, ii], Q[ii], R[ii])
        _, grad_ell_ii_old = f11.quadratic_fn(ZZ_gt[kk, ii], Q[ii], R[ii])

        SS_gt[kk+1, ii] += grad_ell_ii_new - grad_ell_ii_old
        
        ell_ii_gt, _ = f11.quadratic_fn(ZZ_gt[kk, ii], Q[ii], R[ii])
        cost_gt[kk] += ell_ii_gt

    norm_cost_grad_gt[kk] = np.linalg.norm(SS_gt[kk+1])

    if norm_cost_grad_gt[kk]<termcost:
        MAXITERS=kk
        break

#plot result obtained
print("Optimal result:" , ZZ_gt[MAXITERS-1])
p11.plot_cost(MAXITERS, cost_gt, choice_graph)
p11.plot_gradient(MAXITERS, norm_cost_grad_gt, choice_graph)