import numpy as np
from matplotlib import pyplot as plt
import networkx as nx
import functions1_3 as f13
import plots1_3 as p13
np.random.seed(0)

print("\n#-----------------------------------------------------------")
print("#TASK 1.3 : Distributed Classification")
print("#-----------------------------------------------------------\n")

'''
Split (randomly) the dataset in N subsets
Implement the Gradient Tracking algorithm to classify the dataset in a distributed fashion
'''

###### Constant value #######
MAXITERS = 1000 #number of maximum iteration
NN = 5 # number of agents
MM = 200 #number of points in dataset
dd_xy = 2 #number of element for each agents
label = [-1, 1]
termcost = 1e-6 #term condition
alpha = 1e-3 #stepsize

# generate dataset
dataset = f13.get_dataset(MM,dd_xy) 

# generate a connected graph of the preferred type and compute set of weight (AA)
Adj, choice_graph, G = f13.generate_graph(NN)
AA = f13.metropolis_hastings_weights(NN,Adj)

# Initialization w and b as the optimal curve
w_opt, b_opt, type_c = f13.get_parameters_curve()
w_dim = len(w_opt)
n_param = w_dim+1

p13.plot_graph(G, choice_graph, type_c)

# P definition
label = [-1, 1] 
p = f13.p_definition(dataset, type_c, MM, label, w_opt, b_opt)

# split random dataset 
splitted_dataset, num_data_for_agent = f13.split_dataset(MM,NN,dataset,dd_xy, p)

# Plot optimal curve
p13.plot_classification(w_opt, b_opt,MM,label,dataset,p, "Optimal classification", type_c, False, choice_graph)

# Define data structure
ZZ_gt = np.zeros((MAXITERS, NN, n_param)) 
SS_gt = np.zeros((MAXITERS, NN, n_param)) 
cost_gt = np.zeros((MAXITERS))
norm_cost_grad_gt = np.zeros((MAXITERS)) 

zz_mean = np.zeros((MAXITERS,n_param))

# Initialize ZZ
ZZ_gt[0,:,:] = np.random.uniform(size=(NN,n_param))

# Initialize truckers
k=0
for ii in range(NN):
    _, SS_gt[0, ii] = f13.cost(ZZ_gt[0][ii][:len(w_opt)], ZZ_gt[0][ii][len(w_opt):], splitted_dataset[ii], num_data_for_agent)


for kk in range(MAXITERS - 1):
    if kk % 100 == 0:
        print(f"Iteration {kk}")

    grad_ell = np.zeros(n_param)

    # Gradient Tracking
    for ii in range(NN):
        N_ii = np.nonzero(Adj[ii])[0]
        
        ZZ_gt[kk+1, ii] += AA[ii, ii] * ZZ_gt[kk, ii]
        SS_gt[kk+1, ii] += AA[ii, ii] * SS_gt[kk, ii]
        for jj in N_ii:
            ZZ_gt[kk+1, ii] += AA[ii, jj] * ZZ_gt[kk, jj]
            SS_gt[kk+1, ii] += AA[ii, jj] * SS_gt[kk, jj]
        
        ZZ_gt[kk+1, ii] -= alpha * SS_gt[kk, ii]

        _, grad_ell_ii_new = f13.cost(ZZ_gt[kk+1][ii][:len(w_opt)], ZZ_gt[kk+1][ii][len(w_opt):], splitted_dataset[ii], num_data_for_agent)
        _, grad_ell_ii_old = f13.cost(ZZ_gt[kk][ii][:len(w_opt)], ZZ_gt[kk][ii][len(w_opt):],splitted_dataset[ii], num_data_for_agent)

        SS_gt[kk+1, ii] += grad_ell_ii_new - grad_ell_ii_old
        
        ell_ii_gt, _ = f13.cost(ZZ_gt[kk][ii][:len(w_opt)], ZZ_gt[kk][ii][len(w_opt):], splitted_dataset[ii], num_data_for_agent)
        cost_gt[kk] += ell_ii_gt
        grad_ell[:]+=grad_ell_ii_old

    norm_cost_grad_gt[kk] = np.linalg.norm(grad_ell)
    zz_mean[kk,:] = 1/NN*np.sum(ZZ_gt[kk], axis=0)

    if norm_cost_grad_gt[kk]<termcost:
        MAXITERS=kk
        break
    
# print result obtained
print("Optimal w: ",w_opt)
print("Optimal b: ", b_opt)
print("Final w:" , ZZ_gt[MAXITERS-1,:,:w_dim])
print("Final b:" , ZZ_gt[MAXITERS-1,:,w_dim:])

# generate training error
error, p_new = f13.percentage(dataset, p, ZZ_gt[MAXITERS-1,0,:w_dim], ZZ_gt[MAXITERS-1,0,w_dim:], MM, type_c, label)
print(f'Training Error: {np.round(error,2)}%')

#plot result obtained
p13.plot_gradient(MAXITERS,norm_cost_grad_gt, choice_graph, type_c)
p13.plot_cost(MAXITERS, cost_gt, choice_graph, type_c)

#Draw ellipe and dataset point
p13.plot_classification(w_opt,b_opt,MM,label,dataset,p, "Classification Result", type_c, True, choice_graph, ZZ_gt[MAXITERS-1,0, :w_dim], ZZ_gt[MAXITERS-1,0,w_dim:])
p13.plot_consensus_error(ZZ_gt, zz_mean, MAXITERS, NN, choice_graph, type_c)

# generate test error
dataset_test = f13.get_dataset(MM,dd_xy) 
p_test = f13.p_definition(dataset_test, type_c, MM, label, w_opt, b_opt)
error, p_new = f13.percentage(dataset_test, p_test, ZZ_gt[MAXITERS-1,0,:w_dim], ZZ_gt[MAXITERS-1,0,w_dim:], MM, type_c, label)
print(f'Test Classification Error: {np.round(error,2)}%')

