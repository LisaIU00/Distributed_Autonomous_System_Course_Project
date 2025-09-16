import numpy as np
from matplotlib import pyplot as plt
from math import pi
import functions1_2 as f12
import plots1_2 as pl12

np.random.seed(1)


print("\n#-----------------------------------------------------------")
print("#TASK 1.2 : Centralized Classification")
print("#-----------------------------------------------------------\n")

'''
Generate a dataset.
Label the points with a binary label.
Implement a (centralized) Gradient Method to minimize a Logistic Regression Function in order to classify the points.
'''

###### Constant value #######
MAXITERS = 4000 #number of maximum iteration
alpha = 1e-3 #stepsize
dd = 2 #number of element for each agents
MM = 200 #number of points in dataset 
termcost = 1e-4 #term condition

# generate dataset
dataset = f12.get_dataset(MM,dd) 

# Initialization w and b as the optimal curve
w_opt, b_opt, type_c = f12.get_parameters_curve()
w_dim = len(w_opt)
n_param = len(w_opt)+1

# P definition
label = [-1, 1] 
p = f12.p_definition(dataset, MM, label, w_opt, b_opt, type_c)

# Plot optimal curve
pl12.plot_classification(w_opt, b_opt,MM,label,dataset,p, "Optimal classification", type_c, False)

#Inizialization
z = np.zeros(shape=(MAXITERS, n_param))
cost_iter = np.zeros(MAXITERS) # cost for each iteration
cost_grad_gt = np.zeros((MAXITERS, n_param)) 
cost_grad_zz = np.zeros((MAXITERS, n_param)) #gradient of the cost
norm_cost_grad_gt = np.zeros((MAXITERS)) #norm of gradient cost for each iteration

for k in range(MAXITERS-1):
    if k % 100 == 0:
        print(f"Iteration {k}")

    #centralized gradient method at iteration k
    for m in range(MM):
        cost_iter_temp, der_cost_wrt = f12.cost(f12.phi_fn(dataset[m], w_dim), p[m], z[k][:w_dim], z[k][w_dim:])
        for i in range(len(der_cost_wrt)):
            cost_grad_zz[k,i] += der_cost_wrt[i]
        cost_iter[k] += cost_iter_temp
    cost_grad_gt[k] = cost_grad_zz[k,:]
    
    z[k+1] = z[k] - alpha * cost_grad_zz[k]
    
    norm_cost_grad_gt[k] = np.linalg.norm(cost_grad_gt[k])

    if norm_cost_grad_gt[k]<termcost:
        MAXITERS = k
        break

#plot result obtained
print("Optimal result:" , z[MAXITERS-1])
pl12.plot_cost(MAXITERS, cost_iter, type_c)
pl12.plot_gradient(MAXITERS,norm_cost_grad_gt, type_c)
#Draw ellipe and dataset point
pl12.plot_classification(w_opt,b_opt,MM,label,dataset,p, "Classification Result", type_c, True, z[MAXITERS-1,:len(w_opt)], z[MAXITERS-1,len(w_opt):])
