import numpy as np
from matplotlib import pyplot as plt
import networkx as nx
import plots1_1 as p11

def choose_graph(NN):
    choice = int(input("Choose the type of digraph:\n1. Path graph\n2. Star graph\n3. Binomial graph\n4. Cycle graph\n"))
    if choice == 1:
        G = nx.path_graph(NN)
    elif choice == 2:
        G = nx.star_graph(NN-1) 
    elif choice == 3:
        G = nx.binomial_graph(NN, 0.3)
    elif choice == 4:
        G = nx.cycle_graph(NN)
    else:
        print("Invalid choice. Using default binomial graph.")
        G = nx.binomial_graph(NN, p=0.3)
    return G, choice

def generate_graph(NN):
    I_NN = np.eye(NN)
    while 1:
        G,choice = choose_graph(NN)

        Adj = nx.adjacency_matrix(G).toarray() 
        Adj = np.logical_or(Adj, Adj.T) #to force simmetry of the matrix
        Adj = np.multiply(Adj, np.logical_not(I_NN)).astype(int)  

        test = np.linalg.matrix_power(I_NN + Adj, NN) 
        if np.all(test) > 0:
            break #connected
        else:
            continue

    p11.plot_graph(G, choice)
    return Adj, choice

def metropolis_hastings_weights(NN, Adj):
    I_NN = np.eye(NN)
    AA = np.zeros(shape=(NN, NN))
    for ii in range(NN):
        N_ii = np.nonzero(Adj[ii])[0] #neighbors of agent ii
        deg_ii = len(N_ii) #degree of agent ii
        for jj in N_ii:
            N_jj = np.nonzero(Adj[jj])[0]
            deg_jj = len(N_jj)
            AA[ii, jj] = 1 / (1 + max([deg_ii, deg_jj])) #MH weights

    AA += I_NN - np.diag(np.sum(AA, axis=0))

    #if both are vector of ones then matrix double stochastic
    if 0:
        print(np.sum(AA, axis=0))
        print(np.sum(AA, axis=1))

    return AA

# cost function
def quadratic_fn(z, q, r): #return the value of quadratic fcn and his gradient
    return 0.5 * z.T @ q @ z + r.T @ z, q @ z + r 
