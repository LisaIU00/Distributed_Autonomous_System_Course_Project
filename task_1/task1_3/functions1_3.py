import numpy as np
from matplotlib import pyplot as plt
import networkx as nx
from numpy import arange, meshgrid, sqrt
import plots1_3 as p13

# Dataset generation
def get_dataset(MM,dd_xy):
    dataset = np.zeros((MM, dd_xy), dtype=np.float16)

    for ii in range(MM):
        #random element [-4,4]
        for d in range(dd_xy):
            dataset[ii,d] = np.random.uniform(-4,4)
    
    return dataset

def choose_graph(NN):
    choice = int(input("Choose the type of digraph:\n1. Path graph\n2. Star graph\n3. Binomial graph\n4. Cycle graph\n"))
    if choice == 1:
        G = nx.path_graph(NN)
    elif choice == 2:
        G = nx.star_graph(NN-1) 
    elif choice == 3:
        G = nx.binomial_graph(NN, 0.6)
    elif choice == 4:
        G = nx.cycle_graph(NN)
    else:
        print("Invalid choice. Using default binomial graph.")
        G = nx.binomial_graph(NN, p=0.3)
    return G, choice

def generate_graph(NN):
    I_NN = np.eye(NN)
    while 1:
        G, choice = choose_graph(NN)

        Adj = nx.adjacency_matrix(G).toarray() 
        Adj = np.logical_or(Adj, Adj.T) #to force simmetry of the matrix
        Adj = np.multiply(Adj, np.logical_not(I_NN)).astype(int)  

        test = np.linalg.matrix_power(I_NN + Adj, NN) 
        if np.all(test) > 0:
            break #fully connected
        else:
            continue

    return Adj, choice, G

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

def get_parameters_curve():
    return choose_curve()

def choose_curve():
    choice = int(input("Choose the type of curve to classify the point:\n1. Ellipse\n2. Line\n3. Curve\n"))
    if choice == 1:
        w,b = ellipse_parameters()
    elif choice == 2:
        w,b = line_parameters()
    elif choice == 3:
        w,b = curve_parameters()
    else:
        print("Invalid choice. Using default ellipse curve.")
        w,b = ellipse_parameters()
    return w,b, choice

def ellipse_parameters():
    w = np.array([0, 0, 4, 1])
    b=-11
    return w,[b]

def line_parameters():
    w = np.array([-1.6, 2.1])
    b=1
    return w,[b]

def curve_parameters():
    #w = np.array([-1, 3.0, -3, -5.8, 4, 3.0])
    w = np.array([-0.3, 7.0, -0.5, -0.2, 2.7, -15.0])
    b=1
    return w,[b]

def get_eq(w,b,x,y, type):
    if type==1: #ellipse
        return w[0]*x+w[1]*y+w[2]*x**2+w[3]*y**2 + b
    elif type==2: #line
        return w[0]*x+w[1]*y + b        
    elif type==3: #curve
        return w[0]*x+w[1]*y+w[2]*x**2+w[3]*y**2+w[4]*x**3+w[5]*y**3 + b
    else:
        print("ERROR TYPE")
        return 0
    
def p_definition(dataset, type, MM, label, w,b):
    p = np.zeros(MM, dtype=np.int8)

    for ii in range(MM):
        x = dataset[ii,0]
        y = dataset[ii,1]
        if get_eq(w,b,x,y, type) < 0:
            p[ii] = label[0]
        else: 
            p[ii] = label[1]
    
    return p

def split_dataset(MM,NN,dataset, dd_xy, p):
    num_data_for_agent = int(MM/NN)

    splitted_dataset = np.zeros((NN, num_data_for_agent, dd_xy + 1), np.float16)

    for n in range(NN):
        idx = n*num_data_for_agent
        for m in range(num_data_for_agent):
            splitted_dataset[n][m][0] = dataset[idx][0]
            splitted_dataset[n][m][1] = dataset[idx][1]
            splitted_dataset[n][m][2] = p[idx]
            idx+=1

    np.random.shuffle(splitted_dataset) # randomize split dataset

    return splitted_dataset, num_data_for_agent


def phi_fn(xx, w_dim):
    # phi definition
    phi = np.array([xx[0], xx[1], xx[0]**2, xx[1]**2, xx[0]**3, xx[1]**3, xx[0]**4, xx[1]**4], dtype=np.float16)
    
    phi = phi[:w_dim]
    # Check if dimensions of ww and phi are consistent
    if not w_dim == phi.shape[0]:
        print('Dimension of ww and phi are not consistent')
        exit

    return phi

# Cost function
def cost(w, b, split_D, num_data_for_agent):
    cost = 0
    grad_ww = np.zeros(len(w))
    grad_bb = np.zeros(len(b))
    for i in range(num_data_for_agent):
        p_m = split_D[i][2]
        sep_fn_m = -p_m*(w.T@phi_fn(split_D[i][:2], len(w)) + b)
        cost += np.log(1+np.exp(sep_fn_m))
        grad_ww += 1/(1+np.exp(sep_fn_m))*np.exp(sep_fn_m)*(-p_m)*phi_fn(split_D[i],len(w))
        grad_bb += 1/(1+np.exp(sep_fn_m))*np.exp(sep_fn_m)*(-p_m)
    
    der_cost_wrt = grad_ww
    der_cost_wrt = np.append(der_cost_wrt,grad_bb)
    return cost[0], der_cost_wrt

# Calculate error percentage
def percentage(dataset,p, w,b, MM, type, label):
    p_new = np.zeros(MM, dtype=np.int8)
    nWrog = 0

    for ii in range(MM):
        x = dataset[ii,0]
        y = dataset[ii,1]
        if get_eq(w,b,x,y,type) < 0:
            p_new[ii] = label[0]
        else: 
            p_new[ii] = label[1]

        if p_new[ii] != p[ii]: 
            nWrog += 1

    return (nWrog*100)/MM, p_new
