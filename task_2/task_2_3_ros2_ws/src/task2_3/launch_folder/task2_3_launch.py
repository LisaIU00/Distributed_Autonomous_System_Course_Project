from launch import LaunchDescription
from launch_ros.actions import Node
import networkx as nx
from matplotlib import pyplot as plt
import matplotlib.colors as mcol
import numpy as np

print("\n#-----------------------------------------------------------")
print("#TASK 2.3 : Moving inside a corridor")
print("#-----------------------------------------------------------\n")

'''
Design and implement a new cost function that also includes a term that allows the
team to enter in a corridor without colliding with the walls.
'''

def generate_launch_description():

    ###### Constant value #######
    MAXITERS = 1000
    COMM_TIME = 3e-1
    NN = 4
    dd = 2
    I_NN = np.eye(NN)

    # Initialization corridor 
    x_c = [3,6]
    y_c = [2,4]
    
    # Generate a connected graph of the preferred type and compute set of weight (AA)
    Adj, distances, choice_graph = generate_graph(NN)
    AA = metropolis_hastings_weights(NN,Adj)

    # Define data structure
    z_init = np.zeros((NN, dd))
    s_init = np.zeros((NN, dd))

    RR = np.zeros((NN, dd))

    # Initialization    
    for ii in range(NN):
        z_init[ii] = np.array([np.random.uniform(-3, 1), np.random.uniform(0, 6)])
        RR[ii] = np.array([np.random.uniform(8,11), np.random.uniform(0,6)])
        s_init[ii] = phi(z_init[ii])[0]

    node_list=[]

    # Create nodes launch
    for i in range(NN):
        N_ii = np.nonzero(Adj[i])[0].tolist()
        z_init_i = z_init[i].tolist()
        s_init_i = s_init[i].tolist()
        RR_i = RR[i].tolist()
        AA_i = AA[i].tolist()
        distances_ii = distances[i].tolist()
        

        node_list.append(
            Node(
                package="task2_3",
                namespace=f"agent_{i}",
                executable="generic_agent",
                parameters=[
                    {
                        "id": i,
                        "communication_time": COMM_TIME,
                        "neighbors": N_ii,
                        "zzero": z_init_i,
                        "szero": s_init_i,
                        "RR": RR_i,
                        "AA": AA_i,
                        "dist": distances_ii,
                        "maxT": MAXITERS,
                        "NN": NN,
                        "dd": dd,
                        "x_c": x_c,
                        "y_c": y_c,
                    }
                ],
                output="screen",
                prefix=f'xterm -title "agent_{i}" -hold -e',
            )
        )
    
    node_list.append(
            Node(
                package="task2_3",
                namespace="data_collector",
                executable="data_collector",
                parameters=[
                    {
                        "maxT": MAXITERS,
                        "NN": NN,
                        "dd": dd,
                        "x_c": x_c,
                        "y_c": y_c,
                        "choice_graph": choice_graph,
                    }
                ],
                output="screen",
                prefix='xterm -title "data_collector" -hold -e',
            )
        )

    return LaunchDescription(node_list)

#phi function definition
def phi(ZZ):
    grad_phi = np.eye(ZZ.shape[0])
    return ZZ, grad_phi


#  cost function
def cost(z, r_i, sigma):
    weight = [0.4, 0.6]
    cost = weight[0]*np.linalg.norm(z-r_i)**2 + weight[1]*np.linalg.norm(z - sigma)**2
    der_cost_wrt_z = 2*weight[0]*(z-r_i)
    der_cost_wrt_sigma = 2*weight[1]*(z-sigma)
    return cost, der_cost_wrt_z, der_cost_wrt_sigma 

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
        G , choice_graph= choose_graph(NN)
        
        distances = nx.adjacency_matrix(G).toarray() 
        distances = np.logical_or(distances, distances.T) #to force simmetry of the matrix
        distances = np.multiply(distances, np.logical_not(I_NN)).astype(int)  

        test = np.linalg.matrix_power(I_NN + distances, NN) 
        if np.all(test) > 0:
            break #connected
        else:
            continue
    Adj = distances >0
    plot_graph(G,choice_graph)
    return Adj, distances, choice_graph


def plot_graph(G,choice_graph):
    nx.draw_circular(G, with_labels=True)
    pathf = '../../report/figs/task2_3/'+name_graph(choice_graph)+'.png'
    plt.savefig(pathf)
    plt.show(block = True)

def name_graph(choice_graph):
    if choice_graph == 1:
        return "path"
    elif choice_graph == 2:
        return "star"
    elif choice_graph == 3:
        return "binomial"
    elif choice_graph == 4:
        return "cycle"
    else:
        return "binomial"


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
