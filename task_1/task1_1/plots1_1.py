from matplotlib import pyplot as plt
import numpy as np
import networkx as nx


def plot_graph(G, choice_graph):
    nx.draw_circular(G, with_labels=True)
    pathf = './report/figs/task1_1/'+name_graph(choice_graph)+'.png'
    plt.savefig(pathf)
    plt.show(block = False)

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

def plot_cost(MAXITERS, cost_gt, choice_graph):
    fig, ax = plt.subplots()
    ax.plot(np.arange(MAXITERS - 1), cost_gt[:MAXITERS-1])
    ax.set_title("Cost Function Evolution")
    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'Cost: $\ell$') 
    ax.grid()
    pathf = './report/figs/task1_1/cost_'+name_graph(choice_graph)+'.png'
    plt.savefig(pathf)
    plt.show()

def plot_gradient(MAXITERS, norm_cost_grad_gt, choice_graph):
    fig, ax = plt.subplots()
    ax.semilogy(np.arange(MAXITERS - 1), norm_cost_grad_gt[:MAXITERS-1])
    ax.set_title("Gradient Norm Evolution")
    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'Gradient Norm: $||\nabla \ell||$')
    ax.grid()
    pathf = './report/figs/task1_1/grad_'+name_graph(choice_graph)+'.png'
    plt.savefig(pathf)
    plt.show()
