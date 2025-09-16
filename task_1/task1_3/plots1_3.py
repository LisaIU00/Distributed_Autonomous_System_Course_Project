from matplotlib import pyplot as plt
import numpy as np
import networkx as nx
from numpy import arange, meshgrid, sqrt
from matplotlib.lines import Line2D
import functions1_3 as f12

def plot_graph(G, choice_graph, type):
    nx.draw_circular(G, with_labels=True)
    pathf = './report/figs/task1_3/'+name_curve(type)+'/'+name_graph(choice_graph)+'.png'
    plt.savefig(pathf)
    plt.show(block = False)

def name_curve(type_c):
    if  type_c == 1:
        return "ellipse"
    elif  type_c == 2:
        return "line"
    elif  type_c == 3:
        return "curve"
    else:
        return "ellipse"
    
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

def plot_consensus_error(ZZ_gt, zz_mean, MAXITERS, NN, choice_graph, type_c):
    cons_err = np.zeros((MAXITERS,NN))

    for kk in range(MAXITERS):
        for ii in range(NN):
            cons_err[kk,ii] = np.linalg.norm(ZZ_gt[kk,ii,:]-zz_mean[kk,:])

    fig, ax = plt.subplots()
    for ii in range(NN):
        ax.semilogy(np.arange(MAXITERS-1), cons_err[:-1,ii])

    ax.grid()
    ax.legend(['Agent 1', 'Agent 2', 'Agent i']) 
    ax.set_title('Consensus Error Evolution')
    ax.set_xlabel('Iteration: k')
    ax.set_ylabel(r'Consensus Error: $||\delta||$')
    pathf = './report/figs/task1_3/'+name_curve(type_c)+'/consensus_error_'+name_graph(choice_graph)+'.png'
    plt.savefig(pathf)
    
    plt.show()

def plot_classification(w_opt,b_opt, MM, label, dataset, p, title, type, double_plot, choice_graph, w=[], b=[]):
    #Draw curve and dataset point
    fig, ax = plt.subplots()
    ax.set_title(title)
    delta = 0.025
    x, y = meshgrid(
        arange(-4, 4, delta),
        arange(-4, 4, delta)
    )
    ax.contour(
        x, y,
        f12.get_eq(w_opt,b_opt,x,y,type),levels=[0], colors='g'
    )
    handles, labels = ax.get_legend_handles_labels()
    opt_curve = Line2D([0], [0], color='g', lw=2, label='Optimal '+name_curve(type))
    handles.append(opt_curve)
    labels.append('Optimal '+name_curve(type))
    if double_plot:
        ax.contour(
            x, y,
            f12.get_eq(w,b,x,y,type),
            levels=[0], colors='k'
        )
        res_curve = Line2D([0], [0], color='k', lw=2, label='Result '+name_curve(type))
        handles.append(res_curve)
        labels.append('Result '+name_curve(type))
        
    for i in range(MM):
        if p[i] == label[0]:
            ax.plot(dataset[i, 0], dataset[i, 1], "m*")
        else:
            ax.plot(dataset[i, 0], dataset[i, 1], "b.")        
    ax.grid()
    
    ax.legend(handles=handles, labels=labels,loc="upper left")

    pathf = './report/figs/task1_3/'+name_curve(type)+'/classification_'+name_graph(choice_graph)+'.png'
    plt.savefig(pathf)
    plt.show()

def plot_cost(MAXITERS, cost_iter, choice_graph, type_c):
    fig, ax = plt.subplots()
    ax.semilogy(np.arange(MAXITERS - 1), cost_iter[:MAXITERS-1])
    ax.set_title("Cost Function Evolution")
    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'Cost: $\ell$') 
    ax.grid()
    pathf = './report/figs/task1_3/'+name_curve(type_c)+'/cost_'+name_graph(choice_graph)+'.png'
    plt.savefig(pathf)
    plt.show()

def plot_gradient(MAXITERS, norm_cost_grad_gt, choice_graph, type_c):
    fig, ax = plt.subplots()
    ax.semilogy(np.arange(MAXITERS - 1), norm_cost_grad_gt[:MAXITERS-1])
    ax.set_title("Gradient Norm Evolution")
    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'Gradient Norm: $||\nabla \ell||$')
    ax.grid()    
    pathf = './report/figs/task1_3/'+name_curve(type_c)+'/grad_'+name_graph(choice_graph)+'.png'
    plt.savefig(pathf)
    plt.show()

