from matplotlib import pyplot as plt
import numpy as np
import networkx as nx
from numpy import arange, meshgrid, sqrt
from matplotlib.lines import Line2D
import functions1_2 as f12

def plot_classification(w_opt,b_opt, MM, label, dataset, p, title, type, double_plot, w=[], b=[]):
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

    pathf = './report/figs/task1_2/'+name_curve(type)+'.png'
    plt.savefig(pathf)
    plt.show()

def name_curve(type_c):
    if  type_c == 1:
        return "ellipse"
    elif  type_c == 2:
        return "line"
    elif  type_c == 3:
        return "curve"
    else:
        return "ellipse"

def plot_cost(MAXITERS, cost_iter, type_c):
    fig, ax = plt.subplots()
    ax.semilogy(np.arange(MAXITERS - 1), cost_iter[:-1])
    ax.set_title("Cost Function Evolution")
    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'Cost: $\ell$') 
    ax.grid()
    pathf = './report/figs/task1_2/cost_'+name_curve(type_c)+'.png'
    plt.savefig(pathf)
    plt.show()

def plot_gradient(MAXITERS, norm_cost_grad_gt, type_c):
    fig, ax = plt.subplots()
    ax.semilogy(np.arange(MAXITERS - 1), norm_cost_grad_gt[:-1])
    ax.set_title("Gradient Norm Evolution")
    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'Gradient Norm: $||\nabla \ell||$')
    ax.grid()
    pathf = './report/figs/task1_2/grad_'+name_curve(type_c)+'.png'
    plt.savefig(pathf)
    plt.show()

