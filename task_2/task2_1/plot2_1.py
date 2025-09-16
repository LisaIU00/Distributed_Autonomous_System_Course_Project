import numpy as np
import networkx as nx
from matplotlib import pyplot as plt
import matplotlib.colors as mcolors

# ANIMATION
blue_O4S = mcolors.to_rgb((0 / 255, 41 / 255, 69 / 255))
emph_O4S = mcolors.to_rgb((0 / 255, 93 / 255, 137 / 255))
red_O4S = mcolors.to_rgb((127 / 255, 0 / 255, 0 / 255))
gray_O4S = mcolors.to_rgb((112 / 255, 112 / 255, 112 / 255))
green_04S = mcolors.to_rgb((0 / 255, 128 / 255, 0 / 255))#008000 | rgb(0,128,0)

def animation(XX, SS, NN, RR, horizon, Adj):
    for tt in range(horizon):
        # plot trajectories
        plt.plot(
            XX[:horizon-1, :, 0],
            XX[:horizon-1, :, 1],
            color=gray_O4S,
            linestyle="dashed",
            alpha=0.5,
        )

        # plot formation
        xx_tt = XX[tt]
        ss_tt = SS[tt]
        print(f"{tt}: {xx_tt}")
        for ii in range(NN):
            # Plot targets
            plt.plot(
                RR[ii][0],
                RR[ii][1],
                marker="x",
                markersize=10,
                fillstyle="full",
                color=blue_O4S,
            )
            p_prev = xx_tt[ii]
            print(f"{tt}, {ii}, {p_prev}")

            plt.plot(
                p_prev[0],
                p_prev[1],
                marker="^",
                markersize=15,
                fillstyle="full",
                color=red_O4S,
            )

            s_prev = ss_tt[ii]
            print(f"{tt}, {ii}, {s_prev}")

            plt.plot(
                s_prev[0],
                s_prev[1],
                marker="o",
                markersize=10,
                fillstyle="full",
                color=green_04S,
            )

            for jj in range(NN):
                if Adj[ii, jj] & (jj > ii):
                    p_curr = xx_tt[jj]
                    plt.plot(
                        [p_prev[0], p_curr[0]],
                        [p_prev[1], p_curr[1]],
                        linewidth=1,
                        color=emph_O4S,
                        linestyle="solid",
                    )
             
        axes_lim = (np.min(XX) - 1, np.max(XX) + 1)
        plt.xlim(axes_lim)
        plt.ylim(axes_lim)
        plt.axis("equal")
        plt.xlabel("first component")
        plt.ylabel("second component")
        plt.show(block=False)
        plt.pause(0.01)
        plt.clf()


def plot_cost(MAXITERS, cost_var, choice_graph):
    fig, ax = plt.subplots()
    ax.semilogy(np.arange(MAXITERS - 1), cost_var[:MAXITERS-1])
    ax.set_title("Cost Function Evolution")
    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'Cost: $\ell$') 
    ax.grid()
    pathf = './report/figs/task2_1/cost_'+name_graph(choice_graph)+'.png'
    plt.savefig(pathf)
    plt.show()

def plot_gradient(MAXITERS, norm_grad, choice_graph):
    fig, ax = plt.subplots()
    ax.semilogy(np.arange(MAXITERS - 1), norm_grad[:MAXITERS-1])
    ax.set_title("Gradient Norm Evolution")
    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'Gradient Norm: $||\nabla \ell||$')
    ax.grid()
    pathf = './report/figs/task2_1/grad_'+name_graph(choice_graph)+'.png'
    plt.savefig(pathf)
    plt.show()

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

def plot_debug(kk,NN,ZZ,RR, title):
    # Debug plot
    fig, ax = plt.subplots()
    ax.set_title(title)
    for ii in range(NN):
        ax.plot(ZZ[kk, ii, 0], ZZ[kk, ii, 1], "m^")   
        ax.plot(RR[ii, 0], RR[ii, 1], "bx") 
    ax.grid()
    plt.show()

def plot_graph(G, choice_graph):
    nx.draw_circular(G, with_labels=True)
    pathf = './report/figs/task2_1/'+name_graph(choice_graph)+'.png'
    plt.savefig(pathf)
    plt.show(block = False)