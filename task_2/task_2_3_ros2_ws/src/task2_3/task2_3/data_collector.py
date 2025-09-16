import rclpy
from time import sleep
import numpy as np
from matplotlib import pyplot as plt
from  matplotlib import colors as mcolors
from rclpy.node import Node
from std_msgs.msg import String
import json
from std_msgs.msg import Float32MultiArray as MsgFloat

# agent to collect and plot result
class Data_Collector(Node):
    def __init__(self):
        super().__init__(
            "data_collector", 
            allow_undeclared_parameters=True, 
            automatically_declare_parameters_from_overrides=True,
        )

        #take parameter
        self.maxIters = self.get_parameter("maxT").value
        self.NN = self.get_parameter("NN").value
        self.dd = self.get_parameter("dd").value
        self.x_c_c = np.array(self.get_parameter("x_c").value)
        self.y_c_c = np.array(self.get_parameter("y_c").value)
        self.choice_graph = self.get_parameter("choice_graph").value

        self.get_logger().info(f"I am agent: Data Collector")

        self.nn = 0

        self.data={}

        self.subscription = self.create_subscription(String, f"/topic_{self.NN+1}", self.listener_callback, 10)
        

    def listener_callback(self, msg):

        data = json.loads(msg.data)
        agent_name = data["agent"]

        self.get_logger().info(f"Received data from {agent_name}")
        
        if agent_name not in self.data:
            self.data[agent_name]={
                "zM":np.zeros((self.maxIters, self.dd)),
                "sM":np.zeros((self.maxIters, self.dd)), 
                "r":np.zeros(self.dd), 
                "costM":np.zeros(self.maxIters),
                "gradM":np.zeros((self.maxIters, self.dd)),
            }

        self.data[agent_name]["zM"]=np.array(data["zM"],dtype=np.float64)
        self.data[agent_name]["sM"]=np.array(data["sM"], dtype=np.float64)
        self.data[agent_name]["r"]=data["r"]
        self.data[agent_name]["costM"]=np.array(data["costM"],dtype=np.float64)
        self.data[agent_name]["gradM"]=np.array(data["gradM"],dtype=np.float64)
    
        self.nn+=1
        if self.nn == self.NN:
            self.plot_data()
        return None
    # elaborate data receive to create correct structure for plot
    def elaborateToPlot(self):
        ZZ_p = np.zeros((self.maxIters, self.NN, self.dd), dtype=np.float64)

        SS_p = np.zeros((self.maxIters, self.NN, self.dd), dtype=np.float64)
        RR_p = np.zeros((self.NN, self.dd), dtype=np.float64)
        grad_p = np.zeros((self.maxIters,self.NN, self.dd), dtype=np.float64)
        norm_grad_p= np.zeros(self.maxIters, dtype=np.float64)
        cost_p = np.zeros(self.maxIters, dtype=np.float64)

        for agent, matrices in self.data.items():
            self.get_logger().info(f"agent {agent}, matrices[zM] : {ZZ_p.shape}   ")
            RR_p[agent] = matrices["r"]
            for i in range(self.maxIters):
                ZZ_p[i,agent] = matrices["zM"][i]
                SS_p[i,agent]= matrices["sM"][i]
                grad_p[i,agent] = matrices["gradM"][i]
                cost_p[i] += matrices["costM"][i]

        for i in range(self.maxIters):
            norm_grad_p[i] = np.linalg.norm(grad_p[i])
            
        return ZZ_p,SS_p,RR_p,cost_p,norm_grad_p

    def plot_data(self):
        self.get_logger().info(f"Want plot {self.NN}")
        
        ZZ,SS,RR,cost,norm_grad = self.elaborateToPlot()
        
        plot_cost(self.maxIters, cost, self.choice_graph)
        plot_gradient(self.maxIters, norm_grad, self.choice_graph)
        animation(ZZ, SS, self.NN, RR, self.maxIters, self.x_c_c, self.y_c_c)
 
        
        self.destroy_node() 


def main():
    rclpy.init()
    node = Data_Collector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()



# ANIMATION
blue_O4S = mcolors.to_rgb((0 / 255, 41 / 255, 69 / 255))
emph_O4S = mcolors.to_rgb((0 / 255, 93 / 255, 137 / 255))
red_O4S = mcolors.to_rgb((127 / 255, 0 / 255, 0 / 255))
gray_O4S = mcolors.to_rgb((112 / 255, 112 / 255, 112 / 255))
green_04S = mcolors.to_rgb((0 / 255, 128 / 255, 0 / 255))#008000 | rgb(0,128,0)

def animation(XX, SS, NN, RR, horizon, x_c, y_c):#, Adj):
    for tt in range(horizon):
        # plot trajectories
        plt.plot(
            XX[:horizon, :, 0],
            XX[:horizon, :, 1],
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

            #index_ii = ii * n_x + np.arange(n_x)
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

        x1 = np.array([x_c[0], x_c[1], x_c[0], x_c[1]])
        y1 = np.array([y_c[0], y_c[0], y_c[0], y_c[0]])
        y2 = np.array([y_c[1], y_c[1], y_c[1], y_c[1]])
        plt.plot (x1,y1,x1,y2,'k')

        axes_lim = (np.min(XX) - 1, np.max(XX) + 1)
        plt.xlim(axes_lim)
        plt.ylim(axes_lim)
        plt.axis("equal")
        plt.xlabel("first component")
        plt.ylabel("second component")
        #plt.title(f"Formation Control - Simulation time = {horizon[tt]:.2f} s")
        plt.show(block=False)
        plt.pause(0.001)
        plt.clf()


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
        
def plot_cost(MAXITERS, cost_var, choice_graph):
    fig, ax = plt.subplots()
    ax.semilogy(np.arange(MAXITERS - 1), cost_var[:MAXITERS-1])
    ax.set_title("Cost Function Evolution")
    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'Cost: $\ell$') 
    ax.grid()
    pathf = '../../report/figs/task2_3/cost_'+name_graph(choice_graph)+'.png'
    plt.savefig(pathf)
    plt.show()

def plot_gradient(MAXITERS, norm_grad, choice_graph):
    fig, ax = plt.subplots()
    ax.semilogy(np.arange(MAXITERS - 1), norm_grad[:MAXITERS-1])
    ax.set_title("Gradient Norm Evolution")
    ax.set_xlabel('Iteration')
    ax.set_ylabel(r'Gradient Norm: $||\nabla \ell||$')
    ax.grid()
    pathf = '../../report/figs/task2_3/grad_'+name_graph(choice_graph)+'.png'
    plt.savefig(pathf)
    plt.show()




