import rclpy
from time import sleep
import numpy as np
from matplotlib import pyplot as plt
from  matplotlib import colors as mcolors
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray as MsgFloat
import json
from std_msgs.msg import String
import random


alpha = 1e-2
# agent to execute Aggregative Tracking algorithm
class Agent(Node):
    def __init__(self):
        super().__init__(
            "agent", 
            allow_undeclared_parameters=True, 
            automatically_declare_parameters_from_overrides=True,
        )
        
        #take parameters
        self.agent_id = self.get_parameter("id").value
        self.get_logger().info(f"I am agent: {self.agent_id}")

        self.neighbors = self.get_parameter("neighbors").value
        self.z_i = np.array(self.get_parameter("zzero").value)
        self.s_i = np.array(self.get_parameter("szero").value)
        self.RR_i = np.array(self.get_parameter("RR").value)
        self.AA_i = np.array(self.get_parameter("AA").value)
        
        self.x_c = np.array(self.get_parameter("x_c").value)
        self.y_c = np.array(self.get_parameter("y_c").value)

        self.dist_ii = np.array(self.get_parameter("dist").value)
        self.maxIters = self.get_parameter("maxT").value

        self.NN = self.get_parameter("NN").value
        self.dd = self.get_parameter("dd").value

        _,_,self.v_i = cost(self.z_i, self.RR_i, self.s_i, self.x_c, self.y_c)

        # define data structure
        self.ZZ = np.zeros((self.maxIters, self.dd))
        self.SS = np.zeros((self.maxIters, self.dd))
        self.grad = np.zeros((self.maxIters, self.dd))
        self.cost_var = np.zeros((self.maxIters+1)) #cost variable

        self.get_logger().info(f"I am agent: {self.agent_id}")

        communication_time = self.get_parameter("communication_time").value
        self.DeltaT = communication_time / 10

        self.t = 0

        for j in self.neighbors:
            print(self.neighbors)
            self.create_subscription(
                MsgFloat, f"/topic_{j}", self.listener_callback, 10
            )

        self.publisher = self.create_publisher(
            MsgFloat, f"/topic_{self.agent_id}", 10
        ) 

        self.publisher_S = self.create_publisher( String, f"/topic_{self.NN+1}", 10)

        self.timer = self.create_timer(communication_time, self.timer_callback)

        self.received_data = {j: [] for j in self.neighbors}

    def listener_callback(self, msg):
        j = int(msg.data[0])
        msg_j = list(msg.data[1:])
        self.received_data[j].append(msg_j)
        return None

    def timer_callback(self):
        msg = MsgFloat()

        if self.t == 0:
            self.cost_var[self.t], der_cost_wrt_z, _ = cost(self.z_i, self.RR_i, self.s_i, self.x_c, self.y_c)

            der_phi = phi(self.z_i)[1]
            self.grad[self.t] = der_cost_wrt_z+ der_phi@self.v_i

            self.ZZ[self.t] = self.z_i 
            self.SS[self.t] = self.s_i

            # create data to pubblish message for neighbors
            msg.data = [float(self.agent_id), float(self.t)] + self.z_i.tolist() + self.s_i.tolist() + self.v_i.tolist()
            
            self.publisher.publish(msg)
            
            z_i_string = f"{np.array2string(self.z_i, precision=4, floatmode='fixed', separator=', ')}"
            self.get_logger().info(f"Iter: {self.t} x_{self.agent_id}: \n    Z:{z_i_string}  R:{self.RR_i}")

            self.t += 1
        else:
            # verify if received data from all neighbors
            all_received = False

            if all(len(self.received_data[j]) > 0 for j in self.neighbors):
                find_all = []
                for jj in self.neighbors:
                    if self.t-1 == self.received_data[jj][0][0]:
                        find_all.append(jj)
                if len(find_all)==len(self.neighbors):
                    all_received=True
                

            if all_received:
                
                # Aggregative Tracking Algorithm
                self.z_i, self.s_i, self.v_i, self.cost_var[self.t], self.grad[self.t]= agg_trk(
                    self.agent_id,
                    self.z_i,
                    self.neighbors,
                    self.received_data,
                    self.AA_i,
                    self.RR_i,
                    self.s_i,
                    self.v_i,
                    self.dist_ii,
                    self.x_c,
                    self.y_c,
                    self.NN,
                    )

                self.ZZ[self.t] = self.z_i 
                self.SS[self.t] = self.s_i

            # create data to pubblish message for neighbors
            msg.data = [float(self.agent_id), float(self.t)] + self.z_i.tolist() + self.s_i.tolist()  + self.v_i.tolist()
            self.publisher.publish(msg)
            
            if self.t%10:
                z_i_string = f"{np.array2string(self.z_i, precision=4, floatmode='fixed', separator=', ')}"
                self.get_logger().info(f"Iter: {self.t} x_{self.agent_id}: \n    Z:{z_i_string}  R:{self.RR_i}")
                self.get_logger().info(f"Receive:  {find_all}")

            self.t += 1

            # term condition
            if self.t >= self.maxIters:
                print("Max iters reached")
                sleep(self.agent_id)
                
                data_to_publish={
                    "agent":self.agent_id,
                    "zM": self.ZZ.tolist(),
                    "sM": self.SS.tolist(),
                    "r": self.RR_i.tolist(),
                    "costM": self.cost_var.tolist(),
                    "gradM": self.grad.tolist(),
                }

                msg = String()
                msg.data = json.dumps(data_to_publish)
                self.publisher_S.publish(msg)
                self.get_logger().info(f"Pubblished data to plot")

                
                self.destroy_node()


def main():
    rclpy.init()

    agent = Agent()
    sleep(1)
    rclpy.spin(agent)
    agent.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()


# cost function
def cost(z, r_i, sigma, x_c, y_c):
    corridor_length = 3
    corridor_width = 2
    corridor_centre = 3+corridor_length/2
    wallx = corridor_centre
    px=1/np.power((corridor_length+3)/2,6)
    s=15
    py = 1/np.power(s/2,6)
    expr = 0
    expr_der_0=0
    expr_der_1=0
    
    
    A=(px*np.power(z[0]-wallx,6)+py*np.power(z[1]-(y_c[0]-((corridor_width*(s/2))/2)),6)-1)
    B=(px*np.power(z[0]-wallx,6)+py*np.power(z[1]-(y_c[1]+((corridor_width*(s/2))/2)),6)-1)
    expr = 5/A + 5/B
    expr_der_0 = -1/expr *((5*(-6*px*np.power(z[0]-wallx,5)))/np.power(A,2) + (5*(-6*px*np.power(z[0]-wallx,5)))/np.power(B,2))
    expr_der_1 = -1/expr * ((5*(-6*py*np.power(z[1]-(y_c[0]-((corridor_width*(s/2))/2)),5)))/np.power(A,2) + (5*(-6*py*np.power(z[1]-(y_c[1]+((corridor_width*(s/2))/2)),5)))/np.power(B,2))
    
    weight = [0.6, 0.4, 0.5]
    cost = weight[0]*np.linalg.norm(z-r_i)**2 + weight[1]*np.linalg.norm(z-sigma)**2 - weight[2]*np.log(+expr)
    der_cost_wrt_z = 2*weight[0]*(z-r_i)+ 2*weight[1]*(z-sigma) +weight[2]*np.float64([-expr_der_0,-expr_der_1])
    der_cost_wrt_sigma = 2*weight[0]*(z-sigma)

    return cost, der_cost_wrt_z, der_cost_wrt_sigma 


#phi function definition
def phi(ZZ):
    grad_phi = np.eye(ZZ.shape[0])
    return ZZ, grad_phi

# aggregative tracking
def agg_trk(id, z_i, neighbors, received_data, AA_i, RR_i, s_i, v_i, dist_ii, x_c, y_c,NN):
    ss = np.zeros(len(s_i))
    vv = np.zeros(len(v_i))
    zz = np.zeros(len(z_i))

    ss += AA_i[id]*s_i
    vv += AA_i[id]*v_i
    for jj in neighbors:
        data_j = received_data[jj].pop(0)[1:]
        s_j = np.array([np.float64(data_j[2]), np.float64(data_j[3])])
        v_j = np.array([np.float64(data_j[4]), np.float64(data_j[5])])
        ss += AA_i[jj]*s_j
        vv += AA_i[jj]*v_j 

    cost_temp, der_cost_wrt_z, der_cost_wrt_sigma_old = cost(z_i, RR_i,  s_i, x_c, y_c) 
    der_phi = phi(z_i)[1]

    grad = der_cost_wrt_z+ der_phi@v_i
    zz = z_i - alpha*(grad)

    ss += zz - z_i

    _, _, der_cost_wrt_sigma_new = cost(zz, RR_i,  ss, x_c, y_c)

    vv += der_cost_wrt_sigma_new - der_cost_wrt_sigma_old
    
    return zz, ss, vv, cost_temp, grad



