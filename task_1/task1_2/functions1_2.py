import numpy as np
from matplotlib import pyplot as plt
from math import pi

# Dataset generation
def get_dataset(MM,dd_xy):
    dataset = np.zeros((MM, dd_xy), dtype=np.float16)

    for ii in range(MM):
        for d in range(dd_xy):
            dataset[ii,d] = np.random.uniform(-4,4)
    return dataset
            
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
    w = np.array([-2, 0.5, 4, 1])
    b=-11
    return w,[b]

def line_parameters():
    w = np.array([-1.6, 2.1])
    b=1
    return w,[b]

def curve_parameters():
    w = np.array([-1, 8.0, -13, -12, 20, -3.0])
    b=1
    return w,[b]

def get_eq(w,b,x,y, type):
    if type==2:
        return w[0]*x+w[1]*y + b
    elif type==1:
        return w[0]*x+w[1]*y+w[2]*x**2+w[3]*y**2 + b
    elif type==3:
        return w[0]*x+w[1]*y+w[2]*x**2+w[3]*y**2+w[4]*x**3+w[5]*y**3 + b

# Data labeling
def p_definition(dataset, MM, label, w,b, type):
    p = np.zeros(MM, dtype=np.int8)
    

    for ii in range(MM):
        x = dataset[ii,0]
        y = dataset[ii,1]
        if get_eq(w,b,x,y,type) < 0:
            p[ii] = label[0]
        else: 
            p[ii] = label[1]
    return p

def phi_fn(xx, w_dim):
    # phi definition
    phi = np.array([xx[0], xx[1], xx[0]**2, xx[1]**2, xx[0]**3, xx[1]**3], dtype=np.float16)
    phi = phi[:w_dim]
    # Check if dimensions of ww and phi are consistent
    if not w_dim == phi.shape[0]:
        print('Dimension of ww and phi are not consistent')
        exit

    return phi

# cost definition
def cost(phi_m, p_m, w, b):
    sep_fn_m = -p_m*(w.T@phi_m + b)
    cost = np.log(1+np.exp(sep_fn_m))
    
    der_cost_wrt = 1/(1+np.exp(sep_fn_m))*np.exp(sep_fn_m)*(-p_m)*phi_m
    der_cost_wrt = np.append(der_cost_wrt, 1/(1+np.exp(sep_fn_m))*np.exp(sep_fn_m)*(-p_m))

    return cost[0], der_cost_wrt



