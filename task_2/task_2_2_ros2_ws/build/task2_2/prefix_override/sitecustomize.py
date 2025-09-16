import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/lisa/Desktop/[DAS2024]Group11/task_2/task_2_2_ros2_ws/install/task2_2'
