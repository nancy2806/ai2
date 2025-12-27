from Agent import Agent, AgentGreedy
from WarehouseEnv import WarehouseEnv, manhattan_distance
import random
import math
import time
from func_timeout import func_timeout, FunctionTimedOut


# TODO: section a : 3
def smart_heuristic(env: WarehouseEnv, robot_id: int):
    robot = env.get_robot(robot_id)
    closest_charger = min([manhattan_distance(robot.position, charger.position) for charger in env.charge_stations])
    distances = [manhattan_distance(robot.position, p.position) for p in env.packages if p.on_board]
    if distances:
        closest_package = min(distances)
    else:
        closest_package = None 
    h_credit = robot.credit * 10
    res = 0
    if env.robot_is_occupied(robot_id):
        dist_to_des = manhattan_distance(robot.position, robot.package.destination)
        reward = 2 * manhattan_distance(robot.package.position, robot.package.destination)
        if robot.battery >= dist_to_des:
           res = h_credit - dist_to_des + reward
        else:
           res = h_credit - closest_charger
    else:
        if robot.battery < closest_package:
            res = h_credit - closest_charger
        else:
            res = h_credit - closest_package
        
    return res


class AgentGreedyImproved(AgentGreedy):
    def heuristic(self, env: WarehouseEnv, robot_id: int):
        return smart_heuristic(env, robot_id)


class AgentMinimax(Agent):
    # TODO: section b : 4
    
    def __init__(self):
        self.robot_id = None

    def minimax_heuristic(self, env: WarehouseEnv, robot_id: int):
        if env.done():
            credits = env.get_balances()
            #won
            if credits[robot_id] > credits[not robot_id]:
                return math.inf
            #lost
            if credits[robot_id] < credits[not robot_id]:
                return -math.inf
            #teko
            return 0
        return smart_heuristic(env, robot_id)

    def RB_minimax(self, env: WarehouseEnv, agent_id, depth: int):
        if env.done() or depth == 0:
            return self.minimax_heuristic(env, self.robot_id), None

        operators, states = self.successors(env, agent_id)
        if self.robot_id == agent_id:  
            #max_node
            curr_max = -math.inf
            best_operator = None
            for op, child_state in zip(operators, states):
                other_agent_id = (agent_id+1)%2
                minimax_result = self.RB_minimax(child_state,other_agent_id, depth - 1)
                if curr_max < minimax_result[0]:
                    best_operator = op
                    curr_max = minimax_result[0]
            return curr_max, best_operator
        else:
            #min_node
            curr_min = math.inf
            best_operator = None
            for op, child_state in zip(operators, states):
                other_agent_id = (agent_id+1)%2
                minimax_result = self.RB_minimax(child_state,other_agent_id, depth - 1)
                if curr_min > minimax_result[0]:
                    best_operator = op
                    curr_min = minimax_result[0]
            return curr_min, best_operator
    
    def run_step(self, env: WarehouseEnv, agent_id, time_limit):
        self.robot_id = agent_id
        best_operator = None
        depth = 1
        start_time = time.time()
        while depth <= 5:
            remaining_time = time_limit - (time.time() - start_time)
            if remaining_time <= 0:
                break
            try:
                result = func_timeout(remaining_time, self.RB_minimax, (env, agent_id, depth))
                best_operator = result[1]
                depth += 2
            except FunctionTimedOut:
                break
        if best_operator is None:
            return AgentGreedyImproved.run_step(self, env, agent_id, time_limit)
        return best_operator


class AgentAlphaBeta(Agent):
    # TODO: section c : 1
    def __init__(self):
        self.robot_id = None

    def alphabeta_heuristic(self, env: WarehouseEnv, robot_id: int):
        if env.done():
            credits = env.get_balances()
            #won
            if credits[robot_id] > credits[not robot_id]:
                return math.inf
            #lost
            if credits[robot_id] < credits[not robot_id]:
                return -math.inf
            #teko
            return 0
        return smart_heuristic(env, robot_id)

    def RB_alphabeta(self, env: WarehouseEnv, agent_id, depth: int , alpha :int , beta: int ):
        if env.done() or depth == 0:
            return self.alphabeta_heuristic(env, self.robot_id), None

        operators, states = self.successors(env, agent_id)
        if self.robot_id == agent_id:  
            #max_node
            curr_max = -math.inf
            best_operator = None
            for op, child_state in zip(operators, states):
                other_agent_id = (agent_id+1)%2
                minimax_result = self.RB_alphabeta(child_state,other_agent_id, depth - 1 , alpha , beta)
                if curr_max < minimax_result[0]:
                    best_operator = op
                    curr_max = minimax_result[0]
                alpha = max(alpha,curr_max)
                if curr_max >= beta:
                    return math.inf, None
            return curr_max, best_operator
        else:
            #min_node
            curr_min = math.inf
            best_operator = None
            for op, child_state in zip(operators, states):
                other_agent_id = (agent_id+1)%2
                minimax_result = self.RB_alphabeta(child_state,other_agent_id, depth - 1 , alpha ,beta)
                if curr_min > minimax_result[0]:
                    best_operator = op
                    curr_min = minimax_result[0]
                beta = min(beta,curr_min)
                if curr_min <= alpha:
                    return -math.inf, None
            return curr_min, best_operator
    
    def run_step(self, env: WarehouseEnv, agent_id, time_limit):
        self.robot_id = agent_id
        best_operator = None
        depth = 1
        start_time = time.time() 
        while depth <= 5:
            remaining_time = time_limit - (time.time() - start_time)
            if remaining_time <= 0:
                break
            try:
                result = func_timeout(remaining_time, self.RB_alphabeta, (env, agent_id, depth , -math.inf,math.inf))
                best_operator = result[1]
                depth += 2
            except FunctionTimedOut:
                break
        if best_operator is None:
            return AgentGreedyImproved.run_step(self, env, agent_id, time_limit)
        return best_operator


class AgentExpectimax(Agent):
    # TODO: section d : 3
    
   def __init__(self):
        self.robot_id = None

   def RB_expectimax_heuristic(self, env: WarehouseEnv, robot_id: int):
        if env.done():
            credits = env.get_balances()
            #won
            if credits[robot_id] > credits[not robot_id]:
                return math.inf
            #lost
            if credits[robot_id] < credits[not robot_id]:
                return -math.inf
            #teko
            return 0
        return smart_heuristic(env, robot_id)

   def RB_expectimax(self, env: WarehouseEnv, agent_id, depth: int):
        if env.done() or depth == 0:
            return self.RB_expectimax_heuristic(env, self.robot_id), None

        operators, states = self.successors(env, agent_id)
        if self.robot_id == agent_id:  
            #max_node
            curr_max = -math.inf
            best_operator = None
            for op, child_state in zip(operators, states):
                other_agent_id = (agent_id+1)%2
                minimax_result = self.RB_expectimax(child_state,other_agent_id, depth - 1)
                if curr_max < minimax_result[0]:
                    best_operator = op
                    curr_max = minimax_result[0]
            return curr_max, best_operator
        else:
            #chance_node
            total_value = 0
            total_weight = 0
        
            for op, child_state in zip(operators, states):
        
                if op == 'move west' or op == 'pick_up':
                    weight = 3
                else:
                    weight = 1
            
                other_agent_id = (agent_id + 1) % 2
                res = self.RB_expectimax(child_state, other_agent_id, depth - 1)
            
                total_value += weight * res[0]
                total_weight += weight
            
            expected_value = total_value / total_weight
            return expected_value, None
    
   def run_step(self, env: WarehouseEnv, agent_id, time_limit):
        self.robot_id = agent_id
        best_operator = None
        depth = 1
        start_time = time.time() 
        while depth <= 5:
            remaining_time = time_limit - (time.time() - start_time)
            if remaining_time <= 0:
                break
            try:
                result = func_timeout(remaining_time, self.RB_expectimax, (env, agent_id, depth))
                best_operator = result[1]
                depth += 2
            except FunctionTimedOut:
                break
        if best_operator is None:
            return AgentGreedyImproved.run_step(self, env, agent_id, time_limit)
        return best_operator

    


# here you can check specific paths to get to know the environment
class AgentHardCoded(Agent):
    def __init__(self):
        self.step = 0
        # specifiy the path you want to check - if a move is illegal - the agent will choose a random move
        self.trajectory = ["move north", "move east", "move north", "move north", "pick_up", "move east", "move east",
                           "move south", "move south", "move south", "move south", "drop_off"]

    def run_step(self, env: WarehouseEnv, robot_id, time_limit):
        if self.step == len(self.trajectory):
            return self.run_random_step(env, robot_id, time_limit)
        else:
            op = self.trajectory[self.step]
            if op not in env.get_legal_operators(robot_id):
                op = self.run_random_step(env, robot_id, time_limit)
            self.step += 1
            return op

    def run_random_step(self, env: WarehouseEnv, robot_id, time_limit):
        operators, _ = self.successors(env, robot_id)

        return random.choice(operators)
    



    