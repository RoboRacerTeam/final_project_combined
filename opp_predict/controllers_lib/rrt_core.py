"""RRT* local planner core, extracted from motion_planning/scripts/rrt_node.py."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import binary_dilation

from .pure_pursuit_core import PurePursuitCore


class TreeNode:
    def __init__(self, x=0.0, y=0.0, theta=0.0, parent=None, edge=None):
        self.x = x
        self.y = y
        self.parent = parent
        self.cost = 0.0 # only used in RRT*
        self.is_root = parent is None
        self.theta = theta      # Heading (rad)
        self.edge = edge if edge is not None else []


class RRTCore:
    def __init__(self, track_csv: str, L: float = 1.8, Kp: float = 0.85, max_V: float = 1.65,
                 n_substeps: int = 10, steer_step: float = 0.515, goal_tolerance: float = 0.5,
                 wheelbase: float = 0.33, max_steer: float = 0.4189, max_iter: int = 175,
                 goal_bias: float = 0.1, track_lookahead: float = 0.6, nearby_radius: float = 1.0,
                 grid_length: float = 4.0, grid_width: float = 2.0, grid_res: float = 0.05,
                 inflation: float = 0.195, seed: int | None = None,
                 lookahead_per_speed: float = 0.85, max_lookahead: float = 2.0):
        """Same parameters as the node. Goal selection reuses PurePursuitCore (that is what
        the node inherits from `pure_pursuit`).

        Lookahead: the path is followed at clip(lookahead_per_speed * v, track_lookahead,
        max_lookahead) ahead (0.85 s -> 2 m from 2.35 m/s on) instead of the node's fixed 0.5-0.8 m:
        a new random tree every period made the car weave. The grid is made long enough to hold
        that lookahead, and the goal on the waypoints is at least 0.3 m beyond it.
        lookahead_per_speed=0: the node's original behavior (training of pilot_v2 / main_v1 used that)."""
        self.lookahead_per_speed, self.max_lookahead = lookahead_per_speed, max_lookahead
        if lookahead_per_speed > 0:
            grid_length = max(grid_length, 2 * (max_lookahead + 0.4))
        self._la = track_lookahead
        self.pp = PurePursuitCore(track_csv, L=L)
        self.track = self.pp.track
        self.rng = np.random.default_rng(seed)  # use instead of np.random for reproducibility
        self.grid_initialized = False  # Set to True after the first scan
        self.local_frame = None
        self.setup_complete = False
        self._setup_scan_logged = False
        self._setup_odom_logged = False
        self.max_sample_tries = 1000 # Tries to sample a free cell in the grid
        self.grid_length = grid_length
        self.grid_width = grid_width
        self.grid_res = grid_res
        self.n_substeps = n_substeps
        self.steer_step = steer_step
        self.goal_tolerance = goal_tolerance
                # The local planner samples and drives only in front of the car.
        # Keep the grid x-origin at the car and allocate only x >= 0.
        self.n_length_cells = int((self.grid_length / 2) / self.grid_res)
        self.n_width_cells = int(self.grid_width/self.grid_res)
        self.cell_distance  = np.zeros((self.n_length_cells, self.n_width_cells), dtype=np.float64)
        self.cell_direction = np.zeros((self.n_length_cells, self.n_width_cells), dtype=np.int32)
        self.occupancy_grid = np.zeros((self.n_length_cells, self.n_width_cells), dtype=np.int8)
        self.inflation = inflation
        inflation_cell = int(self.inflation / self.grid_res)
        # Circular footprint for obstacle inflation in binary_dilation
        yy, xx = np.ogrid[-inflation_cell:inflation_cell + 1, -inflation_cell:inflation_cell + 1]
        self.inflate_footprint = (xx ** 2 + yy ** 2) <= inflation_cell ** 2
        self.Kp, self.Kd, self.max_V, self.L = Kp, 0.0, max_V, L
        self.prev_curvature = 0.
        self.wheelbase, self.max_steer, self.max_iter = wheelbase, max_steer, max_iter
        self.goal_bias, self.track_lookahead, self.nearby_radius = goal_bias, track_lookahead, nearby_radius

    def init_occupancy_grid(self, angle_min: float, angle_increment: float, n_ranges: int):
        """Node version takes scan_msg; here take its three fields instead."""
        for i in range(self.n_length_cells):
            for j in range(self.n_width_cells):
                x = (i + 0.5) * self.grid_res
                y = (j + 0.5) * self.grid_res - self.grid_width / 2
                self.cell_distance[i, j] = np.sqrt(x**2 + y**2)
                angle = np.arctan2(y, x)
                idx = int(round((angle - angle_min) / angle_increment))
                self.cell_direction[i, j] = idx if 0 <= idx < n_ranges else -1
        self.grid_initialized = True

    def update_occupancy_grid(self, ranges: np.ndarray, range_min: float = 0.0):
        ranges = np.asarray(ranges, dtype=np.float64)
        for i in range(self.n_length_cells):
            for j in range(self.n_width_cells):
                k = self.cell_direction[i, j]
                if k == -1:
                    self.occupancy_grid[i, j] = 0
                else:
                    r = ranges[k]
                    if not (r is None or math.isnan(r) or r < (range_min + 10 ** -8)):
                        self.occupancy_grid[i, j] = 0 if r >= self.cell_distance[i, j] else 1
                    else:
                        self.occupancy_grid[i, j] = 0
        self.occupancy_grid = binary_dilation(self.occupancy_grid.astype(bool),
                                              structure=self.inflate_footprint).astype(np.int8)

    def get_radius(self, n):
        if n <= 1:
            return self.nearby_radius
        gamma = 1.5 # we can tune this param
        eta = self.steer_step * 2.0
        r = gamma * math.sqrt(math.log(n) / n)
        # Do not let the neighborhood collapse below a useful connection
        # scale. The steer range is a practical upper bound, not a lower one.
        return max(self.grid_res, min(r, eta))

    def reaches(self, steered, target, tol=0.1):
        """True if a steered edge actually ends at the target node."""
        return math.hypot(steered.x - target.x, steered.y - target.y) < tol

    def sample(self):
        """
        This method should randomly sample the free space, and returns a viable point
        Args:
        Returns:
            (x, y) (float float): a tuple representing the sampled point
        """
        for _ in range(self.max_sample_tries):
            x = self.rng.uniform(0.0, self.grid_length / 2)                  # Only ahead of the car
            y = self.rng.uniform(-self.grid_width / 2, self.grid_width / 2)
            if self.is_free(x, y):
                return (x, y)
        return None

    def nearest(self, tree, sampled_point):
        """
        This method should return the nearest node on the tree to the sampled point

        Args:
            tree ([]): the current RRT tree
            sampled_point (tuple of (float, float)): point sampled in free space
        Returns:
            nearest_node (int): index of neareset node on the tree
        """
        nearest_node = 0
        min_dist_sq = float('inf')
        for i, node in enumerate(tree):
            dist_sq = (node.x - sampled_point[0]) ** 2 + (node.y - sampled_point[1]) ** 2
            if dist_sq < min_dist_sq:
                min_dist_sq = dist_sq
                nearest_node = i
        return nearest_node


    def steer(self, nearest_node, sampled_point):
        """
        Forward-simulate the car from nearest_node toward sampled_point f
        """
        sx, sy = sampled_point
        x, y, theta = nearest_node.x, nearest_node.y, nearest_node.theta
        ds = self.steer_step / self.n_substeps
        prev_curvature = 0.0

        points = []
        for _ in range(self.n_substeps):
            dx, dy = sx - x, sy - y
            distance = math.hypot(dx, dy)
            if distance < 1e-6:
                break
            step = min(ds, distance)

            lx = math.cos(theta) * dx + math.sin(theta) * dy   # Forward
            ly = -math.sin(theta) * dx + math.cos(theta) * dy  # Left
            local_distance_sq = lx ** 2 + ly ** 2
            if local_distance_sq < 1e-12:
                break
            curvature = 2.0 * ly / local_distance_sq

            # Control law in slide
            delta = self.Kp * math.atan(self.wheelbase * curvature) + self.Kd * (curvature - prev_curvature)
            prev_curvature = curvature
            delta = max(-self.max_steer, min(delta, self.max_steer))

            # Kinematic bicycle model
            theta += step / self.wheelbase * math.tan(delta)
            x += step * math.cos(theta)
            y += step * math.sin(theta)
            points.append((x, y))

        new_node = TreeNode()
        new_node.x, new_node.y, new_node.theta = x, y, theta
        new_node.edge = points
        new_node.parent = nearest_node
        return new_node

    def is_free(self, x, y):
        """ Return True if point (x, y) in meters (car frame) lies on a free cell of the occupancy grid
        """
        i = math.floor(x / self.grid_res)  # Grid contains x >= 0 only
        j = math.floor((y + self.grid_width / 2) / self.grid_res)   # Index along y
        if not (0 <= i < self.n_length_cells and 0 <= j < self.n_width_cells):
            return False  # Outside the grid counts as not free
        return self.occupancy_grid[i, j] == 0

    def check_collision(self, nearest_node, new_node):
        """
        This method should return whether the path between nearest and new_node is
        collision free.

        Args:
            nearest (Node): nearest node on the tree
            new_node (Node): new node from steering
        Returns:
            collision (bool): whether the path between the two nodes are in collision
                              with the occupancy grid
        """
        if not new_node.edge:
            return True
        if not self.is_free(nearest_node.x, nearest_node.y):
            return True
        for x, y in new_node.edge:
            if not self.is_free(x, y):
                return True
        return False

    def is_goal(self, latest_added_node, goal_x, goal_y):
        """
        This method should return whether the latest added node is close enough
        to the goal.

        Args:
            latest_added_node (Node): latest added node on the tree
            goal_x (double): x coordinate of the current goal
            goal_y (double): y coordinate of the current goal
        Returns:
            close_enough (bool): true if node is close enoughg to the goal
        """
        dx = latest_added_node.x - goal_x
        dy = latest_added_node.y - goal_y
        return dx ** 2 + dy ** 2 < self.goal_tolerance ** 2

    def goal_connection(self, node, goal_x, goal_y):
        """Return a collision-free forward connection ending within goal tolerance."""
        if self.reaches(node, TreeNode(goal_x, goal_y), tol=1e-6):
            return TreeNode(node.x, node.y, node.theta)
        edge = self.steer(node, (goal_x, goal_y))
        if (not edge.edge or not self.reaches(edge, TreeNode(goal_x, goal_y),
                                               tol=self.goal_tolerance)
                or self.check_collision(node, edge)):
            return None
        return edge

    def find_path(self, tree, latest_added_node):
        """
        This method returns a path as a list of Nodes connecting the starting point to
        the goal once the latest added node is close enough to the goal

        Args:
            tree ([]): current tree as a list of Nodes
            latest_added_node (Node): latest added node in the tree
        Returns:
            path ([]): valid path as a list of Nodes
        """
        path = []
        node = latest_added_node
        seen = set()
        while node is not None and id(node) not in seen:   # guard: a parent cycle would loop forever
            seen.add(id(node))
            path.append(node)
            node = node.parent
        path.reverse()
        return path

    # The following methods are needed for RRT* and not RRT
    def cost(self, node):
        """
        This method should return the cost of a node

        Args:
            node (Node): the current node the cost is calculated for
        Returns:
            cost (float): the cost value of the node
        """
        # cost of node is determined by the total distance of path from start to that node
        return node.cost

    def line_cost(self, n1, n2):
        """
        This method should return the cost of the straight line between n1 and n2

        Args:
            n1 (Node): node at one end of the straight line
            n2 (Node): node at the other end of the straint line
        Returns:
            cost (float): the cost value of the line
        """

        # Compatibility heuristic for candidate ranking only. Final edge costs
        # use the actual simulated trajectory via edge_cost().
        return math.hypot(n1.x - n2.x, n1.y - n2.y)

    def edge_cost(self, edge, start_node):
        """Length of the simulated (possibly curved) trajectory."""
        if not edge:
            return 0.0
        points = [(start_node.x, start_node.y)] + list(edge)
        return sum(math.hypot(b[0] - a[0], b[1] - a[1])
                   for a, b in zip(points, points[1:]))

    def propagate_costs(self, root, tree):
        """Recompute descendant costs after a subtree is rewired."""
        stack = [root]
        seen = {id(root)}
        while stack:
            parent = stack.pop()
            for child in (n for n in tree if n.parent is parent):
                if id(child) in seen:          # guard: never revisit (a cycle would loop forever)
                    continue
                seen.add(id(child))
                child.cost = parent.cost + self.edge_cost(child.edge, parent)
                stack.append(child)

    def near(self, tree, node, radius):
        """
        This method should return the neighborhood of nodes around the given node since we only care about nodes nearby

        Args:
            tree ([]): current tree as a list of Nodes
            node (Node): current node we're finding neighbors for
        Returns:
            neighborhood ([]): neighborhood of nodes as a list of Nodes
        """
        neighborhood = []
        for n in tree:
            if n is node:
                continue
            if math.hypot(n.x - node.x, n.y - node.y) <= radius:
                neighborhood.append(n)
        return neighborhood


    def compute(self, x: float, y: float, yaw: float, v: float, ranges: np.ndarray,
                angle_min: float, angle_increment: float, range_min: float = 0.0):
        """scan_callback + pose_callback + follow_path in one call, without ROS.

        1. first call: init_occupancy_grid; every call: update_occupancy_grid(ranges)
        2. goal from the waypoints (self.pp.find_goal_point_index + self.pp.goal_to_car_frame),
           clipped like the node
        3. grow the tree (pose_callback lines ~294-401)
        4. follow_path(points) -> return its steering and speed instead of publishing
        Returns: steer, speed, points (list of (x, y) in the CAR frame, for plotting)
        """
        if not getattr(self, "grid_initialized", False):
            self.init_occupancy_grid(angle_min, angle_increment, len(ranges))
        self.update_occupancy_grid(ranges, range_min)
        pos = np.array([x, y])
        self._la = self.track_lookahead
        L_goal = None
        if self.lookahead_per_speed > 0:
            self._la = float(np.clip(self.lookahead_per_speed * v, self.track_lookahead, self.max_lookahead))
            L_goal = max(self.L, self._la + 0.3)
        goal_map = self.track[self.pp.find_goal_point_index(pos, L_goal)][:2]
        gx, gy = self.pp.goal_to_car_frame(goal_map, pos, yaw)
        margin = 0.1
        gx = max(0.3, min(gx, self.grid_length / 2 - margin))
        gy = max(-self.grid_width / 2 + margin, min(gy, self.grid_width / 2 - margin))
        # Grow the tree
        tree = [TreeNode()]
        root = tree[0]
        best_node, best_dist_sq = root, gx ** 2 + gy ** 2  # Closest node to the goal so far
        path = None

        rewire = 0
        for _ in range(self.max_iter):
            # Goal bias
            sampled = (gx, gy) if np.random.rand() < self.goal_bias else self.sample()
            if sampled is None:
                continue
            nearest_node = tree[self.nearest(tree, sampled)]
            new_node = self.steer(nearest_node, sampled)#using input control u
            if self.check_collision(nearest_node, new_node):
                continue
            radius = self.get_radius(len(tree)) # radius dynamically change depending on tree size
            nearby_neighbors = self.near(tree, new_node, radius)

            # for rrt*
            # loop thru the neighbrors to find the node with lowest cost
            lowest_cost = self.cost(nearest_node) + self.line_cost(nearest_node, new_node)
            parent_node = nearest_node
            for neighbor in nearby_neighbors:
                if neighbor is nearest_node:
                    continue
                curr_cost = self.cost(neighbor) + self.line_cost(neighbor, new_node)
                if curr_cost >= lowest_cost:
                    continue
                potential_node = self.steer(neighbor, (new_node.x, new_node.y))
                if (not potential_node.edge or self.check_collision(neighbor, potential_node)
                        or not self.reaches(potential_node, new_node, tol=self.grid_res)):
                    continue
                lowest_cost = self.cost(neighbor) + self.edge_cost(potential_node.edge, neighbor)
                parent_node = neighbor
                new_node.edge = potential_node.edge
                new_node.x, new_node.y = potential_node.x, potential_node.y
                new_node.theta = potential_node.theta

            # The nearest node's candidate also needs an actual edge cost.
            if parent_node is nearest_node:
                lowest_cost = self.cost(nearest_node) + self.edge_cost(new_node.edge, nearest_node)

            new_node.parent = parent_node
            new_node.cost = lowest_cost

            tree.append(new_node)

            # rewire
            for neighbor in nearby_neighbors:
                if neighbor is parent_node:
                    continue
                # Rewiring an ancestor below its descendant would create a cycle.
                ancestor = new_node.parent
                is_ancestor = False
                hops = 0
                while ancestor is not None:
                    if ancestor is neighbor or hops > len(tree):   # hops: cycle guard
                        is_ancestor = True
                        break
                    ancestor = ancestor.parent
                    hops += 1
                if is_ancestor:
                    continue
                new_cost = new_node.cost + self.line_cost(new_node, neighbor)
                if new_cost >= self.cost(neighbor):
                    continue  # not cheaper, skip
                potential_node = self.steer(new_node, (neighbor.x, neighbor.y))
                if (not potential_node.edge or self.check_collision(new_node, potential_node)
                        or not self.reaches(potential_node, neighbor)):
                    continue  # car can't actually drive this edge
                new_cost = new_node.cost + self.edge_cost(potential_node.edge, new_node)
                if new_cost >= neighbor.cost:
                    continue
                neighbor.parent = new_node
                neighbor.cost = new_cost
                neighbor.edge = potential_node.edge
                neighbor.theta = potential_node.theta
                self.propagate_costs(neighbor, tree)
                rewire += 1

            d = (new_node.x - gx) ** 2 + (new_node.y - gy) ** 2
            if d < best_dist_sq:
                best_node, best_dist_sq = new_node, d
            # Keep searching to improve any feasible goal connection.

        # find cheapest node
        best_goal_node = None
        best_goal_edge = None
        for n in tree:
            goal_edge = self.goal_connection(n, gx, gy) if self.is_goal(n, gx, gy) else None
            if goal_edge is not None:
                goal_cost = n.cost + self.edge_cost(goal_edge.edge, n)
                best_cost = (best_goal_node.cost + self.edge_cost(best_goal_edge.edge, best_goal_node)
                             if best_goal_node is not None else float('inf'))
                if goal_cost < best_cost:
                    best_goal_node = n
                    best_goal_edge = goal_edge
        if best_goal_node is not None:
            path = self.find_path(tree, best_goal_node)
            if best_goal_edge.edge:
                goal_terminal = TreeNode(best_goal_edge.x, best_goal_edge.y,
                                         best_goal_edge.theta, parent=best_goal_node,
                                         edge=best_goal_edge.edge)
                goal_terminal.cost = best_goal_node.cost + self.edge_cost(best_goal_edge.edge, best_goal_node)
                path.append(goal_terminal)
        else:
            # nothing reached the goal so use closest node instead
            path = self.find_path(tree, best_node)

        points = [(path[0].x, path[0].y)]
        for node in path[1:]:
            points.extend(node.edge)
        steer, speed = self.follow_path(points)
        return steer, speed, points

    def follow_path(self, points) -> tuple[float, float]:
        """Node's follow_path, returning (steering, speed) instead of publishing."""
        if len(points) < 2:
            self.prev_curvature = 0.0
            return 0.0, 0.0
        target = points[-1]
        for px, py in points:
            if px ** 2 + py ** 2 >= self._la ** 2:
                target = (px, py)
                break
        tx, ty = target
        d_sq = tx ** 2 + ty ** 2
        curvature = 2.0 * ty / d_sq if d_sq > 1e-6 else 0.0
        steering = self.Kp * math.atan(self.wheelbase * curvature) + self.Kd * (curvature - self.prev_curvature)
        self.prev_curvature = curvature
        steering = max(-self.max_steer, min(steering, self.max_steer))
        if abs(steering) > 0.35:
            speed = self.max_V * math.exp(-2.0 * abs(steering) / 2.5)
        else:
            speed = self.max_V
        return float(steering), float(speed)
